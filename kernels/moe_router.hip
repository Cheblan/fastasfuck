#include "kernels/moe_router.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/math_utils.hpp"

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace faf::kernels {

namespace {

// One 32-lane group per token (a whole wave on gfx11's wave32; half of one on wave64 hardware - the shuffles
// use width 32, so correctness doesn't depend on the wave size). Decode is M = 1: a single group, latency-bound.
constexpr int kLanes = 32;
constexpr int64_t kMaxExperts = 1024;  // qwen4_exp has 512; up to 32 logits a lane in registers
constexpr int64_t kMaxTopK = kLanes;   // lane r holds the r-th pick
constexpr int64_t kMaxTokens = 0x7fffffff;

// The logits stay in registers: lane l holds experts l, l + 32, .. (NV of them, -inf past E) and its own best
// (value, index). A round is one 32-lane arg-max over the lanes' bests; only the lane whose best was picked marks it
// -inf and rescans its NV registers. The previous form rescanned all of E from LDS every round (9.6 us traced for
// E = 512, k = 10). Order: larger logit first, then lower index - within a lane the ascending scan with a strict >
// keeps the lower index, across lanes the compare does. Same picks, order and softmax code as before.
template <int NV>
__device__ inline void router_topk_wave(float (&v)[NV], int k, int lane, int32_t *id_row, float *coef_row,
                                        bool has_shared, int32_t shared_id, float sl) {
    auto lane_best = [&](float &bv, int &bi) {
        bv = -INFINITY, bi = INT_MAX;
#pragma unroll
        for (int j = 0; j < NV; ++j)
            if (v[j] > bv) bv = v[j], bi = lane + j * kLanes;
    };
    float lv;
    int li;
    lane_best(lv, li);
    float my_v = -INFINITY, top = 0.f;
    int my_i = -1;
    for (int r = 0; r < k; ++r) {
        float bv = lv;
        int bi = li;
        for (int off = kLanes / 2; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, kLanes);
            const int oi = __shfl_xor(bi, off, kLanes);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if (r == 0) top = bv;
        if (lane == r) my_v = bv, my_i = bi;
        if (bi == li) {  // this lane's best was picked (indices are unique to a lane)
#pragma unroll
            for (int j = 0; j < NV; ++j)
                if (lane + j * kLanes == bi) v[j] = -INFINITY;
            lane_best(lv, li);
        }
    }

    // Softmax over the k picks (= the full softmax renormalized over them).
    const float ex = lane < k ? expf(my_v - top) : 0.f;
    float sum = ex;
    for (int off = kLanes / 2; off > 0; off >>= 1) sum += __shfl_xor(sum, off, kLanes);
    if (lane < k) {
        id_row[lane] = my_i;
        coef_row[lane] = ex / sum;
    }
    if (has_shared && lane == 0) {
        id_row[k] = shared_id;
        coef_row[k] = 1.0f / (1.0f + expf(-sl));
    }
}

template <typename T, int NV>
__global__ void __launch_bounds__(kLanes)
    moe_router_kernel(const T *logits, int64_t ld, int E, int k, const T *shared, int64_t shared_ld, int32_t shared_id,
                      int32_t *ids, float *coef, int A, uint32_t *err) {
    const int64_t m = blockIdx.x;
    const int lane = threadIdx.x;
    const T *row = logits + m * ld;

    // Load; the smallest index of a non-finite logit (E = the shared one), INT_MAX if none.
    float v[NV];
    int bad = INT_MAX;
#pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int e = lane + j * kLanes;
        const float x = e < E ? load(row, e) : -INFINITY;
        v[j] = x;
        if (e < E && !isfinite(x) && e < bad) bad = e;
    }
    float sl = 0.f;
    if (shared != nullptr) {
        sl = load(shared, m * shared_ld);
        if (!isfinite(sl) && E < bad) bad = E;
    }
    for (int off = kLanes / 2; off > 0; off >>= 1) bad = min(bad, __shfl_xor(bad, off, kLanes));
    int32_t *id_row = ids + m * A;
    float *coef_row = coef + m * A;
    if (bad != INT_MAX) {
        if (lane == 0 && atomicCAS(&err[0], 0u, 1u) == 0u) {
            err[1] = (uint32_t)m;
            err[2] = (uint32_t)bad;
        }
        for (int a = lane; a < A; a += kLanes) {
            id_row[a] = -1;
            coef_row[a] = __builtin_nanf("");
        }
        return;
    }
    router_topk_wave<NV>(v, k, lane, id_row, coef_row, shared != nullptr, shared_id, sl);
}

constexpr int kAddThreads = 256;

// Grid (column slices, token rows): a block covers kAddThreads columns of one row. One block per row put a decode
// step's whole row on one workgroup (moe_shared_add_inject measured 15.7 us traced vs 3.4 + 1.9 for the two
// kernels it replaced); the first slice's block raises a row's error.
template <typename T>
__global__ void __launch_bounds__(kAddThreads)
    moe_shared_add_kernel(T *y, const T *s, const float *gate_logit, int64_t gate_ld, int64_t N, uint32_t gate_index,
                          uint32_t *err) {
    const int64_t m = blockIdx.y;
    const float gl = gate_logit[m * gate_ld];
    const bool ok = isfinite(gl);
    if (!ok && blockIdx.x == 0 && threadIdx.x == 0 && atomicCAS(&err[0], 0u, 1u) == 0u) {
        err[1] = (uint32_t)m;
        err[2] = gate_index;
    }
    const float g = ok ? 1.f / (1.f + expf(-gl)) : __builtin_nanf("");
    T *yr = y + m * N;
    const T *sr = s + m * N;
    const int64_t n = (int64_t)blockIdx.x * kAddThreads + threadIdx.x;
    if (n < N) store(yr, n, load(yr, n) + g * load(sr, n));
}

// moe_shared_add then hc_inject in one pass, bit-identical to the two kernels: y as moe_shared_add stores it, then
// each stream x[m, s*N + n] = fma(w_in[m, s], y, x) rounded once (hc_inject's arithmetic on the stored y).
template <typename T>
__global__ void __launch_bounds__(kAddThreads)
    moe_shared_add_inject_kernel(T *y, const T *s, const float *gate_logit, int64_t gate_ld, int64_t N,
                                 uint32_t gate_index, T *x, const float *w_in, uint32_t *err) {
    constexpr int kStreams = 4;
    const int64_t m = blockIdx.y;
    const float gl = gate_logit[m * gate_ld];
    const bool ok = isfinite(gl);
    if (!ok && blockIdx.x == 0 && threadIdx.x == 0 && atomicCAS(&err[0], 0u, 1u) == 0u) {
        err[1] = (uint32_t)m;
        err[2] = gate_index;
    }
    const float g = ok ? 1.f / (1.f + expf(-gl)) : __builtin_nanf("");
    float w[kStreams];
#pragma unroll
    for (int st = 0; st < kStreams; ++st) w[st] = w_in[m * kStreams + st];
    T *yr = y + m * N;
    const T *sr = s + m * N;
    T *xr = x + m * kStreams * N;
    const int64_t n = (int64_t)blockIdx.x * kAddThreads + threadIdx.x;
    if (n < N) {
        const float v = as_stored<T>(load(yr, n) + g * load(sr, n));
        store(yr, n, v);
#pragma unroll
        for (int st = 0; st < kStreams; ++st) store(xr, st * N + n, fmaf(w[st], v, load(xr, st * N + n)));
    }
}

}  // namespace

void moe_router(const void *logits, int64_t ld, int64_t M, int64_t E, int64_t k, const void *shared_logit,
                int64_t shared_ld, int32_t shared_id, int32_t *ids, float *coef, Act act, uint32_t *err,
                hipStream_t stream) {
    FAF_CHECK(logits != nullptr && ids != nullptr && coef != nullptr && err != nullptr,
                "moe_router: null pointer (logits=", logits, ", ids=", (const void *)ids, ", coef=", (const void *)coef,
                ", err=", (const void *)err, ")");
    FAF_CHECK(M >= 1 && M <= kMaxTokens, "moe_router: M = ", M, " tokens, expected 1..", kMaxTokens);
    FAF_CHECK(E >= 1 && E <= kMaxExperts, "moe_router: E = ", E, " experts, expected 1..", kMaxExperts);
    FAF_CHECK(k >= 1 && k <= E && k <= kMaxTopK, "moe_router: k = ", k, ", expected 1..min(E = ", E, ", ",
                kMaxTopK, ")");
    FAF_CHECK(ld >= E, "moe_router: logits row stride ld = ", ld, " < E = ", E);
    if (shared_logit != nullptr) {
        FAF_CHECK(shared_ld >= 1, "moe_router: shared_ld = ", shared_ld, ", expected >= 1");
        FAF_CHECK(shared_id >= 0, "moe_router: shared_id = ", shared_id, ", expected >= 0 (its expert row block)");
    }
    FAF_CHECK((const void *)ids != (const void *)coef, "moe_router: ids and coef are the same buffer");
    const int A = (int)k + (shared_logit != nullptr ? 1 : 0);
    dim3 grid((unsigned)M), block(kLanes);
    FAF_CHECK(act == Act::F32 || act == Act::BF16, "moe_router: unsupported activation dtype ", (int)act);
    // Logits per lane: 16 covers qwen4_exp's 512 (4, 8 for smaller E keep the scan short), 32 the 1024 limit.
    const int nv = E <= 128 ? 4 : E <= 256 ? 8 : E <= 512 ? 16 : 32;
    auto go = [&](auto tag, auto nvc) {
        using T = decltype(tag);
        moe_router_kernel<T, decltype(nvc)::value><<<grid, block, 0, stream>>>(
            static_cast<const T *>(logits), ld, (int)E, (int)k, static_cast<const T *>(shared_logit), shared_ld,
            shared_id, ids, coef, A, err);
    };
    auto by_nv = [&](auto tag) {
        switch (nv) {
            case 4: go(tag, std::integral_constant<int, 4>{}); break;
            case 8: go(tag, std::integral_constant<int, 8>{}); break;
            case 16: go(tag, std::integral_constant<int, 16>{}); break;
            default: go(tag, std::integral_constant<int, 32>{}); break;
        }
    };
    if (act == Act::F32) by_nv(float{});
    else by_nv(uint16_t{});
    FAF_HIP_CHECK_LAUNCH("moe_router ", act_name(act), " M=", M, " E=", E, " k=", k,
                           shared_logit ? " +shared" : "");
}

void moe_shared_add(void *y, const void *s, const float *gate_logit, int64_t gate_ld, int64_t M, int64_t N,
                    uint32_t gate_index, Act act, uint32_t *err, hipStream_t stream) {
    FAF_CHECK(y != nullptr && s != nullptr && gate_logit != nullptr && err != nullptr, "moe_shared_add: null pointer (y=",
                y, ", s=", s, ", gate_logit=", (const void *)gate_logit, ", err=", (const void *)err, ")");
    FAF_CHECK(M >= 1 && M <= kMaxTokens, "moe_shared_add: M = ", M, " tokens, expected 1..", kMaxTokens);
    FAF_CHECK(N >= 1 && N <= (1ll << 24), "moe_shared_add: N = ", N, ", expected 1..2^24");
    FAF_CHECK(gate_ld >= 1, "moe_shared_add: gate_ld = ", gate_ld, ", expected >= 1");
    FAF_CHECK(act == Act::F32 || act == Act::BF16, "moe_shared_add: unsupported activation dtype ", (int)act);
    const int64_t bytes = M * N * (act == Act::F32 ? 4 : 2);
    const auto yb = reinterpret_cast<uintptr_t>(y), sb = reinterpret_cast<uintptr_t>(s);
    FAF_CHECK(yb + (uintptr_t)bytes <= sb || sb + (uintptr_t)bytes <= yb, "moe_shared_add: s [", s, ", +", bytes,
                " B) overlaps y [", y, ", +", bytes, " B)");
    FAF_CHECK(M <= 65535, "moe_shared_add: M = ", M, " tokens, at most 65535 (grid.y)");
    dim3 grid((unsigned)((N + kAddThreads - 1) / kAddThreads), (unsigned)M), block(kAddThreads);
    if (act == Act::F32)
        moe_shared_add_kernel<float><<<grid, block, 0, stream>>>(static_cast<float *>(y), static_cast<const float *>(s),
                                                                 gate_logit, gate_ld, N, gate_index, err);
    else
        moe_shared_add_kernel<uint16_t><<<grid, block, 0, stream>>>(static_cast<uint16_t *>(y),
                                                                    static_cast<const uint16_t *>(s), gate_logit,
                                                                    gate_ld, N, gate_index, err);
    FAF_HIP_CHECK_LAUNCH("moe_shared_add ", act_name(act), " M=", M, " N=", N);
}

void moe_shared_add_inject(void *y, const void *s, const float *gate_logit, int64_t gate_ld, int64_t M, int64_t N,
                           uint32_t gate_index, void *x, const float *w_in, int64_t H, Act act, uint32_t *err,
                           hipStream_t stream) {
    const char *fn = "moe_shared_add_inject";
    FAF_CHECK(y != nullptr && s != nullptr && gate_logit != nullptr && err != nullptr && x != nullptr && w_in != nullptr,
                fn, ": null pointer (y=", y, ", s=", s, ", gate_logit=", (const void *)gate_logit, ", x=", x,
                ", w_in=", (const void *)w_in, ", err=", (const void *)err, ")");
    FAF_CHECK(M >= 1 && M <= kMaxTokens, fn, ": M = ", M, " tokens, expected 1..", kMaxTokens);
    FAF_CHECK(N >= 1 && N <= (1ll << 24), fn, ": N = ", N, ", expected 1..2^24");
    FAF_CHECK(H == 4, fn, ": H = ", H, " streams, expected 4 (qwen4_exp's hc_count)");
    FAF_CHECK(gate_ld >= 1, fn, ": gate_ld = ", gate_ld, ", expected >= 1");
    FAF_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    const int64_t es = act == Act::F32 ? 4 : 2, ybytes = M * N * es, xbytes = M * H * N * es;
    const auto yb = reinterpret_cast<uintptr_t>(y), sb = reinterpret_cast<uintptr_t>(s), xb = reinterpret_cast<uintptr_t>(x);
    auto apart = [](uintptr_t a, int64_t an, uintptr_t b, int64_t bn) { return a + (uintptr_t)an <= b || b + (uintptr_t)bn <= a; };
    FAF_CHECK(apart(yb, ybytes, sb, ybytes), fn, ": s [", s, ", +", ybytes, " B) overlaps y [", y, ", +", ybytes, " B)");
    FAF_CHECK(apart(xb, xbytes, yb, ybytes) && apart(xb, xbytes, sb, ybytes), fn, ": x [", x, ", +", xbytes,
                " B) overlaps y [", y, "] or s [", s, "] (", ybytes, " B each)");
    FAF_CHECK(M <= 65535, fn, ": M = ", M, " tokens, at most 65535 (grid.y)");
    dim3 grid((unsigned)((N + kAddThreads - 1) / kAddThreads), (unsigned)M), block(kAddThreads);
    if (act == Act::F32)
        moe_shared_add_inject_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<float *>(y), static_cast<const float *>(s), gate_logit, gate_ld, N, gate_index,
            static_cast<float *>(x), w_in, err);
    else
        moe_shared_add_inject_kernel<uint16_t><<<grid, block, 0, stream>>>(
            static_cast<uint16_t *>(y), static_cast<const uint16_t *>(s), gate_logit, gate_ld, N, gate_index,
            static_cast<uint16_t *>(x), w_in, err);
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " M=", M, " N=", N);
}

void report_router_error(const uint32_t e[3], const char *what) {
    FAF_CHECK(e[0] == 0, what, ": non-finite router logit at token ", e[1], ", expert ", e[2],
                " (E = the shared-expert gate); that token's ids are -1 and its coefficients NaN");
}

namespace {

constexpr int kFusedLinThreads = 256;
constexpr int kW8 = 8;

template <int MR, int NV>
__global__ void __launch_bounds__(kFusedLinThreads)
    linear_bf16w_moe_router_kernel(const uint16_t *x, const uint16_t *w, float *logits, int64_t E, int64_t K, int KS,
                                   int k, bool has_shared, int32_t shared_id, int32_t *ids, float *coef, int A,
                                   uint32_t *err, uint32_t *done_cnt) {
    __shared__ float part[kFusedLinThreads / 32][MR];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int64_t N = E + 1;
    const int64_t n = (int64_t)blockIdx.x * (kFusedLinThreads / 32 / KS) + wave / KS;
    const int ks = wave % KS;

    float acc[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) acc[r] = 0.f;
    if (n < N) {
        const uint4 *wr = reinterpret_cast<const uint4 *>(w + n * K);
        const int64_t step = (int64_t)KS * 32 * kW8;
        const int64_t k0 = ((int64_t)ks * 32 + lane) * kW8;
        uint4 next_u = (k0 < K) ? wr[k0 / kW8] : make_uint4(0, 0, 0, 0);
        for (int64_t kk = k0; kk < K; kk += step) {
            const uint4 u = next_u;
            if (kk + step < K) next_u = wr[(kk + step) / kW8];
            const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
            float wv[kW8];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                wv[2 * j] = __uint_as_float(w4[j] << 16), wv[2 * j + 1] = __uint_as_float(w4[j] & 0xffff0000u);
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                const uint4 xu = *reinterpret_cast<const uint4 *>(x + r * K + kk);
                const uint32_t x4[4] = {xu.x, xu.y, xu.z, xu.w};
                float xv[kW8];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    xv[2 * j] = __uint_as_float(x4[j] << 16), xv[2 * j + 1] = __uint_as_float(x4[j] & 0xffff0000u);
#pragma unroll
                for (int j = 0; j < kW8; ++j) acc[r] = fmaf(xv[j], wv[j], acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; ++r)
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_xor(acc[r], off, 32);
    if (KS == 1) {
        if (lane == 0 && n < N) {
#pragma unroll
            for (int r = 0; r < MR; ++r) logits[r * N + n] = acc[r];
        }
    } else {
        if (lane == 0)
#pragma unroll
            for (int r = 0; r < MR; ++r) part[wave][r] = acc[r];
        __syncthreads();
        if (lane == 0 && ks == 0 && n < N) {
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                float v = 0.f;
                for (int i = 0; i < KS; ++i) v += part[wave + i][r];
                logits[r * N + n] = v;
            }
        }
    }

    __syncthreads();
    __threadfence();
    __shared__ bool is_last;
    if (threadIdx.x == 0) {
        const uint32_t done = atomicAdd(done_cnt, 1u) + 1u;
        is_last = (done == gridDim.x);
    }
    __syncthreads();
    if (!is_last) return;
    if (threadIdx.x == 0) *done_cnt = 0u;

    // One wave32 per token m = 0..MR-1 (MR <= 8 <= 8 waves/block).
    if (wave >= MR) return;
    const int64_t m = wave;
    const float *row = logits + m * N;

    float v[NV];
    int bad = INT_MAX;
#pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int e = lane + j * kLanes;
        const float lv_e = e < E ? row[e] : -INFINITY;
        v[j] = lv_e;
        if (e < E && !isfinite(lv_e) && e < bad) bad = e;
    }
    float sl = 0.f;
    if (has_shared) {
        sl = row[E];
        if (!isfinite(sl) && E < bad) bad = (int)E;
    }
    for (int off = kLanes / 2; off > 0; off >>= 1) bad = min(bad, __shfl_xor(bad, off, kLanes));
    int32_t *id_row = ids + m * A;
    float *coef_row = coef + m * A;
    if (bad != INT_MAX) {
        if (lane == 0 && atomicCAS(&err[0], 0u, 1u) == 0u) {
            err[1] = (uint32_t)m;
            err[2] = (uint32_t)bad;
        }
        for (int a = lane; a < A; a += kLanes) {
            id_row[a] = -1;
            coef_row[a] = __builtin_nanf("");
        }
        return;
    }
    router_topk_wave<NV>(v, k, lane, id_row, coef_row, has_shared, shared_id, sl);
}

}  // namespace

void linear_bf16w_moe_router(const uint16_t *x, const uint16_t *w, float *logits, int64_t M, int64_t E, int64_t K,
                             int64_t k, bool has_shared, int32_t shared_id, int32_t *ids, float *coef, uint32_t *err,
                             uint32_t *done_cnt, hipStream_t stream) {
    FAF_CHECK(M >= 1 && M <= 8, "linear_bf16w_moe_router: M = ", M, ", expected 1..8");
    FAF_CHECK(E >= 1 && E <= 512, "linear_bf16w_moe_router: E = ", E, ", expected 1..512");
    FAF_CHECK(K % kW8 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(w) % 16 == 0,
                "linear_bf16w_moe_router: alignment/K requirement failed");
    FAF_CHECK(device_warp_size(kFusedLinThreads) == 32, "linear_bf16w_moe_router: needs wave32");
    const int waves = kFusedLinThreads / 32;
    const int64_t per_wave_load = 32 * kW8;
    int KS = 1;
    while (KS < 8 && K > 5 * per_wave_load * KS) KS *= 2;
    const int64_t rows_per_block = waves / KS;
    const int64_t N = E + 1;
    const int A = (int)k + (has_shared ? 1 : 0);
    const int nv = E <= 128 ? 4 : E <= 256 ? 8 : 16;
    dim3 grid((unsigned)((N + rows_per_block - 1) / rows_per_block)), block(kFusedLinThreads);

    auto launch_nv = [&](auto mr_tag, auto nv_tag) {
        linear_bf16w_moe_router_kernel<decltype(mr_tag)::value, decltype(nv_tag)::value><<<grid, block, 0, stream>>>(
            x, w, logits, E, K, KS, (int)k, has_shared, shared_id, ids, coef, A, err, done_cnt);
    };
    auto by_nv = [&](auto mr_tag) {
        switch (nv) {
            case 4: launch_nv(mr_tag, std::integral_constant<int, 4>{}); break;
            case 8: launch_nv(mr_tag, std::integral_constant<int, 8>{}); break;
            default: launch_nv(mr_tag, std::integral_constant<int, 16>{}); break;
        }
    };
    switch ((int)M) {
        case 1: by_nv(std::integral_constant<int, 1>{}); break;
        case 2: by_nv(std::integral_constant<int, 2>{}); break;
        case 3: by_nv(std::integral_constant<int, 3>{}); break;
        case 4: by_nv(std::integral_constant<int, 4>{}); break;
        case 5: by_nv(std::integral_constant<int, 5>{}); break;
        case 6: by_nv(std::integral_constant<int, 6>{}); break;
        case 7: by_nv(std::integral_constant<int, 7>{}); break;
        default: by_nv(std::integral_constant<int, 8>{}); break;
    }
    FAF_HIP_CHECK_LAUNCH("linear_bf16w_moe_router M=", M, " E=", E, " K=", K);
}

namespace {

__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

__launch_bounds__(32) __global__
void sigmoid_bias_router_topk_wave32_kernel(const float *__restrict__ logits, const float *__restrict__ bias,
                                            int32_t *__restrict__ topk_ids, float *__restrict__ topk_weights,
                                            int64_t T_len, int64_t K, float routed_scale) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    const int lane = threadIdx.x;
    const float *row = logits + t * 512;
    float sc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + i * 32;
        sc[i] = sigmoid_f32(row[e]) + bias[e];
    }

    int32_t sel_id[16];
    float sel_w[16];
    float w_sum = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = sc[i];
            const int32_t e = lane + i * 32;
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if ((best_i & 31) == lane) {
            sc[best_i >> 5] = -FLT_MAX;
        }
        if (lane == 0) {
            const float w = sigmoid_f32(row[best_i]);
            sel_id[k] = best_i;
            sel_w[k] = w;
            w_sum += w;
        }
    }

    if (lane == 0) {
        const float inv = (w_sum > 0.0f) ? (routed_scale / w_sum) : 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            topk_ids[t * K + k] = sel_id[k];
            topk_weights[t * K + k] = sel_w[k] * inv;
        }
    }
}

__launch_bounds__(256) __global__
void sigmoid_bias_router_topk_kernel(const float *__restrict__ logits, const float *__restrict__ bias,
                                     int32_t *__restrict__ topk_ids, float *__restrict__ topk_weights, int64_t T_len,
                                     int64_t E, int64_t K, float routed_scale) {
    __shared__ float s_scores[512];
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    const float *row = logits + t * E;
    for (int64_t e = threadIdx.x; e < E; e += blockDim.x) {
        s_scores[e] = sigmoid_f32(row[e]) + bias[e];
    }
    __syncthreads();

    float w_sum = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7fffffff;
        for (int64_t e = threadIdx.x; e < E; e += blockDim.x) {
            const float v = s_scores[e];
            if (v > best_v || (v == best_v && static_cast<int32_t>(e) < best_i)) {
                best_v = v;
                best_i = static_cast<int32_t>(e);
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(best_v, off, 32);
            const int32_t oi = __shfl_down(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        const int lane = threadIdx.x & 31;
        const int wid = threadIdx.x >> 5;
        if (lane == 0) {
            s_val[wid] = best_v;
            s_idx[wid] = best_i;
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_val[lane] : -FLT_MAX;
            int32_t bi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down(bv, off, 32);
                const int32_t oi = __shfl_down(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_idx[0] = bi;
                s_scores[bi] = -FLT_MAX;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int32_t chosen = s_idx[0];
            const float w = sigmoid_f32(row[chosen]);
            topk_ids[t * K + k] = chosen;
            topk_weights[t * K + k] = w;
            w_sum += w;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const float inv = (w_sum > 0.0f) ? (routed_scale / w_sum) : 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            topk_weights[t * K + k] *= inv;
        }
    }
}

}  // namespace

void sigmoid_bias_router_topk(const float *logits, const float *bias, int32_t *topk_ids, float *topk_weights,
                              int64_t T, int64_t E, int64_t K, float routed_scale, hipStream_t stream) {
    if (T <= 0) return;
    FAF_CHECK(E <= 512 && K >= 1 && K <= E, "sigmoid_bias_router_topk: unsupported E=", E, " K=", K);
    if (E == 512 && K <= 16) {
        hipLaunchKernelGGL(sigmoid_bias_router_topk_wave32_kernel, dim3((unsigned)T), dim3(32), 0, stream, logits, bias,
                           topk_ids, topk_weights, T, K, routed_scale);
    } else {
        hipLaunchKernelGGL(sigmoid_bias_router_topk_kernel, dim3((unsigned)T), dim3(256), 0, stream, logits, bias,
                           topk_ids, topk_weights, T, E, K, routed_scale);
    }
    FAF_HIP_CHECK(hipGetLastError(), "sigmoid_bias_router_topk launch");
}

}  // namespace faf::kernels
