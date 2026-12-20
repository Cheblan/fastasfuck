#include "kernels/moe_grouped.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/qsplit.hpp"
#include "kernels/wmma_gemm.hpp"

#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace faf::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int kRouteThreads = 1024;  // one per bucket: E experts + the invalid-id bucket
constexpr int R = kMoeTileRows;
__device__ inline float get_partial(const float *p, int64_t i, bool bf16) {
    return bf16 ? bf16_bits_to_f32(reinterpret_cast<const uint16_t *>(p)[i]) : p[i];
}

constexpr int RW = kMoeWmmaTileRows, RX = kMoeWmmaWideRows;
struct RouteLayout {
    int64_t S, E, Tmax, WTmax, XTmax;
    __host__ __device__ int64_t offsets() const { return 4; }
    __host__ __device__ int64_t slots() const { return offsets() + E + 2; }
    __host__ __device__ int64_t tile_bucket() const { return slots() + S; }
    __host__ __device__ int64_t tile_start() const { return tile_bucket() + Tmax; }
    __host__ __device__ int64_t wtile_bucket() const { return tile_start() + Tmax; }
    __host__ __device__ int64_t wtile_start() const { return wtile_bucket() + WTmax; }
    __host__ __device__ int64_t xtile_bucket() const { return wtile_start() + WTmax; }
    __host__ __device__ int64_t xtile_start() const { return xtile_bucket() + XTmax; }
    __host__ __device__ int64_t n_xtiles() const { return xtile_start() + XTmax; }
    __host__ __device__ int64_t htile_bucket() const { return n_xtiles() + 1; }
    __host__ __device__ int64_t htile_start() const { return htile_bucket() + WTmax; }
    __host__ __device__ int64_t hxtile_bucket() const { return htile_start() + WTmax; }
    __host__ __device__ int64_t hxtile_start() const { return hxtile_bucket() + XTmax; }
    __host__ __device__ int64_t n_htiles() const { return hxtile_start() + XTmax; }
    __host__ __device__ int64_t n_hxtiles() const { return n_htiles() + 1; }
    __host__ __device__ int64_t ints() const { return n_hxtiles() + 1; }
};
__host__ __device__ inline RouteLayout route_layout(int64_t S, int64_t E) {
    const int64_t Tmax = S <= 0 ? 0 : (S < S / R + E + 2 ? S : S / R + E + 2);
    const int64_t WTmax = S <= 0 ? 0 : (S < S / RW + E + 2 ? S : S / RW + E + 2);
    const int64_t XTmax = S <= 0 ? 0 : (S < S / RX + E + 2 ? S : S / RX + E + 2);
    return {S, E, Tmax, WTmax, XTmax};
}
inline RouteLayout route_layout(int64_t M, int64_t A, int64_t E) {
    return route_layout(M * A, E);
}

// Exclusive scan of v over the block's kRouteThreads (1024 = 32 x Wave32) threads using __shfl_up;
// 2 barriers instead of 22, 100% identical exclusive prefix sums and total.
__device__ int block_exclusive_scan(int v, int *buf, int *total) {
    const int t = threadIdx.x;
    const int lane = t & 31, wave = t >> 5;
    int incl = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int add = __shfl_up(incl, off, 32);
        if (lane >= off) incl += add;
    }
    if (lane == 31) buf[wave] = incl;
    __syncthreads();
    if (wave == 0) {
        int wv = buf[lane];
        const int orig = wv;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int add = __shfl_up(wv, off, 32);
            if (lane >= off) wv += add;
        }
        buf[lane] = wv - orig;
        if (lane == 31) buf[32] = wv;
    }
    __syncthreads();
    *total = buf[32];
    return buf[wave] + (incl - v);
}

// One block. Counting sort by bucket (expert b, or b == E: invalid ids) with LDS atomics, each thread taking
// every kRouteThreads-th slot: counts, scans for the bucket and tile offsets, then placement through per-bucket
// cursors. The order of slots within a bucket depends on the atomics, and nothing else does: every output row of the
// grouped GEMMs is computed from its own input row only, never from its tile mates. The first invalid slot (in slot
// order, an atomic minimum) is what err reports.
__global__ void __launch_bounds__(kRouteThreads)
    moe_route_kernel(const int32_t *ids, int64_t S, int64_t E, int64_t Tmax, int64_t WTmax, int64_t XTmax, int32_t *ws,
                     uint32_t *err) {
    __shared__ int cnt[kRouteThreads], cursor[kRouteThreads], buf[kRouteThreads];
    __shared__ int first_bad;
    const int t = threadIdx.x;
    const bool owner = t <= E;
    cnt[t] = 0;
    if (t == 0) first_bad = 0x7fffffff;
    __syncthreads();
    for (int64_t s = t; s < S; s += kRouteThreads) {
        const int32_t id = ids[s];
        const bool bad = id < 0 || id >= E;
        atomicAdd(&cnt[bad ? E : id], 1);
        if (bad) atomicMin(&first_bad, (int)s);
    }
    __syncthreads();
    if (t == 0 && first_bad != 0x7fffffff && atomicCAS(&err[0], 0u, 1u) == 0u) {
        err[1] = (uint32_t)ids[first_bad];
        err[2] = (uint32_t)first_bad;
    }
    const int count = owner ? cnt[t] : 0;
    int total_slots, total_tiles;
    const int start = block_exclusive_scan(count, buf, &total_slots);
    const int tiles = (count + R - 1) / R;
    const int tile0 = block_exclusive_scan(tiles, buf, &total_tiles);
    int total_wtiles, total_xtiles, total_htiles, total_hxtiles;
    const int wtiles = (count + RW - 1) / RW;
    const int wtile0 = block_exclusive_scan(wtiles, buf, &total_wtiles);
    const int xtiles = (count + RX - 1) / RX;
    const int xtile0 = block_exclusive_scan(xtiles, buf, &total_xtiles);
    const int full = count / RX, rem = count % RX;
    const int htiles = (rem > 0 && rem <= RW) ? 1 : 0;
    const int htile0 = block_exclusive_scan(htiles, buf, &total_htiles);
    const int hxtiles = full + (rem > RW ? 1 : 0);
    const int hxtile0 = block_exclusive_scan(hxtiles, buf, &total_hxtiles);
    int32_t *offsets = ws + 4, *slots = offsets + E + 2, *tile_bucket = slots + S, *tile_start = tile_bucket + Tmax;
    int32_t *wtile_bucket = tile_start + Tmax, *wtile_start = wtile_bucket + WTmax;
    int32_t *xtile_bucket = wtile_start + WTmax, *xtile_start = xtile_bucket + XTmax;
    int32_t *htile_bucket = xtile_start + XTmax + 1, *htile_start = htile_bucket + WTmax;
    int32_t *hxtile_bucket = htile_start + WTmax, *hxtile_start = hxtile_bucket + XTmax;
    if (owner) {
        offsets[t] = start;
        cursor[t] = start;
        for (int i = 0; i < tiles; ++i) tile_bucket[tile0 + i] = t, tile_start[tile0 + i] = start + i * R;
        for (int i = 0; i < wtiles; ++i) wtile_bucket[wtile0 + i] = t, wtile_start[wtile0 + i] = start + i * RW;
        for (int i = 0; i < xtiles; ++i) xtile_bucket[xtile0 + i] = t, xtile_start[xtile0 + i] = start + i * RX;
        if (htiles) htile_bucket[htile0] = t, htile_start[htile0] = start + full * RX;
        for (int i = 0; i < hxtiles; ++i) hxtile_bucket[hxtile0 + i] = t, hxtile_start[hxtile0 + i] = start + i * RX;
    }
    if (t == 0) {
        ws[0] = total_tiles, ws[1] = (int32_t)S, ws[2] = (int32_t)E, ws[3] = total_wtiles;
        offsets[E + 1] = total_slots;
        xtile_start[XTmax] = total_xtiles;  // n_xtiles
        hxtile_start[XTmax] = total_htiles;  // n_htiles
        hxtile_start[XTmax + 1] = total_hxtiles;  // n_hxtiles
    }
    __syncthreads();
    for (int64_t s = t; s < S; s += kRouteThreads) {
        const int32_t id = ids[s];
        slots[atomicAdd(&cursor[(id < 0 || id >= E) ? E : id], 1)] = (int32_t)s;
    }
}


// y[m, n] = sum_a coef[m, a] * partial[m * A + a, n], a in order, rounded once; NaN if any of token m's ids is
// invalid (checked here too, so the row is NaN whatever that slot's partial holds). V consecutive columns a thread
// (V = 8: one 16-byte load of BF16 partials a slot, N % 8 == 0); each column's sum is the V = 1 form's, so the
// outputs are bit-identical. One BF16 column a thread (2-byte loads) moved ~171 GB/s at the served shape.
template <int V> struct PartialLoad;
template <> struct PartialLoad<1> {
    __device__ static void run(const float *p, int64_t i, bool bf16, float (&v)[1]) { v[0] = get_partial(p, i, bf16); }
};
template <> struct PartialLoad<8> {
    __device__ static void run(const float *p, int64_t i, bool bf16, float (&v)[8]) {
        if (bf16) {
            const uint4 u = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint16_t *>(p) + i);
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) v[2 * j] = __uint_as_float(w[j] << 16), v[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        } else {
            const float4 a = reinterpret_cast<const float4 *>(p + i)[0], b = reinterpret_cast<const float4 *>(p + i)[1];
            v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
        }
    }
};
template <typename T, int V> __device__ inline void store_v(T *y, int64_t i, const float (&v)[V]) {
    if constexpr (V == 1) {
        store(y, i, v[0]);
    } else if constexpr (sizeof(T) == 2) {
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = (uint32_t)f32_to_bf16_bits(v[2 * j]) | ((uint32_t)f32_to_bf16_bits(v[2 * j + 1]) << 16);
        *reinterpret_cast<uint4 *>(y + i) = make_uint4(w[0], w[1], w[2], w[3]);
    } else {
        reinterpret_cast<float4 *>(y + i)[0] = make_float4(v[0], v[1], v[2], v[3]);
        reinterpret_cast<float4 *>(y + i)[1] = make_float4(v[4], v[5], v[6], v[7]);
    }
}
template <typename T, int V> __device__ inline void load_v(const T *p, int64_t i, float (&v)[V]) {
    if constexpr (V == 1) {
        v[0] = sizeof(T) == 2 ? bf16_bits_to_f32((uint16_t)p[i]) : (float)p[i];
    } else if constexpr (sizeof(T) == 2) {
        const uint4 u = *reinterpret_cast<const uint4 *>(p + i);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) v[2 * j] = __uint_as_float(w[j] << 16), v[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
    } else {
        const float4 a = reinterpret_cast<const float4 *>(p + i)[0], b = reinterpret_cast<const float4 *>(p + i)[1];
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    }
}
// The value v reads back as once stored in T (BF16: rounded once).
template <typename T> __device__ inline float as_stored(float v) {
    if constexpr (sizeof(T) == 2) return bf16_bits_to_f32(f32_to_bf16_bits(v));
    else return v;
}
// SH: the shared expert's gated add folded in (MoeSharedAdd): y = stored(sum) + g s, moe_shared_add's arithmetic.
template <typename T, int V, bool SH>
__global__ void __launch_bounds__(kThreads)
    combine_reduce_kernel(const float *partial, const int32_t *ids, const float *coef, int64_t M, int64_t A,
                          int64_t E, int64_t N, T *y, bool pbf16, const T *s, const float *gate_logit, int64_t gate_ld,
                          uint32_t gate_index, uint32_t *err) {
    const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * V;
    if (i >= M * N) return;
    const int64_t m = i / N, n = i % N;  // N % V == 0: the V columns lie in one row
    bool ok = true;
    float v[V] = {};
    for (int64_t a = 0; a < A; ++a) {
        const int32_t id = ids[m * A + a];
        ok = ok && id >= 0 && id < E;
        const float c = coef[m * A + a];
        float p[V];
        PartialLoad<V>::run(partial, (m * A + a) * N + n, pbf16, p);
#pragma unroll
        for (int j = 0; j < V; ++j) v[j] = fmaf(c, p[j], v[j]);
    }
    if (!ok)
#pragma unroll
        for (int j = 0; j < V; ++j) v[j] = __int_as_float(0x7fc00000);
    if constexpr (SH) {
        const float gl = gate_logit[m * gate_ld];
        const bool gok = isfinite(gl);
        if (!gok && n == 0 && atomicCAS(&err[0], 0u, 1u) == 0u) {
            err[1] = (uint32_t)m;
            err[2] = gate_index;
        }
        const float g = gok ? 1.f / (1.f + expf(-gl)) : __builtin_nanf("");
        float sv[V];
        load_v<T, V>(s, i, sv);
#pragma unroll
        for (int j = 0; j < V; ++j) v[j] = as_stored<T>(v[j]) + g * sv[j];
    }
    store_v<T, V>(y, i, v);
}

// Fused combine_reduce + hc_inject_inv for prefill (BF16, N_DIM in {2048, 2560}, H=4, N_DIM/8 threads).
// Partial reduction in registers, shared expert add in registers, x updated and stored,
// and exact stride-256 warp-shfl tree reduction for 100% bit-identical inv[m, s].
template <typename T, int N_DIM>
__global__ void __launch_bounds__(N_DIM / 8)
combine_reduce_inject_inv_kernel(const float *partial, const int32_t *ids, const float *coef,
                                 int64_t M, int64_t A, int64_t E, int64_t N, bool pbf16,
                                 const T *s, const float *gate_logit, int64_t gate_ld,
                                 uint32_t gate_index, uint32_t *err,
                                 T *x, const float *w_in, float eps, float *inv) {
    constexpr int V = 8;
    constexpr int kStrideIters = N_DIM / 256;
    const int64_t m = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t n = (int64_t)tid * V;
    const int64_t i = m * N + n;

    bool ok = true;
    float v[V] = {};
    for (int64_t a = 0; a < A; ++a) {
        const int32_t id = ids[m * A + a];
        ok = ok && id >= 0 && id < E;
        const float c = coef[m * A + a];
        float p[V];
        PartialLoad<V>::run(partial, (m * A + a) * N + n, pbf16, p);
#pragma unroll
        for (int j = 0; j < V; ++j) v[j] = fmaf(c, p[j], v[j]);
    }
    if (!ok)
#pragma unroll
        for (int j = 0; j < V; ++j) v[j] = __int_as_float(0x7fc00000);

    const float gl = gate_logit[m * gate_ld];
    const bool gok = isfinite(gl);
    if (!gok && n == 0 && atomicCAS(&err[0], 0u, 1u) == 0u) {
        err[1] = (uint32_t)m;
        err[2] = gate_index;
    }
    const float g = gok ? 1.f / (1.f + expf(-gl)) : __builtin_nanf("");
    float sv[V];
    load_v<T, V>(s, i, sv);
    float yv[V];
#pragma unroll
    for (int j = 0; j < V; ++j) yv[j] = as_stored<T>(as_stored<T>(v[j]) + g * sv[j]);

    __shared__ __attribute__((aligned(16))) uint16_t x_lds[N_DIM];
    __shared__ float red[256];

    for (int stream_s = 0; stream_s < 4; ++stream_s) {
        const float ws = w_in[m * 4 + stream_s];
        T *xs = x + (m * 4 + stream_s) * N;
        float xv[V];
        load_v<T, V>(xs, n, xv);

        uint16_t b[V];
#pragma unroll
        for (int j = 0; j < V; ++j) {
            b[j] = f32_to_bf16_bits(fmaf(ws, yv[j], xv[j]));
        }

        uint32_t w4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w4[j] = (uint32_t)b[2 * j] | ((uint32_t)b[2 * j + 1] << 16);
        }
        const uint4 u4 = make_uint4(w4[0], w4[1], w4[2], w4[3]);
        *reinterpret_cast<uint4 *>(xs + n) = u4;
        *reinterpret_cast<uint4 *>(x_lds + n) = u4;

        lds_barrier();

        if (tid < 256) {
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < kStrideIters; ++k) {
                const float val = bf16_bits_to_f32(x_lds[tid + k * 256]);
                ss = fmaf(val, val, ss);
            }
            red[tid] = ss;
        }
        lds_barrier();

        if (tid < 128) {
            red[tid] += red[tid + 128];
        }
        lds_barrier();

        if (tid < 64) {
            red[tid] += red[tid + 64];
        }
        lds_barrier();

        if (tid < 32) {
            float val = red[tid] + red[tid + 32];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                val += __shfl_down(val, off, 32);
            }
            if (tid == 0) {
                inv[m * 4 + stream_s] = 1.0f / sqrtf(val / (float)N + eps);
            }
        }
        lds_barrier();
    }
}


}  // namespace

size_t moe_route_workspace_bytes(int64_t M, int64_t A, int64_t E) {
    FAF_CHECK(M >= 1 && A >= 1 && E >= 1 && E <= kMoeMaxExperts && M * A <= kMoeMaxSlots,
                "moe_route_workspace_bytes: M = ", M, ", A = ", A, ", E = ", E, " (E <= ", kMoeMaxExperts,
                ", M*A <= ", kMoeMaxSlots, ")");
    return (size_t)route_layout(M, A, E).ints() * 4;
}

void moe_group_routes(const int32_t *ids, int64_t M, int64_t A, int64_t E, void *ws, size_t ws_bytes, uint32_t *err,
                      hipStream_t stream) {
    const char *fn = "moe_group_routes";
    FAF_CHECK(ids != nullptr && ws != nullptr && err != nullptr, fn, ": null pointer (ids=", (const void *)ids,
                ", ws=", ws, ", err=", (const void *)err, ")");
    FAF_CHECK(M >= 1 && A >= 1 && A <= 64 && E >= 1 && E <= kMoeMaxExperts && M * A <= kMoeMaxSlots, fn, ": M = ",
                M, ", A = ", A, ", E = ", E, " (A 1..64, E 1..", kMoeMaxExperts, ", M*A <= ", kMoeMaxSlots, ")");
    FAF_CHECK(ws_bytes >= moe_route_workspace_bytes(M, A, E), fn, ": workspace of ", ws_bytes, " bytes, needs ",
                moe_route_workspace_bytes(M, A, E));
    const RouteLayout L = route_layout(M, A, E);
    moe_route_kernel<<<1, kRouteThreads, 0, stream>>>(ids, L.S, E, L.Tmax, L.WTmax, L.XTmax, static_cast<int32_t *>(ws),
                                                      err);
    FAF_HIP_CHECK_LAUNCH(fn, " M=", M, " A=", A, " E=", E);
}


namespace detail {
void moe_combine_reduce(const float *partial, const int32_t *ids, const float *coef,
                        int64_t M, int64_t A, int64_t E, int64_t N, void *y, Act act,
                        bool pbf16, const MoeSharedAdd *shared, hipStream_t stream) {
    const bool vec = N % 8 == 0 && reinterpret_cast<uintptr_t>(partial) % 16 == 0 &&
                     reinterpret_cast<uintptr_t>(y) % 16 == 0 &&
                     (shared == nullptr || reinterpret_cast<uintptr_t>(shared->s) % 16 == 0);
    const unsigned blocks = (unsigned)((M * N / (vec ? 8 : 1) + kThreads - 1) / kThreads);
    auto reduce = [&](auto *yt) {
        using T = std::remove_pointer_t<decltype(yt)>;
        const T *s = shared ? static_cast<const T *>(shared->s) : nullptr;
        const float *gl = shared ? shared->gate_logit : nullptr;
        const int64_t gld = shared ? shared->gate_ld : 0;
        const uint32_t gi = shared ? shared->gate_index : 0;
        uint32_t *err = shared ? shared->err : nullptr;
        const bool can_fuse_inject =
            shared != nullptr && shared->x != nullptr && act == Act::BF16 && (N == 2048 || N == 2560) && shared->H == 4;
        if constexpr (std::is_same_v<T, uint16_t>) {
            if (can_fuse_inject) {
                if (N == 2048) {
                    combine_reduce_inject_inv_kernel<uint16_t, 2048><<<(unsigned)M, 256, 0, stream>>>(
                        partial, ids, coef, M, A, E, N, pbf16, s, gl, gld, gi, err,
                        static_cast<uint16_t *>(shared->x), shared->w_in, shared->eps, shared->inv);
                } else {
                    combine_reduce_inject_inv_kernel<uint16_t, 2560><<<(unsigned)M, 320, 0, stream>>>(
                        partial, ids, coef, M, A, E, N, pbf16, s, gl, gld, gi, err,
                        static_cast<uint16_t *>(shared->x), shared->w_in, shared->eps, shared->inv);
                }
                return;
            }
        }
        auto go = [&](auto v_c, auto sh_c) {
            combine_reduce_kernel<T, decltype(v_c)::value, decltype(sh_c)::value><<<blocks, kThreads, 0, stream>>>(
                partial, ids, coef, M, A, E, N, yt, pbf16, s, gl, gld, gi, err);
        };
        using V1 = std::integral_constant<int, 1>;
        using V8 = std::integral_constant<int, 8>;
        if (vec && shared) go(V8{}, std::true_type{});
        else if (vec) go(V8{}, std::false_type{});
        else if (shared) go(V1{}, std::true_type{});
        else go(V1{}, std::false_type{});
    };
    if (act == Act::F32) reduce(static_cast<float *>(y));
    else reduce(static_cast<uint16_t *>(y));
}
}  // namespace detail

}  // namespace faf::kernels
