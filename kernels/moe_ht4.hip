#include "kernels/moe_ht4.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fwht.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/ht4_device.hpp"
#include "kernels/wmma.hpp"
#include "kernels/wmma_gemm.hpp"

#include <cstdint>
#include <type_traits>

namespace faf::kernels {

namespace {

constexpr int kRouteR = kMoeTileRows;
constexpr int kRouteRW = kMoeWmmaTileRows;
constexpr int kRouteRX = kMoeWmmaWideRows;

struct Ht4RouteLayout {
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
    __host__ __device__ int64_t ints() const { return n_xtiles() + 1; }
};

__host__ __device__ inline Ht4RouteLayout ht4_route_layout(int64_t S, int64_t E) {
    const int64_t Tmax = S <= 0 ? 0 : (S < S / kRouteR + E + 2 ? S : S / kRouteR + E + 2);
    const int64_t WTmax = S <= 0 ? 0 : (S < S / kRouteRW + E + 2 ? S : S / kRouteRW + E + 2);
    const int64_t XTmax = S <= 0 ? 0 : (S < S / kRouteRX + E + 2 ? S : S / kRouteRX + E + 2);
    return {S, E, Tmax, WTmax, XTmax};
}

void check_ht4_experts_view(const char *fn, const Ht4ExpertsView &w) {
    FAF_CHECK(w.E > 0, fn, ": E (", w.E, ") must be > 0");
    FAF_CHECK(w.N > 0 && (w.N % 128) == 0, fn, ": N (", w.N, ") must be a positive multiple of 128");
    FAF_CHECK(w.K > 0 && (w.K % 128) == 0, fn, ": K (", w.K, ") must be a positive multiple of 128");
    ht4_check_aligned16(fn, "w.q", w.q);
    if (w.su != nullptr) ht4_check_aligned16(fn, "w.su", w.su);
    if (w.sv != nullptr) ht4_check_aligned16(fn, "w.sv", w.sv);
}

void check_ws(const char *fn, const void *ws, size_t ws_bytes, int64_t M, int64_t A, int64_t E) {
    FAF_CHECK(ws != nullptr, fn, ": null ws");
    FAF_CHECK(E <= kMoeMaxExperts, fn, ": E (", E, ") exceeds kMoeMaxExperts (", kMoeMaxExperts, ")");
    FAF_CHECK(M * A <= kMoeMaxSlots, fn, ": M * A (", M * A, ") exceeds kMoeMaxSlots (", kMoeMaxSlots, ")");
    const size_t need = (size_t)ht4_route_layout(M * A, E).ints() * sizeof(int32_t);
    FAF_CHECK(ws_bytes >= need, fn, ": ws_bytes (", ws_bytes, ") < required (", need, ")");
}

// ============================================================================
// Grouped per-expert FWHT-128 input rotation via `ws` (no `ids` needed in gather_grouped)
// ============================================================================

template <typename InT>
__global__ void __launch_bounds__(128, 4)
    ht4_fwht128_in_f16_ws_kernel(const InT *__restrict__ x, const float *__restrict__ su,
                                 const int32_t *__restrict__ ws, int64_t A, int64_t K,
                                 uint16_t *__restrict__ x_rot_f16) {
    const int32_t S = ws[1], E = ws[2];
    const Ht4RouteLayout L = ht4_route_layout(S, E);
    const int32_t *offsets = ws + 4, *slots = offsets + E + 2;
    const int32_t *xtile_bucket = slots + S + 2 * L.Tmax + 2 * L.WTmax;
    const int32_t *xtile_start = xtile_bucket + L.XTmax;

    const int64_t tile = (int64_t)blockIdx.y;
    if (tile >= xtile_start[L.XTmax]) return;
    const int64_t blk = (int64_t)blockIdx.x * 4 + (int64_t)(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= K) return;

    const int32_t bucket = xtile_bucket[tile], st = xtile_start[tile];
    const int rows = min(kRouteRX, offsets[bucket + 1] - st);
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + (int64_t)lane * 4;

    if (bucket == E) {
        const uint32_t nan16 = 0x7e007e00u;
        for (int r = 0; r < rows; ++r) {
            const int64_t slot = slots[st + r];
            *reinterpret_cast<uint2 *>(x_rot_f16 + slot * K + col0) = make_uint2(nan16, nan16);
        }
        return;
    }

    const float4 s = (su != nullptr) ? *reinterpret_cast<const float4 *>(su + (int64_t)bucket * K + col0)
                                     : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    for (int r = 0; r < rows; ++r) {
        const int64_t slot = slots[st + r];
        const InT *xp = x + (slot / A) * K + col0;
        float v0, v1, v2, v3;
        if constexpr (sizeof(InT) == 2) {
            const uint2 raw = *reinterpret_cast<const uint2 *>(xp);
            v0 = fwht_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu));
            v1 = fwht_bf16_to_f32((uint16_t)(raw.x >> 16));
            v2 = fwht_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu));
            v3 = fwht_bf16_to_f32((uint16_t)(raw.y >> 16));
        } else {
            const float4 raw = *reinterpret_cast<const float4 *>(xp);
            v0 = raw.x;
            v1 = raw.y;
            v2 = raw.z;
            v3 = raw.w;
        }
        v0 *= s.x;
        v1 *= s.y;
        v2 *= s.z;
        v3 *= s.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        uint2 out;
        out.x = (uint32_t)fwht_f32_to_f16(v0) | ((uint32_t)fwht_f32_to_f16(v1) << 16);
        out.y = (uint32_t)fwht_f32_to_f16(v2) | ((uint32_t)fwht_f32_to_f16(v3) << 16);
        *reinterpret_cast<uint2 *>(x_rot_f16 + slot * K + col0) = out;
    }
}

// ============================================================================
// Path 1: Per-slot MoE raw decode kernel (grid: (N_blocks/16, A, M))
// When DualSwi==true, N is 2*I and grid.x is I/16: each block reads x_rot_f16 ONCE
// for both gate row n_tile and up row n_tile + I/16.
// ============================================================================

template <int KS, bool XStrideSlot, bool DualTile>
__global__ void __launch_bounds__(KS * 32, 4) HT4_CUMODE
    ht4_experts_raw_decode_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                  const int32_t *__restrict__ ids, float *__restrict__ y_rot, int64_t E, int64_t A,
                                  int64_t N, int64_t K, uint32_t *__restrict__ err) {
    const int64_t n_tile = (int64_t)blockIdx.x;
    const int64_t slot = (int64_t)blockIdx.z * A + (int64_t)blockIdx.y;
    const int wave_id = ht4_uniform_i32((int)(threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31);

    const int32_t id = ids[slot];
    if (id < 0 || id >= E) {
        if (n_tile == 0 && wave_id == 0 && lane == 0) ht4_record_bad_expert(err, id, slot);
        if (wave_id == 0 && lane < 16) {
            const float qnan = __int_as_float(0x7fc00000);
            y_rot[slot * N + n_tile * 16 + lane] = qnan;
            if constexpr (DualTile) y_rot[slot * N + (N >> 1) + n_tile * 16 + lane] = qnan;
        }
        return;
    }

    const int64_t k_tiles = K >> 4;
    const int64_t x_row = XStrideSlot ? slot : (int64_t)blockIdx.z;
    const uint32_t w_lane_off = ht4_saddr_off((uint32_t)lane * 4u);
    const uint32_t x_lane_off = ht4_saddr_off((lane >= 16) ? 16u : 0u);
    const uint16_t *x_ptr = ht4_uniform_ptr(x_rot_f16 + x_row * K + ((int64_t)wave_id << 4));

    const uint32_t *w_g_ptr = ht4_uniform_ptr(q_u32 + (((int64_t)id * (N >> 4) + n_tile) * k_tiles + wave_id) * 32);
    const uint32_t *w_u_ptr = DualTile ? ht4_uniform_ptr(w_g_ptr + (N >> 5) * k_tiles * 32) : nullptr;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    auto step_pair = [&](uint32_t cg, uint32_t cu) {
        const uint4 xv = ht4_load_u4_saddr(x_ptr, x_lane_off);
        const uint32_t pg = __shfl(cg, (lane - 1) & 31, 32);
        uint32_t g01, g23, g45, g67;
        ht4_decode_u32_to_f16x2_4<true>(pg, cg, g01, g23, g45, g67);
        acc_g = ht4_fdot2_u32(g01, xv.x, acc_g);
        acc_g = ht4_fdot2_u32(g23, xv.y, acc_g);
        acc_g = ht4_fdot2_u32(g45, xv.z, acc_g);
        acc_g = ht4_fdot2_u32(g67, xv.w, acc_g);
        if constexpr (DualTile) {
            const uint32_t pu = __shfl(cu, (lane - 1) & 31, 32);
            uint32_t u01, u23, u45, u67;
            ht4_decode_u32_to_f16x2_4<true>(pu, cu, u01, u23, u45, u67);
            acc_u = ht4_fdot2_u32(u01, xv.x, acc_u);
            acc_u = ht4_fdot2_u32(u23, xv.y, acc_u);
            acc_u = ht4_fdot2_u32(u45, xv.z, acc_u);
            acc_u = ht4_fdot2_u32(u67, xv.w, acc_u);
        }
    };

    int64_t kt = wave_id;
    if (kt < k_tiles) {
        uint32_t cg = ht4_load_u32_saddr(w_g_ptr, w_lane_off);
        uint32_t cu = DualTile ? ht4_load_u32_saddr(w_u_ptr, w_lane_off) : 0u;
        for (; kt + KS < k_tiles; kt += KS) {
            w_g_ptr += KS * 32;
            if constexpr (DualTile) w_u_ptr += KS * 32;
            const uint32_t ncg = ht4_load_u32_saddr(w_g_ptr, w_lane_off);
            const uint32_t ncu = DualTile ? ht4_load_u32_saddr(w_u_ptr, w_lane_off) : 0u;
            step_pair(cg, cu);
            cg = ncg;
            cu = ncu;
            x_ptr += KS * 16;
        }
        step_pair(cg, cu);
    }

    acc_g += __shfl_xor(acc_g, 16, 32);
    if constexpr (DualTile) acc_u += __shfl_xor(acc_u, 16, 32);

    __shared__ float lds[DualTile ? 2 : 1][KS][16];
    if (lane < 16) {
        lds[0][wave_id][lane] = acc_g;
        if constexpr (DualTile) lds[1][wave_id][lane] = acc_u;
    }
    __syncthreads();
    if (wave_id == 0 && lane < 16) {
        float sg = 0.0f, su_acc = 0.0f;
#pragma unroll
        for (int w = 0; w < KS; ++w) {
            sg += lds[0][w][lane];
            if constexpr (DualTile) su_acc += lds[1][w][lane];
        }
        y_rot[slot * N + n_tile * 16 + lane] = sg;
        if constexpr (DualTile) y_rot[slot * N + (N >> 1) + n_tile * 16 + lane] = su_acc;
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
    ht4_fwht128_out_experts_kernel(const float *__restrict__ y_rot, const float *__restrict__ sv,
                                   const int32_t *__restrict__ ids, int64_t E, OutT *__restrict__ y, int64_t S,
                                   int64_t N, uint32_t *__restrict__ err) {
    const int64_t blk = (int64_t)blockIdx.x * 4 + (int64_t)(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= N) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + (int64_t)lane * 4;
    for (int64_t slot = (int64_t)blockIdx.y; slot < S; slot += (int64_t)gridDim.y) {
        const int32_t id = ids[slot];
        if (id < 0 || id >= E) {
            if (blk == 0 && lane == 0) ht4_record_bad_expert(err, id, slot);
            if constexpr (sizeof(OutT) == 2) {
                const uint32_t nan16 = 0x7fc07fc0u;
                *reinterpret_cast<uint2 *>(y + slot * N + col0) = make_uint2(nan16, nan16);
            } else {
                const float qnan = __int_as_float(0x7fc00000);
                *reinterpret_cast<float4 *>(y + slot * N + col0) = make_float4(qnan, qnan, qnan, qnan);
            }
            continue;
        }
        const float4 raw = *reinterpret_cast<const float4 *>(y_rot + slot * N + col0);
        float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        if (sv != nullptr) {
            const float4 s = *reinterpret_cast<const float4 *>(sv + (int64_t)id * N + col0);
            v0 *= s.x;
            v1 *= s.y;
            v2 *= s.z;
            v3 *= s.w;
        }
        OutT *yp = y + slot * N + col0;
        if constexpr (sizeof(OutT) == 2) {
            uint2 out;
            out.x = (uint32_t)fwht_f32_to_bf16(v0) | ((uint32_t)fwht_f32_to_bf16(v1) << 16);
            out.y = (uint32_t)fwht_f32_to_bf16(v2) | ((uint32_t)fwht_f32_to_bf16(v3) << 16);
            *reinterpret_cast<uint2 *>(yp) = out;
        } else {
            *reinterpret_cast<float4 *>(yp) = make_float4(v0, v1, v2, v3);
        }
    }
}

__device__ __forceinline__ wmma_f16x16 ht4_decode_wmma_b(uint32_t prev, uint32_t cur, int lane) {
    uint32_t a0, a1, a2, a3;
    ht4_decode_u32_to_f16x2_4<false>(prev, cur, a0, a1, a2, a3);
    const uint32_t b0 = __shfl_xor(a0, 16, 32);
    const uint32_t b1 = __shfl_xor(a1, 16, 32);
    const uint32_t b2 = __shfl_xor(a2, 16, 32);
    const uint32_t b3 = __shfl_xor(a3, 16, 32);
    const bool upper = (lane >= 16);
    const wmma_u32x8 bv = {
        upper ? b0 : a0, upper ? b1 : a1, upper ? b2 : a2, upper ? b3 : a3,
        upper ? a0 : b0, upper ? a1 : b1, upper ? a2 : b2, upper ? a3 : b3,
    };
    return __builtin_bit_cast(wmma_f16x16, bv);
}

// ============================================================================
// Path 2: Grouped WMMA gather & combine (uses wtile: RW = 64 slots/tile, BK = 32)
// Specializes tm = (rows + 15) / 16:
//   - tm <= 2: 8 waves cover 16 cols each in registers via __shfl_xor(16) (zero ws LDS, 1 barrier/step)
//   - tm >= 3: 2x4 waves share smem.ws at 50.0% occupancy (15,360 B LDS)
// When FusedOut == false (COMBINE && !sv_per_expert): writes raw FP32 y_rot to partial
// so combine_reduce runs ONE FWHT-128 per token after the A-slot sum!
// ============================================================================

template <bool FusedOut, bool COMBINE, bool XStrideSlot, typename OutT>
__global__ void __launch_bounds__(256, 2)
    grouped_ht4_wmma_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                            const float *__restrict__ sv, bool sv_per_expert, const int32_t *__restrict__ ws,
                            int64_t A, int64_t N, int64_t K, OutT *__restrict__ out) {
    constexpr int BM = kRouteRW;  // 64
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int kLd = BK + 8;   // 40
    constexpr int kFwLd = BN + 4; // 132

    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint16_t xs[BM * kLd];
            __attribute__((aligned(16))) uint16_t ws[BN * kLd];
        };
        __attribute__((aligned(16))) uint16_t xs_pp[2][32 * kLd];
        float fw[16 * kFwLd];
    } smem;
    __shared__ int64_t xoff[BM], ooff[BM];

    const int32_t S = ws[1], E = ws[2];
    const Ht4RouteLayout L = ht4_route_layout(S, E);
    const int32_t *offsets = ws + 4, *slots = offsets + E + 2;
    const int32_t *wtile_bucket = slots + S + 2 * L.Tmax;
    const int32_t *wtile_start = wtile_bucket + L.WTmax;

    const int64_t tile = (int64_t)blockIdx.y;
    if (tile >= ws[3]) return;  // n_wtiles
    const int32_t bucket = wtile_bucket[tile], st = wtile_start[tile];
    const int rows = min(BM, offsets[bucket + 1] - st);
    const int64_t bn_base = (int64_t)blockIdx.x * BN;
    const int tid = (int)threadIdx.x;

    if (tid < rows) {
        const int64_t slot = slots[st + tid];
        xoff[tid] = (XStrideSlot ? slot : (slot / A)) * K;
        ooff[tid] = slot * N;
    }
    lds_barrier();

    if (bucket == E) {
        for (int i = tid; i < rows * BN; i += 256) {
            const int r = i >> 7, c = i & 127;
            OutT *p = out + ooff[r] + bn_base + c;
            if constexpr (sizeof(OutT) == 2) *reinterpret_cast<uint16_t *>(p) = 0x7fc0u;
            else *p = __int_as_float(0x7fc00000);
        }
        return;
    }

    const int wave = ht4_uniform_i32(tid >> 5), lane = tid & 31;
    const int64_t k_tiles = K >> 4;
    const int64_t my_n_tile = (int64_t)bucket * (N >> 4) + (bn_base >> 4) + wave;
    const uint32_t w_lane_off = ht4_saddr_off((uint32_t)lane * 4u);
    const uint32_t *w_tile_ptr = ht4_uniform_ptr(q_u32 + my_n_tile * k_tiles * 32);

    const auto emit_fwht_strip = [&](int r, int lr, const float4 &sv4) {
        if (r >= rows) return;
        const int64_t fw_col0 = bn_base + (int64_t)lane * 4;
        const float4 raw = *reinterpret_cast<const float4 *>(smem.fw + lr * kFwLd + lane * 4);
        float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128 * sv4.x;
        v1 *= kInvSqrt128 * sv4.y;
        v2 *= kInvSqrt128 * sv4.z;
        v3 *= kInvSqrt128 * sv4.w;
        OutT *yp = out + ooff[r] + fw_col0;
        if constexpr (sizeof(OutT) == 2) {
            uint2 p;
            p.x = (uint32_t)fwht_f32_to_bf16(v0) | ((uint32_t)fwht_f32_to_bf16(v1) << 16);
            p.y = (uint32_t)fwht_f32_to_bf16(v2) | ((uint32_t)fwht_f32_to_bf16(v3) << 16);
            *reinterpret_cast<uint2 *>(yp) = p;
        } else {
            *reinterpret_cast<float4 *>(yp) = make_float4(v0, v1, v2, v3);
        }
    };

    const auto load_sv4 = [&]() -> float4 {
        float4 s = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if (sv != nullptr) {
            const float *sv_row = sv_per_expert ? (sv + (int64_t)bucket * N) : sv;
            s = *reinterpret_cast<const float4 *>(sv_row + bn_base + (int64_t)lane * 4);
        }
        return s;
    };

    // Fast specialization for rows <= 32 (tm = 1 or 2): 8 waves handle 1x16 col each, register weights, 1 barrier/step.
    auto run_fast = [&](auto tma_c) {
        constexpr int TMA = decltype(tma_c)::value;
        wmma_f32x8 acc[TMA];
#pragma unroll
        for (int i = 0; i < TMA; ++i) acc[i] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

        const int x_r = tid >> 2, x_c8 = (tid & 3) * 8;
        const uint16_t *x_ptr = (tid < TMA * 64 && x_r < rows) ? (x_rot_f16 + xoff[x_r] + x_c8) : nullptr;
        uint32_t q_cur[2] = {ht4_load_u32_saddr(w_tile_ptr, w_lane_off),
                             ht4_load_u32_saddr(w_tile_ptr + 32, w_lane_off)};
        uint4 x_pf = x_ptr ? *reinterpret_cast<const uint4 *>(x_ptr) : make_uint4(0, 0, 0, 0);

        int buf = 0;
        for (int64_t k0 = 0; k0 < K; k0 += BK) {
            if (tid < TMA * 64) {
                *reinterpret_cast<uint4 *>(smem.xs_pp[buf] + x_r * kLd + x_c8) = x_pf;
            }
            lds_barrier();

            const uint32_t q0 = q_cur[0], q1 = q_cur[1];
            const bool has_next = (k0 + BK < K);
            if (has_next) {
                w_tile_ptr += 64;
                q_cur[0] = ht4_load_u32_saddr(w_tile_ptr, w_lane_off);
                q_cur[1] = ht4_load_u32_saddr(w_tile_ptr + 32, w_lane_off);
                if (x_ptr) x_pf = *reinterpret_cast<const uint4 *>(x_ptr + k0 + BK);
            }

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const uint32_t qc = (kk == 0) ? q0 : q1;
                const uint32_t prev = __shfl(qc, (lane - 1) & 31, 32);
                const wmma_f16x16 b = ht4_decode_wmma_b(prev, qc, lane);
#pragma unroll
                for (int i = 0; i < TMA; ++i) {
                    const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs_pp[buf] + (16 * i) * kLd + kk * 16, kLd);
                    acc[i] = wmma_f16(a, b, acc[i]);
                }
            }
            buf ^= 1;
        }

        const int col_in_tile = lane & 15;
        if constexpr (!FusedOut) {
            const int64_t col = bn_base + (int64_t)wave * 16 + col_in_tile;
#pragma unroll
            for (int i = 0; i < TMA; ++i) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int r = 16 * i + wmma_c_row(v);
                    if (r < rows) out[ooff[r] + col] = (OutT)acc[i][v];
                }
            }
        } else {
            lds_barrier();
            const float4 sv4 = load_sv4();
            const int lc = wave * 16 + col_in_tile;
#pragma unroll
            for (int cm = 0; cm < TMA; ++cm) {
                if (cm * 16 >= rows) break;
#pragma unroll
                for (int v = 0; v < 8; ++v) smem.fw[wmma_c_row(v) * kFwLd + lc] = acc[cm][v];
                lds_barrier();
#pragma unroll
                for (int sr = 0; sr < 2; ++sr) {
                    const int lr = wave * 2 + sr;
                    emit_fwht_strip(cm * 16 + lr, lr, sv4);
                }
                if (cm + 1 < TMA && (cm + 1) * 16 < rows) lds_barrier();
            }
        }
    };

    // Full 64-row tile (33..64 active rows): 2x4 waves share smem.ws, TM = 2, TN = 2.
    auto run_full = [&]() {
        constexpr int TM = 2;
        constexpr int TN = 2;
        const int w_row = wave >> 2, w_col = wave & 3;
        const int wr0 = w_row * (TM * 16), wc0 = w_col * 32;

        wmma_f32x8 acc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

        const int x_r = tid >> 2, x_c8 = (tid & 3) * 8;
        const uint16_t *x_ptr = (x_r < rows) ? (x_rot_f16 + xoff[x_r] + x_c8) : nullptr;
        uint32_t q_cur[2] = {ht4_load_u32_saddr(w_tile_ptr, w_lane_off),
                             ht4_load_u32_saddr(w_tile_ptr + 32, w_lane_off)};
        uint4 x_pf = x_ptr ? *reinterpret_cast<const uint4 *>(x_ptr) : make_uint4(0, 0, 0, 0);

        const int ws_row = wave * 16 + (lane & 15);
        const int w_k_half = (lane >= 16) ? 8 : 0;
        auto decode_w_pf = [&](const uint32_t (&qc)[2], uint4 (&wp)[2]) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t cur = qc[ks];
                const uint32_t prev = __shfl(cur, (lane - 1) & 31, 32);
                uint32_t a0, a1, a2, a3;
                ht4_decode_u32_to_f16x2_4<false>(prev, cur, a0, a1, a2, a3);
                wp[ks] = make_uint4(a0, a1, a2, a3);
            }
        };
        uint4 w_pf[2];
        decode_w_pf(q_cur, w_pf);

        for (int64_t k0 = 0; k0 < K; k0 += BK) {
            *reinterpret_cast<uint4 *>(smem.xs + x_r * kLd + x_c8) = x_pf;
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + w_k_half) = w_pf[0];
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + 16 + w_k_half) = w_pf[1];
            lds_barrier();

            const bool has_next = (k0 + BK < K);
            if (has_next) {
                w_tile_ptr += 64;
                q_cur[0] = ht4_load_u32_saddr(w_tile_ptr, w_lane_off);
                q_cur[1] = ht4_load_u32_saddr(w_tile_ptr + 32, w_lane_off);
                if (x_ptr) x_pf = *reinterpret_cast<const uint4 *>(x_ptr + k0 + BK);
            }

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wmma_f16x16 b[TN];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    b[j] = wmma_load_rows_a16_f16(smem.ws + (wc0 + 16 * j) * kLd + kk * 16, kLd);
                }
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs + (wr0 + 16 * i) * kLd + kk * 16, kLd);
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = wmma_f16(a, b[j], acc[i][j]);
                }
                if (kk == 0 && has_next) decode_w_pf(q_cur, w_pf);
            }
            lds_barrier();
        }

        const int col_in_tile = lane & 15;
        if constexpr (!FusedOut) {
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int64_t col = bn_base + wc0 + 16 * j + col_in_tile;
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const int r = wr0 + 16 * i + wmma_c_row(v);
                        if (r < rows) out[ooff[r] + col] = (OutT)acc[i][j][v];
                    }
                }
            }
        } else {
            const float4 sv4 = load_sv4();
            constexpr int kStrips = BM / 16;  // 4
#pragma unroll
            for (int cm = 0; cm < kStrips; ++cm) {
                if (cm * 16 >= rows) break;
                const int target_w_row = cm / TM;
                const int target_i = cm % TM;
                if (w_row == target_w_row) {
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int lc = wc0 + 16 * j + col_in_tile;
#pragma unroll
                        for (int v = 0; v < 8; ++v) smem.fw[wmma_c_row(v) * kFwLd + lc] = acc[target_i][j][v];
                    }
                }
                lds_barrier();
#pragma unroll
                for (int sr = 0; sr < 2; ++sr) {
                    const int lr = wave * 2 + sr;
                    emit_fwht_strip(cm * 16 + lr, lr, sv4);
                }
                if ((cm + 1) * 16 < rows && cm + 1 < kStrips) lds_barrier();
            }
        }
    };

    const int tm = (rows + 15) >> 4;
    if (tm <= 1) run_fast(std::integral_constant<int, 1>{});
    else if (tm == 2) run_fast(std::integral_constant<int, 2>{});
    else run_full();
}

// ============================================================================
// Path 3: Grouped WMMA gather + SwiGLU (+ optional downstream FWHT-128 -> F16)
// Uses `wtile` (RW = 64 slots/tile). Total LDS = 16,384 B (50.0% occupancy on gfx1151).
// Specializes tm = (rows + 15) / 16:
//   - tm <= 2: 8 waves handle 1x16 col each in registers via __shfl_xor(16) (zero ws LDS, 1 barrier/step)
//   - tm >= 3: 2x4 waves share smem.ws across w_row 0/1
// ============================================================================

template <bool XStrideSlot, typename OutT, bool OutRotF16>
__global__ void __launch_bounds__(256, 2)
    grouped_ht4_wmma_swiglu_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                   const float *__restrict__ sv, const float *__restrict__ down_su,
                                   bool down_su_per_expert, const int32_t *__restrict__ ws, int64_t A, int64_t I,
                                   int64_t K, OutT *__restrict__ h_out) {
    static_assert(!OutRotF16 || sizeof(OutT) == 2, "OutRotF16 requires 16-bit h output");
    constexpr int BM = kRouteRW;  // 64
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int kLd = BK + 8;   // 40
    constexpr int kFwLd = BN + 4; // 132

    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint16_t xs[BM * kLd];
            __attribute__((aligned(16))) uint16_t ws[BN * kLd];
        };
        __attribute__((aligned(16))) uint16_t xs_pp[2][32 * kLd];
        struct {
            float fw_g[8 * kFwLd];
            float fw_u[8 * kFwLd];
        };
    } smem;
    __shared__ int64_t xoff[BM], ooff[BM];

    const int32_t S = ws[1], E = ws[2];
    const Ht4RouteLayout L = ht4_route_layout(S, E);
    const int32_t *offsets = ws + 4, *slots = offsets + E + 2;
    const int32_t *wtile_bucket = slots + S + 2 * L.Tmax;
    const int32_t *wtile_start = wtile_bucket + L.WTmax;

    const int64_t tile = (int64_t)blockIdx.y;
    if (tile >= ws[3]) return;  // n_wtiles
    const int32_t bucket = wtile_bucket[tile], st = wtile_start[tile];
    const int rows = min(BM, offsets[bucket + 1] - st);
    const int64_t bi_base = (int64_t)blockIdx.x * BN;
    const int tid = (int)threadIdx.x;

    if (tid < rows) {
        const int64_t slot = slots[st + tid];
        xoff[tid] = (XStrideSlot ? slot : (slot / A)) * K;
        ooff[tid] = slot * I;
    }
    lds_barrier();

    if (bucket == E) {
        for (int i = tid; i < rows * BN; i += 256) {
            const int r = i >> 7, c = i & 127;
            OutT *p = h_out + ooff[r] + bi_base + c;
            if constexpr (sizeof(OutT) == 2) *reinterpret_cast<uint16_t *>(p) = OutRotF16 ? 0x7e00u : 0x7fc0u;
            else *p = __int_as_float(0x7fc00000);
        }
        return;
    }

    const int wave = ht4_uniform_i32(tid >> 5), lane = tid & 31;
    const int64_t N = 2 * I;
    const int64_t k_tiles = K >> 4;
    const int64_t exp_tile_off = (int64_t)bucket * (N >> 4);
    const uint32_t w_lane_off = ht4_saddr_off((uint32_t)lane * 4u);
    const uint32_t *wg_ptr = ht4_uniform_ptr(q_u32 + (exp_tile_off + (bi_base >> 4) + wave) * k_tiles * 32);
    const uint32_t *wu_ptr = ht4_uniform_ptr(q_u32 + (exp_tile_off + ((I + bi_base) >> 4) + wave) * k_tiles * 32);

    const int col_in_tile = lane & 15;
    const int64_t fw_col0 = bi_base + (int64_t)lane * 4;
    auto emit_swiglu_row = [&](int r, const float4 &svg4, const float4 &svu4, const float4 &dsu4) {
        if (r >= rows) return;
        const float4 rg = *reinterpret_cast<const float4 *>(smem.fw_g + wave * kFwLd + lane * 4);
        const float4 ru = *reinterpret_cast<const float4 *>(smem.fw_u + wave * kFwLd + lane * 4);
        float g0 = rg.x, g1 = rg.y, g2 = rg.z, g3 = rg.w;
        float u0 = ru.x, u1 = ru.y, u2 = ru.z, u3 = ru.w;
        fwht128_wave(g0, g1, g2, g3, lane);
        fwht128_wave(u0, u1, u2, u3, lane);
        g0 *= kInvSqrt128 * svg4.x;
        g1 *= kInvSqrt128 * svg4.y;
        g2 *= kInvSqrt128 * svg4.z;
        g3 *= kInvSqrt128 * svg4.w;
        u0 *= kInvSqrt128 * svu4.x;
        u1 *= kInvSqrt128 * svu4.y;
        u2 *= kInvSqrt128 * svu4.z;
        u3 *= kInvSqrt128 * svu4.w;

        constexpr bool kBf16Round = (sizeof(OutT) == 2);
        float h0 = ht4_swiglu_val<kBf16Round>(g0, u0);
        float h1 = ht4_swiglu_val<kBf16Round>(g1, u1);
        float h2 = ht4_swiglu_val<kBf16Round>(g2, u2);
        float h3 = ht4_swiglu_val<kBf16Round>(g3, u3);

        OutT *hp = h_out + ooff[r] + fw_col0;
        if constexpr (OutRotF16) {
            h0 = ht4_as_stored<true>(h0) * dsu4.x;
            h1 = ht4_as_stored<true>(h1) * dsu4.y;
            h2 = ht4_as_stored<true>(h2) * dsu4.z;
            h3 = ht4_as_stored<true>(h3) * dsu4.w;
            fwht128_wave(h0, h1, h2, h3, lane);
            h0 *= kInvSqrt128;
            h1 *= kInvSqrt128;
            h2 *= kInvSqrt128;
            h3 *= kInvSqrt128;
            uint2 out;
            out.x = (uint32_t)fwht_f32_to_f16(h0) | ((uint32_t)fwht_f32_to_f16(h1) << 16);
            out.y = (uint32_t)fwht_f32_to_f16(h2) | ((uint32_t)fwht_f32_to_f16(h3) << 16);
            *reinterpret_cast<uint2 *>(hp) = out;
        } else if constexpr (sizeof(OutT) == 2) {
            uint2 out;
            out.x = (uint32_t)fwht_f32_to_bf16(h0) | ((uint32_t)fwht_f32_to_bf16(h1) << 16);
            out.y = (uint32_t)fwht_f32_to_bf16(h2) | ((uint32_t)fwht_f32_to_bf16(h3) << 16);
            *reinterpret_cast<uint2 *>(hp) = out;
        } else {
            *reinterpret_cast<float4 *>(hp) = make_float4(h0, h1, h2, h3);
        }
    };

    auto load_scales = [&](float4 &svg4, float4 &svu4, float4 &dsu4) {
        svg4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        svu4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if (sv != nullptr) {
            const float *sv_row = sv + (int64_t)bucket * N;
            svg4 = *reinterpret_cast<const float4 *>(sv_row + fw_col0);
            svu4 = *reinterpret_cast<const float4 *>(sv_row + I + fw_col0);
        }
        dsu4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if constexpr (OutRotF16) {
            if (down_su != nullptr) {
                const float *dsu_row = down_su_per_expert ? (down_su + (int64_t)bucket * I) : down_su;
                dsu4 = *reinterpret_cast<const float4 *>(dsu_row + fw_col0);
            }
        }
    };

    // Fast path for rows <= 32 (tm <= 2): zero smem.ws, register __shfl_xor(16), 1 barrier/step.
    auto run_fast = [&](auto tma_c) {
        constexpr int TMA = decltype(tma_c)::value;
        wmma_f32x8 acc_g[TMA], acc_u[TMA];
#pragma unroll
        for (int i = 0; i < TMA; ++i) {
            acc_g[i] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            acc_u[i] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }

        const int x_r = tid >> 2, x_c8 = (tid & 3) * 8;
        const uint16_t *x_ptr = (tid < TMA * 64 && x_r < rows) ? (x_rot_f16 + xoff[x_r] + x_c8) : nullptr;
        uint32_t qg_cur[2] = {ht4_load_u32_saddr(wg_ptr, w_lane_off), ht4_load_u32_saddr(wg_ptr + 32, w_lane_off)};
        uint32_t qu_cur[2] = {ht4_load_u32_saddr(wu_ptr, w_lane_off), ht4_load_u32_saddr(wu_ptr + 32, w_lane_off)};
        uint4 x_pf = x_ptr ? *reinterpret_cast<const uint4 *>(x_ptr) : make_uint4(0, 0, 0, 0);

        int buf = 0;
        for (int64_t k0 = 0; k0 < K; k0 += BK) {
            if (tid < TMA * 64) {
                *reinterpret_cast<uint4 *>(smem.xs_pp[buf] + x_r * kLd + x_c8) = x_pf;
            }
            lds_barrier();

            const uint32_t qg0 = qg_cur[0], qg1 = qg_cur[1];
            const uint32_t qu0 = qu_cur[0], qu1 = qu_cur[1];
            const bool has_next = (k0 + BK < K);
            if (has_next) {
                wg_ptr += 64;
                wu_ptr += 64;
                qg_cur[0] = ht4_load_u32_saddr(wg_ptr, w_lane_off);
                qg_cur[1] = ht4_load_u32_saddr(wg_ptr + 32, w_lane_off);
                qu_cur[0] = ht4_load_u32_saddr(wu_ptr, w_lane_off);
                qu_cur[1] = ht4_load_u32_saddr(wu_ptr + 32, w_lane_off);
                if (x_ptr) x_pf = *reinterpret_cast<const uint4 *>(x_ptr + k0 + BK);
            }

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wmma_f16x16 a[TMA];
#pragma unroll
                for (int i = 0; i < TMA; ++i) {
                    a[i] = wmma_load_rows_a16_f16(smem.xs_pp[buf] + (16 * i) * kLd + kk * 16, kLd);
                }
                const uint32_t qc_g = (kk == 0) ? qg0 : qg1;
                const wmma_f16x16 bg = ht4_decode_wmma_b(__shfl(qc_g, (lane - 1) & 31, 32), qc_g, lane);
#pragma unroll
                for (int i = 0; i < TMA; ++i) acc_g[i] = wmma_f16(a[i], bg, acc_g[i]);

                const uint32_t qc_u = (kk == 0) ? qu0 : qu1;
                const wmma_f16x16 bu = ht4_decode_wmma_b(__shfl(qc_u, (lane - 1) & 31, 32), qc_u, lane);
#pragma unroll
                for (int i = 0; i < TMA; ++i) acc_u[i] = wmma_f16(a[i], bu, acc_u[i]);
            }
            buf ^= 1;
        }

        lds_barrier();
        float4 svg4, svu4, dsu4;
        load_scales(svg4, svu4, dsu4);
        const int lc = wave * 16 + col_in_tile;
        constexpr int kStrips = TMA * 2;
#pragma unroll
        for (int strip = 0; strip < kStrips; ++strip) {
            if (strip * 8 >= rows) break;
            const int target_i = strip >> 1;
            const int half_lo = strip & 1;
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int vv = half_lo * 4 + v;
                const int lr = wmma_c_row(vv) - half_lo * 8;
                smem.fw_g[lr * kFwLd + lc] = acc_g[target_i][vv];
                smem.fw_u[lr * kFwLd + lc] = acc_u[target_i][vv];
            }
            lds_barrier();
            emit_swiglu_row(strip * 8 + wave, svg4, svu4, dsu4);
            if ((strip + 1) * 8 < rows && strip + 1 < kStrips) lds_barrier();
        }
    };

    // Full 64-row tile (33..64 active rows): 2x4 waves share smem.ws.
    auto run_full = [&]() {
        constexpr int TM = 2;
        constexpr int TN = 2;
        const int w_row = wave >> 2, w_col = wave & 3;
        const int wr0 = w_row * (TM * 16), wc0 = w_col * 32;

        wmma_f32x8 acc_g[TM][TN], acc_u[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                acc_g[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
                acc_u[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            }

        const int x_r = tid >> 2, x_c8 = (tid & 3) * 8;
        const uint16_t *x_ptr = (x_r < rows) ? (x_rot_f16 + xoff[x_r] + x_c8) : nullptr;
        uint32_t qg_cur[2] = {ht4_load_u32_saddr(wg_ptr, w_lane_off), ht4_load_u32_saddr(wg_ptr + 32, w_lane_off)};
        uint32_t qu_cur[2] = {ht4_load_u32_saddr(wu_ptr, w_lane_off), ht4_load_u32_saddr(wu_ptr + 32, w_lane_off)};
        uint4 x_pf = x_ptr ? *reinterpret_cast<const uint4 *>(x_ptr) : make_uint4(0, 0, 0, 0);

        const int ws_row = wave * 16 + (lane & 15);
        const int w_k_half = (lane >= 16) ? 8 : 0;
        auto decode_pair = [&](const uint32_t (&qc)[2], uint4 (&wp)[2]) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t cur = qc[ks];
                const uint32_t prev = __shfl(cur, (lane - 1) & 31, 32);
                uint32_t a0, a1, a2, a3;
                ht4_decode_u32_to_f16x2_4<false>(prev, cur, a0, a1, a2, a3);
                wp[ks] = make_uint4(a0, a1, a2, a3);
            }
        };
        uint4 wg_pf[2];
        decode_pair(qg_cur, wg_pf);

        for (int64_t k0 = 0; k0 < K; k0 += BK) {
            *reinterpret_cast<uint4 *>(smem.xs + x_r * kLd + x_c8) = x_pf;
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + w_k_half) = wg_pf[0];
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + 16 + w_k_half) = wg_pf[1];
            lds_barrier();

            const bool has_next = (k0 + BK < K);
            if (has_next) {
                wg_ptr += 64;
                qg_cur[0] = ht4_load_u32_saddr(wg_ptr, w_lane_off);
                qg_cur[1] = ht4_load_u32_saddr(wg_ptr + 32, w_lane_off);
                if (x_ptr) x_pf = *reinterpret_cast<const uint4 *>(x_ptr + k0 + BK);
            }

            uint4 wu_reg[2];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wmma_f16x16 b[TN];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    b[j] = wmma_load_rows_a16_f16(smem.ws + (wc0 + 16 * j) * kLd + kk * 16, kLd);
                }
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs + (wr0 + 16 * i) * kLd + kk * 16, kLd);
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc_g[i][j] = wmma_f16(a, b[j], acc_g[i][j]);
                }
                if (kk == 0) decode_pair(qu_cur, wu_reg);
            }
            lds_barrier();

            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + w_k_half) = wu_reg[0];
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + 16 + w_k_half) = wu_reg[1];
            lds_barrier();

            if (has_next) {
                wu_ptr += 64;
                qu_cur[0] = ht4_load_u32_saddr(wu_ptr, w_lane_off);
                qu_cur[1] = ht4_load_u32_saddr(wu_ptr + 32, w_lane_off);
            }

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                wmma_f16x16 b[TN];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    b[j] = wmma_load_rows_a16_f16(smem.ws + (wc0 + 16 * j) * kLd + kk * 16, kLd);
                }
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs + (wr0 + 16 * i) * kLd + kk * 16, kLd);
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc_u[i][j] = wmma_f16(a, b[j], acc_u[i][j]);
                }
                if (kk == 0 && has_next) decode_pair(qg_cur, wg_pf);
            }
            lds_barrier();
        }

        float4 svg4, svu4, dsu4;
        load_scales(svg4, svu4, dsu4);
#pragma unroll
        for (int strip = 0; strip < 8; ++strip) {
            if (strip * 8 >= rows) break;
            const int target_w_row = strip >> 2;
            const int target_i = (strip >> 1) & 1;
            const int half_lo = strip & 1;
            if (w_row == target_w_row) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int lc = wc0 + 16 * j + col_in_tile;
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int vv = half_lo * 4 + v;
                        const int lr = wmma_c_row(vv) - half_lo * 8;
                        smem.fw_g[lr * kFwLd + lc] = acc_g[target_i][j][vv];
                        smem.fw_u[lr * kFwLd + lc] = acc_u[target_i][j][vv];
                    }
                }
            }
            lds_barrier();
            emit_swiglu_row(strip * 8 + wave, svg4, svu4, dsu4);
            if ((strip + 1) * 8 < rows && strip + 1 < 8) lds_barrier();
        }
    };

    const int tm = (rows + 15) >> 4;
    if (tm <= 1) run_fast(std::integral_constant<int, 1>{});
    else if (tm == 2) run_fast(std::integral_constant<int, 2>{});
    else run_full();
}

// ============================================================================
// Path 4: Grouped combine reduce kernel (+ post-sum FWHT when !SvPerExpert + optional MoeSharedAdd)
// ============================================================================

template <typename OutT, bool SvPerExpert, bool HaveShared>
__global__ void __launch_bounds__(128, 4)
    ht4_combine_reduce_kernel(const float *__restrict__ partial, const uint16_t *__restrict__ partial_bf16,
                              const float *__restrict__ sv, const int32_t *__restrict__ ids,
                              const float *__restrict__ coef, int64_t M, int64_t A, int64_t E, int64_t N,
                              OutT *__restrict__ y, const OutT *__restrict__ sh_s,
                              const float *__restrict__ gate_logit, int64_t gate_ld, uint32_t gate_index,
                              uint32_t *__restrict__ gate_err) {
    const int64_t blk = (int64_t)blockIdx.x * 4 + (int64_t)(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= N) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + (int64_t)lane * 4;

    for (int64_t m = (int64_t)blockIdx.y; m < M; m += (int64_t)gridDim.y) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        bool ok = true;
        for (int64_t a = 0; a < A; ++a) {
            const int64_t slot = m * A + a;
            const int32_t id = ids[slot];
            if (id < 0 || id >= E) {
                ok = false;
                break;
            }
            const float c = coef[slot];
            float p0, p1, p2, p3;
            if constexpr (SvPerExpert) {
                const uint2 raw = *reinterpret_cast<const uint2 *>(partial_bf16 + slot * N + col0);
                p0 = fwht_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu));
                p1 = fwht_bf16_to_f32((uint16_t)(raw.x >> 16));
                p2 = fwht_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu));
                p3 = fwht_bf16_to_f32((uint16_t)(raw.y >> 16));
            } else {
                const float4 raw = *reinterpret_cast<const float4 *>(partial + slot * N + col0);
                p0 = raw.x;
                p1 = raw.y;
                p2 = raw.z;
                p3 = raw.w;
            }
            acc0 = fmaf(c, p0, acc0);
            acc1 = fmaf(c, p1, acc1);
            acc2 = fmaf(c, p2, acc2);
            acc3 = fmaf(c, p3, acc3);
        }

        if (ok && !SvPerExpert) {
            fwht128_wave(acc0, acc1, acc2, acc3, lane);
            acc0 *= kInvSqrt128;
            acc1 *= kInvSqrt128;
            acc2 *= kInvSqrt128;
            acc3 *= kInvSqrt128;
            if (sv != nullptr) {
                const float4 s = *reinterpret_cast<const float4 *>(sv + col0);
                acc0 *= s.x;
                acc1 *= s.y;
                acc2 *= s.z;
                acc3 *= s.w;
            }
        }

        if constexpr (HaveShared) {
            const float gl = gate_logit[m * gate_ld];
            if (!isfinite(gl)) {
                if (blk == 0 && lane == 0) ht4_record_bad_expert(gate_err, (int32_t)m, (int64_t)gate_index);
                ok = false;
            } else if (ok) {
                const float g = 1.0f / (1.0f + expf(-gl));
                float s0, s1, s2, s3;
                if constexpr (sizeof(OutT) == 2) {
                    const uint2 sr = *reinterpret_cast<const uint2 *>(sh_s + m * N + col0);
                    s0 = fwht_bf16_to_f32((uint16_t)(sr.x & 0xFFFFu));
                    s1 = fwht_bf16_to_f32((uint16_t)(sr.x >> 16));
                    s2 = fwht_bf16_to_f32((uint16_t)(sr.y & 0xFFFFu));
                    s3 = fwht_bf16_to_f32((uint16_t)(sr.y >> 16));
                } else {
                    const float4 sr = *reinterpret_cast<const float4 *>(sh_s + m * N + col0);
                    s0 = sr.x;
                    s1 = sr.y;
                    s2 = sr.z;
                    s3 = sr.w;
                }
                acc0 = fmaf(g, s0, acc0);
                acc1 = fmaf(g, s1, acc1);
                acc2 = fmaf(g, s2, acc2);
                acc3 = fmaf(g, s3, acc3);
            }
        }

        OutT *yp = y + m * N + col0;
        if (!ok) {
            if constexpr (sizeof(OutT) == 2) {
                const uint32_t nan16 = 0x7fc07fc0u;
                *reinterpret_cast<uint2 *>(yp) = make_uint2(nan16, nan16);
            } else {
                const float qnan = __int_as_float(0x7fc00000);
                *reinterpret_cast<float4 *>(yp) = make_float4(qnan, qnan, qnan, qnan);
            }
        } else if constexpr (sizeof(OutT) == 2) {
            uint2 p;
            p.x = (uint32_t)fwht_f32_to_bf16(acc0) | ((uint32_t)fwht_f32_to_bf16(acc1) << 16);
            p.y = (uint32_t)fwht_f32_to_bf16(acc2) | ((uint32_t)fwht_f32_to_bf16(acc3) << 16);
            *reinterpret_cast<uint2 *>(yp) = p;
        } else {
            *reinterpret_cast<float4 *>(yp) = make_float4(acc0, acc1, acc2, acc3);
        }
    }
}

void fwht128_in_f16_ws(const void *x, const float *su, const void *ws, int64_t M, int64_t A, int64_t E, int64_t K,
                       uint16_t *x_rot_f16, Act act, int64_t n_xtiles_hint, hipStream_t stream) {
    // Launch covers worst-case up to `n_xtiles_hint` (kernel exits cleanly if tile >= xtile_start[L.XTmax]).
    const int64_t blocks = K / kFwhtBlockElems;
    const dim3 grid((unsigned int)((blocks + 3) / 4), (unsigned int)(n_xtiles_hint < 65535 ? n_xtiles_hint : 65535));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(ht4_fwht128_in_f16_ws_kernel<uint16_t>, grid, dim3(128), 0, stream,
                           static_cast<const uint16_t *>(x), su, static_cast<const int32_t *>(ws), A, K, x_rot_f16);
    } else {
        hipLaunchKernelGGL(ht4_fwht128_in_f16_ws_kernel<float>, grid, dim3(128), 0, stream,
                           static_cast<const float *>(x), su, static_cast<const int32_t *>(ws), A, K, x_rot_f16);
    }
    FAF_HIP_CHECK_LAUNCH("ht4_fwht128_in_f16_ws ", act_name(act), " M=", M, " A=", A, " E=", E, " K=", K);
}

template <bool XStrideSlot, bool DualSwi>
void launch_experts_raw_decode(const uint16_t *x_rot_f16, const Ht4ExpertsView &w, const int32_t *ids,
                               float *y_rot, int64_t M, int64_t A, uint32_t *err, hipStream_t stream) {
    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    (void)DualSwi;
    const int64_t n_tiles = w.N / 32;
    const dim3 grid((unsigned int)n_tiles, (unsigned int)A, (unsigned int)M);
    if (w.K <= 1024) {
        constexpr int kKS = 4;
        hipLaunchKernelGGL((ht4_experts_raw_decode_kernel<kKS, XStrideSlot, true>), grid, dim3(kKS * 32), 0, stream,
                           x_rot_f16, q_u32, ids, y_rot, w.E, A, w.N, w.K, err);
    } else {
        constexpr int kKS = 8;
        hipLaunchKernelGGL((ht4_experts_raw_decode_kernel<kKS, XStrideSlot, true>), grid, dim3(kKS * 32), 0, stream,
                           x_rot_f16, q_u32, ids, y_rot, w.E, A, w.N, w.K, err);
    }
    FAF_HIP_CHECK_LAUNCH("ht4_experts_raw_decode M=", M, " A=", A, " N=", w.N, " K=", w.K);
}

void fwht128_out_experts(const float *y_rot, const float *sv, bool sv_per_expert, const int32_t *ids, int64_t E,
                         void *y, int64_t S, int64_t N, Act out_act, uint32_t *err, hipStream_t stream) {
    if (!sv_per_expert) {
        fwht128_out(y_rot, sv, y, S, N, out_act, stream);
        return;
    }
    const int64_t blocks = N / kFwhtBlockElems;
    const dim3 grid((unsigned int)((blocks + 3) / 4), (unsigned int)(S < 65535 ? S : 65535));
    if (out_act == Act::BF16) {
        hipLaunchKernelGGL(ht4_fwht128_out_experts_kernel<uint16_t>, grid, dim3(128), 0, stream, y_rot, sv, ids, E,
                           static_cast<uint16_t *>(y), S, N, err);
    } else {
        hipLaunchKernelGGL(ht4_fwht128_out_experts_kernel<float>, grid, dim3(128), 0, stream, y_rot, sv, ids, E,
                           static_cast<float *>(y), S, N, err);
    }
    FAF_HIP_CHECK_LAUNCH("ht4_fwht128_out_experts ", act_name(out_act), " S=", S, " N=", N);
}

}  // namespace

// ============================================================================
// Public Per-Slot APIs
// ============================================================================

void linear_ht4_experts_gather(const void *x, const Ht4ExpertsView &w, const int32_t *ids, int64_t M, int64_t A,
                               void *y, uint16_t *scratch_x_f16, float *scratch_y_f32, Act act, uint32_t *err,
                               hipStream_t stream) {
    const char *fn = "linear_ht4_experts_gather";
    check_ht4_experts_view(fn, w);
    FAF_CHECK(act == Act::BF16 || act == Act::F32, fn, ": unsupported act ", (int)act);
    FAF_CHECK(M >= 1 && A >= 1, fn, ": M=", M, " A=", A, " must be >= 1");
    FAF_CHECK(ids != nullptr && err != nullptr, fn, ": null ids/err");
    ht4_check_aligned16(fn, "x", x);
    ht4_check_aligned16(fn, "y", y);
    ht4_check_aligned16(fn, "scratch_x_f16", scratch_x_f16);
    ht4_check_aligned16(fn, "scratch_y_f32", scratch_y_f32);
    const int64_t es = act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap(fn, "y", y, M * A * w.N * es, "x", x, M * w.K * es);
    ht4_check_no_overlap(fn, "scratch_y_f32", scratch_y_f32, M * A * w.N * 4, "y", y, M * A * w.N * es);

    if (w.su_per_expert) {
        fwht128_in_f16_experts(x, w.su, w.E, ids, scratch_x_f16, M, A, w.K, true, false, act, err, stream);
        launch_experts_raw_decode<true, false>(scratch_x_f16, w, ids, scratch_y_f32, M, A, err, stream);
    } else {
        fwht128_in_f16(x, w.su, scratch_x_f16, M, w.K, act, stream);
        launch_experts_raw_decode<false, false>(scratch_x_f16, w, ids, scratch_y_f32, M, A, err, stream);
    }
    fwht128_out_experts(scratch_y_f32, w.sv, w.sv_per_expert, ids, w.E, y, M * A, w.N, act, err, stream);
}

void linear_ht4_experts_gather_swiglu(const void *x, const Ht4ExpertsView &w, const int32_t *ids, int64_t M, int64_t A,
                                      void *h, uint16_t *scratch_x_f16, float *scratch_y_f32, Act act, uint32_t *err,
                                      hipStream_t stream, const float *down_su, bool down_su_per_expert,
                                      bool force_down_rot_f16) {
    const char *fn = "linear_ht4_experts_gather_swiglu";
    check_ht4_experts_view(fn, w);
    FAF_CHECK((w.N % 256) == 0, fn, ": N (", w.N, ") must be a multiple of 256 (I = N/2 multiple of 128)");
    FAF_CHECK(act == Act::BF16 || act == Act::F32, fn, ": unsupported act ", (int)act);
    FAF_CHECK(M >= 1 && A >= 1, fn, ": M=", M, " A=", A, " must be >= 1");
    FAF_CHECK(ids != nullptr && err != nullptr, fn, ": null ids/err");
    const bool out_rot = force_down_rot_f16 || (down_su != nullptr);
    FAF_CHECK(!out_rot || act == Act::BF16, fn, ": downstream FWHT F16 output requires BF16 act");
    const int64_t I = w.N / 2;
    ht4_check_aligned16(fn, "x", x);
    ht4_check_aligned16(fn, "h", h);
    ht4_check_aligned16(fn, "scratch_x_f16", scratch_x_f16);
    ht4_check_aligned16(fn, "scratch_y_f32", scratch_y_f32);
    if (down_su != nullptr) ht4_check_aligned16(fn, "down_su", down_su);
    const int64_t es = act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap(fn, "h", h, M * A * I * es, "x", x, M * w.K * es);
    ht4_check_no_overlap(fn, "scratch_y_f32", scratch_y_f32, M * A * w.N * 4, "h", h, M * A * I * es);

    if (w.su_per_expert) {
        fwht128_in_f16_experts(x, w.su, w.E, ids, scratch_x_f16, M, A, w.K, true, false, act, err, stream);
        launch_experts_raw_decode<true, true>(scratch_x_f16, w, ids, scratch_y_f32, M, A, err, stream);
    } else {
        fwht128_in_f16(x, w.su, scratch_x_f16, M, w.K, act, stream);
        launch_experts_raw_decode<false, true>(scratch_x_f16, w, ids, scratch_y_f32, M, A, err, stream);
    }
    fwht128_out_swiglu(scratch_y_f32, w.sv, h, M * A, I, act, stream, ids, w.E, err, down_su, down_su_per_expert,
                       force_down_rot_f16);
}

void linear_ht4_experts_combine(const void *h, const Ht4ExpertsView &w, const int32_t *ids, const float *coef, int64_t M,
                                int64_t A, void *y, uint16_t *scratch_x_f16, float *scratch_y_f32, Act act,
                                uint32_t *err, hipStream_t stream, bool h_is_rot_f16) {
    const char *fn = "linear_ht4_experts_combine";
    check_ht4_experts_view(fn, w);
    FAF_CHECK(act == Act::BF16 || act == Act::F32, fn, ": unsupported act ", (int)act);
    FAF_CHECK(!h_is_rot_f16 || act == Act::BF16, fn, ": h_is_rot_f16 requires BF16 act");
    FAF_CHECK(M >= 1 && A >= 1, fn, ": M=", M, " A=", A, " must be >= 1");
    FAF_CHECK(ids != nullptr && coef != nullptr && err != nullptr, fn, ": null ids/coef/err");
    ht4_check_aligned16(fn, "h", h);
    ht4_check_aligned16(fn, "y", y);
    ht4_check_aligned16(fn, "scratch_y_f32", scratch_y_f32);
    const int64_t es = act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap(fn, "y", y, M * w.N * es, "h", h, M * A * w.K * es);
    ht4_check_no_overlap(fn, "scratch_y_f32", scratch_y_f32, M * A * w.N * 4, "y", y, M * w.N * es);

    const uint16_t *h_rot = nullptr;
    if (h_is_rot_f16) {
        h_rot = static_cast<const uint16_t *>(h);
    } else {
        ht4_check_aligned16(fn, "scratch_x_f16", scratch_x_f16);
        fwht128_in_f16_experts(h, w.su, w.E, ids, scratch_x_f16, M, A, w.K, w.su_per_expert, true, act, err, stream);
        h_rot = scratch_x_f16;
    }
    launch_experts_raw_decode<true, false>(h_rot, w, ids, scratch_y_f32, M, A, err, stream);
    fwht128_out_combine(scratch_y_f32, w.sv, ids, coef, y, M, A, w.E, w.N, w.sv_per_expert, act, err, stream);
}

// ============================================================================
// Public Grouped Prefill APIs
// ============================================================================

void linear_ht4_experts_gather_grouped(const void *x, const Ht4ExpertsView &w, const void *ws, size_t ws_bytes,
                                       int64_t M, int64_t A, void *y, uint16_t *scratch_x_f16, Act act,
                                       hipStream_t stream) {
    const char *fn = "linear_ht4_experts_gather_grouped";
    check_ht4_experts_view(fn, w);
    FAF_CHECK(act == Act::BF16 || act == Act::F32, fn, ": unsupported act ", (int)act);
    FAF_CHECK(M >= 1 && A >= 1, fn, ": M=", M, " A=", A, " must be >= 1");
    check_ws(fn, ws, ws_bytes, M, A, w.E);
    ht4_check_aligned16(fn, "x", x);
    ht4_check_aligned16(fn, "y", y);
    ht4_check_aligned16(fn, "scratch_x_f16", scratch_x_f16);
    const int64_t es = act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap(fn, "y", y, M * A * w.N * es, "x", x, M * w.K * es);

    const Ht4RouteLayout L = ht4_route_layout(M * A, w.E);
    if (w.su_per_expert) {
        fwht128_in_f16_ws(x, w.su, ws, M, A, w.E, w.K, scratch_x_f16, act, L.XTmax, stream);
    } else {
        fwht128_in_f16(x, w.su, scratch_x_f16, M, w.K, act, stream);
    }

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    const auto *ws_i32 = static_cast<const int32_t *>(ws);
    FAF_CHECK(L.WTmax <= 65535, fn, ": WTmax (", L.WTmax, ") exceeds grid.y limit 65535");
    const dim3 grid((unsigned int)(w.N / 128), (unsigned int)L.WTmax);
    auto launch = [&](auto xslot_c) {
        constexpr bool kXS = decltype(xslot_c)::value;
        if (act == Act::BF16) {
            hipLaunchKernelGGL((grouped_ht4_wmma_kernel<true, false, kXS, uint16_t>), grid, dim3(256), 0, stream,
                               scratch_x_f16, q_u32, w.sv, w.sv_per_expert, ws_i32, A, w.N, w.K,
                               static_cast<uint16_t *>(y));
        } else {
            hipLaunchKernelGGL((grouped_ht4_wmma_kernel<true, false, kXS, float>), grid, dim3(256), 0, stream,
                               scratch_x_f16, q_u32, w.sv, w.sv_per_expert, ws_i32, A, w.N, w.K,
                               static_cast<float *>(y));
        }
    };
    if (w.su_per_expert) launch(std::true_type{});
    else launch(std::false_type{});
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " M=", M, " A=", A, " E=", w.E, " N=", w.N, " K=", w.K);
}

void linear_ht4_experts_gather_grouped_swiglu(const void *x, const Ht4ExpertsView &w, const void *ws, size_t ws_bytes,
                                              int64_t M, int64_t A, void *h, uint16_t *scratch_x_f16, Act act,
                                              hipStream_t stream, const float *down_su, bool down_su_per_expert,
                                              bool force_down_rot_f16) {
    const char *fn = "linear_ht4_experts_gather_grouped_swiglu";
    check_ht4_experts_view(fn, w);
    FAF_CHECK((w.N % 256) == 0, fn, ": N (", w.N, ") must be a multiple of 256");
    FAF_CHECK(act == Act::BF16 || act == Act::F32, fn, ": unsupported act ", (int)act);
    FAF_CHECK(M >= 1 && A >= 1, fn, ": M=", M, " A=", A, " must be >= 1");
    const bool out_rot = force_down_rot_f16 || (down_su != nullptr);
    FAF_CHECK(!out_rot || act == Act::BF16, fn, ": downstream FWHT F16 output requires BF16 act");
    check_ws(fn, ws, ws_bytes, M, A, w.E);
    const int64_t I = w.N / 2;
    ht4_check_aligned16(fn, "x", x);
    ht4_check_aligned16(fn, "h", h);
    ht4_check_aligned16(fn, "scratch_x_f16", scratch_x_f16);
    if (down_su != nullptr) ht4_check_aligned16(fn, "down_su", down_su);
    const int64_t es = act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap(fn, "h", h, M * A * I * es, "x", x, M * w.K * es);

    const Ht4RouteLayout L = ht4_route_layout(M * A, w.E);
    if (w.su_per_expert) {
        fwht128_in_f16_ws(x, w.su, ws, M, A, w.E, w.K, scratch_x_f16, act, L.XTmax, stream);
    } else {
        fwht128_in_f16(x, w.su, scratch_x_f16, M, w.K, act, stream);
    }

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    const auto *ws_i32 = static_cast<const int32_t *>(ws);
    const dim3 grid((unsigned int)(I / 128), (unsigned int)(L.WTmax < 65535 ? L.WTmax : 65535));
    auto launch = [&](auto xslot_c) {
        constexpr bool kXS = decltype(xslot_c)::value;
        if (act == Act::BF16) {
            if (out_rot) {
                hipLaunchKernelGGL((grouped_ht4_wmma_swiglu_kernel<kXS, uint16_t, true>), grid, dim3(256), 0, stream,
                                   scratch_x_f16, q_u32, w.sv, down_su, down_su_per_expert, ws_i32, A, I, w.K,
                                   static_cast<uint16_t *>(h));
            } else {
                hipLaunchKernelGGL((grouped_ht4_wmma_swiglu_kernel<kXS, uint16_t, false>), grid, dim3(256), 0, stream,
                                   scratch_x_f16, q_u32, w.sv, nullptr, false, ws_i32, A, I, w.K,
                                   static_cast<uint16_t *>(h));
            }
        } else {
            hipLaunchKernelGGL((grouped_ht4_wmma_swiglu_kernel<kXS, float, false>), grid, dim3(256), 0, stream,
                               scratch_x_f16, q_u32, w.sv, nullptr, false, ws_i32, A, I, w.K, static_cast<float *>(h));
        }
    };
    if (w.su_per_expert) launch(std::true_type{});
    else launch(std::false_type{});
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), out_rot ? " +rot_f16" : "", " M=", M, " A=", A, " E=", w.E,
                           " I=", I, " K=", w.K);
}

void linear_ht4_experts_combine_grouped(const void *h, const Ht4ExpertsView &w, const int32_t *ids, const float *coef,
                                        const void *ws, size_t ws_bytes, float *partial, int64_t M, int64_t A, void *y,
                                        uint16_t *scratch_x_f16, Act act, hipStream_t stream,
                                        const MoeSharedAdd *shared, bool h_is_rot_f16) {
    const char *fn = "linear_ht4_experts_combine_grouped";
    check_ht4_experts_view(fn, w);
    FAF_CHECK(act == Act::BF16 || act == Act::F32, fn, ": unsupported act ", (int)act);
    FAF_CHECK(!h_is_rot_f16 || act == Act::BF16, fn, ": h_is_rot_f16 requires BF16 act");
    FAF_CHECK(M >= 1 && A >= 1, fn, ": M=", M, " A=", A, " must be >= 1");
    FAF_CHECK(ids != nullptr && coef != nullptr && partial != nullptr, fn, ": null ids/coef/partial");
    check_ws(fn, ws, ws_bytes, M, A, w.E);
    ht4_check_aligned16(fn, "h", h);
    ht4_check_aligned16(fn, "y", y);
    ht4_check_aligned16(fn, "partial", partial);
    const int64_t es = act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap(fn, "y", y, M * w.N * es, "h", h, M * A * w.K * es);
    ht4_check_no_overlap(fn, "y", y, M * w.N * es, "partial", partial, M * A * w.N * 4);
    ht4_check_no_overlap(fn, "partial", partial, M * A * w.N * 4, "h", h, M * A * w.K * es);
    if (shared != nullptr) {
        FAF_CHECK(shared->s != nullptr && shared->gate_logit != nullptr && shared->err != nullptr, fn,
                    ": shared add null pointer");
        FAF_CHECK(shared->gate_ld >= 1, fn, ": shared gate_ld must be >= 1");
        ht4_check_aligned16(fn, "shared->s", shared->s);
        ht4_check_no_overlap(fn, "y", y, M * w.N * es, "shared->s", shared->s, M * w.N * es);
        ht4_check_no_overlap(fn, "partial", partial, M * A * w.N * 4, "shared->s", shared->s, M * w.N * es);
    }

    const uint16_t *h_rot = nullptr;
    if (h_is_rot_f16) {
        h_rot = static_cast<const uint16_t *>(h);
    } else {
        ht4_check_aligned16(fn, "scratch_x_f16", scratch_x_f16);
        fwht128_in_f16_experts(h, w.su, w.E, ids, scratch_x_f16, M, A, w.K, w.su_per_expert, true, act, nullptr,
                               stream);
        h_rot = scratch_x_f16;
    }

    const Ht4RouteLayout L = ht4_route_layout(M * A, w.E);
    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    const auto *ws_i32 = static_cast<const int32_t *>(ws);
    FAF_CHECK(L.WTmax <= 65535, fn, ": WTmax (", L.WTmax, ") exceeds grid.y limit 65535");
    const dim3 wmma_grid((unsigned int)(w.N / 128), (unsigned int)L.WTmax);
    if (w.sv_per_expert) {
        // Each slot runs FWHT-128 * sv[bucket] in epilogue and stores BF16 partials in partial buffer.
        hipLaunchKernelGGL((grouped_ht4_wmma_kernel<true, true, true, uint16_t>), wmma_grid, dim3(256), 0, stream,
                           h_rot, q_u32, w.sv, true, ws_i32, A, w.N, w.K, reinterpret_cast<uint16_t *>(partial));
    } else {
        // Shared sv: write raw FP32 y_rot to partial -> run 1 FWHT-128 per token AFTER the A-sum!
        hipLaunchKernelGGL((grouped_ht4_wmma_kernel<false, true, true, float>), wmma_grid, dim3(256), 0, stream,
                           h_rot, q_u32, nullptr, false, ws_i32, A, w.N, w.K, partial);
    }
    FAF_HIP_CHECK_LAUNCH(fn, " wmma M=", M, " A=", A, " E=", w.E, " N=", w.N, " K=", w.K);

    const int64_t blocks = w.N / kFwhtBlockElems;
    const dim3 red_grid((unsigned int)((blocks + 3) / 4), (unsigned int)(M < 65535 ? M : 65535));
    auto launch_reduce = [&](auto *yt, auto sv_exp_c, auto sh_c) {
        using T = std::remove_pointer_t<decltype(yt)>;
        constexpr bool kSvE = decltype(sv_exp_c)::value;
        constexpr bool kSh = decltype(sh_c)::value;
        const T *sh_s = shared ? static_cast<const T *>(shared->s) : nullptr;
        const float *gl = shared ? shared->gate_logit : nullptr;
        const int64_t gld = shared ? shared->gate_ld : 0;
        const uint32_t gi = shared ? shared->gate_index : 0;
        uint32_t *gerr = shared ? shared->err : nullptr;
        hipLaunchKernelGGL((ht4_combine_reduce_kernel<T, kSvE, kSh>), red_grid, dim3(128), 0, stream, partial,
                           reinterpret_cast<const uint16_t *>(partial), w.sv, ids, coef, M, A, w.E, w.N, yt, sh_s, gl,
                           gld, gi, gerr);
    };
    auto dispatch_flags = [&](auto *yt) {
        if (w.sv_per_expert && shared) launch_reduce(yt, std::true_type{}, std::true_type{});
        else if (w.sv_per_expert) launch_reduce(yt, std::true_type{}, std::false_type{});
        else if (shared) launch_reduce(yt, std::false_type{}, std::true_type{});
        else launch_reduce(yt, std::false_type{}, std::false_type{});
    };
    if (act == Act::BF16) dispatch_flags(static_cast<uint16_t *>(y));
    else dispatch_flags(static_cast<float *>(y));
    FAF_HIP_CHECK_LAUNCH(fn, " reduce ", act_name(act), w.sv_per_expert ? " sv_exp" : " sv_shared",
                           shared ? " +shared" : "", " M=", M, " A=", A, " N=", w.N);
}

}  // namespace faf::kernels
