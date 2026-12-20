#include "kernels/linear_ht4.hpp"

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

// ============================================================================
// Path 1: Decode kernel (M <= 16, 0-ULP split-invariant across all M = 1..16)
// Software-pipelined weight tile prefetch across K tiles with split-K waves.
// ============================================================================

__device__ __forceinline__ uint32_t ht4_prev_lane_dpp(uint32_t x, int lane) {
    uint32_t shr;
    asm("v_mov_b32_dpp %0, %1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(shr) : "v"(x));
    const uint32_t seam = (uint32_t)__builtin_amdgcn_permlanex16((int)x, (int)x, 0x0000000fu, 0x0000000fu, true, false);
    return ((lane & 15) == 0) ? seam : shr;
}

__device__ __forceinline__ float ht4_xor16_f32(float v) {
    const int i = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, true, false));
}

template <int MR, int KS, bool ExactM = false, bool DualTile = false>
__global__ void __launch_bounds__(KS * 32, (KS <= 8 ? 4 : 2)) HT4_CUMODE
    linear_ht4_decode_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                             float *__restrict__ y_rot, int64_t M, int64_t N, int64_t K) {
    const int64_t n_tile = (int64_t)blockIdx.x;
    const int64_t m0 = (int64_t)blockIdx.y * MR;
    const int wave_id = ht4_uniform_i32((int)(threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31);
    const int64_t k_tiles = K >> 4;
    const uint32_t w_lane_off = ht4_saddr_off((uint32_t)lane * 4u);
    const uint32_t x_lane_off = ht4_saddr_off((lane >= 16) ? 16u : 0u);

    float acc_g[MR];
    float acc_u[DualTile ? MR : 1];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        acc_g[m] = 0.0f;
        if constexpr (DualTile) acc_u[m] = 0.0f;
    }

    const uint32_t *w_g_ptr = ht4_uniform_ptr(q_u32 + (n_tile * k_tiles + wave_id) * 32);
    const uint32_t *w_u_ptr = DualTile ? ht4_uniform_ptr(w_g_ptr + (N >> 5) * k_tiles * 32) : nullptr;
    const uint16_t *x_ptr[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        if constexpr (ExactM) {
            x_ptr[m] = ht4_uniform_ptr(x_rot_f16 + (m0 + m) * K + ((int64_t)wave_id << 4));
        } else {
            x_ptr[m] = (MR == 1 || (m0 + m < M)) ? ht4_uniform_ptr(x_rot_f16 + (m0 + m) * K + ((int64_t)wave_id << 4))
                                                 : nullptr;
        }
    }

    auto step = [&](uint32_t cg, uint32_t cu) {
        uint4 xvs[MR];
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if constexpr (ExactM) {
                xvs[m] = ht4_load_u4_saddr(x_ptr[m], x_lane_off);
            } else if (x_ptr[m]) {
                xvs[m] = ht4_load_u4_saddr(x_ptr[m], x_lane_off);
            }
        }
        const uint32_t pg = ht4_prev_lane_dpp(cg, lane);
        uint32_t g01, g23, g45, g67;
        ht4_decode_u32_to_f16x2_4<true>(pg, cg, g01, g23, g45, g67);
        uint32_t u01 = 0u, u23 = 0u, u45 = 0u, u67 = 0u;
        if constexpr (DualTile) {
            const uint32_t pu = ht4_prev_lane_dpp(cu, lane);
            ht4_decode_u32_to_f16x2_4<true>(pu, cu, u01, u23, u45, u67);
        }
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (ExactM || x_ptr[m]) {
                acc_g[m] = ht4_fdot2_u32(g01, xvs[m].x, acc_g[m]);
                acc_g[m] = ht4_fdot2_u32(g23, xvs[m].y, acc_g[m]);
                acc_g[m] = ht4_fdot2_u32(g45, xvs[m].z, acc_g[m]);
                acc_g[m] = ht4_fdot2_u32(g67, xvs[m].w, acc_g[m]);
                if constexpr (DualTile) {
                    acc_u[m] = ht4_fdot2_u32(u01, xvs[m].x, acc_u[m]);
                    acc_u[m] = ht4_fdot2_u32(u23, xvs[m].y, acc_u[m]);
                    acc_u[m] = ht4_fdot2_u32(u45, xvs[m].z, acc_u[m]);
                    acc_u[m] = ht4_fdot2_u32(u67, xvs[m].w, acc_u[m]);
                }
            }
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
            step(cg, cu);
            cg = ncg;
            cu = ncu;
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (ExactM || x_ptr[m]) x_ptr[m] += KS * 16;
            }
        }
        step(cg, cu);
    }

#pragma unroll
    for (int m = 0; m < MR; ++m) {
        acc_g[m] += ht4_xor16_f32(acc_g[m]);
        if constexpr (DualTile) acc_u[m] += ht4_xor16_f32(acc_u[m]);
    }

    __shared__ float lds[DualTile ? 2 : 1][KS][MR][16];
    if (lane < 16) {
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            lds[0][wave_id][m][lane] = acc_g[m];
            if constexpr (DualTile) lds[1][wave_id][m][lane] = acc_u[m];
        }
    }
    __syncthreads();
    if (wave_id == 0 && lane < 16) {
        const int64_t n = n_tile * 16 + lane;
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (ExactM || (m0 + m < M)) {
                float sg = 0.0f;
#pragma unroll
                for (int w = 0; w < KS; ++w) sg += lds[0][w][m][lane];
                y_rot[(m0 + m) * N + n] = sg;
                if constexpr (DualTile) {
                    float su = 0.0f;
#pragma unroll
                    for (int w = 0; w < KS; ++w) su += lds[1][w][m][lane];
                    y_rot[(m0 + m) * N + (N >> 1) + n] = su;
                }
            }
        }
    }
}

// Single-pass decode kernel for M = 9..16 (grid.y = 1): stages current K-group x_rot_f16[M, KS*16] in 4 KiB LDS
// (shared union with the KS reduction buffer) so weights are read ONCE instead of twice. 0-ULP identical to M = 1.
template <int KS, bool DualTile = false>
__global__ void __launch_bounds__(KS * 32, 2) HT4_CUMODE
    linear_ht4_decode_lds_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                 float *__restrict__ y_rot, int64_t M, int64_t N, int64_t K) {
    constexpr int kMaxM = 16;
    constexpr int kTileK = KS * 16;  // 128 for KS=8
    const int64_t n_tile = (int64_t)blockIdx.x;
    const int wave_id = ht4_uniform_i32((int)(threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31);
    const int tid = (int)threadIdx.x;
    const int64_t k_tiles = K >> 4;
    const uint32_t w_lane_off = ht4_saddr_off((uint32_t)lane * 4u);
    const int x_half = (lane >= 16) ? 8 : 0;

    __shared__ union {
        __attribute__((aligned(16))) uint16_t s_x[kMaxM][kTileK];               // 4096 B
        float red[DualTile ? 2 : 1][KS][kMaxM][16];                             // 4096 B / 8192 B
    } smem;

    float acc_g[kMaxM];
    float acc_u[DualTile ? kMaxM : 1];
#pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
        acc_g[m] = 0.0f;
        if constexpr (DualTile) acc_u[m] = 0.0f;
    }

    const uint32_t *w_g_ptr = ht4_uniform_ptr(q_u32 + (n_tile * k_tiles + wave_id) * 32);
    const uint32_t *w_u_ptr = DualTile ? ht4_uniform_ptr(w_g_ptr + (N >> 5) * k_tiles * 32) : nullptr;
    const int m_cnt = (M < kMaxM) ? (int)M : kMaxM;

    for (int64_t kt0 = 0; kt0 < k_tiles; kt0 += KS) {
        const int64_t k0 = kt0 << 4;
        const int64_t rem_k = K - k0;
        const int load_k = (rem_k < kTileK) ? (int)rem_k : kTileK;
        const int vecs = load_k >> 3;  // uint4 = 8 x f16
        const int total_vecs = m_cnt * vecs;
        for (int vi = tid; vi < total_vecs; vi += KS * 32) {
            const int mr = vi / vecs;
            const int vk = vi - mr * vecs;
            *reinterpret_cast<uint4 *>(&smem.s_x[mr][vk * 8]) =
                *reinterpret_cast<const uint4 *>(x_rot_f16 + (int64_t)mr * K + k0 + vk * 8);
        }
        __syncthreads();

        const int64_t kt = kt0 + wave_id;
        if (kt < k_tiles) {
            const uint32_t cg = ht4_load_u32_saddr(w_g_ptr, w_lane_off);
            const uint32_t pg = __shfl(cg, (lane - 1) & 31, 32);
            uint32_t g01, g23, g45, g67;
            ht4_decode_u32_to_f16x2_4<true>(pg, cg, g01, g23, g45, g67);
            uint32_t u01 = 0u, u23 = 0u, u45 = 0u, u67 = 0u;
            if constexpr (DualTile) {
                const uint32_t cu = ht4_load_u32_saddr(w_u_ptr, w_lane_off);
                const uint32_t pu = __shfl(cu, (lane - 1) & 31, 32);
                ht4_decode_u32_to_f16x2_4<true>(pu, cu, u01, u23, u45, u67);
            }
            const int sx_col = (wave_id << 4) + x_half;
            for (int m = 0; m < m_cnt; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4 *>(&smem.s_x[m][sx_col]);
                acc_g[m] = ht4_fdot2_u32(g01, xv.x, acc_g[m]);
                acc_g[m] = ht4_fdot2_u32(g23, xv.y, acc_g[m]);
                acc_g[m] = ht4_fdot2_u32(g45, xv.z, acc_g[m]);
                acc_g[m] = ht4_fdot2_u32(g67, xv.w, acc_g[m]);
                if constexpr (DualTile) {
                    acc_u[m] = ht4_fdot2_u32(u01, xv.x, acc_u[m]);
                    acc_u[m] = ht4_fdot2_u32(u23, xv.y, acc_u[m]);
                    acc_u[m] = ht4_fdot2_u32(u45, xv.z, acc_u[m]);
                    acc_u[m] = ht4_fdot2_u32(u67, xv.w, acc_u[m]);
                }
            }
            w_g_ptr += KS * 32;
            if constexpr (DualTile) w_u_ptr += KS * 32;
        }
        __syncthreads();
    }

    for (int m = 0; m < m_cnt; ++m) {
        acc_g[m] += __shfl_xor(acc_g[m], 16, 32);
        if constexpr (DualTile) acc_u[m] += __shfl_xor(acc_u[m], 16, 32);
    }
    if (lane < 16) {
        for (int m = 0; m < m_cnt; ++m) {
            smem.red[0][wave_id][m][lane] = acc_g[m];
            if constexpr (DualTile) smem.red[1][wave_id][m][lane] = acc_u[m];
        }
    }
    __syncthreads();
    if (wave_id == 0 && lane < 16) {
        const int64_t n = n_tile * 16 + lane;
        for (int m = 0; m < m_cnt; ++m) {
            float sg = 0.0f;
#pragma unroll
            for (int w = 0; w < KS; ++w) sg += smem.red[0][w][m][lane];
            y_rot[(int64_t)m * N + n] = sg;
            if constexpr (DualTile) {
                float su = 0.0f;
#pragma unroll
                for (int w = 0; w < KS; ++w) su += smem.red[1][w][m][lane];
                y_rot[(int64_t)m * N + (N >> 1) + n] = su;
            }
        }
    }
}

// ============================================================================
// Path 2: Small-M WMMA kernel (M = 9..16): BM=16, BN=32, BK=64, 8 waves = 2 N-cols x 4 K-split waves.
// ============================================================================

__global__ void __launch_bounds__(256, 4) HT4_CUMODE
    linear_ht4_smallm_wmma_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                  float *__restrict__ y_rot, int64_t M, int64_t N, int64_t K) {
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int kLd = BK + 8;  // 72
    constexpr int KS = 4;

    __shared__ union {
        __attribute__((aligned(16))) uint16_t xs_pp[2][BM * kLd];
        float red[KS][2][16][16];  // [ks][col_tile 0..1][m 0..15][n 0..15] = 8192 B
    } smem;

    const int tid = (int)threadIdx.x;
    const int wave = ht4_uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int w_col = wave & 1;   // 0..1 (16 cols each)
    const int w_ks = wave >> 1;   // 0..3 (16 K each)

    const int64_t bn_base = (int64_t)blockIdx.x * BN;
    const int64_t n_tile = (bn_base >> 4) + w_col;
    const int64_t k_tiles = K >> 4;
    const uint32_t w_lane_off = ht4_saddr_off((uint32_t)lane * 4u);

    wmma_f32x8 acc = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int kXVecs = BM * (BK / 8);  // 128 vecs, 256 threads
    uint4 x_pf{0, 0, 0, 0};
    if (tid < kXVecs) {
        const int r = tid >> 3;
        const int c8 = (tid & 7) << 3;
        if (r < M) x_pf = *reinterpret_cast<const uint4 *>(x_rot_f16 + (int64_t)r * K + c8);
    }
    const uint32_t *q_ptr = ht4_uniform_ptr(q_u32 + (n_tile * k_tiles + w_ks) * 32);
    uint32_t cur = ht4_load_u32_saddr(q_ptr, w_lane_off);

    int buf = 0;
    for (int64_t k0 = 0; k0 < K; k0 += BK) {
        if (tid < kXVecs) {
            const int r = tid >> 3;
            const int c8 = (tid & 7) << 3;
            *reinterpret_cast<uint4 *>(smem.xs_pp[buf] + r * kLd + c8) = x_pf;
        }
        lds_barrier();

        const bool has_next = (k0 + BK < K);
        uint32_t cur_next = 0u;
        if (has_next) {
            q_ptr += 4 * 32;
            cur_next = ht4_load_u32_saddr(q_ptr, w_lane_off);
            if (tid < kXVecs) {
                const int r = tid >> 3;
                const int c8 = (tid & 7) << 3;
                x_pf = (r < M) ? *reinterpret_cast<const uint4 *>(x_rot_f16 + (int64_t)r * K + k0 + BK + c8)
                               : make_uint4(0, 0, 0, 0);
            }
        }

        const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs_pp[buf] + w_ks * 16, kLd);

        const uint32_t prev = ht4_prev_lane_dpp(cur, lane);
        uint32_t p01, p23, p45, p67;
        ht4_decode_u32_to_f16x2_4<true>(prev, cur, p01, p23, p45, p67);

        const uint32_t q01 = (uint32_t)__builtin_amdgcn_permlanex16((int)p01, (int)p01, 0x76543210u, 0xfedcba98u, true, false);
        const uint32_t q23 = (uint32_t)__builtin_amdgcn_permlanex16((int)p23, (int)p23, 0x76543210u, 0xfedcba98u, true, false);
        const uint32_t q45 = (uint32_t)__builtin_amdgcn_permlanex16((int)p45, (int)p45, 0x76543210u, 0xfedcba98u, true, false);
        const uint32_t q67 = (uint32_t)__builtin_amdgcn_permlanex16((int)p67, (int)p67, 0x76543210u, 0xfedcba98u, true, false);

        const bool lo_half = (lane < 16);
        const wmma_u32x8 bv = {
            lo_half ? p01 : q01, lo_half ? p23 : q23, lo_half ? p45 : q45, lo_half ? p67 : q67,
            lo_half ? q01 : p01, lo_half ? q23 : p23, lo_half ? q45 : p45, lo_half ? q67 : p67,
        };
        const wmma_f16x16 b = __builtin_bit_cast(wmma_f16x16, bv);
        acc = wmma_f16(a, b, acc);

        cur = cur_next;
        buf ^= 1;
    }

    lds_barrier();
    const int col = lane & 15;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int r = wmma_c_row(v);
        smem.red[w_ks][w_col][r][col] = acc[v];
    }
    lds_barrier();

    for (int idx = tid; idx < (int)M * BN; idx += 256) {
        const int r = idx >> 5;
        const int c = idx & 31;
        const int ct = c >> 4;
        const int cl = c & 15;
        float sum = smem.red[0][ct][r][cl] + smem.red[1][ct][r][cl] + smem.red[2][ct][r][cl] + smem.red[3][ct][r][cl];
        y_rot[(int64_t)r * N + bn_base + c] = sum;
    }
}

// ============================================================================
// Path 3: Large-M WMMA kernel (BM=64 or 128, BN=128, BK=32).
// ============================================================================

template <int BM, int BK, bool FusedOut, typename OutT = float, bool FusedClampedRelu2Rot = false, bool Bf16Act = true>
__global__ void __launch_bounds__(256, 2) HT4_CUMODE
    linear_ht4_wmma_large_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                 const float *__restrict__ sv, OutT *__restrict__ y_out, int64_t M, int64_t N,
                                 int64_t K, const float *__restrict__ down_su = nullptr, float clamp_scale = 0.0f) {
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    static_assert(BK == 32, "BK must be 32");
    constexpr int BN = 128;
    constexpr int kLd = BK + 8;
    constexpr int kFwLd = BN + 4;
    constexpr int TM = BM / 32;  // 2 for BM=64, 4 for BM=128
    constexpr int TN = 2;
    constexpr int kKTilesPerStep = BK / 16;  // 2

    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint16_t xs[BM * kLd];
            __attribute__((aligned(16))) uint16_t ws[BN * kLd];
        };
        float fw[16 * kFwLd];
    } smem;

    const int tid = (int)threadIdx.x;
    const int wave = ht4_uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int w_row = wave >> 2;  // 0..1
    const int w_col = wave & 3;   // 0..3

    const int64_t bm_base = (int64_t)blockIdx.y * BM;
    const int64_t bn_base = (int64_t)blockIdx.x * BN;
    const int wr0 = w_row * (TM * 16);
    const int wc0 = w_col * 32;

    wmma_f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int kXVecsPerRow = BK / 8;
    constexpr int kTotalXVecs = BM * kXVecsPerRow;
    constexpr int kXPerThread = kTotalXVecs / 256;

    const int64_t my_n_tile = (bn_base >> 4) + wave;
    const int64_t k_tiles = K >> 4;
    const uint32_t w_lane_off = ht4_saddr_off((uint32_t)lane * 4u);
    const uint32_t *w_tile_ptr = ht4_uniform_ptr(q_u32 + my_n_tile * k_tiles * 32);

    auto load_x_pf = [&](int64_t k_off, uint4 (&dst)[kXPerThread]) {
#pragma unroll
        for (int s = 0; s < kXPerThread; ++s) {
            const int idx = tid + s * 256;
            const int r = idx / kXVecsPerRow;
            const int c8 = (idx % kXVecsPerRow) * 8;
            dst[s] = (bm_base + r < M) ? *reinterpret_cast<const uint4 *>(x_rot_f16 + (bm_base + r) * K + k_off + c8)
                                       : make_uint4(0, 0, 0, 0);
        }
    };

    uint32_t q_cur[kKTilesPerStep];
#pragma unroll
    for (int ks = 0; ks < kKTilesPerStep; ++ks) q_cur[ks] = ht4_load_u32_saddr(w_tile_ptr + ks * 32, w_lane_off);
    uint4 x_pf[kXPerThread];
    load_x_pf(0, x_pf);

    const int w_row_in_tile = lane & 15;
    const int w_k_half = (lane >= 16) ? 8 : 0;

    auto decode_w_pf = [&](const uint32_t (&qc)[kKTilesPerStep], uint4 (&wp)[kKTilesPerStep]) {
#pragma unroll
        for (int ks = 0; ks < kKTilesPerStep; ++ks) {
            const uint32_t cur = qc[ks];
            const uint32_t prev = __shfl(cur, (lane - 1) & 31, 32);
            uint32_t a0, a1, a2, a3;
            ht4_decode_u32_to_f16x2_4<true>(prev, cur, a0, a1, a2, a3);
            wp[ks] = make_uint4(a0, a1, a2, a3);
        }
    };

    uint4 w_pf[kKTilesPerStep];
    decode_w_pf(q_cur, w_pf);

    const int ws_row = wave * 16 + w_row_in_tile;
    for (int64_t k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int s = 0; s < kXPerThread; ++s) {
            const int idx = tid + s * 256;
            const int r = idx / kXVecsPerRow;
            const int c8 = (idx % kXVecsPerRow) * 8;
            *reinterpret_cast<uint4 *>(smem.xs + r * kLd + c8) = x_pf[s];
        }
#pragma unroll
        for (int ks = 0; ks < kKTilesPerStep; ++ks) {
            *reinterpret_cast<uint4 *>(smem.ws + ws_row * kLd + ks * 16 + w_k_half) = w_pf[ks];
        }
        lds_barrier();

        const bool has_next = (k0 + BK < K);
        if (has_next) {
            w_tile_ptr += kKTilesPerStep * 32;
#pragma unroll
            for (int ks = 0; ks < kKTilesPerStep; ++ks) q_cur[ks] = ht4_load_u32_saddr(w_tile_ptr + ks * 32, w_lane_off);
            load_x_pf(k0 + BK, x_pf);
        }

#pragma unroll
        for (int kk = 0; kk < kKTilesPerStep; ++kk) {
            wmma_f16x16 b[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                b[j] = wmma_load_rows_a16_f16(smem.ws + (wc0 + 16 * j) * kLd + kk * 16, kLd);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs + (wr0 + 16 * i) * kLd + kk * 16, kLd);
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = wmma_f16(a, b[j], acc[i][j]);
                }
            }
            if (kk == 0 && has_next) {
                decode_w_pf(q_cur, w_pf);
            }
        }
        lds_barrier();
    }

    if constexpr (!FusedOut) {
        const int col_in_tile = lane & 15;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int64_t col = bn_base + wc0 + 16 * j + col_in_tile;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int64_t row = bm_base + wr0 + 16 * i + wmma_c_row(v);
                    if (row < M && col < N) {
                        y_out[row * N + col] = acc[i][j][v];
                    }
                }
            }
        }
    } else {
        const int col_in_tile = lane & 15;
        const int64_t fw_col0 = bn_base + (int64_t)lane * 4;
        float4 sv4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if (sv != nullptr) sv4 = *reinterpret_cast<const float4 *>(sv + fw_col0);
        float4 dsu4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if constexpr (FusedClampedRelu2Rot) {
            if (down_su != nullptr) dsu4 = *reinterpret_cast<const float4 *>(down_su + fw_col0);
        }

        constexpr int kStrips = BM / 16;  // 4 for BM=64, 8 for BM=128
#pragma unroll
        for (int cm = 0; cm < kStrips; ++cm) {
            const int target_w_row = cm / TM;
            const int target_i = cm % TM;
            if (w_row == target_w_row) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int lc = wc0 + 16 * j + col_in_tile;
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const int lr = wmma_c_row(v);
                        smem.fw[lr * kFwLd + lc] = acc[target_i][j][v];
                    }
                }
            }
            lds_barrier();

#pragma unroll
            for (int sr = 0; sr < 2; ++sr) {
                const int lr = wave * 2 + sr;
                const int64_t row = bm_base + cm * 16 + lr;
                if (row < M) {
                    const float4 raw = *reinterpret_cast<const float4 *>(smem.fw + lr * kFwLd + lane * 4);
                    float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
                    fwht128_wave(v0, v1, v2, v3, lane);
                    v0 *= kInvSqrt128 * sv4.x;
                    v1 *= kInvSqrt128 * sv4.y;
                    v2 *= kInvSqrt128 * sv4.z;
                    v3 *= kInvSqrt128 * sv4.w;
                    OutT *yp = y_out + row * N + fw_col0;
                    if constexpr (FusedClampedRelu2Rot) {
                        auto act_fn = [&](float x) {
                            x = ht4_as_stored<Bf16Act>(x);
                            if (x <= 0.0f) return 0.0f;
                            const float c = clamp_scale * tanhf(x / clamp_scale);
                            const float r = fmaxf(0.0f, c);
                            return ht4_as_stored<Bf16Act>(r * r);
                        };
                        v0 = act_fn(v0) * dsu4.x;
                        v1 = act_fn(v1) * dsu4.y;
                        v2 = act_fn(v2) * dsu4.z;
                        v3 = act_fn(v3) * dsu4.w;
                        fwht128_wave(v0, v1, v2, v3, lane);
                        v0 *= kInvSqrt128;
                        v1 *= kInvSqrt128;
                        v2 *= kInvSqrt128;
                        v3 *= kInvSqrt128;
                        uint2 out;
                        out.x = (uint32_t)fwht_f32_to_f16(v0) | ((uint32_t)fwht_f32_to_f16(v1) << 16);
                        out.y = (uint32_t)fwht_f32_to_f16(v2) | ((uint32_t)fwht_f32_to_f16(v3) << 16);
                        *reinterpret_cast<uint2 *>(yp) = out;
                    } else if constexpr (sizeof(OutT) == 2) {
                        uint2 out;
                        out.x = (uint32_t)fwht_f32_to_bf16(v0) | ((uint32_t)fwht_f32_to_bf16(v1) << 16);
                        out.y = (uint32_t)fwht_f32_to_bf16(v2) | ((uint32_t)fwht_f32_to_bf16(v3) << 16);
                        *reinterpret_cast<uint2 *>(yp) = out;
                    } else {
                        *reinterpret_cast<float4 *>(yp) = make_float4(v0, v1, v2, v3);
                    }
                }
            }
            if (cm + 1 < kStrips) lds_barrier();
        }
    }
}

// ============================================================================
// Path 4: Fused dense gate_up + SwiGLU (+ optional downstream FWHT-128 -> F16) WMMA kernel (M > 16)
// BM=64, BK=32: stages x_rot_f16 ONCE for both gate[0..I-1] and up[I..2I-1], reuses 10240 B ws LDS!
// Total LDS: 5120 + 10240 = 15360 B (50.0% occupancy on gfx1151). Epilogue fits two 8-row FWHT strips (8448 B).
// ============================================================================

template <typename OutT, bool OutRotF16>
__global__ void __launch_bounds__(256, 2) HT4_CUMODE
    linear_ht4_wmma_swiglu_kernel(const uint16_t *__restrict__ x_rot_f16, const uint32_t *__restrict__ q_u32,
                                  const float *__restrict__ sv, const float *__restrict__ down_su,
                                  OutT *__restrict__ h_out, int64_t M, int64_t I, int64_t K) {
    static_assert(!OutRotF16 || sizeof(OutT) == 2, "OutRotF16 requires 16-bit h output");
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int kLd = BK + 8;   // 40
    constexpr int kFwLd = BN + 4; // 132
    constexpr int TM = 2;
    constexpr int TN = 2;

    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint16_t xs[BM * kLd];  // 5120 B
            __attribute__((aligned(16))) uint16_t ws_g[BN * kLd];  // 10240 B
            __attribute__((aligned(16))) uint16_t ws_u[BN * kLd];  // 10240 B -> 25600 B (50% occ)
        };
        struct {
            float fw_g[16 * kFwLd];  // 8448 B
            float fw_u[16 * kFwLd];  // 8448 B -> 16896 B <= 25600 B
        };
    } smem;

    const int tid = (int)threadIdx.x;
    const int wave = ht4_uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int w_row = wave >> 2;  // 0..1
    const int w_col = wave & 3;   // 0..3

    const int64_t bm_base = (int64_t)blockIdx.y * BM;
    const int64_t bi_base = (int64_t)blockIdx.x * BN;
    const int wr0 = w_row * (TM * 16);
    const int wc0 = w_col * 32;

    wmma_f32x8 acc_g[TM][TN], acc_u[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc_g[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            acc_u[i][j] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        }

    const int64_t k_tiles = K >> 4;
    const int64_t g_tile = (bi_base >> 4) + wave;
    const int64_t u_tile = ((I + bi_base) >> 4) + wave;
    const uint32_t w_lane_off = ht4_saddr_off((uint32_t)lane * 4u);
    const uint32_t *wg_ptr = ht4_uniform_ptr(q_u32 + g_tile * k_tiles * 32);
    const uint32_t *wu_ptr = ht4_uniform_ptr(q_u32 + u_tile * k_tiles * 32);

    const int x_r = tid >> 2;
    const int x_c8 = (tid & 3) * 8;
    const uint16_t *x_ptr = (bm_base + x_r < M) ? (x_rot_f16 + (bm_base + x_r) * K + x_c8) : nullptr;

    uint32_t qg_cur[2] = {ht4_load_u32_saddr(wg_ptr, w_lane_off), ht4_load_u32_saddr(wg_ptr + 32, w_lane_off)};
    uint32_t qu_cur[2] = {ht4_load_u32_saddr(wu_ptr, w_lane_off), ht4_load_u32_saddr(wu_ptr + 32, w_lane_off)};
    uint4 x_pf = x_ptr ? *reinterpret_cast<const uint4 *>(x_ptr) : make_uint4(0, 0, 0, 0);

    const int w_row_in_tile = lane & 15;
    const int w_k_half = (lane >= 16) ? 8 : 0;
    const int ws_row = wave * 16 + w_row_in_tile;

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
        uint4 wu_reg[2];
        decode_pair(qu_cur, wu_reg);
        *reinterpret_cast<uint4 *>(smem.xs + x_r * kLd + x_c8) = x_pf;
        *reinterpret_cast<uint4 *>(smem.ws_g + ws_row * kLd + w_k_half) = wg_pf[0];
        *reinterpret_cast<uint4 *>(smem.ws_g + ws_row * kLd + 16 + w_k_half) = wg_pf[1];
        *reinterpret_cast<uint4 *>(smem.ws_u + ws_row * kLd + w_k_half) = wu_reg[0];
        *reinterpret_cast<uint4 *>(smem.ws_u + ws_row * kLd + 16 + w_k_half) = wu_reg[1];
        lds_barrier();

        const bool has_next = (k0 + BK < K);
        if (has_next) {
            wg_ptr += 64;
            wu_ptr += 64;
            qg_cur[0] = ht4_load_u32_saddr(wg_ptr, w_lane_off);
            qg_cur[1] = ht4_load_u32_saddr(wg_ptr + 32, w_lane_off);
            qu_cur[0] = ht4_load_u32_saddr(wu_ptr, w_lane_off);
            qu_cur[1] = ht4_load_u32_saddr(wu_ptr + 32, w_lane_off);
            x_pf = x_ptr ? *reinterpret_cast<const uint4 *>(x_ptr + k0 + BK) : make_uint4(0, 0, 0, 0);
        }

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            wmma_f16x16 bg[TN], bu[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                bg[j] = wmma_load_rows_a16_f16(smem.ws_g + (wc0 + 16 * j) * kLd + kk * 16, kLd);
                bu[j] = wmma_load_rows_a16_f16(smem.ws_u + (wc0 + 16 * j) * kLd + kk * 16, kLd);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const wmma_f16x16 a = wmma_load_rows_a16_f16(smem.xs + (wr0 + 16 * i) * kLd + kk * 16, kLd);
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc_g[i][j] = wmma_f16(a, bg[j], acc_g[i][j]);
                    acc_u[i][j] = wmma_f16(a, bu[j], acc_u[i][j]);
                }
            }
            if (kk == 0 && has_next) decode_pair(qg_cur, wg_pf);
        }
        lds_barrier();
    }

    // Epilogue: 16 rows per strip -> 8 waves x 2 rows each -> fw_g + fw_u!
    const int col_in_tile = lane & 15;
    const int64_t fw_col0 = bi_base + (int64_t)lane * 4;
    float4 svg4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 svu4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (sv != nullptr) {
        svg4 = *reinterpret_cast<const float4 *>(sv + fw_col0);
        svu4 = *reinterpret_cast<const float4 *>(sv + I + fw_col0);
    }
    float4 dsu4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if constexpr (OutRotF16) {
        if (down_su != nullptr) dsu4 = *reinterpret_cast<const float4 *>(down_su + fw_col0);
    }

    constexpr int kStrips = BM / 16;  // 4
#pragma unroll
    for (int cm = 0; cm < kStrips; ++cm) {
        const int target_w_row = cm / TM;
        const int target_i = cm % TM;
        if (w_row == target_w_row) {
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int lc = wc0 + 16 * j + col_in_tile;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int lr = wmma_c_row(v);
                    smem.fw_g[lr * kFwLd + lc] = acc_g[target_i][j][v];
                    smem.fw_u[lr * kFwLd + lc] = acc_u[target_i][j][v];
                }
            }
        }
        lds_barrier();

#pragma unroll
        for (int sr = 0; sr < 2; ++sr) {
            const int lr = wave * 2 + sr;
            const int64_t row = bm_base + cm * 16 + lr;
            if (row < M) {
                const float4 rg = *reinterpret_cast<const float4 *>(smem.fw_g + lr * kFwLd + lane * 4);
                const float4 ru = *reinterpret_cast<const float4 *>(smem.fw_u + lr * kFwLd + lane * 4);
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

                OutT *hp = h_out + row * I + fw_col0;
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
            }
        }
        if (cm + 1 < kStrips) lds_barrier();
    }
}

__global__ void ht4_dump_codebook_kernel(uint16_t *out) {
    const uint32_t idx = (uint32_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 65536u) out[idx] = ht4_codebook_f16_bits_u16(idx);
}

template <int MR, int KS, bool ExactM = false, bool DualTile = false>
void launch_decode_mr(const uint16_t *x_rot_f16, const uint32_t *q_u32, float *y_rot, int64_t M, int64_t N,
                      int64_t K, hipStream_t stream) {
    const int64_t n_tiles = DualTile ? (N / 32) : (N / 16);
    const dim3 grid((unsigned int)n_tiles, (unsigned int)((M + MR - 1) / MR));
    hipLaunchKernelGGL((linear_ht4_decode_kernel<MR, KS, ExactM, DualTile>), grid, dim3(KS * 32), 0, stream,
                       x_rot_f16, q_u32, y_rot, M, N, K);
    FAF_HIP_CHECK_LAUNCH("linear_ht4_decode M=", M, " N=", N, " K=", K);
}

template <int KS, bool DualTile>
void launch_raw_decode_rows(const uint16_t *x_rot_f16, const uint32_t *q_u32, float *y_rot, int64_t M, int64_t N,
                            int64_t K, hipStream_t stream) {
    if (M == 1) launch_decode_mr<1, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 2) launch_decode_mr<2, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 3) launch_decode_mr<3, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 4) launch_decode_mr<4, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 5) launch_decode_mr<5, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 6) launch_decode_mr<6, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 7) launch_decode_mr<7, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M == 8) launch_decode_mr<8, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else if (M >= 9 && M <= 16) {
        constexpr int kKS = 8;
        const int64_t n_tiles = DualTile ? (N / 32) : (N / 16);
        hipLaunchKernelGGL((linear_ht4_decode_lds_kernel<kKS, DualTile>), dim3((unsigned int)n_tiles, 1),
                           dim3(kKS * 32), 0, stream, x_rot_f16, q_u32, y_rot, M, N, K);
        FAF_HIP_CHECK_LAUNCH("linear_ht4_decode_lds M=", M, " N=", N, " K=", K);
    } else if ((M % 8) == 0) launch_decode_mr<8, KS, true, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
    else launch_decode_mr<8, KS, false, DualTile>(x_rot_f16, q_u32, y_rot, M, N, K, stream);
}

void check_ht4_view(const char *fn, const Ht4DeviceView &w) {
    FAF_CHECK(w.N > 0 && (w.N % 128) == 0, fn, ": N (", w.N, ") must be a positive multiple of 128");
    FAF_CHECK(w.K > 0 && (w.K % 128) == 0, fn, ": K (", w.K, ") must be a positive multiple of 128");
    ht4_check_aligned16(fn, "w.q", w.q);
    if (w.su != nullptr) ht4_check_aligned16(fn, "w.su", w.su);
    if (w.sv != nullptr) ht4_check_aligned16(fn, "w.sv", w.sv);
}

}  // namespace

void ht4_dump_codebook_f16(uint16_t *out65536, hipStream_t stream) {
    FAF_CHECK(out65536 != nullptr, "ht4_dump_codebook_f16: null out65536");
    hipLaunchKernelGGL(ht4_dump_codebook_kernel, dim3(256), dim3(256), 0, stream, out65536);
    FAF_HIP_CHECK_LAUNCH("ht4_dump_codebook_f16");
}

void linear_ht4_raw_decode(const uint16_t *x_rot_f16, const Ht4DeviceView &w, float *y_rot, int64_t M,
                           hipStream_t stream) {
    check_ht4_view("linear_ht4_raw_decode", w);
    if (M <= 0) return;
    ht4_check_aligned16("linear_ht4_raw_decode", "x_rot_f16", x_rot_f16);
    ht4_check_aligned16("linear_ht4_raw_decode", "y_rot", y_rot);
    ht4_check_no_overlap("linear_ht4_raw_decode", "y_rot", y_rot, M * w.N * 4, "x_rot_f16", x_rot_f16, M * w.K * 2);

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    // Avoid DualTile's huge N/2 DRAM stride except for narrow-N, wide-K matrices (e.g. M5 dense2 3072x12288),
    // where DualTile keeps more blocks resident per wave. SingleTile KS=16 + DPP reaches ~189-194 GB/s (95% ceiling).
    if (w.N <= 4096 && w.K >= 8192 && (w.N % 32) == 0) {
        launch_raw_decode_rows<8, true>(x_rot_f16, q_u32, y_rot, M, w.N, w.K, stream);
    } else {
        launch_raw_decode_rows<16, false>(x_rot_f16, q_u32, y_rot, M, w.N, w.K, stream);
    }
}

void linear_ht4_raw_wmma(const uint16_t *x_rot_f16, const Ht4DeviceView &w, float *y_rot, int64_t M,
                         hipStream_t stream) {
    check_ht4_view("linear_ht4_raw_wmma", w);
    if (M <= 0) return;
    ht4_check_aligned16("linear_ht4_raw_wmma", "x_rot_f16", x_rot_f16);
    ht4_check_aligned16("linear_ht4_raw_wmma", "y_rot", y_rot);
    ht4_check_no_overlap("linear_ht4_raw_wmma", "y_rot", y_rot, M * w.N * 4, "x_rot_f16", x_rot_f16, M * w.K * 2);

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    if (M <= 16) {
        const dim3 grid((unsigned int)(w.N / 32), 1);
        hipLaunchKernelGGL(linear_ht4_smallm_wmma_kernel, grid, dim3(256), 0, stream, x_rot_f16, q_u32, y_rot, M,
                           w.N, w.K);
    } else if (M <= 64) {
        const dim3 grid((unsigned int)(w.N / 128), (unsigned int)((M + 63) / 64));
        hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<64, 32, false, float>), grid, dim3(256), 0, stream,
                           x_rot_f16, q_u32, nullptr, y_rot, M, w.N, w.K);
    } else {
        const dim3 grid((unsigned int)(w.N / 128), (unsigned int)((M + 127) / 128));
        hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<128, 32, false, float>), grid, dim3(256), 0, stream,
                           x_rot_f16, q_u32, nullptr, y_rot, M, w.N, w.K);
    }
    FAF_HIP_CHECK_LAUNCH("linear_ht4_raw_wmma M=", M, " N=", w.N, " K=", w.K);
}

void linear_ht4_raw(const uint16_t *x_rot_f16, const Ht4DeviceView &w, float *y_rot, int64_t M, hipStream_t stream) {
    if (M <= 8) {
        linear_ht4_raw_decode(x_rot_f16, w, y_rot, M, stream);
    } else {
        linear_ht4_raw_wmma(x_rot_f16, w, y_rot, M, stream);
    }
}

void linear_ht4_from_rot(const uint16_t *x_rot_f16, const Ht4DeviceView &w, void *y, float *scratch_y_f32, int64_t M,
                         Act out_act, hipStream_t stream) {
    check_ht4_view("linear_ht4_from_rot", w);
    FAF_CHECK(out_act == Act::BF16 || out_act == Act::F32, "linear_ht4_from_rot: unsupported out_act ",
                (int)out_act);
    if (M <= 0) return;
    ht4_check_aligned16("linear_ht4_from_rot", "x_rot_f16", x_rot_f16);
    ht4_check_aligned16("linear_ht4_from_rot", "y", y);
    const int64_t es_out = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("linear_ht4_from_rot", "y", y, M * w.N * es_out, "x_rot_f16", x_rot_f16, M * w.K * 2);

    if (M <= 16) {
        ht4_check_aligned16("linear_ht4_from_rot", "scratch_y_f32", scratch_y_f32);
        ht4_check_no_overlap("linear_ht4_from_rot", "scratch_y_f32", scratch_y_f32, M * w.N * 4, "y", y,
                             M * w.N * es_out);
        linear_ht4_raw(x_rot_f16, w, scratch_y_f32, M, stream);
        fwht128_out(scratch_y_f32, w.sv, y, M, w.N, out_act, stream);
        return;
    }

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    auto launch_fused = [&](auto bm_c) {
        constexpr int BM = decltype(bm_c)::value;
        const dim3 grid((unsigned int)(w.N / 128), (unsigned int)((M + BM - 1) / BM));
        if (out_act == Act::BF16) {
            hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<BM, 32, true, uint16_t>), grid, dim3(256), 0, stream,
                               x_rot_f16, q_u32, w.sv, static_cast<uint16_t *>(y), M, w.N, w.K);
        } else {
            hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<BM, 32, true, float>), grid, dim3(256), 0, stream,
                               x_rot_f16, q_u32, w.sv, static_cast<float *>(y), M, w.N, w.K);
        }
    };
    if (M <= 64) {
        launch_fused(std::integral_constant<int, 64>{});
    } else {
        launch_fused(std::integral_constant<int, 128>{});
    }
    FAF_HIP_CHECK_LAUNCH("linear_ht4_from_rot ", act_name(out_act), " M=", M, " N=", w.N, " K=", w.K);
}

void linear_ht4(const void *x, const Ht4DeviceView &w, void *y, uint16_t *scratch_x_f16, float *scratch_y_f32,
                int64_t M, Act act, Act out_act, hipStream_t stream) {
    ht4_check_acts("linear_ht4", act, out_act);
    check_ht4_view("linear_ht4", w);
    if (M <= 0) return;
    ht4_check_aligned16("linear_ht4", "x", x);
    ht4_check_aligned16("linear_ht4", "y", y);
    const int64_t es_in = act == Act::BF16 ? 2 : 4, es_out = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("linear_ht4", "y", y, M * w.N * es_out, "x", x, M * w.K * es_in);

    fwht128_in_f16(x, w.su, scratch_x_f16, M, w.K, act, stream);
    linear_ht4_from_rot(scratch_x_f16, w, y, scratch_y_f32, M, out_act, stream);
}

void linear_ht4(const void *x, const Ht4DeviceView &w, void *y, uint16_t *scratch_x_f16, float *scratch_y_f32,
                int64_t M, Act act, hipStream_t stream) {
    linear_ht4(x, w, y, scratch_x_f16, scratch_y_f32, M, act, act, stream);
}

void Ht4Scratch::ensure_x(int64_t n) {
    if (n <= x_cap) return;
    free_all();  // the y plane is sized per call too; freeing both keeps the caps honest
    FAF_HIP_CHECK(hipMalloc(&x_f16, (size_t)n * 2), "Ht4Scratch: hipMalloc ", n, " uint16");
    x_cap = n;
}
void Ht4Scratch::ensure_y(int64_t n) {
    if (n <= y_cap && y_f32) return;
    if (y_f32) { (void)hipFree(y_f32); y_f32 = nullptr; y_cap = 0; }
    FAF_HIP_CHECK(hipMalloc(&y_f32, (size_t)n * 4), "Ht4Scratch: hipMalloc ", n, " float");
    y_cap = n;
}
void Ht4Scratch::free_all() {
    if (x_f16) (void)hipFree(x_f16);
    if (y_f32) (void)hipFree(y_f32);
    x_f16 = nullptr, y_f32 = nullptr, x_cap = 0, y_cap = 0;
}

void linear_ht4_swiglu_from_rot(const uint16_t *x_rot_f16, const Ht4DeviceView &w_gate_up, void *h,
                                float *scratch_y_f32, int64_t M, Act out_act, hipStream_t stream,
                                const float *down_su, bool force_down_rot_f16) {
    check_ht4_view("linear_ht4_swiglu_from_rot", w_gate_up);
    FAF_CHECK(out_act == Act::BF16 || out_act == Act::F32, "linear_ht4_swiglu_from_rot: unsupported out_act ",
                (int)out_act);
    FAF_CHECK((w_gate_up.N % 256) == 0, "linear_ht4_swiglu_from_rot: N (", w_gate_up.N,
                ") must be a multiple of 256 so I = N/2 is a multiple of 128");
    const bool out_rot = force_down_rot_f16 || (down_su != nullptr);
    FAF_CHECK(!out_rot || out_act == Act::BF16,
                "linear_ht4_swiglu_from_rot: downstream FWHT F16 output requires BF16 out_act");
    if (M <= 0) return;

    const int64_t I = w_gate_up.N / 2;
    ht4_check_aligned16("linear_ht4_swiglu_from_rot", "x_rot_f16", x_rot_f16);
    ht4_check_aligned16("linear_ht4_swiglu_from_rot", "h", h);
    if (down_su != nullptr) ht4_check_aligned16("linear_ht4_swiglu_from_rot", "down_su", down_su);
    const int64_t es_out = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("linear_ht4_swiglu_from_rot", "h", h, M * I * es_out, "x_rot_f16", x_rot_f16,
                         M * w_gate_up.K * 2);

    if (M <= 16) {
        ht4_check_aligned16("linear_ht4_swiglu_from_rot", "scratch_y_f32", scratch_y_f32);
        ht4_check_no_overlap("linear_ht4_swiglu_from_rot", "scratch_y_f32", scratch_y_f32, M * w_gate_up.N * 4, "h", h,
                             M * I * es_out);
        const auto *q_u32 = reinterpret_cast<const uint32_t *>(w_gate_up.q);
        launch_raw_decode_rows<8, true>(x_rot_f16, q_u32, scratch_y_f32, M, w_gate_up.N, w_gate_up.K, stream);
        fwht128_out_swiglu(scratch_y_f32, w_gate_up.sv, h, M, I, out_act, stream, nullptr, 0, nullptr, down_su, false,
                           force_down_rot_f16);
        return;
    }

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w_gate_up.q);
    const dim3 grid((unsigned int)(I / 128), (unsigned int)((M + 63) / 64));
    if (out_act == Act::BF16) {
        if (out_rot) {
            hipLaunchKernelGGL((linear_ht4_wmma_swiglu_kernel<uint16_t, true>), grid, dim3(256), 0, stream, x_rot_f16,
                               q_u32, w_gate_up.sv, down_su, static_cast<uint16_t *>(h), M, I, w_gate_up.K);
        } else {
            hipLaunchKernelGGL((linear_ht4_wmma_swiglu_kernel<uint16_t, false>), grid, dim3(256), 0, stream,
                               x_rot_f16, q_u32, w_gate_up.sv, nullptr, static_cast<uint16_t *>(h), M, I,
                               w_gate_up.K);
        }
    } else {
        hipLaunchKernelGGL((linear_ht4_wmma_swiglu_kernel<float, false>), grid, dim3(256), 0, stream, x_rot_f16, q_u32,
                           w_gate_up.sv, nullptr, static_cast<float *>(h), M, I, w_gate_up.K);
    }
    FAF_HIP_CHECK_LAUNCH("linear_ht4_swiglu_from_rot ", act_name(out_act), out_rot ? " +rot_f16" : "", " M=", M,
                           " I=", I, " K=", w_gate_up.K);
}

void linear_ht4_swiglu(const void *x, const Ht4DeviceView &w_gate_up, void *h, uint16_t *scratch_x_f16,
                       float *scratch_y_f32, int64_t M, Act act, Act out_act, hipStream_t stream,
                       const float *down_su, bool force_down_rot_f16) {
    ht4_check_acts("linear_ht4_swiglu", act, out_act);
    check_ht4_view("linear_ht4_swiglu", w_gate_up);
    if (M <= 0) return;
    const int64_t I = w_gate_up.N / 2;
    ht4_check_aligned16("linear_ht4_swiglu", "x", x);
    ht4_check_aligned16("linear_ht4_swiglu", "h", h);
    const int64_t es_in = act == Act::BF16 ? 2 : 4, es_out = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("linear_ht4_swiglu", "h", h, M * I * es_out, "x", x, M * w_gate_up.K * es_in);

    fwht128_in_f16(x, w_gate_up.su, scratch_x_f16, M, w_gate_up.K, act, stream);
    linear_ht4_swiglu_from_rot(scratch_x_f16, w_gate_up, h, scratch_y_f32, M, out_act, stream, down_su,
                               force_down_rot_f16);
}

void linear_ht4_clamped_relu2_rot_from_rot(const uint16_t *x_rot_f16, const Ht4DeviceView &w, const float *down_su,
                                           void *h_rot_f16, int64_t M, float clamp_scale, Act act, hipStream_t stream) {
    check_ht4_view("linear_ht4_clamped_relu2_rot_from_rot", w);
    FAF_CHECK(act == Act::BF16 || act == Act::F32, "linear_ht4_clamped_relu2_rot_from_rot: unsupported act ",
                (int)act);
    FAF_CHECK(M > 16, "linear_ht4_clamped_relu2_rot_from_rot: requires M > 16, got ", M);
    ht4_check_aligned16("linear_ht4_clamped_relu2_rot_from_rot", "x_rot_f16", x_rot_f16);
    ht4_check_aligned16("linear_ht4_clamped_relu2_rot_from_rot", "h_rot_f16", h_rot_f16);
    if (down_su != nullptr) ht4_check_aligned16("linear_ht4_clamped_relu2_rot_from_rot", "down_su", down_su);
    ht4_check_no_overlap("linear_ht4_clamped_relu2_rot_from_rot", "h_rot_f16", h_rot_f16, M * w.N * 2, "x_rot_f16",
                         x_rot_f16, M * w.K * 2);

    const auto *q_u32 = reinterpret_cast<const uint32_t *>(w.q);
    auto launch = [&](auto bm_c) {
        constexpr int BM = decltype(bm_c)::value;
        const dim3 grid((unsigned int)(w.N / 128), (unsigned int)((M + BM - 1) / BM));
        if (act == Act::BF16) {
            hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<BM, 32, true, uint16_t, true, true>), grid, dim3(256), 0,
                               stream, x_rot_f16, q_u32, w.sv, static_cast<uint16_t *>(h_rot_f16), M, w.N, w.K,
                               down_su, clamp_scale);
        } else {
            hipLaunchKernelGGL((linear_ht4_wmma_large_kernel<BM, 32, true, uint16_t, true, false>), grid, dim3(256), 0,
                               stream, x_rot_f16, q_u32, w.sv, static_cast<uint16_t *>(h_rot_f16), M, w.N, w.K,
                               down_su, clamp_scale);
        }
    };
    if (M <= 64) {
        launch(std::integral_constant<int, 64>{});
    } else {
        launch(std::integral_constant<int, 128>{});
    }
    FAF_HIP_CHECK_LAUNCH("linear_ht4_clamped_relu2_rot_from_rot M=", M, " N=", w.N, " K=", w.K);
}

}  // namespace faf::kernels
