#include "kernels/linear_q4.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/linear_q_common.hpp"
#include "kernels/qsplit.hpp"

#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace faf::kernels {

namespace {

constexpr int kThreads = kDenseQThreads;
constexpr int kChunk = 32;  // codes per lane per load (16 bytes)
constexpr int64_t kMaxN = kDenseQMaxN;
constexpr int64_t kMaxK = kDenseQMaxK;

__device__ inline void load_x8(const float *x, int64_t off, float (&v)[8]) {
    const float4 *p = reinterpret_cast<const float4 *>(x + off);
    const float4 f0 = p[0], f1 = p[1];
    v[0] = f0.x, v[1] = f0.y, v[2] = f0.z, v[3] = f0.w;
    v[4] = f1.x, v[5] = f1.y, v[6] = f1.z, v[7] = f1.w;
}

// Expert kernels (MoE): the weight is E experts stacked as one [E*N, K] Q4
// matrix, so expert e's rows are e*N .. e*N+N-1. Expert ids come from the
// device (router output); a bad id sets err (first one wins) and poisons its
// outputs with NaN instead of reading out of bounds.
template <int HB>
__device__ __forceinline__ uint32_t code_pair_q45(uint32_t wi, uint32_t hbw, int g8, int p) {
    const uint32_t b = (wi >> (8 * p)) & 0xFFu;
    uint32_t c0 = b & 0xFu;
    uint32_t c1 = b >> 4;
    if constexpr (HB == 1) {
        const uint32_t hn = (hbw >> (8 * g8 + 2 * p)) & 0x3u;
        c0 |= (hn & 1u) << 4;
        c1 |= (hn >> 1) << 4;
    }
    const float f0 = (float)c0, f1 = (float)c1;
    return pack_bf16_pair_exact(f0, f1);
}

// Helper: load one 32-code Q4/Q5 chunk (codes, high bits, scale, min).
template <int G, int HB, bool P16>
__device__ __forceinline__ void load_q4_chunk(const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                              int64_t K, int64_t chunks, int64_t groups, int64_t row, int64_t c,
                                              uint32_t (&words)[4], QHigh32<HB> &hb, float &s, float &mn) {
    constexpr int64_t kTileBytes = HB ? 320 : 256;
    uint4 packed;
    uint32_t hi_p16 = 0;
    const uint8_t *qrow = nullptr;
    if constexpr (P16) {
        const int64_t p = row / 16, rr = row & 15;
        const uint8_t *tp = q + (p * chunks + c) * kTileBytes;
        packed = reinterpret_cast<const uint4 *>(tp)[rr];
        if constexpr (HB == 1) hi_p16 = *reinterpret_cast<const uint32_t *>(tp + 256 + rr * 4);
        s = bf16_bits_to_f32(scale[(p * groups + c * kChunk / G) * 16 + rr]);
        mn = bf16_bits_to_f32(minv[(p * groups + c * kChunk / G) * 16 + rr]);
    } else {
        qrow = q + row * qsplit_row_bytes<HB>(K);
        packed = reinterpret_cast<const uint4 *>(qrow)[c];
        s = bf16_bits_to_f32(scale[row * groups + c * kChunk / G]);
        mn = bf16_bits_to_f32(minv[row * groups + c * kChunk / G]);
    }
    words[0] = packed.x, words[1] = packed.y, words[2] = packed.z, words[3] = packed.w;
    hb = P16 ? QHigh32<HB>{hi_p16} : QHigh32<HB>::load(qrow, K, c * kChunk);
}

template <typename T, int G, int HB, bool P16 = false>
__global__ void __launch_bounds__(kThreads) FAF_CUMODE
    linear_q4_experts_gather_swiglu_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                           const int32_t *ids, int64_t E, int64_t A, T *y, int64_t N, int64_t K,
                                           int KS, uint32_t *err) {
    __shared__ float part_g[kThreads / 32], part_u[kThreads / 32];
    const int lane = threadIdx.x % warpSize, wave = faf_uniform_i32(threadIdx.x / warpSize), ks = wave % KS;
    const int64_t I = N / 2, j = (int64_t)blockIdx.x * (blockDim.x / warpSize / KS) + wave / KS;
    const int64_t slot = (int64_t)blockIdx.z * A + blockIdx.y;
    const int32_t id = ids[slot];
    const bool ok = id >= 0 && id < E;
    float vg = 0.f, vu = 0.f;
    if (ok && j < I) {
        const T *xr = x + (int64_t)blockIdx.z * K;
        const int64_t rg = (int64_t)id * N + j, ru = rg + I;
        const int64_t chunks = K / kChunk, groups = K / G;
        for (int64_t c = (int64_t)ks * warpSize + lane; c < chunks; c += (int64_t)KS * warpSize) {
            uint32_t wg[4], wu[4];
            QHigh32<HB> hbg, hbu;
            float sg, mng, su, mnu;
            load_q4_chunk<G, HB, P16>(q, scale, minv, K, chunks, groups, rg, c, wg, hbg, sg, mng);
            load_q4_chunk<G, HB, P16>(q, scale, minv, K, chunks, groups, ru, c, wu, hbu, su, mnu);
            float dot_g = 0.f, dot_u = 0.f, xsum = 0.f;
            if constexpr (std::is_same_v<T, uint16_t>) {
                const uint4 *xp = reinterpret_cast<const uint4 *>(xr + c * kChunk);
#pragma unroll
                for (int g8 = 0; g8 < 4; ++g8) {
                    const uint4 xu = xp[g8];
                    const uint32_t xw[4] = {xu.x, xu.y, xu.z, xu.w};
                    const uint32_t wgi = wg[g8], wui = wu[g8];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        dot_g = dot2(xw[p], code_pair_q45<HB>(wgi, hbg.w, g8, p), dot_g);
                        dot_u = dot2(xw[p], code_pair_q45<HB>(wui, hbu.w, g8, p), dot_u);
                        xsum = dot2(xw[p], kOnePair, xsum);
                    }
                }
            } else {
#pragma unroll
                for (int g8 = 0; g8 < 4; ++g8) {
                    float xv[8];
                    load_x8(xr, c * kChunk + g8 * 8, xv);
                    const uint32_t wgi = wg[g8], wui = wu[g8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float xval = xv[k];
                        dot_g = fmaf(xval, (float)(((wgi >> (4 * k)) & 0xFu) | hbg.at(g8 * 8 + k)), dot_g);
                        dot_u = fmaf(xval, (float)(((wui >> (4 * k)) & 0xFu) | hbu.at(g8 * 8 + k)), dot_u);
                        xsum += xval;
                    }
                }
            }
            vg = fmaf(sg, dot_g, fmaf(mng, xsum, vg));
            vu = fmaf(su, dot_u, fmaf(mnu, xsum, vu));
        }
    }
    vg = reduce_row(vg, part_g, wave, ks, KS);
    vu = reduce_row(vu, part_u, wave, ks, KS);
    if (lane == 0 && ks == 0 && j < I) {
        if (!ok && j == 0) expert_id_ok(id, E, err, slot);
        using OutT = std::remove_pointer_t<decltype(y)>;
        const float g = as_stored<OutT>(vg), u = as_stored<OutT>(vu);
        const float hv = as_stored<OutT>(silu(g)) * u;  // BF16: bf16(bf16(silu(g)) * u), as swiglu_bf16
        store(y, slot * I + j, ok ? hv : __int_as_float(0x7fc00000));
    }
}

constexpr int kSmallDedupMaxE = 1024;
constexpr int kSmallDedupMaxM = 16;
constexpr int kSmallDedupMaxS = 256;

__global__ void __launch_bounds__(256)
    moe_dedup_small_kernel(const int32_t *ids, int64_t S, int64_t E, int32_t *ws, uint32_t *err) {
    __shared__ int32_t s_uidx[kSmallDedupMaxE];
    __shared__ int32_t s_n;
    const int tid = (int)threadIdx.x;
    for (int i = tid; i < (int)E; i += 256) s_uidx[i] = -1;
    if (tid == 0) s_n = 0;
    __syncthreads();

    int32_t *u_expert = ws + 1;
    int32_t *u_count = u_expert + S;
    int32_t *u_slots = u_count + S;

    int my_u = -1;
    if (tid < S) {
        const int32_t id = ids[tid];
        if (id < 0 || id >= E) {
            expert_id_ok(id, E, err, tid);
            my_u = atomicAdd(&s_n, 1);
            u_expert[my_u] = -1;
            u_count[my_u] = 1;
            u_slots[my_u * kSmallDedupMaxM] = tid;
        } else {
            if (atomicCAS(&s_uidx[id], -1, tid) == -1) {
                const int u = atomicAdd(&s_n, 1);
                s_uidx[id] = u;
                u_expert[u] = id;
                u_count[u] = 0;
            }
        }
    }
    __syncthreads();
    if (tid < S) {
        const int32_t id = ids[tid];
        if (id >= 0 && id < E) {
            const int u = s_uidx[id];
            const int pos = atomicAdd(&u_count[u], 1);
            if (pos < kSmallDedupMaxM) u_slots[u * kSmallDedupMaxM + pos] = tid;
        }
    }
    __syncthreads();
    if (tid == 0) ws[0] = s_n;
}

template <typename T, int G, int HB, bool P16, int MAX_R>
__global__ void __launch_bounds__(kThreads) FAF_CUMODE
    linear_q4_experts_gather_swiglu_dedup_kernel(const T *x, const uint8_t *q, const uint16_t *scale,
                                                 const uint16_t *minv, const int32_t *ws, int64_t S, int64_t E,
                                                 int64_t A, T *y, int64_t N, int64_t K, int KS) {
    const int32_t n_unique = ws[0];
    const int32_t u_idx = (int32_t)blockIdx.y;
    if (u_idx >= n_unique) return;

    __shared__ float part_g[kThreads / 32], part_u[kThreads / 32];
    __shared__ int32_t s_m[MAX_R];
    __shared__ int32_t s_slot[MAX_R];
    const int32_t *u_expert = ws + 1;
    const int32_t *u_count = u_expert + S;
    const int32_t *u_slots = u_count + S;

    const int32_t id = u_expert[u_idx];
    const int rows = min(MAX_R, (int)u_count[u_idx]);
    if ((int)threadIdx.x < rows) {
        const int32_t slot = u_slots[u_idx * kSmallDedupMaxM + threadIdx.x];
        s_slot[threadIdx.x] = slot;
        s_m[threadIdx.x] = slot / (int32_t)A;
    }
    __syncthreads();

    const int lane = threadIdx.x % warpSize, wave = faf_uniform_i32(threadIdx.x / warpSize), ks = wave % KS;
    const int64_t I = N / 2, j = (int64_t)blockIdx.x * (blockDim.x / warpSize / KS) + wave / KS;
    const bool ok = id >= 0 && id < E;
    float vg[MAX_R], vu[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) vg[r] = 0.f, vu[r] = 0.f;

    if (ok && j < I) {
        const int64_t rg = (int64_t)id * N + j, ru = rg + I;
        const int64_t chunks = K / kChunk, groups = K / G;
        for (int64_t c = (int64_t)ks * warpSize + lane; c < chunks; c += (int64_t)KS * warpSize) {
            uint32_t wg[4], wu[4];
            QHigh32<HB> hbg, hbu;
            float sg, mng, su, mnu;
            load_q4_chunk<G, HB, P16>(q, scale, minv, K, chunks, groups, rg, c, wg, hbg, sg, mng);
            load_q4_chunk<G, HB, P16>(q, scale, minv, K, chunks, groups, ru, c, wu, hbu, su, mnu);
            if constexpr (std::is_same_v<T, uint16_t>) {
                uint32_t cpg[16], cpu[16];
#pragma unroll
                for (int g8 = 0; g8 < 4; ++g8) {
                    const uint32_t wgi = wg[g8], wui = wu[g8];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        cpg[g8 * 4 + p] = code_pair_q45<HB>(wgi, hbg.w, g8, p);
                        cpu[g8 * 4 + p] = code_pair_q45<HB>(wui, hbu.w, g8, p);
                    }
                }
                for (int r = 0; r < rows; ++r) {
                    const uint4 *xp = reinterpret_cast<const uint4 *>(x + (int64_t)s_m[r] * K + c * kChunk);
                    float dot_g = 0.f, dot_u = 0.f, xsum = 0.f;
#pragma unroll
                    for (int g8 = 0; g8 < 4; ++g8) {
                        const uint4 xu = xp[g8];
                        const uint32_t xw[4] = {xu.x, xu.y, xu.z, xu.w};
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            dot_g = dot2(xw[p], cpg[g8 * 4 + p], dot_g);
                            dot_u = dot2(xw[p], cpu[g8 * 4 + p], dot_u);
                            xsum = dot2(xw[p], kOnePair, xsum);
                        }
                    }
                    vg[r] = fmaf(sg, dot_g, fmaf(mng, xsum, vg[r]));
                    vu[r] = fmaf(su, dot_u, fmaf(mnu, xsum, vu[r]));
                }
            } else {
                for (int r = 0; r < rows; ++r) {
                    const T *xr = x + (int64_t)s_m[r] * K;
                    float dot_g = 0.f, dot_u = 0.f, xsum = 0.f;
#pragma unroll
                    for (int g8 = 0; g8 < 4; ++g8) {
                        float xv[8];
                        load_x8(xr, c * kChunk + g8 * 8, xv);
                        const uint32_t wgi = wg[g8], wui = wu[g8];
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float xval = xv[k];
                            dot_g = fmaf(xval, (float)(((wgi >> (4 * k)) & 0xFu) | hbg.at(g8 * 8 + k)), dot_g);
                            dot_u = fmaf(xval, (float)(((wui >> (4 * k)) & 0xFu) | hbu.at(g8 * 8 + k)), dot_u);
                            xsum += xval;
                        }
                    }
                    vg[r] = fmaf(sg, dot_g, fmaf(mng, xsum, vg[r]));
                    vu[r] = fmaf(su, dot_u, fmaf(mnu, xsum, vu[r]));
                }
            }
        }
    }
    for (int r = 0; r < rows; ++r) {
        const float rg_v = reduce_row(vg[r], part_g, wave, ks, KS);
        const float ru_v = reduce_row(vu[r], part_u, wave, ks, KS);
        if (lane == 0 && ks == 0 && j < I) {
            using OutT = std::remove_pointer_t<decltype(y)>;
            const float g = as_stored<OutT>(rg_v), u = as_stored<OutT>(ru_v);
            const float hv = as_stored<OutT>(silu(g)) * u;
            store(y, (int64_t)s_slot[r] * I + j, ok ? hv : __int_as_float(0x7fc00000));
        }
        if (KS > 1 && r + 1 < rows) __syncthreads();
    }
}

// Combine: y[m, :] = sum_a coef[m, a] * h[m, a, :] * W[ids[m, a]]^T - one
// output row is a single A*K-long reduction; lanes walk its chunks flattened
// across experts in 4x8 streaming (float xv[8]) to keep VGPR <= 64.
// Co-schedules tokens on blockIdx.x (m = blockIdx.x, col_blk = blockIdx.y) for L2/MALL reuse,
// caches ids/coef in LDS, and eliminates integer division/modulo from the K loop.
template <typename T, int G, int HB, bool P16 = false>
__global__ void __launch_bounds__(kThreads) FAF_CUMODE
    linear_q4_experts_combine_kernel(const T *h, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                     const int32_t *ids, const float *coef, int64_t E, int64_t A, T *y, int64_t N,
                                     int64_t K, int KS, uint32_t *err) {
    static_assert(!P16 || HB == 0 || HB == 1, "Panel16 only for Q4/Q5");
    __shared__ float part[kThreads / 32];
    __shared__ int32_t s_ids[64];
    __shared__ float s_coef[64];
    __shared__ uint8_t s_ok[64];
    const int lane = threadIdx.x % warpSize, wave = faf_uniform_i32(threadIdx.x / warpSize), ks = wave % KS;
    const int64_t m = blockIdx.x;
    const int64_t n = (int64_t)blockIdx.y * (blockDim.x / warpSize / KS) + wave / KS;
    const uint32_t kc = (uint32_t)(K / kChunk);  // chunks per expert row (32-bit: A*kc < 2^32, checked on launch)
    const int64_t groups = K / G;
    if (threadIdx.x < A) {
        const int32_t id = ids[m * A + threadIdx.x];
        s_ids[threadIdx.x] = id;
        s_coef[threadIdx.x] = coef[m * A + threadIdx.x];
        s_ok[threadIdx.x] = (id >= 0 && id < E) ? 1u : 0u;
    }
    __syncthreads();
    bool ok = true;
    for (int a_i = 0; a_i < (int)A; ++a_i) {
        if (!s_ok[a_i]) {
            ok = false;
            break;
        }
    }
    float acc = 0.f;
    if (ok && n < N) {
        const uint32_t c0 = (uint32_t)(ks * warpSize + lane);
        const uint32_t step = (uint32_t)(KS * warpSize);
        const uint32_t total_c = (uint32_t)A * kc;
        uint32_t a = c0 / kc, cc = c0 % kc;
        const uint32_t step_a = step / kc, step_cc = step % kc;
        for (uint32_t c = c0; c < total_c; c += step) {
            const int64_t row = (int64_t)s_ids[a] * N + n;
            uint32_t words[4];
            QHigh32<HB> hb;
            float s, mn;
            load_q4_chunk<G, HB, P16>(q, scale, minv, K, kc, groups, row, cc, words, hb, s, mn);
            float dot = 0.f, xsum = 0.f;
            const int64_t hoff = (m * A + a) * K + (int64_t)cc * kChunk;
            if constexpr (std::is_same_v<T, uint16_t>) {
                const uint4 *hp = reinterpret_cast<const uint4 *>(h + hoff);
#pragma unroll
                for (int g8 = 0; g8 < 4; ++g8) {
                    const uint4 xu = hp[g8];
                    const uint32_t xw[4] = {xu.x, xu.y, xu.z, xu.w};
                    const uint32_t wi = words[g8];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        dot = dot2(xw[p], code_pair_q45<HB>(wi, hb.w, g8, p), dot);
                        xsum = dot2(xw[p], kOnePair, xsum);
                    }
                }
            } else {
#pragma unroll
                for (int g8 = 0; g8 < 4; ++g8) {
                    float xv[8];
                    load_x8(h, hoff + g8 * 8, xv);
                    const uint32_t wi = words[g8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float xval = xv[k];
                        dot = fmaf(xval, (float)(((wi >> (4 * k)) & 0xFu) | hb.at(g8 * 8 + k)), dot);
                        xsum += xval;
                    }
                }
            }
            acc = fmaf(s_coef[a], fmaf(s, dot, mn * xsum), acc);
            a += step_a;
            cc += step_cc;
            if (cc >= kc) {
                cc -= kc;
                ++a;
            }
        }
    }
    acc = reduce_row(acc, part, wave, ks, KS);
    if (lane == 0 && ks == 0 && n < N) {
        if (!ok && n == 0)
            for (int64_t a = 0; a < A; ++a)
                if (!expert_id_ok(s_ids[a], E, err, m * A + a)) break;
        store(y, m * N + n, ok ? acc : __int_as_float(0x7fc00000));
    }
}

// Short 125B down: preserve combine's (token, column) grid and flattened A*K reduction.
// One wave owns each output. Keep route metadata in lanes 0..A-1 instead of staging terms in LDS.
__global__ void __launch_bounds__(kThreads) FAF_CUMODE
    q4_combine_wave_kernel(const uint16_t *h, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                           const int32_t *ids, const float *coef, int E, int A, uint16_t *y, uint32_t *err) {
    constexpr int K = 640, N = 2560, chunks = K / kChunk;
    const int m = blockIdx.x, lane = threadIdx.x % 32;
    const int n = blockIdx.y * (kThreads / 32) + faf_uniform_i32(threadIdx.x / 32);
    const int slot = m * A + lane;
    const int id = lane < A ? ids[slot] : 0;
    const float weight = lane < A ? coef[slot] : 0.f;
    const unsigned bad = (unsigned)__ballot(id < 0 || id >= E);
    if (bad) {
        if (n == 0 && lane == __ffs(bad) - 1) expert_id_ok(id, E, err, slot);
        if (lane == 0) store(y, m * N + n, __int_as_float(0x7fc00000));
        return;
    }
    float acc = 0.f;
    for (int base = 0; base < A * chunks; base += 32) {
        const int c = base + lane, a = c / chunks;
        // All lanes must shuffle before masking the tail. A=10 ends with 8 lanes needing lane 9.
        const int expert = __shfl(id, a, 32);
        const float coeff = __shfl(weight, a, 32);
        if (c >= A * chunks) break;
        uint32_t words[4];
        QHigh32<0> hb;
        float s, mn;
        load_q4_chunk<128, 0, false>(q, scale, minv, K, chunks, K / 128, expert * N + n, c % chunks, words, hb, s, mn);
        const auto *hp = reinterpret_cast<const uint4 *>(h + m * A * K + c * kChunk);
        float dot = 0.f, xsum = 0.f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint4 v = hp[g];
            const uint32_t x[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                dot = dot2(x[p], code_pair_q45<0>(words[g], 0, g, p), dot);
                xsum = dot2(x[p], kOnePair, xsum);
            }
        }
        acc = fmaf(coeff, fmaf(s, dot, mn * xsum), acc);
    }
    acc = reduce_row(acc, nullptr, 0, 0, 1);
    if (lane == 0) store(y, m * N + n, acc);
}

int device_warp_size() { return kernels::device_warp_size(kThreads); }

template <typename T, int HB, bool P16 = false>
void launch_experts(const T *x, const Q4DeviceView &w, int64_t E, const int32_t *ids, const float *coef, int64_t M,
                    int64_t A, T *y, uint32_t *err, hipStream_t stream, bool swiglu) {
    const int64_t N = w.N / E;
    const bool combine = coef != nullptr;
    // Split by the contiguous row length (K), as for the dense kernel: combine's
    // A*K reduction is already A separate rows, and splitting it further
    // measured slower (2560x640 x10: 85% unsplit, 78% at 2 waves, 64% at 8).
    const int KS = linear_q_split_k<4>(w.K);
    const int waves = kThreads / device_warp_size();
    FAF_CHECK(waves % KS == 0, "linear_q4 experts: split-K factor ", KS, " must divide the ", waves, " waves");
    const int64_t rows_per_block = waves / KS;
    // combine walks its A*K reduction as one 32-bit chunk index (the kernel's kc) and caches ids/coef in LDS[64].
    FAF_CHECK(!combine || A <= 64, "linear_q4 experts combine: A = ", A, " exceeds LDS cache 64");
    FAF_CHECK(!combine || A * (w.K / kChunk) <= (int64_t)UINT32_MAX, "linear_q4 experts combine: A = ", A,
                " x K / ", kChunk, " = ", A * (w.K / kChunk), " chunks, expected < 2^32 (a 32-bit index)");
    const int64_t out_rows = swiglu ? N / 2 : N;  // swiglu: a wave per (gate, up) row pair
    const unsigned bx = (unsigned)((out_rows + rows_per_block - 1) / rows_per_block);
    dim3 block(kThreads);
#define FAF_Q4_EXPERTS(G)                                                                                              \
    if (swiglu)                                                                                                          \
        linear_q4_experts_gather_swiglu_kernel<T, G, HB, P16><<<dim3(bx, (unsigned)A, (unsigned)M), block, 0, stream>>>( \
            x, w.q, w.scale, w.minv, ids, E, A, y, N, w.K, KS, err);                                                     \
    else if (combine)                                                                                                    \
        linear_q4_experts_combine_kernel<T, G, HB, P16><<<dim3((unsigned)M, bx), block, 0, stream>>>(                    \
            x, w.q, w.scale, w.minv, ids, coef, E, A, y, N, w.K, KS, err);
    switch (w.G) {
        case 32: FAF_Q4_EXPERTS(32) break;
        case 64: FAF_Q4_EXPERTS(64) break;
        case 128: FAF_Q4_EXPERTS(128) break;
        default: FAF_FAIL("linear_q4 experts: group size ", w.G, " unsupported (32, 64 or 128)");
    }
#undef FAF_Q4_EXPERTS
}

void check_weight_view(const char *fn, const Q4DeviceView &w) {
    FAF_CHECK(w.q != nullptr && w.scale != nullptr && w.minv != nullptr, fn, ": null weight pointer (q=",
                (const void *)w.q, ", scale=", w.scale, ", min=", w.minv, ")");
    FAF_CHECK(w.G == 32 || w.G == 64 || w.G == 128, fn, ": group size ", w.G, " unsupported (32, 64 or 128)");
    FAF_CHECK(w.N >= 1 && w.N <= kMaxN, fn, ": N = ", w.N, ", expected 1..", kMaxN);
    FAF_CHECK(w.K >= w.G && w.K <= kMaxK && w.K % w.G == 0, fn, ": K = ", w.K,
                " must be a positive multiple of group size ", w.G, " and <= ", kMaxK);
    FAF_CHECK(reinterpret_cast<uintptr_t>(w.q) % 16 == 0, fn, ": code array ", (const void *)w.q,
                " must be 16-byte aligned for vector loads");
}

void check_no_overlap(const char *fn, const void *in, int64_t in_bytes, const void *out, int64_t out_bytes) {
    auto ib = reinterpret_cast<uintptr_t>(in), ob = reinterpret_cast<uintptr_t>(out);
    FAF_CHECK(ob + (uintptr_t)out_bytes <= ib || ib + (uintptr_t)in_bytes <= ob, fn, ": output [", out, ", +",
                out_bytes, " B) overlaps input [", in, ", +", in_bytes, " B)");
}

// hb: the rows' high-bit plane (kernels/qsplit.hpp) - 0 for Q4, 1 for Q5 (w then holds a Q5 view's pointers and
// shape: the same fields).
// swiglu (gathers only): W holds [gate | up] rows per expert and y gets h = silu(gate) * up, [M, A, N/2].
void linear_q4_experts(const char *fn, const void *x, const Q4DeviceView &w, int64_t E, const int32_t *ids,
                       const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err, hipStream_t stream,
                       int hb = 0, bool swiglu = false, bool p16 = false) {
    FAF_CHECK(x != nullptr && y != nullptr && ids != nullptr && err != nullptr, fn, ": null pointer (x=", x,
                ", y=", y, ", ids=", (const void *)ids, ", err=", (const void *)err, ")");
    check_weight_view(fn, w);
    FAF_CHECK(hb == 0 || hb == 1, fn, ": high bits ", hb, ", expected 0 (Q4) or 1 (Q5)");
    FAF_CHECK(hb == 0 || w.K % 128 == 0, fn, ": Q5 K = ", w.K, " is not a multiple of 128 (the layout's)");
    FAF_CHECK(E >= 1 && w.N % E == 0, fn, ": weight has ", w.N, " rows, not a multiple of E = ", E, " experts");
    FAF_CHECK(!p16 || ((hb == 0 || hb == 1) && (w.N / E) % 16 == 0), fn,
                ": Panel16 requires Q4/Q5 and (N/E) % 16 == 0");
    FAF_CHECK(M >= 1 && M <= 65535, fn, ": M (tokens) = ", M, ", expected 1..65535");
    FAF_CHECK(A >= 1 && A <= 64 && A <= E, fn, ": A (active experts per token) = ", A, ", expected 1..min(64, E=",
                E, ")");
    FAF_CHECK(reinterpret_cast<uintptr_t>(x) % 16 == 0, fn, ": input ", x, " must be 16-byte aligned");
    FAF_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    const int64_t es = act == Act::F32 ? 4 : 2, N = w.N / E;
    const bool combine = coef != nullptr;
    FAF_CHECK(!(swiglu && combine), fn, ": the SwiGLU epilogue is for gathers only");
    FAF_CHECK(!swiglu || N % 2 == 0, fn, ": SwiGLU gather needs an even row count per expert ([gate | up]), got ",
                N);
    check_no_overlap(fn, x, (combine ? M * A : M) * w.K * es, y, (combine ? M : M * A) * (swiglu ? N / 2 : N) * es);
    auto go = [&](auto hbc, auto p16c) {
        constexpr int HB = decltype(hbc)::value;
        constexpr bool P16 = decltype(p16c)::value;
        if (act == Act::F32)
            launch_experts<float, HB, P16>(static_cast<const float *>(x), w, E, ids, coef, M, A,
                                           static_cast<float *>(y), err, stream, swiglu);
        else
            launch_experts<uint16_t, HB, P16>(static_cast<const uint16_t *>(x), w, E, ids, coef, M, A,
                                              static_cast<uint16_t *>(y), err, stream, swiglu);
    };
    if (hb == 1) {
        if (p16) go(std::integral_constant<int, 1>{}, std::true_type{});
        else go(std::integral_constant<int, 1>{}, std::false_type{});
    } else {
        if (p16) go(std::integral_constant<int, 0>{}, std::true_type{});
        else go(std::integral_constant<int, 0>{}, std::false_type{});
    }
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " M=", M, " A=", A, " E=", E, " N=", N, " K=", w.K, " G=", w.G,
                           swiglu ? " swiglu" : "");
}

}  // namespace

void linear_q4(const void *x, const Q4DeviceView &w, void *y, int64_t M, Act act, hipStream_t stream) {
    linear_q4(x, w, y, M, act, act, stream);
}

void linear_q4(const void *x, const Q4DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    linear_q_dense<4>("linear_q4", x, w, y, M, act, out_act, stream);
}

void linear_q4_experts_gather_swiglu(const void *x, const Q4DeviceView &w, int64_t E, const int32_t *ids, int64_t M,
                                     int64_t A, void *h, Act act, uint32_t *err, hipStream_t stream) {
    linear_q4_experts("linear_q4_experts_gather_swiglu", x, w, E, ids, nullptr, M, A, h, act, err, stream, 0, true,
                      w.layout == WeightLayout::Panel16);
}

void linear_q5_experts_gather_swiglu(const void *x, const Q5DeviceView &w, int64_t E, const int32_t *ids, int64_t M,
                                     int64_t A, void *h, Act act, uint32_t *err, hipStream_t stream) {
    linear_q4_experts("linear_q5_experts_gather_swiglu", x, {w.q, w.scale, w.minv, w.N, w.K, w.G}, E, ids, nullptr, M,
                      A, h, act, err, stream, 1, true, w.layout == WeightLayout::Panel16);
}

void linear_q4_experts_combine(const void *h, const Q4DeviceView &w, int64_t E, const int32_t *ids,
                               const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err,
                               hipStream_t stream) {
    FAF_CHECK(coef != nullptr, "linear_q4_experts_combine: null coef");
    linear_q4_experts("linear_q4_experts_combine", h, w, E, ids, coef, M, A, y, act, err, stream, 0, false,
                      w.layout == WeightLayout::Panel16);
}

void linear_q5_experts_combine(const void *h, const Q5DeviceView &w, int64_t E, const int32_t *ids,
                               const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err,
                               hipStream_t stream) {
    FAF_CHECK(coef != nullptr, "linear_q5_experts_combine: null coef");
    linear_q4_experts("linear_q5_experts_combine", h, {w.q, w.scale, w.minv, w.N, w.K, w.G}, E, ids, coef, M, A, y,
                      act, err, stream, 1, false, w.layout == Q5Layout::Panel16);
}

void check_expert_error(const uint32_t *err, const char *what) {
    FAF_CHECK(err != nullptr, "check_expert_error(", what, "): null err");
    uint32_t e[3];
    FAF_HIP_CHECK(hipMemcpy(e, err, sizeof(e), hipMemcpyDeviceToHost), "reading expert error word for ", what);
    report_expert_error(e, what);
}

void report_expert_error(const uint32_t e[3], const char *what) {
    FAF_CHECK(e[0] == 0, what, ": expert id ", (int32_t)e[1], " at slot ", e[2],
                " (token * A + a) is out of range; outputs for that token are NaN");
}

bool try_q4_combine_wave(const void *h, const Q4DeviceView &w, int64_t E, const int32_t *ids, const float *coef,
                         int64_t M, int64_t A, void *y, Act act, uint32_t *err, hipStream_t stream) {
    if (M < 1 || M > 15 || (A != 10 && A != 11) || E < A || E > 1024 || w.N != E * 2560 ||
        w.K != 640 || w.G != 128 || w.layout != WeightLayout::RowMajor || act != Act::BF16 ||
        linear_q_split_k<4>(w.K) != 1 || device_warp_size() != 32) return false;
    check_weight_view("try_q4_combine_wave", w);
    FAF_CHECK(ids && coef && h && y && err && (uintptr_t)h % 16 == 0, "try_q4_combine_wave: bad pointer or alignment");
    check_no_overlap("try_q4_combine_wave", h, M * A * w.K * 2, y, M * 2560 * 2);
    q4_combine_wave_kernel<<<dim3((unsigned)M, 2560 / (kThreads / 32)), kThreads, 0, stream>>>(
        static_cast<const uint16_t *>(h), w.q, w.scale, w.minv, ids, coef, (int)E, (int)A, static_cast<uint16_t *>(y), err);
    FAF_HIP_CHECK_LAUNCH("q4_combine_wave M=", M, " A=", A);
    return true;
}

size_t moe_dedup_small_bytes(int64_t M, int64_t A) {
    const int64_t S = M * A;
    return (size_t)(1 + 2 * S + S * kSmallDedupMaxM) * sizeof(int32_t);
}

void moe_dedup_small(const int32_t *ids, int64_t M, int64_t A, int64_t E, void *ws, size_t ws_bytes, uint32_t *err,
                     hipStream_t stream) {
    const int64_t S = M * A;
    FAF_CHECK(M >= 1 && M <= kSmallDedupMaxM && S <= kSmallDedupMaxS && E >= 1 && E <= kSmallDedupMaxE,
                "moe_dedup_small: M=", M, " A=", A, " E=", E);
    FAF_CHECK(ws_bytes >= moe_dedup_small_bytes(M, A), "moe_dedup_small: ws_bytes too small");
    moe_dedup_small_kernel<<<1, 256, 0, stream>>>(ids, S, E, static_cast<int32_t *>(ws), err);
    FAF_HIP_CHECK_LAUNCH("moe_dedup_small M=", M, " A=", A, " E=", E);
}

template <typename T, int HB, bool P16>
void launch_experts_dedup(const T *x, const Q4DeviceView &w, int64_t E, const int32_t *ws, int64_t M, int64_t A,
                          T *y, hipStream_t stream) {
    const int64_t N = w.N / E, I = N / 2, S = M * A;
    const int KS = linear_q_split_k<4>(w.K);
    const int waves = kThreads / device_warp_size();
    const int64_t rows_per_block = waves / KS;
    const unsigned bx = (unsigned)((I + rows_per_block - 1) / rows_per_block);
    const unsigned by = (unsigned)(S < E ? S : E);
    dim3 grid(bx, by), block(kThreads);
    auto go = [&](auto g_c) {
        constexpr int G = decltype(g_c)::value;
        if (M <= 5) {
            linear_q4_experts_gather_swiglu_dedup_kernel<T, G, HB, P16, 5><<<grid, block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ws, S, E, A, y, N, w.K, KS);
        } else if (M <= 8) {
            linear_q4_experts_gather_swiglu_dedup_kernel<T, G, HB, P16, 8><<<grid, block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ws, S, E, A, y, N, w.K, KS);
        } else if (M <= 12) {
            linear_q4_experts_gather_swiglu_dedup_kernel<T, G, HB, P16, 12><<<grid, block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ws, S, E, A, y, N, w.K, KS);
        } else {
            linear_q4_experts_gather_swiglu_dedup_kernel<T, G, HB, P16, kSmallDedupMaxM><<<grid, block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ws, S, E, A, y, N, w.K, KS);
        }
    };
    switch (w.G) {
        case 32: go(std::integral_constant<int, 32>{}); break;
        case 64: go(std::integral_constant<int, 64>{}); break;
        case 128: go(std::integral_constant<int, 128>{}); break;
        default: FAF_FAIL("linear_q4 experts dedup: group size ", w.G, " unsupported");
    }
    FAF_HIP_CHECK_LAUNCH("linear_q4_experts_gather_swiglu_dedup M=", M, " A=", A, " E=", E);
}

void linear_q4_experts_gather_swiglu_dedup(const void *x, const Q4DeviceView &w, int64_t E, const void *ws,
                                           size_t ws_bytes, int64_t M, int64_t A, void *h, Act act, uint32_t *err,
                                           hipStream_t stream) {
    (void)err;
    FAF_CHECK(ws_bytes >= moe_dedup_small_bytes(M, A), "dedup ws_bytes");
    check_weight_view("linear_q4_experts_gather_swiglu_dedup", w);
    const auto *wsi = static_cast<const int32_t *>(ws);
    if (act == Act::BF16) {
        if (w.layout == WeightLayout::Panel16)
            launch_experts_dedup<uint16_t, 0, true>(static_cast<const uint16_t *>(x), w, E, wsi, M, A, static_cast<uint16_t *>(h), stream);
        else
            launch_experts_dedup<uint16_t, 0, false>(static_cast<const uint16_t *>(x), w, E, wsi, M, A, static_cast<uint16_t *>(h), stream);
    } else {
        if (w.layout == WeightLayout::Panel16)
            launch_experts_dedup<float, 0, true>(static_cast<const float *>(x), w, E, wsi, M, A, static_cast<float *>(h), stream);
        else
            launch_experts_dedup<float, 0, false>(static_cast<const float *>(x), w, E, wsi, M, A, static_cast<float *>(h), stream);
    }
}

void linear_q5_experts_gather_swiglu_dedup(const void *x, const Q5DeviceView &w, int64_t E, const void *ws,
                                           size_t ws_bytes, int64_t M, int64_t A, void *h, Act act, uint32_t *err,
                                           hipStream_t stream) {
    (void)err;
    FAF_CHECK(ws_bytes >= moe_dedup_small_bytes(M, A), "dedup ws_bytes");
    Q4DeviceView qv{w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout};
    const auto *wsi = static_cast<const int32_t *>(ws);
    if (act == Act::BF16) {
        if (w.layout == Q5Layout::Panel16)
            launch_experts_dedup<uint16_t, 1, true>(static_cast<const uint16_t *>(x), qv, E, wsi, M, A, static_cast<uint16_t *>(h), stream);
        else
            launch_experts_dedup<uint16_t, 1, false>(static_cast<const uint16_t *>(x), qv, E, wsi, M, A, static_cast<uint16_t *>(h), stream);
    } else {
        if (w.layout == Q5Layout::Panel16)
            launch_experts_dedup<float, 1, true>(static_cast<const float *>(x), qv, E, wsi, M, A, static_cast<float *>(h), stream);
        else
            launch_experts_dedup<float, 1, false>(static_cast<const float *>(x), qv, E, wsi, M, A, static_cast<float *>(h), stream);
    }
}

}  // namespace faf::kernels
