#include "kernels/hc.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/math_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace faf::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int kH = 4;              // streams (qwen4_exp hc_count); the kernels keep per-stream sums in registers
constexpr int kChunk = 32;         // codes per chunk: one 16-byte load at Q4, two at Q8
constexpr int64_t kMaxR = 320;     // low rank, held in LDS by hc_mix_up (320 for Qwen 3.8-Flash-Next)
constexpr int64_t kMaxTokens = 65535;  // grid.y
constexpr int64_t kMaxD = 1 << 20;

// A 32-code chunk's BITS words (4 at Q4, 8 at Q8): 16-byte loads from p (16-byte aligned), code i out of them.
template <int BITS> __device__ inline void load_chunk(const uint8_t *p, uint32_t (&w)[BITS]) {
    const uint4 *v = reinterpret_cast<const uint4 *>(p);
#pragma unroll
    for (int i = 0; i < BITS / 4; ++i) {
        const uint4 u = v[i];
        w[4 * i] = u.x, w[4 * i + 1] = u.y, w[4 * i + 2] = u.z, w[4 * i + 3] = u.w;
    }
}
template <int BITS> __device__ inline float code(const uint32_t (&w)[BITS], int i) {
    constexpr int per = 32 / BITS;
    return (float)((w[i / per] >> (BITS * (i % per))) & ((1u << BITS) - 1u));
}

template <int BITS> __device__ __forceinline__ uint32_t code_pair_hc(const uint32_t (&w)[BITS], int p) {
    static_assert(BITS == 4 || BITS == 8, "hc_down supports Q4 and Q8");
    float c0, c1;
    if constexpr (BITS == 4) {
        const uint32_t b = (w[p / 4] >> (8 * (p % 4))) & 0xFFu;
        c0 = (float)(b & 0xFu);
        c1 = (float)(b >> 4);
    } else {
        const uint32_t word = w[p / 2], sh = 16 * (p % 2);
        c0 = (float)((word >> sh) & 0xFFu);
        c1 = (float)((word >> (sh + 8)) & 0xFFu);
    }
    return (__float_as_uint(c0) >> 16) | (__float_as_uint(c1) & 0xffff0000u);
}

// hc_mix_down: RW weight rows per wave sharing each X load, KS waves per row group (split-K over the H*d
// inputs), grid.y = token. Each lane accumulates, per stream, its chunks' partial dots with the RW (folded)
// weight rows and its sum of X^2 - a 32-code chunk lies in one stream since d % 32 == 0. A chunk's sum and sum of
// squares are the same for every row: computed once per block into LDS (per row they were ~40% of the loop's
// VALU work at T = 5). Partials meet by shuffles, then in LDS across the KS waves. The token stays in the grid:
// sharing each weight load across a verify's tokens was slower here (28.2 vs 26.9 us at T = 5, Q8 - the T blocks
// read the matrix at the same time, so L2 serves the repeats, and T x the waves hide the latency better).
template <typename T, int G, int RW, int BITS, bool P16 = false>
__global__ void __launch_bounds__(kThreads)
    hc_down_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, int64_t R, int64_t K,
                   int64_t d, int r, float eps, int KS, float *h, float *w_in, float *inv) {
    constexpr int kV = (RW + 1) * kH;              // per wave: RW rows' dots per stream, then the sums of squares
    __shared__ float part[kThreads / 32][kV];      // per wave (wave32 worst case)
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    const int64_t n0 = ((int64_t)blockIdx.x * (blockDim.x / warpSize / KS) + wave / KS) * RW;
    const int ks = wave % KS;
    const int64_t t = blockIdx.y;
    const T *xr = x + t * K;
    const int64_t nc = K / kChunk, groups = K / G;
    const int64_t KT = (BITS == 8) ? (K / 16) : nc;
    float v[kV];
#pragma unroll
    for (int i = 0; i < kV; ++i) v[i] = 0.f;
    if (n0 < R) {  // no early return: every wave reaches the barrier below
        for (int64_t c = (int64_t)ks * warpSize + lane; c < nc; c += (int64_t)KS * warpSize) {
            float xsum = 0.f, sq = 0.f;
            float xv[std::is_same_v<T, uint16_t> ? 1 : kChunk];
            uint32_t xw[std::is_same_v<T, uint16_t> ? 16 : 1];
            if constexpr (std::is_same_v<T, uint16_t>) {
                const uint4 *xp = reinterpret_cast<const uint4 *>(xr + c * kChunk);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint4 xu = xp[u];
                    xw[u * 4 + 0] = xu.x, xw[u * 4 + 1] = xu.y, xw[u * 4 + 2] = xu.z, xw[u * 4 + 3] = xu.w;
                }
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    xsum = dot2(xw[p], kOnePair, xsum);
                    sq = dot2(xw[p], xw[p], sq);
                }
            } else {
                load_x32(xr, c * kChunk, xv);
#pragma unroll
                for (int i = 0; i < kChunk; ++i) xsum += xv[i], sq = fmaf(xv[i], xv[i], sq);
            }
            const int g = (int)(c * kChunk / d);
#pragma unroll
            for (int rw = 0; rw < RW; ++rw) {
                const int64_t n = n0 + rw;
                if (n >= R) break;
                uint32_t words[BITS];
                float sc, mn;
                if constexpr (P16) {
                    const int64_t p = n / 16, rr = n & 15, gr = c * kChunk / G;
                    if constexpr (BITS == 4) {
                        *reinterpret_cast<uint4 *>(words) = reinterpret_cast<const uint4 *>(q + (p * KT + c) * 256)[rr];
                    } else {
                        *reinterpret_cast<uint4 *>(words) = reinterpret_cast<const uint4 *>(q + (p * KT + 2 * c) * 256)[rr];
                        *reinterpret_cast<uint4 *>(words + 4) = reinterpret_cast<const uint4 *>(q + (p * KT + 2 * c + 1) * 256)[rr];
                    }
                    sc = bf16_bits_to_f32(scale[(p * groups + gr) * 16 + rr]);
                    mn = bf16_bits_to_f32(minv[(p * groups + gr) * 16 + rr]);
                } else {
                    load_chunk<BITS>(q + n * (K * BITS / 8) + c * (kChunk * BITS / 8), words);
                    sc = bf16_bits_to_f32(scale[n * groups + c * kChunk / G]);
                    mn = bf16_bits_to_f32(minv[n * groups + c * kChunk / G]);
                }
                float dot = 0.f;
                if constexpr (std::is_same_v<T, uint16_t>) {
#pragma unroll
                    for (int p = 0; p < 16; ++p) dot = dot2(xw[p], code_pair_hc<BITS>(words, p), dot);
                } else {
#pragma unroll
                    for (int i = 0; i < kChunk; ++i) dot = fmaf(xv[i], code<BITS>(words, i), dot);
                }
                const float pv = fmaf(sc, dot, mn * xsum);
#pragma unroll
                for (int s = 0; s < kH; ++s)  // static indices keep v in registers
                    if (s == g) v[rw * kH + s] += pv;
            }
#pragma unroll
            for (int s = 0; s < kH; ++s)
                if (s == g) v[RW * kH + s] += sq;
        }
    }
#pragma unroll
    for (int i = 0; i < kV; ++i)
        for (int off = warpSize / 2; off > 0; off >>= 1) v[i] += __shfl_xor(v[i], off);
    if (KS > 1) {
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < kV; ++i) part[wave][i] = v[i];
        __syncthreads();
        if (lane == 0 && ks == 0)
#pragma unroll
            for (int i = 0; i < kV; ++i) {
                v[i] = 0.f;
                for (int k = 0; k < KS; ++k) v[i] += part[wave + k][i];
            }
    }
    if (lane == 0 && ks == 0 && n0 < R) {
        float iv[kH];
#pragma unroll
        for (int s = 0; s < kH; ++s) iv[s] = 1.0f / sqrtf(v[RW * kH + s] / (float)d + eps);  // correctly rounded
#pragma unroll
        for (int rw = 0; rw < RW; ++rw) {
            const int64_t n = n0 + rw;
            if (n >= R) break;
            float a = 0.f;
#pragma unroll
            for (int s = 0; s < kH; ++s) a = fmaf(iv[s], v[rw * kH + s], a);
            const float z = a / (float)kH;
            if (n < r) h[t * r + n] = z / (1.0f + expf(-z));
            else w_in[t * kH + (n - r)] = 2.0f / (1.0f + expf(-z));
        }
        if (n0 == 0)
#pragma unroll
            for (int s = 0; s < kH; ++s) inv[t * kH + s] = iv[s];
    }
}

// Multi-token hc_mix_down for small verify batches (MT = 2..8): 1 row per wave, KS = 1, grid.y = 1.
// Loads each W_down chunk once with 1-step software prefetch and shares it across MT tokens in the wave,
// preserving exact FP32 accumulation & __shfl_xor reduction order of hc_down_kernel (KS = 1).
template <typename T, int G, int BITS, int MT, bool P16 = false, bool COMPUTE_INV = true>
__global__ void __launch_bounds__(kThreads)
    hc_down_mt_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, int64_t R, int64_t K,
                      int64_t d, int r, float eps, int64_t Tn, float *h, float *w_in, float *inv) {
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
    const int64_t n = (int64_t)blockIdx.x * (blockDim.x / warpSize) + wave;
    if (n >= R) return;
    const int64_t t0 = (int64_t)blockIdx.y * MT;
    const int nt = (int)(Tn - t0 < MT ? Tn - t0 : MT);
    const int64_t nc = K / kChunk, groups = K / G;
    const int64_t KT = (BITS == 8) ? (K / 16) : nc;
    const int64_t p = n / 16, rr = n & 15;

    float v[MT][kH] = {};
    float sq_acc[COMPUTE_INV ? MT : 1][COMPUTE_INV ? kH : 1] = {};

    uint32_t nwords[BITS];
    float nsc = 0.f, nmn = 0.f;
    auto fetch_w = [&](int64_t c) {
        if constexpr (P16) {
            const int64_t gr = c * kChunk / G;
            if constexpr (BITS == 4) {
                *reinterpret_cast<uint4 *>(nwords) = reinterpret_cast<const uint4 *>(q + (p * KT + c) * 256)[rr];
            } else {
                *reinterpret_cast<uint4 *>(nwords) = reinterpret_cast<const uint4 *>(q + (p * KT + 2 * c) * 256)[rr];
                *reinterpret_cast<uint4 *>(nwords + 4) =
                    reinterpret_cast<const uint4 *>(q + (p * KT + 2 * c + 1) * 256)[rr];
            }
            nsc = bf16_bits_to_f32(scale[(p * groups + gr) * 16 + rr]);
            nmn = bf16_bits_to_f32(minv[(p * groups + gr) * 16 + rr]);
        } else {
            load_chunk<BITS>(q + n * (K * BITS / 8) + c * (kChunk * BITS / 8), nwords);
            nsc = bf16_bits_to_f32(scale[n * groups + c * kChunk / G]);
            nmn = bf16_bits_to_f32(minv[n * groups + c * kChunk / G]);
        }
    };

    if (lane < nc) fetch_w(lane);
    for (int64_t c = lane; c < nc; c += warpSize) {
        uint32_t cp[std::is_same_v<T, uint16_t> ? 16 : 1];
        uint32_t words[std::is_same_v<T, uint16_t> ? 1 : BITS];
        if constexpr (std::is_same_v<T, uint16_t>) {
#pragma unroll
            for (int p = 0; p < 16; ++p) cp[p] = code_pair_hc<BITS>(nwords, p);
        } else {
#pragma unroll
            for (int i = 0; i < BITS; ++i) words[i] = nwords[i];
        }
        const float sc = nsc, mn = nmn;
        if (c + warpSize < nc) fetch_w(c + warpSize);

        const int g = (int)(c * kChunk / d);
#pragma unroll
        for (int tt = 0; tt < MT; ++tt) {
            if (tt >= nt) break;
            float xsum = 0.f, sq = 0.f, dot = 0.f;
            if constexpr (std::is_same_v<T, uint16_t>) {
                const uint4 *xp = reinterpret_cast<const uint4 *>(x + (t0 + tt) * K + c * kChunk);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint4 xu = xp[u];
                    const uint32_t xw[4] = {xu.x, xu.y, xu.z, xu.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        xsum = dot2(xw[j], kOnePair, xsum);
                        if constexpr (COMPUTE_INV) sq = dot2(xw[j], xw[j], sq);
                        dot = dot2(xw[j], cp[u * 4 + j], dot);
                    }
                }
            } else {
                float xv[kChunk];
                load_x32(x + (t0 + tt) * K, c * kChunk, xv);
#pragma unroll
                for (int i = 0; i < kChunk; ++i) {
                    xsum += xv[i];
                    if constexpr (COMPUTE_INV) sq = fmaf(xv[i], xv[i], sq);
                    dot = fmaf(xv[i], code<BITS>(words, i), dot);
                }
            }
            const float pv = fmaf(sc, dot, mn * xsum);
#pragma unroll
            for (int s = 0; s < kH; ++s) {
                if (s == g) {
                    v[tt][s] += pv;
                    if constexpr (COMPUTE_INV) sq_acc[tt][s] += sq;
                }
            }
        }
    }

#pragma unroll
    for (int tt = 0; tt < MT; ++tt) {
        if (tt >= nt) break;
#pragma unroll
        for (int s = 0; s < kH; ++s) {
            for (int off = warpSize / 2; off > 0; off >>= 1) {
                v[tt][s] += __shfl_xor(v[tt][s], off);
                if constexpr (COMPUTE_INV) sq_acc[tt][s] += __shfl_xor(sq_acc[tt][s], off);
            }
        }
    }

    if (lane == 0) {
        for (int tt = 0; tt < nt; ++tt) {
            const int64_t t = t0 + tt;
            float a = 0.f;
            if constexpr (COMPUTE_INV) {
                float iv[kH];
#pragma unroll
                for (int s = 0; s < kH; ++s) iv[s] = 1.0f / sqrtf(sq_acc[tt][s] / (float)d + eps);
#pragma unroll
                for (int s = 0; s < kH; ++s) a = fmaf(iv[s], v[tt][s], a);
                if (n == 0) {
#pragma unroll
                    for (int s = 0; s < kH; ++s) inv[t * kH + s] = iv[s];
                }
            } else {
#pragma unroll
                for (int s = 0; s < kH; ++s) a = fmaf(inv[t * kH + s], v[tt][s], a);
            }
            const float z = a / (float)kH;
            if (n < r) h[t * r + n] = z / (1.0f + expf(-z));
            else w_in[t * kH + (n - r)] = 2.0f / (1.0f + expf(-z));
        }
    }
}

// Multi-token + split-K hc_mix_down (wave32, 8 waves/block):
// Combines KS waves per output row with MT tokens per block to saturate all 40 CUs while reading W_down once.
// Uses hc_inv_exact_kernel beforehand when COMPUTE_INV == false.
template <typename T, int G, int BITS, int MT, int KS, bool P16 = false, bool COMPUTE_INV = true>
__global__ void __launch_bounds__(kThreads)
    hc_down_mt_ks_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, int64_t R,
                         int64_t K, int64_t d, int r, float eps, int64_t Tn, float *h, float *w_in, float *inv) {
    constexpr int kRPB = 8 / KS;
    __shared__ float part[KS > 1 ? 8 : 1][KS > 1 ? MT * kH : 1];
    __shared__ float part_sq[(KS > 1 && COMPUTE_INV) ? 8 : 1][(KS > 1 && COMPUTE_INV) ? MT * kH : 1];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int64_t n = (int64_t)blockIdx.x * kRPB + wave / KS;
    const int ks = wave % KS;
    const int64_t t0 = (int64_t)blockIdx.y * MT;
    const int nt = (int)(Tn - t0 < MT ? Tn - t0 : MT);
    const int64_t nc = K / kChunk, groups = K / G;
    const int64_t KT = (BITS == 8) ? (K / 16) : nc;
    const int64_t p = n / 16, rr = n & 15;

    float v[MT][kH] = {};
    float sq_acc[COMPUTE_INV ? MT : 1][COMPUTE_INV ? kH : 1] = {};

    if (n < R) {
        const int64_t stride = (int64_t)KS * 32;
        for (int64_t c = (int64_t)ks * 32 + lane; c < nc; c += stride) {
            uint32_t nwords[BITS];
            float sc, mn;
            if constexpr (P16) {
                const int64_t gr = c * kChunk / G;
                if constexpr (BITS == 4) {
                    *reinterpret_cast<uint4 *>(nwords) = reinterpret_cast<const uint4 *>(q + (p * KT + c) * 256)[rr];
                } else {
                    *reinterpret_cast<uint4 *>(nwords) = reinterpret_cast<const uint4 *>(q + (p * KT + 2 * c) * 256)[rr];
                    *reinterpret_cast<uint4 *>(nwords + 4) =
                        reinterpret_cast<const uint4 *>(q + (p * KT + 2 * c + 1) * 256)[rr];
                }
                sc = bf16_bits_to_f32(scale[(p * groups + gr) * 16 + rr]);
                mn = bf16_bits_to_f32(minv[(p * groups + gr) * 16 + rr]);
            } else {
                load_chunk<BITS>(q + n * (K * BITS / 8) + c * (kChunk * BITS / 8), nwords);
                sc = bf16_bits_to_f32(scale[n * groups + c * kChunk / G]);
                mn = bf16_bits_to_f32(minv[n * groups + c * kChunk / G]);
            }
            uint32_t cp[std::is_same_v<T, uint16_t> ? 16 : 1];
            if constexpr (std::is_same_v<T, uint16_t>) {
#pragma unroll
                for (int pi = 0; pi < 16; ++pi) cp[pi] = code_pair_hc<BITS>(nwords, pi);
            }
            const int g = (int)(c * kChunk / d);
#pragma unroll
            for (int tt = 0; tt < MT; ++tt) {
                if (tt >= nt) break;
                float xsum = 0.f, sq = 0.f, dot = 0.f;
                if constexpr (std::is_same_v<T, uint16_t>) {
                    const uint4 *xp = reinterpret_cast<const uint4 *>(x + (t0 + tt) * K + c * kChunk);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint4 xu = xp[u];
                        const uint32_t xw[4] = {xu.x, xu.y, xu.z, xu.w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            xsum = dot2(xw[j], kOnePair, xsum);
                            if constexpr (COMPUTE_INV) sq = dot2(xw[j], xw[j], sq);
                            dot = dot2(xw[j], cp[u * 4 + j], dot);
                        }
                    }
                } else {
                    float xv[kChunk];
                    load_x32(x + (t0 + tt) * K, c * kChunk, xv);
#pragma unroll
                    for (int i = 0; i < kChunk; ++i) {
                        xsum += xv[i];
                        if constexpr (COMPUTE_INV) sq = fmaf(xv[i], xv[i], sq);
                        dot = fmaf(xv[i], code<BITS>(nwords, i), dot);
                    }
                }
                const float pv = fmaf(sc, dot, mn * xsum);
#pragma unroll
                for (int s = 0; s < kH; ++s) {
                    if (s == g) {
                        v[tt][s] += pv;
                        if constexpr (COMPUTE_INV) sq_acc[tt][s] += sq;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int tt = 0; tt < MT; ++tt) {
        if (tt >= nt) break;
#pragma unroll
        for (int s = 0; s < kH; ++s) {
            for (int off = 16; off > 0; off >>= 1) {
                v[tt][s] += __shfl_xor(v[tt][s], off);
                if constexpr (COMPUTE_INV) sq_acc[tt][s] += __shfl_xor(sq_acc[tt][s], off);
            }
        }
    }

    if constexpr (KS > 1) {
        if (lane == 0) {
#pragma unroll
            for (int tt = 0; tt < MT; ++tt)
#pragma unroll
                for (int s = 0; s < kH; ++s) {
                    part[wave][tt * kH + s] = v[tt][s];
                    if constexpr (COMPUTE_INV) part_sq[wave][tt * kH + s] = sq_acc[tt][s];
                }
        }
        __syncthreads();
        if (lane == 0 && ks == 0 && n < R) {
            for (int tt = 0; tt < nt; ++tt) {
                const int64_t t = t0 + tt;
                float sumv[kH] = {};
                float sumsq[COMPUTE_INV ? kH : 1] = {};
                for (int k = 0; k < KS; ++k)
#pragma unroll
                    for (int s = 0; s < kH; ++s) {
                        sumv[s] += part[wave + k][tt * kH + s];
                        if constexpr (COMPUTE_INV) sumsq[s] += part_sq[wave + k][tt * kH + s];
                    }
                float a = 0.f;
                if constexpr (COMPUTE_INV) {
                    float iv[kH];
#pragma unroll
                    for (int s = 0; s < kH; ++s) iv[s] = 1.0f / sqrtf(sumsq[s] / (float)d + eps);
#pragma unroll
                    for (int s = 0; s < kH; ++s) a = fmaf(iv[s], sumv[s], a);
                    if (n == 0)
#pragma unroll
                        for (int s = 0; s < kH; ++s) inv[t * kH + s] = iv[s];
                } else {
#pragma unroll
                    for (int s = 0; s < kH; ++s) a = fmaf(inv[t * kH + s], sumv[s], a);
                }
                const float z = a / (float)kH;
                if (n < r) h[t * r + n] = z / (1.0f + expf(-z));
                else w_in[t * kH + (n - r)] = 2.0f / (1.0f + expf(-z));
            }
        }
    } else {
        if (lane == 0 && n < R) {
            for (int tt = 0; tt < nt; ++tt) {
                const int64_t t = t0 + tt;
                float a = 0.f;
                if constexpr (COMPUTE_INV) {
                    float iv[kH];
#pragma unroll
                    for (int s = 0; s < kH; ++s) iv[s] = 1.0f / sqrtf(sq_acc[tt][s] / (float)d + eps);
#pragma unroll
                    for (int s = 0; s < kH; ++s) a = fmaf(iv[s], v[tt][s], a);
                    if (n == 0)
#pragma unroll
                        for (int s = 0; s < kH; ++s) inv[t * kH + s] = iv[s];
                } else {
#pragma unroll
                    for (int s = 0; s < kH; ++s) a = fmaf(inv[t * kH + s], v[tt][s], a);
                }
                const float z = a / (float)kH;
                if (n < r) h[t * r + n] = z / (1.0f + expf(-z));
                else w_in[t * kH + (n - r)] = 2.0f / (1.0f + expf(-z));
            }
        }
    }
}

// Computes inv in the EXACT same KS-sharded wave32 reduction order as hc_down_mt_ks_kernel<..., KS, CINV=true>,
// guaranteeing 0-ULP bit-identical inv/h/w_in between single-token (MT=1, CINV=true) and verify batches (MT=4, CINV=false).
template <typename T, int KS = 1>
__global__ void __launch_bounds__(32 * KS)
    hc_inv_exact_kernel(const T *x, int64_t K, int64_t d, float eps, float *inv) {
    __shared__ float s_sq[KS > 1 ? KS : 1][kH];
    const int lane = threadIdx.x & 31;
    const int ks = threadIdx.x >> 5;
    const int64_t t = blockIdx.x;
    const int64_t nc = K / kChunk;
    float sq_acc[kH] = {};
    for (int64_t c = (int64_t)ks * 32 + lane; c < nc; c += (int64_t)KS * 32) {
        const int g = (int)(c * kChunk / d);
        float sq = 0.f;
        if constexpr (std::is_same_v<T, uint16_t>) {
            const uint4 *xp = reinterpret_cast<const uint4 *>(x + t * K + c * kChunk);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint4 xu = xp[u];
                const uint32_t xw[4] = {xu.x, xu.y, xu.z, xu.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) sq = dot2(xw[j], xw[j], sq);
            }
        } else {
            float xv[kChunk];
            load_x32(x + t * K, c * kChunk, xv);
#pragma unroll
            for (int i = 0; i < kChunk; ++i) sq = fmaf(xv[i], xv[i], sq);
        }
#pragma unroll
        for (int s = 0; s < kH; ++s) {
            if (s == g) sq_acc[s] += sq;
        }
    }
#pragma unroll
    for (int s = 0; s < kH; ++s) {
        for (int off = 16; off > 0; off >>= 1) sq_acc[s] += __shfl_xor(sq_acc[s], off);
    }
    if constexpr (KS > 1) {
        if (lane == 0)
#pragma unroll
            for (int s = 0; s < kH; ++s) s_sq[ks][s] = sq_acc[s];
        __syncthreads();
        if (ks == 0 && lane == 0) {
#pragma unroll
            for (int s = 0; s < kH; ++s) {
                float tot = 0.f;
                for (int k = 0; k < KS; ++k) tot += s_sq[k][s];
                inv[t * kH + s] = 1.0f / sqrtf(tot / (float)d + eps);
            }
        }
    } else {
        if (lane == 0) {
#pragma unroll
            for (int s = 0; s < kH; ++s) inv[t * kH + s] = 1.0f / sqrtf(sq_acc[s] / (float)d + eps);
        }
    }
}

// hc_mix_up: a block covers kUpJ outputs j x the H streams for MT tokens; thread (s, jl) owns row s*d + j of W_up
// (the threads of a wave take consecutive rows of one stream, adjacent in the chunk-major layout, so each 16-byte
// load instruction is one contiguous run). It loads each weight chunk once and dots it with every token's h (in
// LDS; each chunk's sum of h, the same for every row, once per block), gates its stream's normalized value with the
// sigmoid, and the H streams of each j meet in LDS. A token's math doesn't depend on MT. At T = 5 (Q8, the served
// verify): 27.2 us with a block per token -> 25.5 us.
constexpr int kUpJ = kThreads / kH;  // 64

template <typename T, int G, int BITS, int MT, int UPJ = kUpJ, bool DOT2 = false>
__global__ void __launch_bounds__(UPJ * kH)
    hc_up_kernel(const float *h, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, const T *x,
                 const float *norm_w, const float *inv, int64_t d, int r, int64_t Tn, T *u) {
    __shared__ uint32_t hs_b[DOT2 ? MT : 1][kMaxR / 2];
    __shared__ float hs[DOT2 ? 1 : MT][kMaxR];
    __shared__ float contrib[MT][kH][UPJ];
    const int64_t t0 = (int64_t)blockIdx.y * MT;
    const int nt = (int)(Tn - t0 < MT ? Tn - t0 : MT);  // tokens in this block, 1..MT
    __shared__ float hsums[MT][kMaxR / kChunk];  // each chunk's sum of h, the same for every row
    if constexpr (DOT2) {
        for (int tt = 0; tt < nt; ++tt)
            for (int i = threadIdx.x; i < r / 2; i += blockDim.x)
                hs_b[tt][i] = pack_bf16_pair_exact(h[(t0 + tt) * r + 2 * i], h[(t0 + tt) * r + 2 * i + 1]);
    } else {
        for (int tt = 0; tt < nt; ++tt)
            for (int i = threadIdx.x; i < r; i += blockDim.x) hs[tt][i] = h[(t0 + tt) * r + i];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nt * (r / kChunk); i += blockDim.x) {
        const int tt = i / (r / kChunk), c = i % (r / kChunk);
        float hsum = 0.f;
        if constexpr (DOT2) {
            for (int k = 0; k < kChunk / 2; ++k) hsum = dot2(hs_b[tt][c * (kChunk / 2) + k], kOnePair, hsum);
        } else {
            for (int k = 0; k < kChunk; ++k) hsum += hs[tt][c * kChunk + k];
        }
        hsums[tt][c] = hsum;
    }
    __syncthreads();
    const int s = threadIdx.x / UPJ, jl = threadIdx.x % UPJ;
    const int64_t j = (int64_t)blockIdx.x * UPJ + jl, N = kH * d;
    if (j < d) {
        const int64_t row = s * d + j;
        float acc[MT];
#pragma unroll
        for (int tt = 0; tt < MT; ++tt) acc[tt] = 0.f;
        uint32_t nwords[BITS];
        float nsc, nmn;
        auto fetch = [&](int c) {
            load_chunk<BITS>(q + ((int64_t)c * N + row) * (kChunk * BITS / 8), nwords);
            if constexpr (G > kChunk) {
                if (c % (G / kChunk) == 0) {
                    const int64_t gi = (int64_t)(c * kChunk / G) * N + row;
                    nsc = bf16_bits_to_f32(scale[gi]), nmn = bf16_bits_to_f32(minv[gi]);
                }
            } else {
                const int64_t gi = (int64_t)(c * kChunk / G) * N + row;
                nsc = bf16_bits_to_f32(scale[gi]), nmn = bf16_bits_to_f32(minv[gi]);
            }
        };
        fetch(0);
        for (int c = 0; c < r / kChunk; ++c) {
            uint32_t words[BITS];
#pragma unroll
            for (int i = 0; i < BITS; ++i) words[i] = nwords[i];
            const float sc = nsc, mn = nmn;
            if (c + 1 < r / kChunk) fetch(c + 1);

            float dot[MT] = {};
            if constexpr (DOT2) {
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    const uint32_t cp = code_pair_hc<BITS>(words, p);
#pragma unroll
                    for (int tt = 0; tt < MT; ++tt) {
                        if (tt < nt) dot[tt] = dot2(hs_b[tt][c * 16 + p], cp, dot[tt]);
                    }
                }
            } else {
#pragma unroll
                for (int s4 = 0; s4 < 8; ++s4) {
                    float w0, w1, w2, w3;
                    if constexpr (BITS == 8) {
                        const uint32_t w = words[s4];
                        w0 = (float)(w & 0xFFu);
                        w1 = (float)((w >> 8) & 0xFFu);
                        w2 = (float)((w >> 16) & 0xFFu);
                        w3 = (float)((w >> 24) & 0xFFu);
                    } else {
                        const uint32_t w = words[s4 >> 1] >> ((s4 & 1) * 16);
                        w0 = (float)(w & 0xFu);
                        w1 = (float)((w >> 4) & 0xFu);
                        w2 = (float)((w >> 8) & 0xFu);
                        w3 = (float)((w >> 12) & 0xFu);
                    }
#pragma unroll
                    for (int tt = 0; tt < MT; ++tt) {
                        if (tt < nt) {
                            const float4 h4 = *reinterpret_cast<const float4 *>(&hs[tt][c * kChunk + 4 * s4]);
                            dot[tt] = fmaf(h4.x, w0, dot[tt]);
                            dot[tt] = fmaf(h4.y, w1, dot[tt]);
                            dot[tt] = fmaf(h4.z, w2, dot[tt]);
                            dot[tt] = fmaf(h4.w, w3, dot[tt]);
                        }
                    }
                }
            }
#pragma unroll
            for (int tt = 0; tt < MT; ++tt) {
                if (tt < nt) {
                    acc[tt] = fmaf(sc, dot[tt], fmaf(mn, hsums[tt][c], acc[tt]));
                }
            }
        }
        const float nw = 1.0f + norm_w[row];
#pragma unroll
        for (int tt = 0; tt < MT; ++tt) {
            if (tt >= nt) break;
            const int64_t t = t0 + tt;
            const float z = 1.0f / (1.0f + expf(-acc[tt]));
            contrib[tt][s][jl] = z * (load(x, t * N + row) * inv[t * kH + s] * nw);
        }
    }
    __syncthreads();
    if (s == 0 && j < d)
        for (int tt = 0; tt < nt; ++tt) {
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < kH; ++k) sum += contrib[tt][k][jl];
            store(u, (t0 + tt) * d + j, sum / (float)kH);
        }
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    hc_inject_kernel(T *x, const float *w_in, const T *y, int64_t n_rows, int64_t d) {
    for (int64_t row = blockIdx.y; row < n_rows; row += gridDim.y) {
        const int64_t t = row / kH;
        const float w = w_in[row];
        const T *y_row = y + t * d;
        T *x_row = x + row * d;
        for (int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; j < d; j += (int64_t)gridDim.x * blockDim.x) {
            store(x_row, j, fmaf(w, load(y_row, j), load(x_row, j)));
        }
    }
}

// Rows per wave (RW) and waves per row group (KS) for hc_mix_down, swept at the target's shape (324 x 10240,
// Q4 G64; RW 1/2/4 x KS 1/2/4/8): T = 1 best at RW 1, KS 2
// (13.2 us, 62% of read peak - the ~1.9 MB matrix is latency-bound like linear_q4's of that size); T = 4 at
// RW 2, KS 1 (21.3 us), where sharing each X load across rows starts to pay. Sharing X didn't help at T = 1.
int split_k(int64_t) { return 1; }
int rows_per_wave(int64_t T) { return T == 1 ? 1 : 2; }

// Tokens per block (MT) for hc_mix_up: MT <= 2 for T <= 8 keeps grid.y scaling on 20 WGPs with minimal VGPR/LDS;
// T = 9..16 uses MT = 4, and T >= 17 uses MT = 6 to amortize weight reads across larger batches.
int tokens_per_block(int64_t T) {
    if (T <= 2) return (int)T;
    if (T <= 8) return 2;
    if (T <= 16) return 4;
    return 6;
}

// A weight's arrays whichever format it's in (the kernels take raw pointers + BITS).
struct QArrays {
    const uint8_t *q;
    const uint16_t *scale, *minv;
    int64_t N, K, G;
    WeightLayout layout = WeightLayout::RowMajor;
};

void check_weight(const char *fn, const QArrays &w, int bits) {
    FAF_CHECK(w.q != nullptr && w.scale != nullptr && w.minv != nullptr, fn, ": null Q", bits,
                " weight pointer (q=", (const void *)w.q, ", scale=", w.scale, ", min=", w.minv, ")");
    FAF_CHECK(w.G == 32 || w.G == 64 || w.G == 128, fn, ": group size ", w.G, " unsupported (32, 64 or 128)");
    FAF_CHECK(w.K >= w.G && w.K % w.G == 0, fn, ": K = ", w.K, " must be a positive multiple of group size ", w.G);
    FAF_CHECK(reinterpret_cast<uintptr_t>(w.q) % 16 == 0, fn, ": code array ", (const void *)w.q,
                " must be 16-byte aligned for vector loads");
}

void check_shape(const char *fn, int64_t T, int64_t H, int64_t d) {
    FAF_CHECK(H == kH, fn, ": H = ", H, " streams, only ", kH, " (qwen4_exp) is supported");
    FAF_CHECK(T >= 1 && T <= kMaxTokens, fn, ": T = ", T, " tokens, expected 1..", kMaxTokens);
    FAF_CHECK(d >= kChunk && d <= kMaxD && d % kChunk == 0, fn, ": d = ", d, ", expected a multiple of ", kChunk,
                " in ", kChunk, "..", kMaxD);
}

template <int BITS>
void mix_down(const void *x, const QArrays &w, int64_t T, int64_t H, int64_t d, int64_t r, bool inject, float eps,
              float *h, float *w_in, float *inv, Act act, hipStream_t stream, int ks_override = 0) {
    const char *fn = "hc_mix_down";
    check_shape(fn, T, H, d);
    check_weight(fn, w, BITS);
    act_elem_size(fn, act);
    FAF_CHECK(x != nullptr && h != nullptr && inv != nullptr, fn, ": null pointer (x=", x, ", h=", (void *)h,
                ", inv=", (void *)inv, ")");
    FAF_CHECK(inject == (w_in != nullptr), fn, ": w_in must be given exactly when inject (inject=", inject,
                ", w_in=", (void *)w_in, ")");
    FAF_CHECK(r >= 1 && r <= kMaxR, fn, ": r = ", r, ", expected 1..", kMaxR);
    FAF_CHECK(w.K == H * d, fn, ": weight K = ", w.K, " != H*d = ", H * d);
    const int64_t R = r + (inject ? H : 0);
    FAF_CHECK(w.N == R, fn, ": weight has ", w.N, " rows, expected r", inject ? " + H" : "", " = ", R);
    FAF_CHECK(reinterpret_cast<uintptr_t>(x) % 16 == 0, fn, ": x ", x, " must be 16-byte aligned");
    FAF_CHECK(std::isfinite(eps) && eps > 0.f, fn, ": eps must be finite and > 0, got ", eps);
    const int waves = kThreads / device_warp_size(kThreads);
    if (ks_override <= 0 && T >= 1 && device_warp_size(kThreads) == 32) {
        if (T <= 8) {
            // T<=2 fuses inv (CINV=true, 1 launch); T=3..8 runs KS-matched hc_inv_exact_kernel + CINV=false (95 VGPR).
            // Same KS and reduction order across T=1..8 guarantees 0-ULP bit-identity between AR (M=1) and verify (M=2..8).
#define FAF_HC_DOWN_MTKS_CALL(TT, G, MTV, KSV, P16V, CINV) \
    hc_down_mt_ks_kernel<TT, G, BITS, MTV, KSV, P16V, CINV><<<dim3((unsigned)((R + (8 / KSV) - 1) / (8 / KSV)), (unsigned)((T + (MTV) - 1) / (MTV))), dim3(kThreads), 0, stream>>>( \
        static_cast<const TT *>(x), w.q, w.scale, w.minv, R, w.K, d, (int)r, eps, T, h, w_in, inv)
#define FAF_HC_DOWN_MTKS_G(TT, MTV, KSV, P16V, CINV) \
    switch (w.G) { \
        case 32: FAF_HC_DOWN_MTKS_CALL(TT, 32, MTV, KSV, P16V, CINV); break; \
        case 64: FAF_HC_DOWN_MTKS_CALL(TT, 64, MTV, KSV, P16V, CINV); break; \
        default: FAF_HC_DOWN_MTKS_CALL(TT, 128, MTV, KSV, P16V, CINV); break; \
    }
#define FAF_HC_DOWN_MTKS_MT(TT, KSV, P16V) \
    if (T <= 2) { FAF_HC_DOWN_MTKS_G(TT, 1, KSV, P16V, true); } \
    else { \
        hc_inv_exact_kernel<TT, KSV><<<(unsigned)T, 32 * KSV, 0, stream>>>(static_cast<const TT *>(x), w.K, d, eps, inv); \
        FAF_HC_DOWN_MTKS_G(TT, 4, KSV, P16V, false); \
    }
            if (R <= 280) {
                if (w.layout == WeightLayout::Panel16) {
                    if (act == Act::F32) FAF_HC_DOWN_MTKS_MT(float, 4, true) else FAF_HC_DOWN_MTKS_MT(uint16_t, 4, true)
                } else {
                    if (act == Act::F32) FAF_HC_DOWN_MTKS_MT(float, 4, false) else FAF_HC_DOWN_MTKS_MT(uint16_t, 4, false)
                }
            } else {
                if (w.layout == WeightLayout::Panel16) {
                    if (act == Act::F32) FAF_HC_DOWN_MTKS_MT(float, 2, true) else FAF_HC_DOWN_MTKS_MT(uint16_t, 2, true)
                } else {
                    if (act == Act::F32) FAF_HC_DOWN_MTKS_MT(float, 2, false) else FAF_HC_DOWN_MTKS_MT(uint16_t, 2, false)
                }
            }
#undef FAF_HC_DOWN_MTKS_MT
#undef FAF_HC_DOWN_MTKS_G
#undef FAF_HC_DOWN_MTKS_CALL
            FAF_HIP_CHECK_LAUNCH(fn, " mtks Q", BITS, " ", act_name(act), " T=", T, " R=", R, " K=", w.K, " G=", w.G);
            return;
        }
        const int MT_down = (T == 1) ? 1 : (T <= 8 ? 2 : 6);
        dim3 grid_mt((unsigned)((R + waves - 1) / waves), (unsigned)((T + MT_down - 1) / MT_down)),
            block_mt(kThreads);
        if (T >= 9) {
            if (act == Act::F32)
                hc_inv_exact_kernel<float><<<(unsigned)T, 32, 0, stream>>>(static_cast<const float *>(x), w.K, d, eps,
                                                                           inv);
            else
                hc_inv_exact_kernel<uint16_t><<<(unsigned)T, 32, 0, stream>>>(static_cast<const uint16_t *>(x), w.K, d,
                                                                              eps, inv);
        }
#define FAF_HC_DOWN_MT_CALL(TT, G, MTV, P16V, CINV) \
    hc_down_mt_kernel<TT, G, BITS, MTV, P16V, CINV><<<grid_mt, block_mt, 0, stream>>>( \
        static_cast<const TT *>(x), w.q, w.scale, w.minv, R, w.K, d, (int)r, eps, T, h, w_in, inv)
#define FAF_HC_DOWN_MT_DISPATCH(TT, G, P16V) \
    if (T == 1) FAF_HC_DOWN_MT_CALL(TT, G, 1, P16V, true); \
    else if (T <= 8) FAF_HC_DOWN_MT_CALL(TT, G, 2, P16V, true); \
    else FAF_HC_DOWN_MT_CALL(TT, G, 6, P16V, false)
#define FAF_HC_DOWN_MT_G(TT, P16V) \
    switch (w.G) { \
        case 32: FAF_HC_DOWN_MT_DISPATCH(TT, 32, P16V); break; \
        case 64: FAF_HC_DOWN_MT_DISPATCH(TT, 64, P16V); break; \
        default: FAF_HC_DOWN_MT_DISPATCH(TT, 128, P16V); break; \
    }
        if (w.layout == WeightLayout::Panel16) {
            if (act == Act::F32) FAF_HC_DOWN_MT_G(float, true) else FAF_HC_DOWN_MT_G(uint16_t, true)
        } else {
            if (act == Act::F32) FAF_HC_DOWN_MT_G(float, false) else FAF_HC_DOWN_MT_G(uint16_t, false)
        }
#undef FAF_HC_DOWN_MT_G
#undef FAF_HC_DOWN_MT_DISPATCH
#undef FAF_HC_DOWN_MT_CALL
        FAF_HIP_CHECK_LAUNCH(fn, " mt Q", BITS, " ", act_name(act), " T=", T, " R=", R, " K=", w.K, " G=", w.G);
        return;
    }
    const int KS = ks_override > 0 ? ks_override : split_k(T);
    FAF_CHECK(waves % KS == 0, fn, ": split-K factor ", KS, " must divide the ", waves, " waves of a block");
    const int RW = rows_per_wave(T);
    const int64_t rows_per_block = waves / KS * RW;
    dim3 grid((unsigned)((R + rows_per_block - 1) / rows_per_block), (unsigned)T), block(kThreads);
#define FAF_HC_DOWN_RW(TT, G, RWV, P16V)                                                                        \
    hc_down_kernel<TT, G, RWV, BITS, P16V><<<grid, block, 0, stream>>>(static_cast<const TT *>(x), w.q, w.scale,  \
                                                                       w.minv, R, w.K, d, (int)r, eps, KS, h,     \
                                                                       w_in, inv)
#define FAF_HC_DOWN(TT, G, P16V)                                                              \
    switch (RW) {                                                                               \
        case 1: FAF_HC_DOWN_RW(TT, G, 1, P16V); break;                                        \
        default: FAF_HC_DOWN_RW(TT, G, 2, P16V); break;                                       \
    }
#define FAF_HC_DOWN_G(TT, P16V)                                                               \
    switch (w.G) {                                                                              \
        case 32: FAF_HC_DOWN(TT, 32, P16V); break;                                            \
        case 64: FAF_HC_DOWN(TT, 64, P16V); break;                                            \
        default: FAF_HC_DOWN(TT, 128, P16V); break;                                           \
    }
    if (w.layout == WeightLayout::Panel16) {
        if (act == Act::F32) FAF_HC_DOWN_G(float, true) else FAF_HC_DOWN_G(uint16_t, true)
    } else {
        if (act == Act::F32) FAF_HC_DOWN_G(float, false) else FAF_HC_DOWN_G(uint16_t, false)
    }
#undef FAF_HC_DOWN_G
#undef FAF_HC_DOWN
#undef FAF_HC_DOWN_RW
    FAF_HIP_CHECK_LAUNCH(fn, " Q", BITS, " ", act_name(act), " T=", T, " R=", R, " K=", w.K, " G=", w.G);
}

template <int BITS>
void mix_up(const float *h, const QArrays &w_up, const void *x, const float *norm_w, const float *inv, int64_t T,
            int64_t H, int64_t d, void *u, Act act, hipStream_t stream) {
    const char *fn = "hc_mix_up";
    check_shape(fn, T, H, d);
    check_weight(fn, w_up, BITS);
    const size_t es = act_elem_size(fn, act);
    FAF_CHECK(h != nullptr && x != nullptr && norm_w != nullptr && inv != nullptr && u != nullptr, fn,
                ": null pointer (h=", (const void *)h, ", x=", x, ", norm_w=", (const void *)norm_w,
                ", inv=", (const void *)inv, ", u=", u, ")");
    FAF_CHECK(w_up.N == H * d, fn, ": W_up has ", w_up.N, " rows, expected H*d = ", H * d);
    FAF_CHECK(w_up.K >= kChunk && w_up.K <= kMaxR && w_up.K % kChunk == 0, fn, ": W_up K (the rank r) = ", w_up.K,
                ", expected a multiple of ", kChunk, " up to ", kMaxR);
    FAF_CHECK(!buffers_overlap(u, (size_t)(T * d) * es, x, (size_t)(T * H * d) * es), fn,
                ": u overlaps the streams x");
    const int MT = tokens_per_block(T);
    const bool use_j32 = (T >= 2 && T <= 4);
    const int upj = use_j32 ? 32 : kUpJ;
    dim3 grid((unsigned)((d + upj - 1) / upj), (unsigned)((T + (use_j32 ? 1 : MT) - 1) / (use_j32 ? 1 : MT))),
        block(upj * kH);
#define FAF_HC_UP_MT(TT, G, MTV, UPJV, D2V)                                                                      \
    hc_up_kernel<TT, G, BITS, MTV, UPJV, D2V><<<grid, block, 0, stream>>>(h, w_up.q, w_up.scale, w_up.minv,      \
                                                              static_cast<const TT *>(x), norm_w, inv, d,        \
                                                              (int)w_up.K, T, static_cast<TT *>(u))
#define FAF_HC_UP(TT, G)                                                                      \
    if (use_j32) { FAF_HC_UP_MT(TT, G, 1, 32, false); }                                       \
    else switch (MT) {                                                                        \
        case 1: FAF_HC_UP_MT(TT, G, 1, 64, false); break;                                     \
        case 2: FAF_HC_UP_MT(TT, G, 2, 64, false); break;                                     \
        case 4: FAF_HC_UP_MT(TT, G, 4, 64, false); break;                                     \
        default: FAF_HC_UP_MT(TT, G, 6, 64, false); break;                                    \
    }
#define FAF_HC_UP_G(TT)                                                                       \
    switch (w_up.G) {                                                                           \
        case 32: FAF_HC_UP(TT, 32); break;                                                    \
        case 64: FAF_HC_UP(TT, 64); break;                                                    \
        default: FAF_HC_UP(TT, 128); break;                                                   \
    }
    if (act == Act::F32) FAF_HC_UP_G(float) else FAF_HC_UP_G(uint16_t)
#undef FAF_HC_UP_G
#undef FAF_HC_UP
#undef FAF_HC_UP_MT
    FAF_HIP_CHECK_LAUNCH(fn, " Q", BITS, " ", act_name(act), " T=", T, " d=", d, " r=", w_up.K, " G=", w_up.G,
                           " MT=", MT);
}

}  // namespace

void hc_mix_down(const void *x, const Q4DeviceView &w, int64_t T, int64_t H, int64_t d, int64_t r, bool inject,
                 float eps, float *h, float *w_in, float *inv, Act act, hipStream_t stream, int ks_override) {
    mix_down<4>(x, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, T, H, d, r, inject, eps, h, w_in, inv, act, stream, ks_override);
}
void hc_mix_down(const void *x, const Q8DeviceView &w, int64_t T, int64_t H, int64_t d, int64_t r, bool inject,
                 float eps, float *h, float *w_in, float *inv, Act act, hipStream_t stream, int ks_override) {
    mix_down<8>(x, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, T, H, d, r, inject, eps, h, w_in, inv, act, stream, ks_override);
}

void hc_mix_up(const float *h, const Q4ChunkMajorView &w, const void *x, const float *norm_w, const float *inv,
               int64_t T, int64_t H, int64_t d, void *u, Act act, hipStream_t stream) {
    mix_up<4>(h, {w.q, w.scale, w.minv, w.N, w.K, w.G}, x, norm_w, inv, T, H, d, u, act, stream);
}
void hc_mix_up(const float *h, const Q8ChunkMajorView &w, const void *x, const float *norm_w, const float *inv,
               int64_t T, int64_t H, int64_t d, void *u, Act act, hipStream_t stream) {
    mix_up<8>(h, {w.q, w.scale, w.minv, w.N, w.K, w.G}, x, norm_w, inv, T, H, d, u, act, stream);
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    hc_inject_u4_kernel(uint16_t *__restrict__ x, const float *__restrict__ w_in, const uint16_t *__restrict__ y,
                        int64_t n_rows, int64_t d) {
    const int64_t d8 = d >> 3;
    for (int64_t row = blockIdx.y; row < n_rows; row += gridDim.y) {
        const int64_t t = row / kH;
        const float w = w_in[row];
        const uint4 *yp = reinterpret_cast<const uint4 *>(y + t * d);
        uint4 *xp = reinterpret_cast<uint4 *>(x + row * d);
        for (int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; j < d8;
             j += (int64_t)gridDim.x * blockDim.x) {
            const uint4 yv = yp[j], xv = xp[j];
            auto mix2 = [&](uint32_t x2, uint32_t y2) -> uint32_t {
                const float a = fmaf(w, bf16_bits_to_f32((uint16_t)y2), bf16_bits_to_f32((uint16_t)x2));
                const float b = fmaf(w, bf16_bits_to_f32((uint16_t)(y2 >> 16)), bf16_bits_to_f32((uint16_t)(x2 >> 16)));
                return (uint32_t)f32_to_bf16_bits(a) | ((uint32_t)f32_to_bf16_bits(b) << 16);
            };
            xp[j] = {mix2(xv.x, yv.x), mix2(xv.y, yv.y), mix2(xv.z, yv.z), mix2(xv.w, yv.w)};
        }
    }
}

void hc_inject(void *x, const float *w_in, const void *y, int64_t T, int64_t H, int64_t d, Act act,
               hipStream_t stream) {
    const char *fn = "hc_inject";
    check_shape(fn, T, H, d);
    const size_t es = act_elem_size(fn, act);
    FAF_CHECK(x != nullptr && w_in != nullptr && y != nullptr, fn, ": null pointer (x=", x, ", w_in=",
                (const void *)w_in, ", y=", y, ")");
    FAF_CHECK(!buffers_overlap(x, (size_t)(T * H * d) * es, y, (size_t)(T * d) * es), fn,
                ": y overlaps the streams x");
    const int64_t n_rows = T * H;
    const unsigned grid_y = (unsigned)std::min<int64_t>(n_rows, 65535);
    if (act == Act::F32) {
        const unsigned grid_x = (unsigned)((d + kThreads - 1) / kThreads);
        hc_inject_kernel<float><<<dim3(grid_x, grid_y), kThreads, 0, stream>>>(static_cast<float *>(x), w_in,
                                                                               static_cast<const float *>(y), n_rows, d);
    } else if (T >= 2 && (d & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0 &&
               (reinterpret_cast<uintptr_t>(y) & 15) == 0) {
        const unsigned grid_x = (unsigned)(((d >> 3) + kThreads - 1) / kThreads);
        hc_inject_u4_kernel<uint16_t><<<dim3(grid_x, grid_y), kThreads, 0, stream>>>(
            static_cast<uint16_t *>(x), w_in, static_cast<const uint16_t *>(y), n_rows, d);
    } else {
        const unsigned grid_x = (unsigned)((d + kThreads - 1) / kThreads);
        hc_inject_kernel<uint16_t><<<dim3(grid_x, grid_y), kThreads, 0, stream>>>(
            static_cast<uint16_t *>(x), w_in, static_cast<const uint16_t *>(y), n_rows, d);
    }
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " T=", T, " d=", d);
}

}  // namespace faf::kernels
