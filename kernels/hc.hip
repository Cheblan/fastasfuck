#include "kernels/hc.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strix::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int kH = 4;              // streams (qwen4_exp hc_count); the kernels keep per-stream sums in registers
constexpr int kChunk = 32;         // codes per chunk: one 16-byte load at Q4, two at Q8
constexpr int64_t kMaxR = 320;     // low rank, held in LDS by hc_mix_up (320 for Qwen 3.8-Flash-Next)
constexpr int64_t kMaxTokens = 65535;  // grid.y
constexpr int64_t kMaxD = 1 << 20;

__device__ inline float bf16_bits_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ inline float load(const float *p, int64_t i) { return p[i]; }
__device__ inline float load(const uint16_t *p, int64_t i) { return bf16_bits_to_f32(p[i]); }
__device__ inline void store(float *p, int64_t i, float v) { p[i] = v; }
__device__ inline void store(uint16_t *p, int64_t i, float v) { p[i] = f32_to_bf16_bits(v); }

__device__ inline void load_x32(const float *x, int64_t off, float (&v)[kChunk]) {
    const float4 *p = reinterpret_cast<const float4 *>(x + off);
#pragma unroll
    for (int i = 0; i < kChunk / 4; ++i) {
        const float4 f = p[i];
        v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
    }
}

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

typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
__device__ inline float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a), __builtin_bit_cast(bf16x2, b), c, false);
}
constexpr uint32_t kOnePair = 0x3F803F80u;  // BF16 (1, 1)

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
template <typename T, int G, int BITS, int MT, bool P16 = false>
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
    float sq_acc[MT][kH] = {};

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
                        sq = dot2(xw[j], xw[j], sq);
                        dot = dot2(xw[j], cp[u * 4 + j], dot);
                    }
                }
            } else {
                float xv[kChunk];
                load_x32(x + (t0 + tt) * K, c * kChunk, xv);
#pragma unroll
                for (int i = 0; i < kChunk; ++i) {
                    xsum += xv[i];
                    sq = fmaf(xv[i], xv[i], sq);
                    dot = fmaf(xv[i], code<BITS>(words, i), dot);
                }
            }
            const float pv = fmaf(sc, dot, mn * xsum);
#pragma unroll
            for (int s = 0; s < kH; ++s) {
                if (s == g) {
                    v[tt][s] += pv;
                    sq_acc[tt][s] += sq;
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
                sq_acc[tt][s] += __shfl_xor(sq_acc[tt][s], off);
            }
        }
    }

    if (lane == 0) {
        for (int tt = 0; tt < nt; ++tt) {
            const int64_t t = t0 + tt;
            float iv[kH];
#pragma unroll
            for (int s = 0; s < kH; ++s) iv[s] = 1.0f / sqrtf(sq_acc[tt][s] / (float)d + eps);
            float a = 0.f;
#pragma unroll
            for (int s = 0; s < kH; ++s) a = fmaf(iv[s], v[tt][s], a);
            const float z = a / (float)kH;
            if (n < r) h[t * r + n] = z / (1.0f + expf(-z));
            else w_in[t * kH + (n - r)] = 2.0f / (1.0f + expf(-z));
            if (n == 0) {
#pragma unroll
                for (int s = 0; s < kH; ++s) inv[t * kH + s] = iv[s];
            }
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

template <typename T, int G, int BITS, int MT>
__global__ void __launch_bounds__(kThreads)
    hc_up_kernel(const float *h, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, const T *x,
                 const float *norm_w, const float *inv, int64_t d, int r, int64_t Tn, T *u) {
    __shared__ float hs[MT][kMaxR];
    __shared__ float contrib[MT][kH][kUpJ];
    const int64_t t0 = (int64_t)blockIdx.y * MT;
    const int nt = (int)(Tn - t0 < MT ? Tn - t0 : MT);  // tokens in this block, 1..MT
    __shared__ float hsums[MT][kMaxR / kChunk];  // each chunk's sum of h, the same for every row
    for (int tt = 0; tt < nt; ++tt)
        for (int i = threadIdx.x; i < r; i += blockDim.x) hs[tt][i] = h[(t0 + tt) * r + i];
    __syncthreads();
    for (int i = threadIdx.x; i < nt * (r / kChunk); i += blockDim.x) {
        const int tt = i / (r / kChunk), c = i % (r / kChunk);
        float hsum = 0.f;
        for (int k = 0; k < kChunk; ++k) hsum += hs[tt][c * kChunk + k];
        hsums[tt][c] = hsum;
    }
    __syncthreads();
    const int s = threadIdx.x / kUpJ, jl = threadIdx.x % kUpJ;
    const int64_t j = (int64_t)blockIdx.x * kUpJ + jl, N = kH * d;
    if (j < d) {
        const int64_t row = s * d + j;
        float acc[MT];
#pragma unroll
        for (int tt = 0; tt < MT; ++tt) acc[tt] = 0.f;
        // The next chunk's weights load while this one computes: a thread has only r / 32 chunks, loaded in turn
        // otherwise (T = 5: 27.1 -> 26.0 us, T = 1 unchanged; hc_mix_down didn't gain from the same).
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
int split_k(int64_t T) { return T == 1 ? 2 : 1; }
int rows_per_wave(int64_t T) { return T == 1 ? 1 : 2; }

// Tokens per block (MT) for hc_mix_up: cap at 2 so grid.y scales on 20 WGPs with minimal VGPR/LDS.
int tokens_per_block(int64_t T) {
    if (T <= 2) return (int)T;
    return 2;
}

// A weight's arrays whichever format it's in (the kernels take raw pointers + BITS).
struct QArrays {
    const uint8_t *q;
    const uint16_t *scale, *minv;
    int64_t N, K, G;
    WeightLayout layout = WeightLayout::RowMajor;
};

void check_weight(const char *fn, const QArrays &w, int bits) {
    STRIX_CHECK(w.q != nullptr && w.scale != nullptr && w.minv != nullptr, fn, ": null Q", bits,
                " weight pointer (q=", (const void *)w.q, ", scale=", w.scale, ", min=", w.minv, ")");
    STRIX_CHECK(w.G == 32 || w.G == 64 || w.G == 128, fn, ": group size ", w.G, " unsupported (32, 64 or 128)");
    STRIX_CHECK(w.K >= w.G && w.K % w.G == 0, fn, ": K = ", w.K, " must be a positive multiple of group size ", w.G);
    STRIX_CHECK(reinterpret_cast<uintptr_t>(w.q) % 16 == 0, fn, ": code array ", (const void *)w.q,
                " must be 16-byte aligned for vector loads");
}

void check_shape(const char *fn, int64_t T, int64_t H, int64_t d) {
    STRIX_CHECK(H == kH, fn, ": H = ", H, " streams, only ", kH, " (qwen4_exp) is supported");
    STRIX_CHECK(T >= 1 && T <= kMaxTokens, fn, ": T = ", T, " tokens, expected 1..", kMaxTokens);
    STRIX_CHECK(d >= kChunk && d <= kMaxD && d % kChunk == 0, fn, ": d = ", d, ", expected a multiple of ", kChunk,
                " in ", kChunk, "..", kMaxD);
}

size_t act_size(const char *fn, Act act) {
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    return act == Act::F32 ? 4 : 2;
}

template <int BITS>
void mix_down(const void *x, const QArrays &w, int64_t T, int64_t H, int64_t d, int64_t r, bool inject, float eps,
              float *h, float *w_in, float *inv, Act act, hipStream_t stream, int ks_override = 0) {
    const char *fn = "hc_mix_down";
    check_shape(fn, T, H, d);
    check_weight(fn, w, BITS);
    act_size(fn, act);
    STRIX_CHECK(x != nullptr && h != nullptr && inv != nullptr, fn, ": null pointer (x=", x, ", h=", (void *)h,
                ", inv=", (void *)inv, ")");
    STRIX_CHECK(inject == (w_in != nullptr), fn, ": w_in must be given exactly when inject (inject=", inject,
                ", w_in=", (void *)w_in, ")");
    STRIX_CHECK(r >= 1 && r <= kMaxR, fn, ": r = ", r, ", expected 1..", kMaxR);
    STRIX_CHECK(w.K == H * d, fn, ": weight K = ", w.K, " != H*d = ", H * d);
    const int64_t R = r + (inject ? H : 0);
    STRIX_CHECK(w.N == R, fn, ": weight has ", w.N, " rows, expected r", inject ? " + H" : "", " = ", R);
    STRIX_CHECK(reinterpret_cast<uintptr_t>(x) % 16 == 0, fn, ": x ", x, " must be 16-byte aligned");
    STRIX_CHECK(std::isfinite(eps) && eps > 0.f, fn, ": eps must be finite and > 0, got ", eps);
    const int waves = kThreads / device_warp_size(kThreads);
    if (ks_override <= 0 && T >= 2 && T <= 8 && device_warp_size(kThreads) == 32) {
        const int MT_down = (T <= 4) ? 2 : 4;
        dim3 grid_mt((unsigned)((R + waves - 1) / waves), (unsigned)((T + MT_down - 1) / MT_down)), block_mt(kThreads);
#define STRIX_HC_DOWN_MT_CALL(TT, G, MTV, P16V)                                                                   \
    hc_down_mt_kernel<TT, G, BITS, MTV, P16V><<<grid_mt, block_mt, 0, stream>>>(                                 \
        static_cast<const TT *>(x), w.q, w.scale, w.minv, R, w.K, d, (int)r, eps, T, h, w_in, inv)
#define STRIX_HC_DOWN_MT(TT, G, P16V)                                                                             \
    switch (MT_down) {                                                                                            \
        case 2: STRIX_HC_DOWN_MT_CALL(TT, G, 2, P16V); break;                                                     \
        default: STRIX_HC_DOWN_MT_CALL(TT, G, 4, P16V); break;                                                    \
    }
#define STRIX_HC_DOWN_MT_G(TT, P16V)                                                                              \
    switch (w.G) {                                                                                                \
        case 32: STRIX_HC_DOWN_MT(TT, 32, P16V); break;                                                           \
        case 64: STRIX_HC_DOWN_MT(TT, 64, P16V); break;                                                           \
        default: STRIX_HC_DOWN_MT(TT, 128, P16V); break;                                                          \
    }
        if (w.layout == WeightLayout::Panel16) {
            if (act == Act::F32) STRIX_HC_DOWN_MT_G(float, true) else STRIX_HC_DOWN_MT_G(uint16_t, true)
        } else {
            if (act == Act::F32) STRIX_HC_DOWN_MT_G(float, false) else STRIX_HC_DOWN_MT_G(uint16_t, false)
        }
#undef STRIX_HC_DOWN_MT_G
#undef STRIX_HC_DOWN_MT
#undef STRIX_HC_DOWN_MT_CALL
        STRIX_HIP_CHECK_LAUNCH(fn, " mt Q", BITS, " ", act_name(act), " T=", T, " R=", R, " K=", w.K, " G=", w.G);
        return;
    }
    const int KS = ks_override > 0 ? ks_override : split_k(T);
    STRIX_CHECK(waves % KS == 0, fn, ": split-K factor ", KS, " must divide the ", waves, " waves of a block");
    const int RW = rows_per_wave(T);
    const int64_t rows_per_block = waves / KS * RW;
    dim3 grid((unsigned)((R + rows_per_block - 1) / rows_per_block), (unsigned)T), block(kThreads);
#define STRIX_HC_DOWN_RW(TT, G, RWV, P16V)                                                                        \
    hc_down_kernel<TT, G, RWV, BITS, P16V><<<grid, block, 0, stream>>>(static_cast<const TT *>(x), w.q, w.scale,  \
                                                                       w.minv, R, w.K, d, (int)r, eps, KS, h,     \
                                                                       w_in, inv)
#define STRIX_HC_DOWN(TT, G, P16V)                                                              \
    switch (RW) {                                                                               \
        case 1: STRIX_HC_DOWN_RW(TT, G, 1, P16V); break;                                        \
        default: STRIX_HC_DOWN_RW(TT, G, 2, P16V); break;                                       \
    }
#define STRIX_HC_DOWN_G(TT, P16V)                                                               \
    switch (w.G) {                                                                              \
        case 32: STRIX_HC_DOWN(TT, 32, P16V); break;                                            \
        case 64: STRIX_HC_DOWN(TT, 64, P16V); break;                                            \
        default: STRIX_HC_DOWN(TT, 128, P16V); break;                                           \
    }
    if (w.layout == WeightLayout::Panel16) {
        if (act == Act::F32) STRIX_HC_DOWN_G(float, true) else STRIX_HC_DOWN_G(uint16_t, true)
    } else {
        if (act == Act::F32) STRIX_HC_DOWN_G(float, false) else STRIX_HC_DOWN_G(uint16_t, false)
    }
#undef STRIX_HC_DOWN_G
#undef STRIX_HC_DOWN
#undef STRIX_HC_DOWN_RW
    STRIX_HIP_CHECK_LAUNCH(fn, " Q", BITS, " ", act_name(act), " T=", T, " R=", R, " K=", w.K, " G=", w.G);
}

template <int BITS>
void mix_up(const float *h, const QArrays &w_up, const void *x, const float *norm_w, const float *inv, int64_t T,
            int64_t H, int64_t d, void *u, Act act, hipStream_t stream) {
    const char *fn = "hc_mix_up";
    check_shape(fn, T, H, d);
    check_weight(fn, w_up, BITS);
    const size_t es = act_size(fn, act);
    STRIX_CHECK(h != nullptr && x != nullptr && norm_w != nullptr && inv != nullptr && u != nullptr, fn,
                ": null pointer (h=", (const void *)h, ", x=", x, ", norm_w=", (const void *)norm_w,
                ", inv=", (const void *)inv, ", u=", u, ")");
    STRIX_CHECK(w_up.N == H * d, fn, ": W_up has ", w_up.N, " rows, expected H*d = ", H * d);
    STRIX_CHECK(w_up.K >= kChunk && w_up.K <= kMaxR && w_up.K % kChunk == 0, fn, ": W_up K (the rank r) = ", w_up.K,
                ", expected a multiple of ", kChunk, " up to ", kMaxR);
    auto ub = reinterpret_cast<uintptr_t>(u), xb = reinterpret_cast<uintptr_t>(x);
    STRIX_CHECK(ub + (uintptr_t)(T * d) * es <= xb || xb + (uintptr_t)(T * H * d) * es <= ub, fn,
                ": u overlaps the streams x");
    const int MT = tokens_per_block(T);
    dim3 grid((unsigned)((d + kUpJ - 1) / kUpJ), (unsigned)((T + MT - 1) / MT)), block(kThreads);
#define STRIX_HC_UP_MT(TT, G, MTV)                                                                                 \
    hc_up_kernel<TT, G, BITS, MTV><<<grid, block, 0, stream>>>(h, w_up.q, w_up.scale, w_up.minv,                   \
                                                              static_cast<const TT *>(x), norm_w, inv, d,           \
                                                              (int)w_up.K, T, static_cast<TT *>(u))
#define STRIX_HC_UP(TT, G)                                                                      \
    switch (MT) {                                                                               \
        case 1: STRIX_HC_UP_MT(TT, G, 1); break;                                                \
        case 2: STRIX_HC_UP_MT(TT, G, 2); break;                                                \
        case 3: STRIX_HC_UP_MT(TT, G, 3); break;                                                \
        case 4: STRIX_HC_UP_MT(TT, G, 4); break;                                                \
        case 5: STRIX_HC_UP_MT(TT, G, 5); break;                                                \
        case 6: STRIX_HC_UP_MT(TT, G, 6); break;                                                \
        case 7: STRIX_HC_UP_MT(TT, G, 7); break;                                                \
        default: STRIX_HC_UP_MT(TT, G, 8); break;                                               \
    }
#define STRIX_HC_UP_G(TT)                                                                       \
    switch (w_up.G) {                                                                           \
        case 32: STRIX_HC_UP(TT, 32); break;                                                    \
        case 64: STRIX_HC_UP(TT, 64); break;                                                    \
        default: STRIX_HC_UP(TT, 128); break;                                                   \
    }
    if (act == Act::F32) STRIX_HC_UP_G(float) else STRIX_HC_UP_G(uint16_t)
#undef STRIX_HC_UP_G
#undef STRIX_HC_UP
#undef STRIX_HC_UP_MT
    STRIX_HIP_CHECK_LAUNCH(fn, " Q", BITS, " ", act_name(act), " T=", T, " d=", d, " r=", w_up.K, " G=", w_up.G,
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

void hc_inject(void *x, const float *w_in, const void *y, int64_t T, int64_t H, int64_t d, Act act,
               hipStream_t stream) {
    const char *fn = "hc_inject";
    check_shape(fn, T, H, d);
    const size_t es = act_size(fn, act);
    STRIX_CHECK(x != nullptr && w_in != nullptr && y != nullptr, fn, ": null pointer (x=", x, ", w_in=",
                (const void *)w_in, ", y=", y, ")");
    auto xb = reinterpret_cast<uintptr_t>(x), yb = reinterpret_cast<uintptr_t>(y);
    STRIX_CHECK(yb + (uintptr_t)(T * d) * es <= xb || xb + (uintptr_t)(T * H * d) * es <= yb, fn,
                ": y overlaps the streams x");
    const int64_t n_rows = T * H;
    const unsigned grid_x = (unsigned)((d + kThreads - 1) / kThreads);
    const unsigned grid_y = (unsigned)std::min<int64_t>(n_rows, 65535);
    dim3 grid(grid_x, grid_y);
    if (act == Act::F32)
        hc_inject_kernel<float><<<grid, kThreads, 0, stream>>>(static_cast<float *>(x), w_in,
                                                               static_cast<const float *>(y), n_rows, d);
    else
        hc_inject_kernel<uint16_t><<<grid, kThreads, 0, stream>>>(static_cast<uint16_t *>(x), w_in,
                                                                  static_cast<const uint16_t *>(y), n_rows, d);
    STRIX_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " T=", T, " d=", d);
}

}  // namespace strix::kernels
