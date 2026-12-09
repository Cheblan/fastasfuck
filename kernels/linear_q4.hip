#include "kernels/linear_q4.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/qsplit.hpp"

#include <cstdint>
#include <type_traits>

namespace strix::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerPass = 8;  // x rows accumulated together per W pass
// M > 8 (several slots' batched verifies below kWmmaMinTokens): 16 rows a pass, so 9-16 rows read W once.
constexpr int kWideRowsPerPass = 16;
constexpr int kChunk = 32;       // codes per lane per load (16 bytes)
constexpr int64_t kMaxN = 0x7fffffff;
constexpr int64_t kMaxM = 65535ll * kRowsPerPass;
constexpr int64_t kMaxK = 1 << 24;

__device__ inline float bf16_bits_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ inline void store(float *p, int64_t i, float v) { p[i] = v; }
__device__ inline void store(uint16_t *p, int64_t i, float v) { p[i] = f32_to_bf16_bits(v); }

// 32 consecutive activations of row `row` starting at k, as FP32.
__device__ inline void load_x32(const float *x, int64_t off, float (&v)[kChunk]) {
    const float4 *p = reinterpret_cast<const float4 *>(x + off);
#pragma unroll
    for (int i = 0; i < kChunk / 4; ++i) {
        float4 f = p[i];
        v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
    }
}
__device__ inline void load_x32(const uint16_t *x, int64_t off, float (&v)[kChunk]) {
    const uint4 *p = reinterpret_cast<const uint4 *>(x + off);
#pragma unroll
    for (int i = 0; i < kChunk / 8; ++i) {
        uint4 u = p[i];
        uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * i + 2 * j] = __uint_as_float(w4[j] << 16);
            v[8 * i + 2 * j + 1] = __uint_as_float(w4[j] & 0xffff0000u);
        }
    }
}

__device__ inline void load_x8(const float *x, int64_t off, float (&v)[8]) {
    const float4 *p = reinterpret_cast<const float4 *>(x + off);
    const float4 f0 = p[0], f1 = p[1];
    v[0] = f0.x, v[1] = f0.y, v[2] = f0.z, v[3] = f0.w;
    v[4] = f1.x, v[5] = f1.y, v[6] = f1.z, v[7] = f1.w;
}

// BF16 activations: the products go through v_dot2_f32_bf16, as linear_q8_kernel (kernels/linear_q8.hip): the codes
// (0..15, exact in BF16) are converted to packed BF16 pairs once per chunk and shared by every row, x stays in its
// packed BF16 pairs, and the group sum of x is a second dot2 against (1, 1). At M = 8 the scalar form ran 2.3x its
// M = 1 time, against 1.47x for the Q8 kernel with dot2 - instruction-bound on the per-row x conversion and FMAs.
// Products are exact in FP32; only the summation order differs from the scalar form.
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
__device__ inline float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a), __builtin_bit_cast(bf16x2, b), c, false);
}
// Codes 2p and 2p+1 of a 32-code chunk (nibbles of `words`, low nibble first) as a packed BF16 pair.
__device__ inline uint32_t code_pair(const uint32_t (&words)[4], int p) {
    const uint32_t b = (words[p / 4] >> (8 * (p % 4))) & 0xFFu;
    const float lo = (float)(b & 0xFu), hi = (float)(b >> 4);
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
}
constexpr uint32_t kOnePair = 0x3F803F80u;  // BF16 (1, 1)

// One output row per KS waves of a block: wave w handles row w / KS and the
// K chunks with index = w % KS (mod KS), interleaved so the KS waves of a row
// read adjacent 512-byte runs. Partial sums meet in LDS.
// TX/TY: activation types of x and y (the same except BF16 -> F32, for outputs kept FP32 such as the router logits).
template <typename TX, typename TY, int G, int MR, bool P16 = false>
__global__ void __launch_bounds__(kThreads) linear_q4_kernel(const TX *x, const uint8_t *q, const uint16_t *scale,
                                                             const uint16_t *minv, TY *y, int64_t M, int64_t N,
                                                             int64_t K, int KS) {
    __shared__ float part[kThreads / 32][MR];  // per wave (wave32 worst case)
    const int lane = threadIdx.x % warpSize;
    const int wave = threadIdx.x / warpSize;
    const int64_t n = (int64_t)blockIdx.x * (blockDim.x / warpSize / KS) + wave / KS;
    const int ks = wave % KS;
    const int64_t m0 = (int64_t)blockIdx.y * MR;
    const int rows = (int)((M - m0) < MR ? (M - m0) : MR);

    float acc[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) acc[r] = 0.f;

    if (n < N) {  // no early return: every wave reaches the barrier below
        const int64_t p16_p = n / 16, p16_rr = n & 15, KT = K / kChunk, groups = K / G;
        const uint4 *qrow = reinterpret_cast<const uint4 *>(q + n * (K / 2));
        const uint16_t *srow = scale + n * groups;
        const uint16_t *mrow = minv + n * groups;
        auto load_w = [&](int64_t k, uint4 &packed, float &s, float &mn) {
            if constexpr (P16) {
                const int64_t c = k / kChunk, g = k / G;
                packed = reinterpret_cast<const uint4 *>(q + (p16_p * KT + c) * 256)[p16_rr];
                s = bf16_bits_to_f32(scale[(p16_p * groups + g) * 16 + p16_rr]);
                mn = bf16_bits_to_f32(minv[(p16_p * groups + g) * 16 + p16_rr]);
            } else {
                packed = qrow[k / kChunk];
                s = bf16_bits_to_f32(srow[k / G]);
                mn = bf16_bits_to_f32(mrow[k / G]);
            }
        };
        for (int64_t k = ((int64_t)ks * warpSize + lane) * kChunk; k < K; k += (int64_t)KS * warpSize * kChunk) {
            if constexpr (std::is_same_v<TX, uint16_t>) {
                if constexpr (MR <= 11) {
                    uint4 u0[MR], u1[MR], u2[MR], u3[MR];
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        if (r < rows) {
                            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m0 + r) * K + k);
                            u0[r] = xp[0];
                            u1[r] = xp[1];
                            u2[r] = xp[2];
                            u3[r] = xp[3];
                        }
                    }

                    uint4 packed;
                    float s, mn;
                    load_w(k, packed, s, mn);
                    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

                    uint32_t cp[kChunk / 2];
#pragma unroll
                    for (int p = 0; p < kChunk / 2; ++p) cp[p] = code_pair(words, p);

#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        if (r < rows) {
                            const uint32_t xw0[4] = {u0[r].x, u0[r].y, u0[r].z, u0[r].w};
                            const uint32_t xw1[4] = {u1[r].x, u1[r].y, u1[r].z, u1[r].w};
                            const uint32_t xw2[4] = {u2[r].x, u2[r].y, u2[r].z, u2[r].w};
                            const uint32_t xw3[4] = {u3[r].x, u3[r].y, u3[r].z, u3[r].w};
                            float dot = 0.f, xsum = 0.f;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                dot = dot2(xw0[j], cp[j], dot);
                                xsum = dot2(xw0[j], kOnePair, xsum);
                            }
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                dot = dot2(xw1[j], cp[4 + j], dot);
                                xsum = dot2(xw1[j], kOnePair, xsum);
                            }
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                dot = dot2(xw2[j], cp[8 + j], dot);
                                xsum = dot2(xw2[j], kOnePair, xsum);
                            }
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                dot = dot2(xw3[j], cp[12 + j], dot);
                                xsum = dot2(xw3[j], kOnePair, xsum);
                            }
                            acc[r] = fmaf(s, dot, fmaf(mn, xsum, acc[r]));
                        }
                    }
                } else {
                    uint4 packed;
                    float s, mn;
                    load_w(k, packed, s, mn);
                    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

                    uint32_t cp[kChunk / 2];
#pragma unroll
                    for (int p = 0; p < kChunk / 2; ++p) cp[p] = code_pair(words, p);

#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        if (r < rows) {
                            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m0 + r) * K + k);
                            const uint4 u0_val = xp[0];
                            const uint4 u1_val = xp[1];
                            const uint4 u2_val = xp[2];
                            const uint4 u3_val = xp[3];
                            const uint32_t xw0[4] = {u0_val.x, u0_val.y, u0_val.z, u0_val.w};
                            const uint32_t xw1[4] = {u1_val.x, u1_val.y, u1_val.z, u1_val.w};
                            const uint32_t xw2[4] = {u2_val.x, u2_val.y, u2_val.z, u2_val.w};
                            const uint32_t xw3[4] = {u3_val.x, u3_val.y, u3_val.z, u3_val.w};
                            float dot = 0.f, xsum = 0.f;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                dot = dot2(xw0[j], cp[j], dot);
                                xsum = dot2(xw0[j], kOnePair, xsum);
                            }
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                dot = dot2(xw1[j], cp[4 + j], dot);
                                xsum = dot2(xw1[j], kOnePair, xsum);
                            }
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                dot = dot2(xw2[j], cp[8 + j], dot);
                                xsum = dot2(xw2[j], kOnePair, xsum);
                            }
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                dot = dot2(xw3[j], cp[12 + j], dot);
                                xsum = dot2(xw3[j], kOnePair, xsum);
                            }
                            acc[r] = fmaf(s, dot, fmaf(mn, xsum, acc[r]));
                        }
                    }
                }
                continue;
            }

            uint4 packed;
            float s, mn;
            load_w(k, packed, s, mn);
            const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

#pragma nounroll
            for (int r = 0; r < MR; ++r) {
                if (r < rows) {
                    float xv[kChunk];
                    load_x32(x, (m0 + r) * K + k, xv);
                    float dot = 0.f, xsum = 0.f;
#pragma unroll
                    for (int i = 0; i < kChunk; ++i) {
                        dot = fmaf(xv[i], (float)((words[i / 8] >> (4 * (i % 8))) & 0xFu), dot);
                        xsum += xv[i];
                    }
                    acc[r] = fmaf(s, dot, fmaf(mn, xsum, acc[r]));
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MR; ++r)
        for (int off = warpSize / 2; off > 0; off >>= 1) acc[r] += __shfl_xor(acc[r], off);
    if (KS == 1) {
        if (lane == 0 && n < N)
            for (int r = 0; r < rows; ++r) store(y, (m0 + r) * N + n, acc[r]);
        return;
    }
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < MR; ++r) part[wave][r] = acc[r];
    __syncthreads();
    if (lane == 0 && ks == 0 && n < N)
        for (int r = 0; r < rows; ++r) {
            float v = 0.f;
            for (int i = 0; i < KS; ++i) v += part[wave + i][r];
            store(y, (m0 + r) * N + n, v);
        }
}

// Expert kernels (MoE): the weight is E experts stacked as one [E*N, K] Q4
// matrix, so expert e's rows are e*N .. e*N+N-1. Expert ids come from the
// device (router output); a bad id sets err (first one wins) and poisons its
// outputs with NaN instead of reading out of bounds.
__device__ inline bool expert_id_ok(int32_t id, int64_t E, uint32_t *err, int64_t slot) {
    if (id >= 0 && id < E) return true;
    if (atomicCAS(err, 0u, 1u) == 0u) {
        err[1] = (uint32_t)id;
        err[2] = (uint32_t)slot;
    }
    return false;
}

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
    return (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xffff0000u);
}

// Lane partial of dot(W row, x) over the chunks c = ks*warp + lane (mod
// KS*warp) of chunk range [0, chunks); chunk c covers codes 32c..32c+31.
// HB: the row's high-bit plane (kernels/qsplit.hpp) - 0 for Q4, 1 for Q5.
// P16 (HB == 1 only): Q5 Panel16 layout ([N/16][K/32][256B lo | 64B hi], scales/mins [N/16][K/G][16]).
template <typename T, int G, int HB = 0, bool P16 = false>
__device__ inline float q4_row_partial(const uint8_t *qrow, const uint16_t *srow, const uint16_t *mrow, const T *xrow,
                                       int64_t chunks, int ks, int KS, int lane, int64_t K = 0, int64_t row = 0) {
    static_assert(!P16 || HB == 0 || HB == 1, "Panel16 only for Q4/Q5");
    constexpr int64_t kTileBytes = HB ? 320 : 256;
    const int64_t groups = K / G, p = row / 16, rr = row & 15;
    float acc = 0.f;
    for (int64_t c = (int64_t)ks * warpSize + lane; c < chunks; c += (int64_t)KS * warpSize) {
        uint4 packed;
        uint32_t hi_p16 = 0;
        float s, mn;
        if constexpr (P16) {
            const uint8_t *tp = qrow + (p * chunks + c) * kTileBytes;
            packed = reinterpret_cast<const uint4 *>(tp)[rr];
            if constexpr (HB == 1) hi_p16 = *reinterpret_cast<const uint32_t *>(tp + 256 + rr * 4);
            s = bf16_bits_to_f32(srow[(p * groups + c * kChunk / G) * 16 + rr]);
            mn = bf16_bits_to_f32(mrow[(p * groups + c * kChunk / G) * 16 + rr]);
        } else {
            packed = reinterpret_cast<const uint4 *>(qrow)[c];
            s = bf16_bits_to_f32(srow[c * kChunk / G]);
            mn = bf16_bits_to_f32(mrow[c * kChunk / G]);
        }
        uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
        const QHigh32<HB> hb = P16 ? QHigh32<HB>{hi_p16} : QHigh32<HB>::load(qrow, K, c * kChunk);
        float dot = 0.f, xsum = 0.f;
        if constexpr (std::is_same_v<T, uint16_t>) {
            const uint4 *xp = reinterpret_cast<const uint4 *>(xrow + c * kChunk);
#pragma unroll
            for (int g8 = 0; g8 < 4; ++g8) {
                const uint4 xu = xp[g8];
                const uint32_t xw[4] = {xu.x, xu.y, xu.z, xu.w};
                const uint32_t wi = words[g8];
#pragma unroll
                for (int pp = 0; pp < 4; ++pp) {
                    dot = dot2(xw[pp], code_pair_q45<HB>(wi, hb.w, g8, pp), dot);
                    xsum = dot2(xw[pp], kOnePair, xsum);
                }
            }
        } else {
            float xv[kChunk];
            load_x32(xrow, c * kChunk, xv);
#pragma unroll
            for (int i = 0; i < kChunk; ++i) {
                dot = fmaf(xv[i], (float)(((words[i / 8] >> (4 * (i % 8))) & 0xFu) | hb.at(i)), dot);
                xsum += xv[i];
            }
        }
        acc = fmaf(s, dot, fmaf(mn, xsum, acc));
    }
    return acc;
}

// Wave-reduce each lane's partial, then combine the KS waves of a row in
// LDS; returns the row total on lane 0 of the row's first wave (ks == 0).
__device__ inline float reduce_row(float v, float *part, int wave, int ks, int KS) {
    for (int off = warpSize / 2; off > 0; off >>= 1) v += __shfl_xor(v, off);
    if (KS == 1) return v;
    if (threadIdx.x % warpSize == 0) part[wave] = v;
    __syncthreads();
    if (ks != 0) return 0.f;
    float t = 0.f;
    for (int i = 0; i < KS; ++i) t += part[wave + i];
    return t;
}

// Gather: y[m, a, :] = x[m, :] * W[ids[m, a]]^T  (grid: rows, a, m).
template <typename T, int G, int HB, bool P16 = false>
__global__ void __launch_bounds__(kThreads)
    linear_q4_experts_gather_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                    const int32_t *ids, int64_t E, int64_t A, T *y, int64_t N, int64_t K, int KS,
                                    uint32_t *err) {
    __shared__ float part[kThreads / 32];
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, ks = wave % KS;
    const int64_t n = (int64_t)blockIdx.x * (blockDim.x / warpSize / KS) + wave / KS;
    const int64_t slot = (int64_t)blockIdx.z * A + blockIdx.y;
    const int32_t id = ids[slot];
    const bool ok = id >= 0 && id < E;
    float v = 0.f;
    if (ok && n < N) {  // no early return: every wave reaches reduce_row's barrier
        const int64_t row = (int64_t)id * N + n;
        if constexpr (P16)
            v = q4_row_partial<T, G, HB, true>(q, scale, minv, x + (int64_t)blockIdx.z * K, K / kChunk, ks, KS, lane, K,
                                               row);
        else
            v = q4_row_partial<T, G, HB>(q + row * qsplit_row_bytes<HB>(K), scale + row * (K / G), minv + row * (K / G),
                                         x + (int64_t)blockIdx.z * K, K / kChunk, ks, KS, lane, K);
    }
    v = reduce_row(v, part, wave, ks, KS);
    if (lane == 0 && ks == 0 && n < N) {
        if (!ok && n == 0) expert_id_ok(id, E, err, slot);
        store(y, slot * N + n, ok ? v : __int_as_float(0x7fc00000));
    }
}

// A value as its store and reload in dtype T would give it back (BF16: rounded to nearest even; F32: itself).
__device__ inline float as_stored(float v, const float *) { return v; }
__device__ inline float as_stored(float v, const uint16_t *) { return bf16_bits_to_f32(f32_to_bf16_bits(v)); }
__device__ inline float silu(float v) { return v / (1.0f + expf(-v)); }  // kernels/swiglu.hip's form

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
__global__ void __launch_bounds__(kThreads)
    linear_q4_experts_gather_swiglu_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                           const int32_t *ids, int64_t E, int64_t A, T *y, int64_t N, int64_t K,
                                           int KS, uint32_t *err) {
    __shared__ float part_g[kThreads / 32], part_u[kThreads / 32];
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, ks = wave % KS;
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
        const float g = as_stored(vg, y), u = as_stored(vu, y);
        const float hv = as_stored(silu(g), y) * u;  // BF16: bf16(bf16(silu(g)) * u), as swiglu_bf16
        store(y, slot * I + j, ok ? hv : __int_as_float(0x7fc00000));
    }
}

// Combine: y[m, :] = sum_a coef[m, a] * h[m, a, :] * W[ids[m, a]]^T - one
// output row is a single A*K-long reduction; lanes walk its chunks flattened
// across experts in 4x8 streaming (float xv[8]) to keep VGPR <= 64.
// Co-schedules tokens on blockIdx.x (m = blockIdx.x, col_blk = blockIdx.y) for L2/MALL reuse,
// caches ids/coef in LDS, and eliminates integer division/modulo from the K loop.
template <typename T, int G, int HB, bool P16 = false>
__global__ void __launch_bounds__(kThreads)
    linear_q4_experts_combine_kernel(const T *h, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                     const int32_t *ids, const float *coef, int64_t E, int64_t A, T *y, int64_t N,
                                     int64_t K, int KS, uint32_t *err) {
    static_assert(!P16 || HB == 0 || HB == 1, "Panel16 only for Q4/Q5");
    constexpr int64_t kTileBytes = HB ? 320 : 256;
    __shared__ float part[kThreads / 32];
    __shared__ int32_t s_ids[64];
    __shared__ float s_coef[64];
    __shared__ int s_bad;
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, ks = wave % KS;
    const int64_t m = blockIdx.x;
    const int64_t n = (int64_t)blockIdx.y * (blockDim.x / warpSize / KS) + wave / KS;
    const uint32_t kc = (uint32_t)(K / kChunk);  // chunks per expert row (32-bit: A*kc < 2^32, checked on launch)
    const int64_t groups = K / G;
    if (threadIdx.x == 0) s_bad = 0;
    __syncthreads();
    if (threadIdx.x < A) {
        const int32_t id = ids[m * A + threadIdx.x];
        s_ids[threadIdx.x] = id;
        s_coef[threadIdx.x] = coef[m * A + threadIdx.x];
        if (id < 0 || id >= E) atomicExch(&s_bad, 1);
    }
    __syncthreads();
    const bool ok = (s_bad == 0);
    float acc = 0.f;
    if (ok && n < N) {
        const uint32_t c0 = (uint32_t)(ks * warpSize + lane);
        const uint32_t step = (uint32_t)(KS * warpSize);
        const uint32_t total_c = (uint32_t)A * kc;
        uint32_t a = c0 / kc, cc = c0 % kc;
        const uint32_t step_a = step / kc, step_cc = step % kc;
        for (uint32_t c = c0; c < total_c; c += step) {
            const int64_t row = (int64_t)s_ids[a] * N + n;
            uint4 packed;
            uint32_t hi_p16 = 0;
            float s, mn;
            const uint8_t *qrow = nullptr;
            if constexpr (P16) {
                const int64_t p = row / 16, rr = row & 15;
                const uint8_t *tp = q + (p * kc + cc) * kTileBytes;
                packed = reinterpret_cast<const uint4 *>(tp)[rr];
                if constexpr (HB == 1) hi_p16 = *reinterpret_cast<const uint32_t *>(tp + 256 + rr * 4);
                s = bf16_bits_to_f32(scale[(p * groups + (int64_t)cc * kChunk / G) * 16 + rr]);
                mn = bf16_bits_to_f32(minv[(p * groups + (int64_t)cc * kChunk / G) * 16 + rr]);
            } else {
                qrow = q + row * qsplit_row_bytes<HB>(K);
                packed = reinterpret_cast<const uint4 *>(qrow)[cc];
                s = bf16_bits_to_f32(scale[row * groups + (int64_t)cc * kChunk / G]);
                mn = bf16_bits_to_f32(minv[row * groups + (int64_t)cc * kChunk / G]);
            }
            const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
            const QHigh32<HB> hb = P16 ? QHigh32<HB>{hi_p16} : QHigh32<HB>::load(qrow, K, (int64_t)cc * kChunk);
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

int device_warp_size() { return kernels::device_warp_size(kThreads); }

template <typename TX, typename TY, int MR>
void launch_mr(const TX *x, const Q4DeviceView &w, TY *y, int64_t M, int KS, hipStream_t stream) {
    int waves = kThreads / device_warp_size();
    STRIX_CHECK(KS >= 1 && waves % KS == 0, "linear_q4: split-K factor ", KS, " must divide the ", waves,
                " waves of a block");
    int64_t rows_per_block = waves / KS;
    dim3 grid((unsigned)((w.N + rows_per_block - 1) / rows_per_block), (unsigned)((M + MR - 1) / MR)),
        block(kThreads);
    auto go = [&](auto p16_c) {
        constexpr bool P16 = decltype(p16_c)::value;
        switch (w.G) {
            case 32: linear_q4_kernel<TX, TY, 32, MR, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            case 64: linear_q4_kernel<TX, TY, 64, MR, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            case 128: linear_q4_kernel<TX, TY, 128, MR, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            default: STRIX_FAIL("linear_q4: group size ", w.G, " unsupported (32, 64 or 128)");
        }
    };
    if (w.layout == WeightLayout::Panel16) go(std::true_type{});
    else go(std::false_type{});
}

// Split-K factor: waves per output row. One wave per row leaves long-K
// shapes with few, long waves and an underfilled last round on the GPU;
// splitting so each wave covers ~2048 codes measured best across the bench
// shapes, while short K loses to the LDS reduction.
int split_k(int64_t K) {
    int ks = 1;
    while (ks < 8 && K / (2048 * (ks * 2)) >= 1) ks *= 2;
    return ks;
}

template <typename TX, typename TY>
void launch(const TX *x, const Q4DeviceView &w, TY *y, int64_t M, hipStream_t stream) {
    // Rows of x per weight pass: as many as there are, up to kRowsPerPass - fewer accumulators for short M
    // (MTP verify, M = 2-5) keep the occupancy of the M = 1 kernel.
    // Exact short-M unrolling for MTP speculative verify and batched verification (M = 1-11)
    if (M == 1) launch_mr<TX, TY, 1>(x, w, y, M, split_k(w.K), stream);
    else if (M == 2) launch_mr<TX, TY, 2>(x, w, y, M, split_k(w.K), stream);
    else if (M == 3) launch_mr<TX, TY, 3>(x, w, y, M, split_k(w.K), stream);
    else if (M == 4) launch_mr<TX, TY, 4>(x, w, y, M, split_k(w.K), stream);
    else if (M == 5) launch_mr<TX, TY, 5>(x, w, y, M, split_k(w.K), stream);
    else if (M == 6) launch_mr<TX, TY, 6>(x, w, y, M, split_k(w.K), stream);
    else if (M == 7) launch_mr<TX, TY, 7>(x, w, y, M, split_k(w.K), stream);
    else if (M == 8) launch_mr<TX, TY, 8>(x, w, y, M, split_k(w.K), stream);
    else if (M == 9) launch_mr<TX, TY, 9>(x, w, y, M, split_k(w.K), stream);
    else if (M == 10) launch_mr<TX, TY, 10>(x, w, y, M, split_k(w.K), stream);
    else if (M == 11) launch_mr<TX, TY, 11>(x, w, y, M, split_k(w.K), stream);
    else launch_mr<TX, TY, kWideRowsPerPass>(x, w, y, M, split_k(w.K), stream);
}

template <typename T, int HB, bool P16 = false>
void launch_experts(const T *x, const Q4DeviceView &w, int64_t E, const int32_t *ids, const float *coef, int64_t M,
                    int64_t A, T *y, uint32_t *err, hipStream_t stream, bool swiglu) {
    const int64_t N = w.N / E;
    const bool combine = coef != nullptr;
    // Split by the contiguous row length (K), as for the dense kernel: combine's
    // A*K reduction is already A separate rows, and splitting it further
    // measured slower (2560x640 x10: 85% unsplit, 78% at 2 waves, 64% at 8).
    const int KS = split_k(w.K);
    const int waves = kThreads / device_warp_size();
    STRIX_CHECK(waves % KS == 0, "linear_q4 experts: split-K factor ", KS, " must divide the ", waves, " waves");
    const int64_t rows_per_block = waves / KS;
    // combine walks its A*K reduction as one 32-bit chunk index (the kernel's kc) and caches ids/coef in LDS[64].
    STRIX_CHECK(!combine || A <= 64, "linear_q4 experts combine: A = ", A, " exceeds LDS cache 64");
    STRIX_CHECK(!combine || A * (w.K / kChunk) <= (int64_t)UINT32_MAX, "linear_q4 experts combine: A = ", A,
                " x K / ", kChunk, " = ", A * (w.K / kChunk), " chunks, expected < 2^32 (a 32-bit index)");
    const int64_t out_rows = swiglu ? N / 2 : N;  // swiglu: a wave per (gate, up) row pair
    const unsigned bx = (unsigned)((out_rows + rows_per_block - 1) / rows_per_block);
    dim3 block(kThreads);
#define STRIX_Q4_EXPERTS(G)                                                                                              \
    if (swiglu)                                                                                                          \
        linear_q4_experts_gather_swiglu_kernel<T, G, HB, P16><<<dim3(bx, (unsigned)A, (unsigned)M), block, 0, stream>>>( \
            x, w.q, w.scale, w.minv, ids, E, A, y, N, w.K, KS, err);                                                     \
    else if (combine)                                                                                                    \
        linear_q4_experts_combine_kernel<T, G, HB, P16><<<dim3((unsigned)M, bx), block, 0, stream>>>(                    \
            x, w.q, w.scale, w.minv, ids, coef, E, A, y, N, w.K, KS, err);                                               \
    else                                                                                                                 \
        linear_q4_experts_gather_kernel<T, G, HB, P16><<<dim3(bx, (unsigned)A, (unsigned)M), block, 0, stream>>>(        \
            x, w.q, w.scale, w.minv, ids, E, A, y, N, w.K, KS, err);
    switch (w.G) {
        case 32: STRIX_Q4_EXPERTS(32) break;
        case 64: STRIX_Q4_EXPERTS(64) break;
        case 128: STRIX_Q4_EXPERTS(128) break;
        default: STRIX_FAIL("linear_q4 experts: group size ", w.G, " unsupported (32, 64 or 128)");
    }
#undef STRIX_Q4_EXPERTS
}

void check_weight_view(const char *fn, const Q4DeviceView &w) {
    STRIX_CHECK(w.q != nullptr && w.scale != nullptr && w.minv != nullptr, fn, ": null weight pointer (q=",
                (const void *)w.q, ", scale=", w.scale, ", min=", w.minv, ")");
    STRIX_CHECK(w.G == 32 || w.G == 64 || w.G == 128, fn, ": group size ", w.G, " unsupported (32, 64 or 128)");
    STRIX_CHECK(w.N >= 1 && w.N <= kMaxN, fn, ": N = ", w.N, ", expected 1..", kMaxN);
    STRIX_CHECK(w.K >= w.G && w.K <= kMaxK && w.K % w.G == 0, fn, ": K = ", w.K,
                " must be a positive multiple of group size ", w.G, " and <= ", kMaxK);
    STRIX_CHECK(reinterpret_cast<uintptr_t>(w.q) % 16 == 0, fn, ": code array ", (const void *)w.q,
                " must be 16-byte aligned for vector loads");
}

void check_no_overlap(const char *fn, const void *in, int64_t in_bytes, const void *out, int64_t out_bytes) {
    auto ib = reinterpret_cast<uintptr_t>(in), ob = reinterpret_cast<uintptr_t>(out);
    STRIX_CHECK(ob + (uintptr_t)out_bytes <= ib || ib + (uintptr_t)in_bytes <= ob, fn, ": output [", out, ", +",
                out_bytes, " B) overlaps input [", in, ", +", in_bytes, " B)");
}

// hb: the rows' high-bit plane (kernels/qsplit.hpp) - 0 for Q4, 1 for Q5 (w then holds a Q5 view's pointers and
// shape: the same fields).
// swiglu (gathers only): W holds [gate | up] rows per expert and y gets h = silu(gate) * up, [M, A, N/2].
void linear_q4_experts(const char *fn, const void *x, const Q4DeviceView &w, int64_t E, const int32_t *ids,
                       const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err, hipStream_t stream,
                       int hb = 0, bool swiglu = false, bool p16 = false) {
    STRIX_CHECK(x != nullptr && y != nullptr && ids != nullptr && err != nullptr, fn, ": null pointer (x=", x,
                ", y=", y, ", ids=", (const void *)ids, ", err=", (const void *)err, ")");
    check_weight_view(fn, w);
    STRIX_CHECK(hb == 0 || hb == 1, fn, ": high bits ", hb, ", expected 0 (Q4) or 1 (Q5)");
    STRIX_CHECK(hb == 0 || w.K % 128 == 0, fn, ": Q5 K = ", w.K, " is not a multiple of 128 (the layout's)");
    STRIX_CHECK(E >= 1 && w.N % E == 0, fn, ": weight has ", w.N, " rows, not a multiple of E = ", E, " experts");
    STRIX_CHECK(!p16 || ((hb == 0 || hb == 1) && (w.N / E) % 16 == 0), fn,
                ": Panel16 requires Q4/Q5 and (N/E) % 16 == 0");
    STRIX_CHECK(M >= 1 && M <= 65535, fn, ": M (tokens) = ", M, ", expected 1..65535");
    STRIX_CHECK(A >= 1 && A <= 64 && A <= E, fn, ": A (active experts per token) = ", A, ", expected 1..min(64, E=",
                E, ")");
    STRIX_CHECK(reinterpret_cast<uintptr_t>(x) % 16 == 0, fn, ": input ", x, " must be 16-byte aligned");
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    const int64_t es = act == Act::F32 ? 4 : 2, N = w.N / E;
    const bool combine = coef != nullptr;
    STRIX_CHECK(!(swiglu && combine), fn, ": the SwiGLU epilogue is for gathers only");
    STRIX_CHECK(!swiglu || N % 2 == 0, fn, ": SwiGLU gather needs an even row count per expert ([gate | up]), got ",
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
    STRIX_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " M=", M, " A=", A, " E=", E, " N=", N, " K=", w.K, " G=", w.G,
                           swiglu ? " swiglu" : "");
}

}  // namespace

void linear_q4(const void *x, const Q4DeviceView &w, void *y, int64_t M, Act act, hipStream_t stream) {
    linear_q4(x, w, y, M, act, act, stream);
}

void linear_q4(const void *x, const Q4DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    STRIX_CHECK(x != nullptr && y != nullptr && w.q != nullptr && w.scale != nullptr && w.minv != nullptr,
                "linear_q4: null pointer (x=", x, ", y=", y, ", q=", (const void *)w.q, ", scale=", w.scale,
                ", min=", w.minv, ")");
    STRIX_CHECK(w.G == 32 || w.G == 64 || w.G == 128, "linear_q4: group size ", w.G, " unsupported (32, 64 or 128)");
    STRIX_CHECK(M >= 1 && M <= kMaxM, "linear_q4: M (rows of x) = ", M, ", expected 1..", kMaxM);
    STRIX_CHECK(w.N >= 1 && w.N <= kMaxN, "linear_q4: N = ", w.N, ", expected 1..", kMaxN);
    STRIX_CHECK(w.K >= w.G && w.K <= kMaxK && w.K % w.G == 0, "linear_q4: K = ", w.K,
                " must be a positive multiple of group size ", w.G, " and <= ", kMaxK);
    STRIX_CHECK(reinterpret_cast<uintptr_t>(w.q) % 16 == 0, "linear_q4: code array ", (const void *)w.q,
                " must be 16-byte aligned for vector loads");
    STRIX_CHECK(reinterpret_cast<uintptr_t>(x) % 16 == 0, "linear_q4: x ", x, " must be 16-byte aligned for vector loads");
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, "linear_q4: unsupported activation dtype ", (int)act);
    STRIX_CHECK(out_act == act || (act == Act::BF16 && out_act == Act::F32), "linear_q4: output dtype ",
                act_name(out_act), " with input ", act_name(act), " unsupported (same dtype, or BF16 -> F32)");
    const size_t es = act == Act::F32 ? 4 : 2, oes = out_act == Act::F32 ? 4 : 2;
    auto xb = reinterpret_cast<uintptr_t>(x), yb = reinterpret_cast<uintptr_t>(y);
    uintptr_t xe = xb + (uintptr_t)(M * w.K) * es, ye = yb + (uintptr_t)(M * w.N) * oes;
    STRIX_CHECK(ye <= xb || xe <= yb, "linear_q4: output y [", y, ", +", M * w.N * (int64_t)oes,
                " B) overlaps input x [", x, ", +", M * w.K * (int64_t)es, " B)");

    if (act == Act::F32) launch(static_cast<const float *>(x), w, static_cast<float *>(y), M, stream);
    else if (out_act == Act::F32) launch(static_cast<const uint16_t *>(x), w, static_cast<float *>(y), M, stream);
    else launch(static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(y), M, stream);
    STRIX_HIP_CHECK_LAUNCH("linear_q4 ", act_name(act), "->", act_name(out_act), " M=", M, " N=", w.N, " K=", w.K,
                           " G=", w.G);
}

}  // namespace strix::kernels

namespace strix::kernels {

void linear_q4_experts_gather(const void *x, const Q4DeviceView &w, int64_t E, const int32_t *ids, int64_t M,
                              int64_t A, void *y, Act act, uint32_t *err, hipStream_t stream) {
    linear_q4_experts("linear_q4_experts_gather", x, w, E, ids, nullptr, M, A, y, act, err, stream, 0, false,
                      w.layout == WeightLayout::Panel16);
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
    STRIX_CHECK(coef != nullptr, "linear_q4_experts_combine: null coef");
    linear_q4_experts("linear_q4_experts_combine", h, w, E, ids, coef, M, A, y, act, err, stream, 0, false,
                      w.layout == WeightLayout::Panel16);
}

void linear_q5_experts_gather(const void *x, const Q5DeviceView &w, int64_t E, const int32_t *ids, int64_t M,
                              int64_t A, void *y, Act act, uint32_t *err, hipStream_t stream) {
    linear_q4_experts("linear_q5_experts_gather", x, {w.q, w.scale, w.minv, w.N, w.K, w.G}, E, ids, nullptr, M, A, y,
                      act, err, stream, 1, false, w.layout == Q5Layout::Panel16);
}

void linear_q5_experts_combine(const void *h, const Q5DeviceView &w, int64_t E, const int32_t *ids,
                               const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err,
                               hipStream_t stream) {
    STRIX_CHECK(coef != nullptr, "linear_q5_experts_combine: null coef");
    linear_q4_experts("linear_q5_experts_combine", h, {w.q, w.scale, w.minv, w.N, w.K, w.G}, E, ids, coef, M, A, y,
                      act, err, stream, 1, false, w.layout == Q5Layout::Panel16);
}

void check_expert_error(const uint32_t *err, const char *what) {
    STRIX_CHECK(err != nullptr, "check_expert_error(", what, "): null err");
    uint32_t e[3];
    STRIX_HIP_CHECK(hipMemcpy(e, err, sizeof(e), hipMemcpyDeviceToHost), "reading expert error word for ", what);
    report_expert_error(e, what);
}

void report_expert_error(const uint32_t e[3], const char *what) {
    STRIX_CHECK(e[0] == 0, what, ": expert id ", (int32_t)e[1], " at slot ", e[2],
                " (token * A + a) is out of range; outputs for that token are NaN");
}

}  // namespace strix::kernels
