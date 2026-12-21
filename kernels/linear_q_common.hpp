#pragma once

// Shared dense quantized GEMV kernels and launch helpers for Q4, Q5, Q6, and Q8.
// Preserves exact per-format arithmetic (kChunk, kTwoPhaseFma, split_k) for 0-ULP Bit-Identity.

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/qsplit.hpp"
#include "kernels/types.hpp"

#include <cstdint>
#include <type_traits>

namespace faf::kernels {

constexpr int kDenseQThreads = 256;
constexpr int kDenseQRowsPerPass = 8;
constexpr int kDenseQWideRowsPerPass = 16;
constexpr int64_t kDenseQMaxN = 0x7fffffff;
constexpr int64_t kDenseQMaxM = 65535ll * kDenseQRowsPerPass;
constexpr int64_t kDenseQMaxK = 1 << 24;

template <int Bits> struct QuantTraits;

template <> struct QuantTraits<4> {
    static constexpr int kChunk = 32;
    static constexpr int64_t kKAlign = 32;
    static constexpr bool kTwoPhaseFma = false;
    static constexpr int kMaxUnrollM = 11;

    struct HighBits {};

    template <int G, bool P16>
    __device__ static inline void load_w(const uint8_t *q, const uint16_t *scale, const uint16_t *minv, int64_t n,
                                         int64_t K, int64_t k, uint4 &lo, HighBits &, float &s, float &mn) {
        const int64_t c = k / kChunk, groups = K / G;
        if constexpr (P16) {
            const int64_t p = n / 16, rr = n & 15, chunks = K / kChunk;
            const uint8_t *tp = q + (p * chunks + c) * 256;
            lo = reinterpret_cast<const uint4 *>(tp)[rr];
            s = bf16_bits_to_f32(scale[(p * groups + k / G) * 16 + rr]);
            mn = bf16_bits_to_f32(minv[(p * groups + k / G) * 16 + rr]);
        } else {
            const uint8_t *row = q + n * (K / 2);
            lo = reinterpret_cast<const uint4 *>(row)[c];
            s = bf16_bits_to_f32(scale[n * groups + k / G]);
            mn = bf16_bits_to_f32(minv[n * groups + k / G]);
        }
    }

    __device__ static inline uint32_t code_pair(const uint32_t (&words)[4], const HighBits &, int p) {
        const uint32_t b = (words[p / 4] >> (8 * (p % 4))) & 0xFFu;
        const float lo = (float)(b & 0xFu), hi = (float)(b >> 4);
        return pack_bf16_pair_exact(lo, hi);
    }

    __device__ static inline uint32_t code_at(const uint32_t (&words)[4], const HighBits &, int i) {
        return (words[i / 8] >> (4 * (i % 8))) & 0xFu;
    }
};

template <> struct QuantTraits<5> {
    static constexpr int kChunk = 32;
    static constexpr int64_t kKAlign = 128;
    static constexpr bool kTwoPhaseFma = true;
    static constexpr int kMaxUnrollM = 11;

    struct HighBits {
        uint32_t w;
    };

    template <int G, bool P16>
    __device__ static inline void load_w(const uint8_t *q, const uint16_t *scale, const uint16_t *minv, int64_t n,
                                         int64_t K, int64_t k, uint4 &lo, HighBits &hb, float &s, float &mn) {
        const int64_t c = k / kChunk, groups = K / G;
        if constexpr (P16) {
            const int64_t p = n / 16, rr = n & 15, chunks = K / kChunk;
            const uint8_t *tp = q + (p * chunks + c) * 320;
            lo = reinterpret_cast<const uint4 *>(tp)[rr];
            hb.w = reinterpret_cast<const uint32_t *>(tp + 256)[rr];
            s = bf16_bits_to_f32(scale[(p * groups + k / G) * 16 + rr]);
            mn = bf16_bits_to_f32(minv[(p * groups + k / G) * 16 + rr]);
        } else {
            const uint8_t *row = q + n * (K / 2 + K / 8);
            lo = reinterpret_cast<const uint4 *>(row)[c];
            hb.w = *reinterpret_cast<const uint32_t *>(row + K / 2 + k / 8);
            s = bf16_bits_to_f32(scale[n * groups + k / G]);
            mn = bf16_bits_to_f32(minv[n * groups + k / G]);
        }
    }

    __device__ static inline uint32_t code_pair(const uint32_t (&words)[4], const HighBits &hb, int p) {
        const uint32_t b = (words[p / 4] >> (8 * (p % 4))) & 0xFFu;
        const uint32_t hn = (hb.w >> (2 * p)) & 0x3u;
        const float c0 = (float)((b & 0xFu) | ((hn & 1u) << 4));
        const float c1 = (float)((b >> 4) | ((hn >> 1) << 4));
        return pack_bf16_pair_exact(c0, c1);
    }

    __device__ static inline uint32_t code_at(const uint32_t (&words)[4], const HighBits &hb, int i) {
        return ((words[i / 8] >> (4 * (i % 8))) & 0xFu) | (((hb.w >> i) & 1u) << 4);
    }
};

template <> struct QuantTraits<6> {
    static constexpr int kChunk = 32;
    static constexpr int64_t kKAlign = 64;
    static constexpr bool kTwoPhaseFma = true;
    static constexpr int kMaxUnrollM = 9;

    struct HighBits {
        uint32_t w[2];
    };

    template <int G, bool P16>
    __device__ static inline void load_w(const uint8_t *q, const uint16_t *scale, const uint16_t *minv, int64_t n,
                                         int64_t K, int64_t k, uint4 &lo, HighBits &hb, float &s, float &mn) {
        const int64_t c = k / kChunk, groups = K / G;
        if constexpr (P16) {
            const int64_t p = n / 16, rr = n & 15, chunks = K / kChunk;
            const uint8_t *tp = q + (p * chunks + c) * 384;
            lo = reinterpret_cast<const uint4 *>(tp)[rr];
            const uint2 v = reinterpret_cast<const uint2 *>(tp + 256)[rr];
            hb.w[0] = v.x;
            hb.w[1] = v.y;
            s = bf16_bits_to_f32(scale[(p * groups + k / G) * 16 + rr]);
            mn = bf16_bits_to_f32(minv[(p * groups + k / G) * 16 + rr]);
        } else {
            const uint8_t *row = q + n * (K / 2 + K / 4);
            lo = reinterpret_cast<const uint4 *>(row)[c];
            const uint2 v = *reinterpret_cast<const uint2 *>(row + K / 2 + k / 4);
            hb.w[0] = v.x;
            hb.w[1] = v.y;
            s = bf16_bits_to_f32(scale[n * groups + k / G]);
            mn = bf16_bits_to_f32(minv[n * groups + k / G]);
        }
    }

    __device__ static inline uint32_t code_pair(const uint32_t (&words)[4], const HighBits &hb, int p) {
        const uint32_t b = (words[p / 4] >> (8 * (p % 4))) & 0xFFu;
        const uint32_t hw = (p < 8) ? hb.w[0] : hb.w[1];
        const uint32_t hn = (hw >> (4 * (p % 8))) & 0xFu;
        const float c0 = (float)((b & 0xFu) | ((hn & 0x3u) << 4));
        const float c1 = (float)((b >> 4) | ((hn >> 2) << 4));
        return pack_bf16_pair_exact(c0, c1);
    }

    __device__ static inline uint32_t code_at(const uint32_t (&words)[4], const HighBits &hb, int i) {
        const uint32_t lo_nib = (words[i / 8] >> (4 * (i % 8))) & 0xFu;
        const uint32_t hi_2b = (hb.w[i / 16] >> (2 * (i % 16))) & 0x3u;
        return lo_nib | (hi_2b << 4);
    }
};

template <> struct QuantTraits<8> {
    static constexpr int kChunk = 16;
    static constexpr int64_t kKAlign = 16;
    static constexpr bool kTwoPhaseFma = false;
    static constexpr int kMaxUnrollM = 11;

    struct HighBits {};

    template <int G, bool P16>
    __device__ static inline void load_w(const uint8_t *q, const uint16_t *scale, const uint16_t *minv, int64_t n,
                                         int64_t K, int64_t k, uint4 &lo, HighBits &, float &s, float &mn) {
        const int64_t c = k / kChunk, groups = K / G;
        if constexpr (P16) {
            const int64_t p = n / 16, rr = n & 15, chunks = K / kChunk;
            const uint8_t *tp = q + (p * chunks + c) * 256;
            lo = reinterpret_cast<const uint4 *>(tp)[rr];
            s = bf16_bits_to_f32(scale[(p * groups + k / G) * 16 + rr]);
            mn = bf16_bits_to_f32(minv[(p * groups + k / G) * 16 + rr]);
        } else {
            lo = reinterpret_cast<const uint4 *>(q + n * K)[c];
            s = bf16_bits_to_f32(scale[n * groups + k / G]);
            mn = bf16_bits_to_f32(minv[n * groups + k / G]);
        }
    }

    __device__ static inline uint32_t code_pair(const uint32_t (&words)[4], const HighBits &, int p) {
        const uint32_t w = words[p / 2], sh = 16 * (p % 2);
        const float lo = (float)((w >> sh) & 0xFFu), hi = (float)((w >> (sh + 8)) & 0xFFu);
        return pack_bf16_pair_exact(lo, hi);
    }

    __device__ static inline uint32_t code_at(const uint32_t (&words)[4], const HighBits &, int i) {
        return (words[i / 4] >> (8 * (i % 4))) & 0xFFu;
    }
};

template <int Bits, typename TX, typename TY, int G, int MR, bool P16 = false>
__global__ void __launch_bounds__(kDenseQThreads)
    linear_q_dense_kernel(const TX *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, TY *y, int64_t M,
                          int64_t N, int64_t K, int KS) {
    using Traits = QuantTraits<Bits>;
    constexpr int kChunk = Traits::kChunk;
    __shared__ float part[kDenseQThreads / 32][MR];
    const int lane = threadIdx.x % warpSize;
    const int wave = faf_uniform_i32(threadIdx.x / warpSize);
    const int64_t n = (int64_t)blockIdx.x * (blockDim.x / warpSize / KS) + wave / KS;
    const int ks = wave % KS;
    const int64_t m0 = (int64_t)blockIdx.y * MR;
    const int rows = (int)((M - m0) < MR ? (M - m0) : MR);
    float acc[MR] = {};
    if (n < N) {
        const int64_t stride = (int64_t)KS * warpSize * kChunk;
        for (int64_t k = ((int64_t)ks * warpSize + lane) * kChunk; k < K; k += stride) {
            if constexpr (std::is_same_v<TX, uint16_t>) {
                if constexpr (Traits::kTwoPhaseFma) {
                    static_assert(kChunk == 32, "two-phase FMA expects 32-code chunks");
                    uint4 lo;
                    typename Traits::HighBits hb;
                    float s, mn;
                    Traits::template load_w<G, P16>(q, scale, minv, n, K, k, lo, hb, s, mn);
                    const uint32_t words[4] = {lo.x, lo.y, lo.z, lo.w};
                    uint32_t cp[kChunk / 2];
#pragma unroll
                    for (int p = 0; p < kChunk / 2; ++p) cp[p] = Traits::code_pair(words, hb, p);

                    if constexpr (MR <= 11) {
                        {
                            uint4 u0[MR], u1[MR];
#pragma unroll
                            for (int r = 0; r < MR; ++r) {
                                if (r < rows) {
                                    const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m0 + r) * K + k);
                                    u0[r] = xp[0];
                                    u1[r] = xp[1];
                                }
                            }
#pragma unroll
                            for (int r = 0; r < MR; ++r) {
                                if (r < rows) {
                                    const uint32_t xw0[4] = {u0[r].x, u0[r].y, u0[r].z, u0[r].w};
                                    const uint32_t xw1[4] = {u1[r].x, u1[r].y, u1[r].z, u1[r].w};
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
                                    acc[r] = fmaf(s, dot, fmaf(mn, xsum, acc[r]));
                                }
                            }
                        }
                        {
                            uint4 u2[MR], u3[MR];
#pragma unroll
                            for (int r = 0; r < MR; ++r) {
                                if (r < rows) {
                                    const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m0 + r) * K + k);
                                    u2[r] = xp[2];
                                    u3[r] = xp[3];
                                }
                            }
#pragma unroll
                            for (int r = 0; r < MR; ++r) {
                                if (r < rows) {
                                    const uint32_t xw2[4] = {u2[r].x, u2[r].y, u2[r].z, u2[r].w};
                                    const uint32_t xw3[4] = {u3[r].x, u3[r].y, u3[r].z, u3[r].w};
                                    float dot = 0.f, xsum = 0.f;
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
                    } else {
#pragma unroll
                        for (int r = 0; r < MR; ++r) {
                            if (r < rows) {
                                const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m0 + r) * K + k);
                                const uint4 u0_val = xp[0], u1_val = xp[1], u2_val = xp[2], u3_val = xp[3];
                                const uint32_t xw0[4] = {u0_val.x, u0_val.y, u0_val.z, u0_val.w};
                                const uint32_t xw1[4] = {u1_val.x, u1_val.y, u1_val.z, u1_val.w};
                                const uint32_t xw2[4] = {u2_val.x, u2_val.y, u2_val.z, u2_val.w};
                                const uint32_t xw3[4] = {u3_val.x, u3_val.y, u3_val.z, u3_val.w};
                                float dot0 = 0.f, xsum0 = 0.f;
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    dot0 = dot2(xw0[j], cp[j], dot0);
                                    xsum0 = dot2(xw0[j], kOnePair, xsum0);
                                }
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    dot0 = dot2(xw1[j], cp[4 + j], dot0);
                                    xsum0 = dot2(xw1[j], kOnePair, xsum0);
                                }
                                acc[r] = fmaf(s, dot0, fmaf(mn, xsum0, acc[r]));
                                float dot1 = 0.f, xsum1 = 0.f;
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    dot1 = dot2(xw2[j], cp[8 + j], dot1);
                                    xsum1 = dot2(xw2[j], kOnePair, xsum1);
                                }
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    dot1 = dot2(xw3[j], cp[12 + j], dot1);
                                    xsum1 = dot2(xw3[j], kOnePair, xsum1);
                                }
                                acc[r] = fmaf(s, dot1, fmaf(mn, xsum1, acc[r]));
                            }
                        }
                    }
                } else {
                    if constexpr (MR <= 11) {
                        uint4 u0[MR], u1[MR];
                        uint4 u2[kChunk == 32 ? MR : 1], u3[kChunk == 32 ? MR : 1];
#pragma unroll
                        for (int r = 0; r < MR; ++r) {
                            if (r < rows) {
                                const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m0 + r) * K + k);
                                u0[r] = xp[0];
                                u1[r] = xp[1];
                                if constexpr (kChunk == 32) {
                                    u2[r] = xp[2];
                                    u3[r] = xp[3];
                                }
                            }
                        }
                        uint4 lo;
                        typename Traits::HighBits hb;
                        float s, mn;
                        Traits::template load_w<G, P16>(q, scale, minv, n, K, k, lo, hb, s, mn);
                        const uint32_t words[4] = {lo.x, lo.y, lo.z, lo.w};
                        uint32_t cp[kChunk / 2];
#pragma unroll
                        for (int p = 0; p < kChunk / 2; ++p) cp[p] = Traits::code_pair(words, hb, p);
#pragma unroll
                        for (int r = 0; r < MR; ++r) {
                            if (r < rows) {
                                float dot = 0.f, xsum = 0.f;
                                if constexpr (kChunk == 32) {
                                    const uint32_t xw[16] = {u0[r].x, u0[r].y, u0[r].z, u0[r].w, u1[r].x, u1[r].y,
                                                             u1[r].z, u1[r].w, u2[r].x, u2[r].y, u2[r].z, u2[r].w,
                                                             u3[r].x, u3[r].y, u3[r].z, u3[r].w};
#pragma unroll
                                    for (int p = 0; p < 16; ++p) {
                                        dot = dot2(xw[p], cp[p], dot);
                                        xsum = dot2(xw[p], kOnePair, xsum);
                                    }
                                } else {
                                    const uint32_t xw[8] = {u0[r].x, u0[r].y, u0[r].z, u0[r].w,
                                                            u1[r].x, u1[r].y, u1[r].z, u1[r].w};
#pragma unroll
                                    for (int p = 0; p < 8; ++p) {
                                        dot = dot2(xw[p], cp[p], dot);
                                        xsum = dot2(xw[p], kOnePair, xsum);
                                    }
                                }
                                acc[r] = fmaf(s, dot, fmaf(mn, xsum, acc[r]));
                            }
                        }
                    } else {
                        uint4 lo;
                        typename Traits::HighBits hb;
                        float s, mn;
                        Traits::template load_w<G, P16>(q, scale, minv, n, K, k, lo, hb, s, mn);
                        const uint32_t words[4] = {lo.x, lo.y, lo.z, lo.w};
                        uint32_t cp[kChunk / 2];
#pragma unroll
                        for (int p = 0; p < kChunk / 2; ++p) cp[p] = Traits::code_pair(words, hb, p);
#pragma unroll
                        for (int r = 0; r < MR; ++r) {
                            if (r < rows) {
                                const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m0 + r) * K + k);
                                float dot = 0.f, xsum = 0.f;
                                if constexpr (kChunk == 32) {
                                    const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3];
                                    const uint32_t xw[16] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w,
                                                             u2.x, u2.y, u2.z, u2.w, u3.x, u3.y, u3.z, u3.w};
#pragma unroll
                                    for (int p = 0; p < 16; ++p) {
                                        dot = dot2(xw[p], cp[p], dot);
                                        xsum = dot2(xw[p], kOnePair, xsum);
                                    }
                                } else {
                                    const uint4 u0 = xp[0], u1 = xp[1];
                                    const uint32_t xw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
                                    for (int p = 0; p < 8; ++p) {
                                        dot = dot2(xw[p], cp[p], dot);
                                        xsum = dot2(xw[p], kOnePair, xsum);
                                    }
                                }
                                acc[r] = fmaf(s, dot, fmaf(mn, xsum, acc[r]));
                            }
                        }
                    }
                }
                continue;
            }

            uint4 lo;
            typename Traits::HighBits hb;
            float s, mn;
            Traits::template load_w<G, P16>(q, scale, minv, n, K, k, lo, hb, s, mn);
            const uint32_t words[4] = {lo.x, lo.y, lo.z, lo.w};

#pragma nounroll
            for (int r = 0; r < MR; ++r) {
                if (r < rows) {
                    float xv[kChunk];
                    load_x<kChunk>(x, (m0 + r) * K + k, xv);
                    float dot = 0.f, xsum = 0.f;
#pragma unroll
                    for (int i = 0; i < kChunk; ++i) {
                        dot = fmaf(xv[i], (float)Traits::code_at(words, hb, i), dot);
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

template <int Bits, typename TY, int G, int MR, int RB, bool P16 = false>
__global__ void __launch_bounds__(kDenseQThreads)
    linear_q_dense_rw2_kernel(const uint16_t *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, TY *y,
                              int64_t M, int64_t N, int64_t K) {
    using Traits = QuantTraits<Bits>;
    constexpr int kChunk = Traits::kChunk;
    static_assert(kChunk == 32, "linear_q_dense_rw2_kernel expects 32-code chunks");
    const int lane = threadIdx.x & 31;
    const int wave = faf_uniform_i32(threadIdx.x >> 5);
    const int64_t n0 = ((int64_t)blockIdx.x * 8 + wave) * 2;
    const int64_t m0 = (int64_t)blockIdx.y * MR;
    const int rows = (int)((M - m0) < MR ? (M - m0) : MR);
    float acc[2][MR] = {};
    if (n0 < N) {
        for (int64_t k = (int64_t)lane * kChunk; k < K; k += 32 * kChunk) {
            uint32_t cp[2][16];
            float s_v[2], mn_v[2];
#pragma unroll
            for (int rw = 0; rw < 2; ++rw) {
                const int64_t n = n0 + rw;
                if (n < N) {
                    uint4 lo;
                    typename Traits::HighBits hb;
                    Traits::template load_w<G, P16>(q, scale, minv, n, K, k, lo, hb, s_v[rw], mn_v[rw]);
                    const uint32_t wd[4] = {lo.x, lo.y, lo.z, lo.w};
#pragma unroll
                    for (int p = 0; p < 16; ++p) cp[rw][p] = Traits::code_pair(wd, hb, p);
                }
            }
#pragma unroll
            for (int r0 = 0; r0 < MR; r0 += RB) {
                uint4 u0[RB], u1[RB], u2[RB], u3[RB];
#pragma unroll
                for (int ri = 0; ri < RB; ++ri) {
                    if (r0 + ri < rows) {
                        const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m0 + r0 + ri) * K + k);
                        u0[ri] = xp[0];
                        u1[ri] = xp[1];
                        u2[ri] = xp[2];
                        u3[ri] = xp[3];
                    }
                }
#pragma unroll
                for (int ri = 0; ri < RB; ++ri) {
                    const int r = r0 + ri;
                    if (r < rows) {
                        const uint32_t xw0[4] = {u0[ri].x, u0[ri].y, u0[ri].z, u0[ri].w};
                        const uint32_t xw1[4] = {u1[ri].x, u1[ri].y, u1[ri].z, u1[ri].w};
                        const uint32_t xw2[4] = {u2[ri].x, u2[ri].y, u2[ri].z, u2[ri].w};
                        const uint32_t xw3[4] = {u3[ri].x, u3[ri].y, u3[ri].z, u3[ri].w};
                        if constexpr (Traits::kTwoPhaseFma) {
                            float xs0 = 0.f, xs1 = 0.f;
#pragma unroll
                            for (int j = 0; j < 4; ++j) xs0 = dot2(xw0[j], kOnePair, xs0);
#pragma unroll
                            for (int j = 0; j < 4; ++j) xs0 = dot2(xw1[j], kOnePair, xs0);
#pragma unroll
                            for (int j = 0; j < 4; ++j) xs1 = dot2(xw2[j], kOnePair, xs1);
#pragma unroll
                            for (int j = 0; j < 4; ++j) xs1 = dot2(xw3[j], kOnePair, xs1);
#pragma unroll
                            for (int rw = 0; rw < 2; ++rw) {
                                if (n0 + rw < N) {
                                    float d0 = 0.f, d1 = 0.f;
#pragma unroll
                                    for (int j = 0; j < 4; ++j) d0 = dot2(xw0[j], cp[rw][j], d0);
#pragma unroll
                                    for (int j = 0; j < 4; ++j) d0 = dot2(xw1[j], cp[rw][4 + j], d0);
                                    acc[rw][r] = fmaf(s_v[rw], d0, fmaf(mn_v[rw], xs0, acc[rw][r]));
#pragma unroll
                                    for (int j = 0; j < 4; ++j) d1 = dot2(xw2[j], cp[rw][8 + j], d1);
#pragma unroll
                                    for (int j = 0; j < 4; ++j) d1 = dot2(xw3[j], cp[rw][12 + j], d1);
                                    acc[rw][r] = fmaf(s_v[rw], d1, fmaf(mn_v[rw], xs1, acc[rw][r]));
                                }
                            }
                        } else {
                            float xs = 0.f;
#pragma unroll
                            for (int j = 0; j < 4; ++j) xs = dot2(xw0[j], kOnePair, xs);
#pragma unroll
                            for (int j = 0; j < 4; ++j) xs = dot2(xw1[j], kOnePair, xs);
#pragma unroll
                            for (int j = 0; j < 4; ++j) xs = dot2(xw2[j], kOnePair, xs);
#pragma unroll
                            for (int j = 0; j < 4; ++j) xs = dot2(xw3[j], kOnePair, xs);
#pragma unroll
                            for (int rw = 0; rw < 2; ++rw) {
                                if (n0 + rw < N) {
                                    float d = 0.f;
#pragma unroll
                                    for (int j = 0; j < 4; ++j) d = dot2(xw0[j], cp[rw][j], d);
#pragma unroll
                                    for (int j = 0; j < 4; ++j) d = dot2(xw1[j], cp[rw][4 + j], d);
#pragma unroll
                                    for (int j = 0; j < 4; ++j) d = dot2(xw2[j], cp[rw][8 + j], d);
#pragma unroll
                                    for (int j = 0; j < 4; ++j) d = dot2(xw3[j], cp[rw][12 + j], d);
                                    acc[rw][r] = fmaf(s_v[rw], d, fmaf(mn_v[rw], xs, acc[rw][r]));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int rw = 0; rw < 2; ++rw)
#pragma unroll
        for (int r = 0; r < MR; ++r)
            for (int off = warpSize / 2; off > 0; off >>= 1) acc[rw][r] += __shfl_xor(acc[rw][r], off);
    if (lane == 0)
        for (int rw = 0; rw < 2; ++rw)
            if (n0 + rw < N)
                for (int r = 0; r < rows; ++r) store(y, (m0 + r) * N + n0 + rw, acc[rw][r]);
}

template <int Bits> inline int linear_q_split_k(int64_t K) {
    if constexpr (Bits == 8) {
        if (K <= 2560) return 1;
        int ks = 1;
        while (ks < 8 && K / (1024 * (ks * 2)) >= 1) ks *= 2;
        return ks;
    } else if constexpr (Bits == 6) {
        if (K <= 4096) return 1;
        int ks = 1;
        while (ks < 8 && K / (2048 * (ks * 2)) >= 1) ks *= 2;
        return ks;
    } else {
        int ks = 1;
        while (ks < 8 && K / (2048 * (ks * 2)) >= 1) ks *= 2;
        return ks;
    }
}

template <int Bits, typename TX, typename TY, int MR, typename DeviceView>
void linear_q_launch_mr(const char *fn, const TX *x, const DeviceView &w, TY *y, int64_t M, int KS,
                        hipStream_t stream) {
    const int waves = kDenseQThreads / device_warp_size(kDenseQThreads);
    FAF_CHECK(KS >= 1 && waves % KS == 0, fn, ": split-K factor ", KS, " must divide the ", waves, " waves of a block");
    const int64_t rows_per_block = waves / KS;
    const dim3 grid((unsigned)((w.N + rows_per_block - 1) / rows_per_block), (unsigned)((M + MR - 1) / MR)),
        block(kDenseQThreads);
    auto go = [&](auto p16_c) {
        constexpr bool P16 = decltype(p16_c)::value;
        switch (w.G) {
            case 32: linear_q_dense_kernel<Bits, TX, TY, 32, MR, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            case 64: linear_q_dense_kernel<Bits, TX, TY, 64, MR, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            case 128: linear_q_dense_kernel<Bits, TX, TY, 128, MR, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            default: FAF_FAIL(fn, ": group size ", w.G, " unsupported (32, 64 or 128)");
        }
    };
    if (w.layout == WeightLayout::Panel16) go(std::true_type{});
    else go(std::false_type{});
}

template <int Bits, typename TX, typename TY, typename DeviceView>
void linear_q_launch_dense(const char *fn, const TX *x, const DeviceView &w, TY *y, int64_t M, hipStream_t stream) {
    const int KS = linear_q_split_k<Bits>(w.K);
    if constexpr (std::is_same_v<TX, uint16_t> && (Bits == 4 || Bits == 6)) {
        if (M == 8 && KS == 1 && w.N >= 8192 && device_warp_size(kDenseQThreads) == 32) {
            const dim3 grid((unsigned)((w.N + 15) / 16), 1), block(kDenseQThreads);
            auto go = [&](auto p16_c) {
                constexpr bool P16 = decltype(p16_c)::value;
                // RB=2 for Q4 Panel16 (-15.5 us on Q38_gdn_in), RB=4 for Q4 RM / Q6 (-6.5..-11.2 us).
                constexpr int RB = (Bits == 4 && P16) ? 2 : 4;
                switch (w.G) {
                    case 32: linear_q_dense_rw2_kernel<Bits, TY, 32, 8, RB, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K); break;
                    case 64: linear_q_dense_rw2_kernel<Bits, TY, 64, 8, RB, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K); break;
                    case 128: linear_q_dense_rw2_kernel<Bits, TY, 128, 8, RB, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K); break;
                    default: FAF_FAIL(fn, ": group size ", w.G, " unsupported (32, 64 or 128)");
                }
            };
            if (w.layout == WeightLayout::Panel16) go(std::true_type{});
            else go(std::false_type{});
            return;
        }
    }
    if (M == 1) linear_q_launch_mr<Bits, TX, TY, 1>(fn, x, w, y, M, KS, stream);
    else if (M == 2) linear_q_launch_mr<Bits, TX, TY, 2>(fn, x, w, y, M, KS, stream);
    else if (M == 3) linear_q_launch_mr<Bits, TX, TY, 3>(fn, x, w, y, M, KS, stream);
    else if (M == 4) linear_q_launch_mr<Bits, TX, TY, 4>(fn, x, w, y, M, KS, stream);
    else if (M == 5) linear_q_launch_mr<Bits, TX, TY, 5>(fn, x, w, y, M, KS, stream);
    else if (M == 6) linear_q_launch_mr<Bits, TX, TY, 6>(fn, x, w, y, M, KS, stream);
    else if (M == 7) linear_q_launch_mr<Bits, TX, TY, 7>(fn, x, w, y, M, KS, stream);
    else if (M == 8) linear_q_launch_mr<Bits, TX, TY, 8>(fn, x, w, y, M, KS, stream);
    else if (M == 9) linear_q_launch_mr<Bits, TX, TY, 9>(fn, x, w, y, M, KS, stream);
    else if constexpr (QuantTraits<Bits>::kMaxUnrollM >= 11) {
        if (M == 10) linear_q_launch_mr<Bits, TX, TY, 10>(fn, x, w, y, M, KS, stream);
        else if (M == 11) linear_q_launch_mr<Bits, TX, TY, 11>(fn, x, w, y, M, KS, stream);
        else linear_q_launch_mr<Bits, TX, TY, kDenseQWideRowsPerPass>(fn, x, w, y, M, KS, stream);
    } else {
        linear_q_launch_mr<Bits, TX, TY, kDenseQWideRowsPerPass>(fn, x, w, y, M, KS, stream);
    }
}

template <int Bits, typename DeviceView>
void linear_q_validate_dense(const char *fn, const void *x, const DeviceView &w, void *y, int64_t M, Act act,
                             Act out_act) {
    constexpr int64_t kKAlign = QuantTraits<Bits>::kKAlign;
    FAF_CHECK(x != nullptr && y != nullptr && w.q != nullptr && w.scale != nullptr && w.minv != nullptr, fn,
                ": null pointer (x=", x, ", y=", y, ", q=", (const void *)w.q, ", scale=", w.scale, ", min=", w.minv,
                ")");
    FAF_CHECK(w.G == 32 || w.G == 64 || w.G == 128, fn, ": group size ", w.G, " unsupported (32, 64 or 128)");
    FAF_CHECK(M >= 1 && M <= kDenseQMaxM, fn, ": M (rows of x) = ", M, ", expected 1..", kDenseQMaxM);
    FAF_CHECK(w.N >= 1 && w.N <= kDenseQMaxN, fn, ": N = ", w.N, ", expected 1..", kDenseQMaxN);
    FAF_CHECK(w.K >= w.G && w.K <= kDenseQMaxK && w.K % w.G == 0 && w.K % kKAlign == 0, fn, ": K = ", w.K,
                " must be a positive multiple of group size ", w.G, " and of ", kKAlign, ", and <= ", kDenseQMaxK);
    FAF_CHECK(reinterpret_cast<uintptr_t>(w.q) % 16 == 0, fn, ": code array ", (const void *)w.q,
                " must be 16-byte aligned for vector loads");
    FAF_CHECK(reinterpret_cast<uintptr_t>(x) % 16 == 0, fn, ": x ", x, " must be 16-byte aligned for vector loads");
    FAF_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    FAF_CHECK(out_act == act || (act == Act::BF16 && out_act == Act::F32), fn, ": output dtype ", act_name(out_act),
                " with input ", act_name(act), " unsupported (same dtype, or BF16 -> F32)");
    const size_t es = act == Act::F32 ? 4 : 2, oes = out_act == Act::F32 ? 4 : 2;
    const auto xb = reinterpret_cast<uintptr_t>(x), yb = reinterpret_cast<uintptr_t>(y);
    const uintptr_t xe = xb + (uintptr_t)(M * w.K) * es, ye = yb + (uintptr_t)(M * w.N) * oes;
    FAF_CHECK(ye <= xb || xe <= yb, fn, ": output y [", y, ", +", M * w.N * (int64_t)oes, " B) overlaps input x [",
                x, ", +", M * w.K * (int64_t)es, " B)");
}

template <int Bits, typename DeviceView>
void linear_q_dense(const char *fn, const void *x, const DeviceView &w, void *y, int64_t M, Act act, Act out_act,
                    hipStream_t stream) {
    linear_q_validate_dense<Bits>(fn, x, w, y, M, act, out_act);
    if (act == Act::F32)
        linear_q_launch_dense<Bits>(fn, static_cast<const float *>(x), w, static_cast<float *>(y), M, stream);
    else if (out_act == Act::F32)
        linear_q_launch_dense<Bits>(fn, static_cast<const uint16_t *>(x), w, static_cast<float *>(y), M, stream);
    else
        linear_q_launch_dense<Bits>(fn, static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(y), M, stream);
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), "->", act_name(out_act), " M=", M, " N=", w.N, " K=", w.K,
                           " G=", w.G);
}

}  // namespace faf::kernels
