#include "kernels/linear_q8.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"

#include <cstdint>
#include <type_traits>

namespace strix::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int kRowsPerPass = 8;  // x rows accumulated together per W pass
// M > 8 (several slots' batched verifies below kWmmaMinTokens): 16 rows a pass, so 9-16 rows read W once.
constexpr int kWideRowsPerPass = 16;
constexpr int kChunk = 16;       // codes per lane per load (16 bytes)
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

// 16 consecutive activations starting at off, as FP32.
__device__ inline void load_x16(const float *x, int64_t off, float (&v)[kChunk]) {
    const float4 *p = reinterpret_cast<const float4 *>(x + off);
#pragma unroll
    for (int i = 0; i < kChunk / 4; ++i) {
        const float4 f = p[i];
        v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
    }
}
__device__ inline void load_x16(const uint16_t *x, int64_t off, float (&v)[kChunk]) {
    const uint4 *p = reinterpret_cast<const uint4 *>(x + off);
#pragma unroll
    for (int i = 0; i < kChunk / 8; ++i) {
        const uint4 u = p[i];
        const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * i + 2 * j] = __uint_as_float(w4[j] << 16);
            v[8 * i + 2 * j + 1] = __uint_as_float(w4[j] & 0xffff0000u);
        }
    }
}

// BF16 activations: the products go through v_dot2_f32_bf16 (two bf16 products summed into an FP32 accumulator in
// one instruction). The codes (0..255, exact in BF16) are converted to packed BF16 pairs once per chunk and shared by
// every row; x stays in its packed BF16 pairs - no per-row conversion - and the group sum of x is a second dot2
// against (1, 1). At M = 5 the scalar form was instruction-bound (35-37% of wave cycles waiting to issue, 3+ VALU
// per weight per row); this is ~1. Products are exact in FP32; only the summation order
// differs from the scalar form.
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
__device__ inline float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a), __builtin_bit_cast(bf16x2, b), c, false);
}
// Codes 2p and 2p+1 of a chunk (bytes of `words`) as a packed BF16 pair.
__device__ inline uint32_t code_pair(const uint32_t (&words)[4], int p) {
    const uint32_t w = words[p / 2], sh = 16 * (p % 2);
    const float lo = (float)((w >> sh) & 0xFFu), hi = (float)((w >> (sh + 8)) & 0xFFu);
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
}
constexpr uint32_t kOnePair = 0x3F803F80u;  // BF16 (1, 1)

// One output row per KS waves of a block (as linear_q4_kernel): wave w handles row w / KS and the chunks with
// index = w % KS (mod KS), so the KS waves of a row read adjacent 512-byte runs; partial sums meet in LDS.
template <typename TX, typename TY, int G, int MR, bool P16 = false>
__global__ void __launch_bounds__(kThreads) linear_q8_kernel(const TX *x, const uint8_t *q, const uint16_t *scale,
                                                             const uint16_t *minv, TY *y, int64_t M, int64_t N,
                                                             int64_t K, int KS) {
    __shared__ float part[kThreads / 32][MR];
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
        const uint4 *qrow = reinterpret_cast<const uint4 *>(q + n * K);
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
                    uint4 u0[MR], u1[MR];
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        if (r < rows) {
                            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m0 + r) * K + k);
                            u0[r] = xp[0];
                            u1[r] = xp[1];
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
                            const uint32_t xw[kChunk / 2] = {u0[r].x, u0[r].y, u0[r].z, u0[r].w,
                                                             u1[r].x, u1[r].y, u1[r].z, u1[r].w};
                            float dot = 0.f, xsum = 0.f;
#pragma unroll
                            for (int p = 0; p < kChunk / 2; ++p) {
                                dot = dot2(xw[p], cp[p], dot);
                                xsum = dot2(xw[p], kOnePair, xsum);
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
                            const uint32_t xw[kChunk / 2] = {u0_val.x, u0_val.y, u0_val.z, u0_val.w,
                                                             u1_val.x, u1_val.y, u1_val.z, u1_val.w};
                            float dot = 0.f, xsum = 0.f;
#pragma unroll
                            for (int p = 0; p < kChunk / 2; ++p) {
                                dot = dot2(xw[p], cp[p], dot);
                                xsum = dot2(xw[p], kOnePair, xsum);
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
                    load_x16(x, (m0 + r) * K + k, xv);
                    float dot = 0.f, xsum = 0.f;
#pragma unroll
                    for (int i = 0; i < kChunk; ++i) {
                        dot = fmaf(xv[i], (float)((words[i / 4] >> (8 * (i % 4))) & 0xFFu), dot);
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

// Split-K factor: waves per output row. Swept at the target's shapes (M = 1, KS 1/2/4/8): K <= 2560 is best at KS 1 (3-8% over KS 2 on the small, latency-bound matrices - the
// shared expert, [512-1280, 2560] - and equal on the large ones); K = 6144 at KS 4 (KS 1 is 30% slower), which the
// ~2048 code bytes per wave rule gives.
int split_k(int64_t K) {
    if (K <= 2560) return 1;
    int ks = 1;
    while (ks < 8 && K / (1024 * (ks * 2)) >= 1) ks *= 2;
    return ks;
}

template <typename TX, typename TY, int MR>
void launch_mr(const TX *x, const Q8DeviceView &w, TY *y, int64_t M, int KS, hipStream_t stream) {
    const int waves = kThreads / device_warp_size(kThreads);
    STRIX_CHECK(KS >= 1 && waves % KS == 0, "linear_q8: split-K factor ", KS, " must divide the ", waves,
                " waves of a block");
    const int64_t rows_per_block = waves / KS;
    const dim3 grid((unsigned)((w.N + rows_per_block - 1) / rows_per_block), (unsigned)((M + MR - 1) / MR)),
        block(kThreads);
    auto go = [&](auto p16_c) {
        constexpr bool P16 = decltype(p16_c)::value;
        switch (w.G) {
            case 32: linear_q8_kernel<TX, TY, 32, MR, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            case 64: linear_q8_kernel<TX, TY, 64, MR, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            case 128: linear_q8_kernel<TX, TY, 128, MR, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            default: STRIX_FAIL("linear_q8: group size ", w.G, " unsupported (32, 64 or 128)");
        }
    };
    if (w.layout == WeightLayout::Panel16) go(std::true_type{});
    else go(std::false_type{});
}

template <typename TX, typename TY>
void launch(const TX *x, const Q8DeviceView &w, TY *y, int64_t M, hipStream_t stream) {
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

// ---- Routed MoE expert kernels for Q8 weights ----

__device__ inline float as_stored(float v, const float *) { return v; }
__device__ inline float as_stored(float v, const uint16_t *) { return bf16_bits_to_f32(f32_to_bf16_bits(v)); }
__device__ inline float silu(float v) { return v / (1.0f + expf(-v)); }

__device__ inline bool expert_id_ok(int32_t id, int64_t E, uint32_t *err, int64_t slot) {
    if (id >= 0 && id < E) return true;
    if (atomicCAS(&err[0], 0u, 1u) == 0u) err[1] = (uint32_t)id, err[2] = (uint32_t)slot;
    return false;
}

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

template <int G, bool P16>
__device__ __forceinline__ void load_q8_chunk(const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                              int64_t K, int64_t chunks, int64_t groups, int64_t row, int64_t c,
                                              uint4 &packed, float &s, float &mn) {
    if constexpr (P16) {
        const int64_t p = row / 16, rr = row & 15, g = (c * kChunk) / G;
        packed = reinterpret_cast<const uint4 *>(q + (p * chunks + c) * 256)[rr];
        s = bf16_bits_to_f32(scale[(p * groups + g) * 16 + rr]);
        mn = bf16_bits_to_f32(minv[(p * groups + g) * 16 + rr]);
    } else {
        const uint4 *qrow = reinterpret_cast<const uint4 *>(q + row * K);
        const int64_t g = (c * kChunk) / G;
        packed = qrow[c];
        s = bf16_bits_to_f32(scale[row * groups + g]);
        mn = bf16_bits_to_f32(minv[row * groups + g]);
    }
}

__device__ __forceinline__ float q8_dot_chunk(const uint16_t *xptr, const uint4 &packed, float s, float mn,
                                              float *xsum_out = nullptr) {
    const uint4 *xp = reinterpret_cast<const uint4 *>(xptr);
    const uint4 u0 = xp[0], u1 = xp[1];
    const uint32_t xw[kChunk / 2] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float dot = 0.f, xsum = 0.f;
#pragma unroll
    for (int p = 0; p < kChunk / 2; ++p) {
        dot = dot2(xw[p], code_pair(words, p), dot);
        xsum = dot2(xw[p], kOnePair, xsum);
    }
    if (xsum_out) *xsum_out = xsum;
    return fmaf(s, dot, mn * xsum);
}

__device__ __forceinline__ float q8_dot_chunk(const float *xptr, const uint4 &packed, float s, float mn,
                                              float *xsum_out = nullptr) {
    float xv[kChunk];
    load_x16(xptr, 0, xv);
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    float dot = 0.f, xsum = 0.f;
#pragma unroll
    for (int i = 0; i < kChunk; ++i) {
        dot = fmaf(xv[i], (float)((words[i / 4] >> (8 * (i % 4))) & 0xFFu), dot);
        xsum += xv[i];
    }
    if (xsum_out) *xsum_out = xsum;
    return fmaf(s, dot, mn * xsum);
}

__device__ __forceinline__ void q8_dot_pair(const uint16_t *xptr, const uint4 &pg, const uint4 &pu, float sg,
                                            float mng, float su, float mnu, float &vg, float &vu) {
    const uint4 *xp = reinterpret_cast<const uint4 *>(xptr);
    const uint4 u0 = xp[0], u1 = xp[1];
    const uint32_t xw[kChunk / 2] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    const uint32_t wg[4] = {pg.x, pg.y, pg.z, pg.w}, wu[4] = {pu.x, pu.y, pu.z, pu.w};
    float dg = 0.f, du = 0.f, xsum = 0.f;
#pragma unroll
    for (int p = 0; p < kChunk / 2; ++p) {
        dg = dot2(xw[p], code_pair(wg, p), dg);
        du = dot2(xw[p], code_pair(wu, p), du);
        xsum = dot2(xw[p], kOnePair, xsum);
    }
    vg = fmaf(sg, dg, fmaf(mng, xsum, vg));
    vu = fmaf(su, du, fmaf(mnu, xsum, vu));
}

__device__ __forceinline__ void q8_dot_pair(const float *xptr, const uint4 &pg, const uint4 &pu, float sg, float mng,
                                            float su, float mnu, float &vg, float &vu) {
    float xv[kChunk];
    load_x16(xptr, 0, xv);
    const uint32_t wg[4] = {pg.x, pg.y, pg.z, pg.w}, wu[4] = {pu.x, pu.y, pu.z, pu.w};
    float dg = 0.f, du = 0.f, xsum = 0.f;
#pragma unroll
    for (int i = 0; i < kChunk; ++i) {
        const float xval = xv[i];
        const int wi = i / 4, sh = 8 * (i % 4);
        dg = fmaf(xval, (float)((wg[wi] >> sh) & 0xFFu), dg);
        du = fmaf(xval, (float)((wu[wi] >> sh) & 0xFFu), du);
        xsum += xval;
    }
    vg = fmaf(sg, dg, fmaf(mng, xsum, vg));
    vu = fmaf(su, du, fmaf(mnu, xsum, vu));
}

template <typename T, int G, bool P16 = false>
__global__ void __launch_bounds__(kThreads)
    linear_q8_experts_gather_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                    const int32_t *ids, int64_t E, int64_t A, T *y, int64_t N, int64_t K, int KS,
                                    uint32_t *err) {
    __shared__ float part[kThreads / 32];
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, ks = wave % KS;
    const int64_t n = (int64_t)blockIdx.x * (blockDim.x / warpSize / KS) + wave / KS;
    const int64_t slot = (int64_t)blockIdx.z * A + blockIdx.y;
    const int32_t id = ids[slot];
    const bool ok = id >= 0 && id < E;
    float v = 0.f;
    if (ok && n < N) {
        const T *xr = x + (int64_t)blockIdx.z * K;
        const int64_t row = (int64_t)id * N + n;
        const int64_t chunks = K / kChunk, groups = K / G;
        for (int64_t c = (int64_t)ks * warpSize + lane; c < chunks; c += (int64_t)KS * warpSize) {
            uint4 packed;
            float s, mn;
            load_q8_chunk<G, P16>(q, scale, minv, K, chunks, groups, row, c, packed, s, mn);
            v += q8_dot_chunk(xr + c * kChunk, packed, s, mn);
        }
    }
    v = reduce_row(v, part, wave, ks, KS);
    if (lane == 0 && ks == 0 && n < N) {
        if (!ok && n == 0) expert_id_ok(id, E, err, slot);
        store(y, slot * N + n, ok ? v : __int_as_float(0x7fc00000));
    }
}

template <typename T, int G, bool P16 = false>
__global__ void __launch_bounds__(kThreads)
    linear_q8_experts_gather_swiglu_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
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
            uint4 pg, pu;
            float sg, mng, su, mnu;
            load_q8_chunk<G, P16>(q, scale, minv, K, chunks, groups, rg, c, pg, sg, mng);
            load_q8_chunk<G, P16>(q, scale, minv, K, chunks, groups, ru, c, pu, su, mnu);
            q8_dot_pair(xr + c * kChunk, pg, pu, sg, mng, su, mnu, vg, vu);
        }
    }
    vg = reduce_row(vg, part_g, wave, ks, KS);
    vu = reduce_row(vu, part_u, wave, ks, KS);
    if (lane == 0 && ks == 0 && j < I) {
        if (!ok && j == 0) expert_id_ok(id, E, err, slot);
        const float g = as_stored(vg, y), u = as_stored(vu, y);
        const float hv = as_stored(silu(g), y) * u;
        store(y, slot * I + j, ok ? hv : __int_as_float(0x7fc00000));
    }
}

template <typename T, int G, bool P16 = false>
__global__ void __launch_bounds__(kThreads)
    linear_q8_experts_combine_kernel(const T *h, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                                     const int32_t *ids, const float *coef, int64_t E, int64_t A, T *y, int64_t N,
                                     int64_t K, int KS, uint32_t *err) {
    __shared__ float part[kThreads / 32];
    __shared__ int32_t s_ids[64];
    __shared__ float s_coef[64];
    __shared__ int s_bad;
    const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, ks = wave % KS;
    const int64_t m = blockIdx.x;
    const int64_t n = (int64_t)blockIdx.y * (blockDim.x / warpSize / KS) + wave / KS;
    const uint32_t kc = (uint32_t)(K / kChunk);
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
            float s, mn;
            load_q8_chunk<G, P16>(q, scale, minv, K, kc, groups, row, cc, packed, s, mn);
            const int64_t hoff = (m * A + a) * K + (int64_t)cc * kChunk;
            acc = fmaf(s_coef[a], q8_dot_chunk(h + hoff, packed, s, mn), acc);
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

template <typename T, bool P16>
void launch_q8_experts(const T *x, const Q8DeviceView &w, int64_t E, const int32_t *ids, const float *coef, int64_t M,
                       int64_t A, T *y, uint32_t *err, hipStream_t stream, bool swiglu) {
    const int64_t N = w.N / E;
    const bool combine = coef != nullptr;
    const int KS = split_k(w.K);
    const int waves = kThreads / device_warp_size(kThreads);
    STRIX_CHECK(waves % KS == 0, "linear_q8 experts: split-K factor ", KS, " must divide the ", waves, " waves");
    const int64_t rows_per_block = waves / KS;
    STRIX_CHECK(!combine || A <= 64, "linear_q8 experts combine: A = ", A, " exceeds LDS cache 64");
    STRIX_CHECK(!combine || A * (w.K / kChunk) <= (int64_t)UINT32_MAX, "linear_q8 experts combine: A = ", A,
                " x K / ", kChunk, " = ", A * (w.K / kChunk), " chunks, expected < 2^32 (a 32-bit index)");
    const int64_t out_rows = swiglu ? N / 2 : N;
    const unsigned bx = (unsigned)((out_rows + rows_per_block - 1) / rows_per_block);
    const dim3 block(kThreads);
    auto go = [&](auto g_c) {
        constexpr int G = decltype(g_c)::value;
        if (swiglu)
            linear_q8_experts_gather_swiglu_kernel<T, G, P16><<<dim3(bx, (unsigned)A, (unsigned)M), block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ids, E, A, y, N, w.K, KS, err);
        else if (combine)
            linear_q8_experts_combine_kernel<T, G, P16><<<dim3((unsigned)M, bx), block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ids, coef, E, A, y, N, w.K, KS, err);
        else
            linear_q8_experts_gather_kernel<T, G, P16><<<dim3(bx, (unsigned)A, (unsigned)M), block, 0, stream>>>(
                x, w.q, w.scale, w.minv, ids, E, A, y, N, w.K, KS, err);
    };
    switch (w.G) {
        case 32: go(std::integral_constant<int, 32>{}); break;
        case 64: go(std::integral_constant<int, 64>{}); break;
        case 128: go(std::integral_constant<int, 128>{}); break;
        default: STRIX_FAIL("linear_q8 experts: group size ", w.G, " unsupported (32, 64 or 128)");
    }
}

void linear_q8_experts_impl(const char *fn, const void *x, const Q8DeviceView &w, int64_t E, const int32_t *ids,
                            const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err,
                            hipStream_t stream, bool swiglu) {
    STRIX_CHECK(x != nullptr && y != nullptr && ids != nullptr && err != nullptr, fn, ": null pointer (x=", x,
                ", y=", y, ", ids=", (const void *)ids, ", err=", (const void *)err, ")");
    STRIX_CHECK(w.q != nullptr && w.scale != nullptr && w.minv != nullptr, fn, ": null weight pointer (q=",
                (const void *)w.q, ", scale=", w.scale, ", min=", w.minv, ")");
    STRIX_CHECK(w.G == 32 || w.G == 64 || w.G == 128, fn, ": group size ", w.G, " unsupported (32, 64 or 128)");
    STRIX_CHECK(w.N >= 1 && w.N <= kMaxN, fn, ": N = ", w.N, ", expected 1..", kMaxN);
    STRIX_CHECK(w.K >= w.G && w.K <= kMaxK && w.K % w.G == 0, fn, ": K = ", w.K,
                " must be a positive multiple of group size ", w.G, " and <= ", kMaxK);
    STRIX_CHECK(reinterpret_cast<uintptr_t>(w.q) % 16 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0, fn,
                ": code array ", (const void *)w.q, " and input ", x, " must be 16-byte aligned");
    STRIX_CHECK(E >= 1 && w.N % E == 0, fn, ": weight has ", w.N, " rows, not a multiple of E = ", E, " experts");
    const bool p16 = w.layout == WeightLayout::Panel16;
    STRIX_CHECK(!p16 || ((w.N / E) % 16 == 0 && w.K % 64 == 0), fn,
                ": Panel16 requires (N/E) % 16 == 0 and K % 64 == 0");
    STRIX_CHECK(M >= 1 && M <= 65535, fn, ": M (tokens) = ", M, ", expected 1..65535");
    STRIX_CHECK(A >= 1 && A <= 64 && A <= E, fn, ": A (active experts per token) = ", A, ", expected 1..min(64, E=",
                E, ")");
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    const int64_t es = act == Act::F32 ? 4 : 2, N = w.N / E;
    const bool combine = coef != nullptr;
    STRIX_CHECK(!(swiglu && combine), fn, ": the SwiGLU epilogue is for gathers only");
    STRIX_CHECK(!swiglu || N % 2 == 0, fn, ": SwiGLU gather needs an even row count per expert ([gate | up]), got ",
                N);
    const auto xb = reinterpret_cast<uintptr_t>(x), yb = reinterpret_cast<uintptr_t>(y);
    const uintptr_t in_b = (uintptr_t)((combine ? M * A : M) * w.K) * (uintptr_t)es;
    const uintptr_t out_b = (uintptr_t)((combine ? M : M * A) * (swiglu ? N / 2 : N)) * (uintptr_t)es;
    STRIX_CHECK(yb + out_b <= xb || xb + in_b <= yb, fn, ": output [", y, ", +", out_b, " B) overlaps input [", x,
                ", +", in_b, " B)");
    auto go = [&](auto p16_c) {
        constexpr bool P16 = decltype(p16_c)::value;
        if (act == Act::F32)
            launch_q8_experts<float, P16>(static_cast<const float *>(x), w, E, ids, coef, M, A,
                                          static_cast<float *>(y), err, stream, swiglu);
        else
            launch_q8_experts<uint16_t, P16>(static_cast<const uint16_t *>(x), w, E, ids, coef, M, A,
                                             static_cast<uint16_t *>(y), err, stream, swiglu);
    };
    if (p16) go(std::true_type{});
    else go(std::false_type{});
    STRIX_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " M=", M, " A=", A, " E=", E, " N=", N, " K=", w.K, " G=", w.G,
                           swiglu ? " swiglu" : "");
}

}  // namespace

void linear_q8_experts_gather(const void *x, const Q8DeviceView &w, int64_t E, const int32_t *ids, int64_t M,
                              int64_t A, void *y, Act act, uint32_t *err, hipStream_t stream) {
    linear_q8_experts_impl("linear_q8_experts_gather", x, w, E, ids, nullptr, M, A, y, act, err, stream, false);
}

void linear_q8_experts_gather_swiglu(const void *x, const Q8DeviceView &w, int64_t E, const int32_t *ids, int64_t M,
                                     int64_t A, void *h, Act act, uint32_t *err, hipStream_t stream) {
    linear_q8_experts_impl("linear_q8_experts_gather_swiglu", x, w, E, ids, nullptr, M, A, h, act, err, stream, true);
}

void linear_q8_experts_combine(const void *h, const Q8DeviceView &w, int64_t E, const int32_t *ids,
                               const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err,
                               hipStream_t stream) {
    STRIX_CHECK(coef != nullptr, "linear_q8_experts_combine: null coef");
    linear_q8_experts_impl("linear_q8_experts_combine", h, w, E, ids, coef, M, A, y, act, err, stream, false);
}

void linear_q8(const void *x, const Q8DeviceView &w, void *y, int64_t M, Act act, hipStream_t stream) {
    linear_q8(x, w, y, M, act, act, stream);
}

void linear_q8(const void *x, const Q8DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    STRIX_CHECK(x != nullptr && y != nullptr && w.q != nullptr && w.scale != nullptr && w.minv != nullptr,
                "linear_q8: null pointer (x=", x, ", y=", y, ", q=", (const void *)w.q, ", scale=", w.scale,
                ", min=", w.minv, ")");
    STRIX_CHECK(w.G == 32 || w.G == 64 || w.G == 128, "linear_q8: group size ", w.G, " unsupported (32, 64 or 128)");
    STRIX_CHECK(M >= 1 && M <= kMaxM, "linear_q8: M (rows of x) = ", M, ", expected 1..", kMaxM);
    STRIX_CHECK(w.N >= 1 && w.N <= kMaxN, "linear_q8: N = ", w.N, ", expected 1..", kMaxN);
    STRIX_CHECK(w.K >= w.G && w.K <= kMaxK && w.K % w.G == 0, "linear_q8: K = ", w.K,
                " must be a positive multiple of group size ", w.G, " and <= ", kMaxK);
    STRIX_CHECK(reinterpret_cast<uintptr_t>(w.q) % 16 == 0, "linear_q8: code array ", (const void *)w.q,
                " must be 16-byte aligned for vector loads");
    STRIX_CHECK(reinterpret_cast<uintptr_t>(x) % 16 == 0, "linear_q8: x ", x, " must be 16-byte aligned for vector loads");
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, "linear_q8: unsupported activation dtype ", (int)act);
    STRIX_CHECK(out_act == act || (act == Act::BF16 && out_act == Act::F32), "linear_q8: output dtype ",
                act_name(out_act), " with input ", act_name(act), " unsupported (same dtype, or BF16 -> F32)");
    const size_t es = act == Act::F32 ? 4 : 2, oes = out_act == Act::F32 ? 4 : 2;
    const auto xb = reinterpret_cast<uintptr_t>(x), yb = reinterpret_cast<uintptr_t>(y);
    const uintptr_t xe = xb + (uintptr_t)(M * w.K) * es, ye = yb + (uintptr_t)(M * w.N) * oes;
    STRIX_CHECK(ye <= xb || xe <= yb, "linear_q8: output y [", y, ", +", M * w.N * (int64_t)oes,
                " B) overlaps input x [", x, ", +", M * w.K * (int64_t)es, " B)");
    if (act == Act::F32) launch(static_cast<const float *>(x), w, static_cast<float *>(y), M, stream);
    else if (out_act == Act::F32) launch(static_cast<const uint16_t *>(x), w, static_cast<float *>(y), M, stream);
    else launch(static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(y), M, stream);
    STRIX_HIP_CHECK_LAUNCH("linear_q8 ", act_name(act), "->", act_name(out_act), " M=", M, " N=", w.N, " K=", w.K,
                           " G=", w.G);
}

}  // namespace strix::kernels
