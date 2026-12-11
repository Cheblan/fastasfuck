#include "kernels/hc_wmma.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/wmma_gemm.hpp"

#include <cmath>
#include <cstdint>

namespace strix::kernels {

namespace {

constexpr int kH = 4;
constexpr int BM = 64, BN = 128;  // tokens x weight rows per block; 8 waves as 2 x 4, each 32 x 32
constexpr int kUpJ = BN / kH;     // up: output positions j per block (all H streams of each)
constexpr int kInvThreads = 256;
constexpr int64_t kMaxTokens = 65535ll * BM;

__device__ inline float to_f32(float v) { return v; }
__device__ inline float to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ inline void store(float *p, int64_t i, float v) { p[i] = v; }
__device__ inline void store(uint16_t *p, int64_t i, float v) { p[i] = wmma_f32_to_bf16(v); }

// inv[t, s] = 1 / sqrt(mean(X_s[t]^2) + eps), FP32 (a block per token).
template <typename T>
__global__ void __launch_bounds__(kInvThreads) hc_inv_kernel(const T *x, int64_t d, float eps, float *inv) {
    __shared__ float red[kInvThreads];
    const int64_t t = blockIdx.x;
    for (int s = 0; s < kH; ++s) {
        const T *xs = x + (t * kH + s) * d;
        float ss = 0.f;
        for (int64_t j = threadIdx.x; j < d; j += kInvThreads) {
            const float v = to_f32(xs[j]);
            ss = fmaf(v, v, ss);
        }
        red[threadIdx.x] = ss;
        __syncthreads();
        for (int off = kInvThreads / 2; off > 0; off >>= 1) {
            if ((int)threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0) inv[t * kH + s] = 1.0f / sqrtf(red[0] / (float)d + eps);
        __syncthreads();
    }
}

// Injection fused with the next mix's inverse RMS (a block per token): X_s[t, j] += w_in[t, s] y[t, j] (one FP32
// fma, then the activation dtype's rounding - hc_inject's arithmetic), and inv[t, s] from the stored values with
// hc_inv_kernel's reduction shape - so both are bit-identical to hc_inject then hc_inv, in one pass over X.
template <typename T>
__global__ void __launch_bounds__(kInvThreads)
    hc_inject_inv_kernel(T *x, const float *w_in, const T *y, int64_t d, float eps, float *inv) {
    const int64_t t = blockIdx.x;
    float ss[kH] = {0.f};
    const float w[kH] = {w_in[t * kH + 0], w_in[t * kH + 1], w_in[t * kH + 2], w_in[t * kH + 3]};

    if constexpr (sizeof(T) == 2) {
        if ((d & 7) == 0 && reinterpret_cast<uintptr_t>(y) % 16 == 0) {
            __shared__ __attribute__((aligned(16))) uint16_t smem[kH][2048];
            __shared__ float red[kH][kInvThreads];
            const int tid = (int)threadIdx.x;
            for (int64_t j0 = 0; j0 < d; j0 += 2048) {
                const int valid = (int)((d - j0) < 2048 ? (d - j0) : 2048);
                const int64_t jv = j0 + (int64_t)tid * 8;
                if (jv < d) {
                    const uint4 yu = *reinterpret_cast<const uint4 *>(y + t * d + jv);
                    const uint16_t *yp = reinterpret_cast<const uint16_t *>(&yu);
#pragma unroll
                    for (int s = 0; s < kH; ++s) {
                        uint16_t *xs = reinterpret_cast<uint16_t *>(x) + (t * kH + s) * d + jv;
                        const uint4 xu = *reinterpret_cast<const uint4 *>(xs);
                        const uint16_t *xp = reinterpret_cast<const uint16_t *>(&xu);
                        uint4 out_u;
                        uint16_t *op = reinterpret_cast<uint16_t *>(&out_u);
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            op[e] = wmma_f32_to_bf16(fmaf(w[s], to_f32(yp[e]), to_f32(xp[e])));
                        }
                        *reinterpret_cast<uint4 *>(xs) = out_u;
                        *reinterpret_cast<uint4 *>(&smem[s][tid * 8]) = out_u;
                    }
                }
                __syncthreads();
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int idx = tid + k * kInvThreads;
                    if (idx < valid) {
#pragma unroll
                        for (int s = 0; s < kH; ++s) {
                            const float v = to_f32(smem[s][idx]);
                            ss[s] = fmaf(v, v, ss[s]);
                        }
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int s = 0; s < kH; ++s) red[s][tid] = ss[s];
            __syncthreads();
            for (int off = kInvThreads / 2; off > 0; off >>= 1) {
                if (tid < off) {
#pragma unroll
                    for (int s = 0; s < kH; ++s) red[s][tid] += red[s][tid + off];
                }
                __syncthreads();
            }
            if (tid < kH) {
                inv[t * kH + tid] = 1.0f / sqrtf(red[tid][0] / (float)d + eps);
            }
            return;
        }
    }

    __shared__ float red[kH][kInvThreads];
    for (int64_t j = threadIdx.x; j < d; j += kInvThreads) {
        const float yv = to_f32(y[t * d + j]);
#pragma unroll
        for (int s = 0; s < kH; ++s) {
            T *xs = x + (t * kH + s) * d;
            store(xs, j, fmaf(w[s], yv, to_f32(xs[j])));
            const float v = to_f32(xs[j]);
            ss[s] = fmaf(v, v, ss[s]);
        }
    }

#pragma unroll
    for (int s = 0; s < kH; ++s) red[s][threadIdx.x] = ss[s];
    __syncthreads();

    for (int off = kInvThreads / 2; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) {
#pragma unroll
            for (int s = 0; s < kH; ++s) red[s][threadIdx.x] += red[s][threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x < kH) {
        const int s = threadIdx.x;
        inv[t * kH + s] = 1.0f / sqrtf(red[s][0] / (float)d + eps);
    }
}



// Down, one stream per blockIdx.z: P_s [T, R] FP32 = X_s W'_s^T over the stream's d inputs, on F16: the codes
// dequantized once while staged (code * scale + min -> F16 in LDS), x staged as F16, the whole stream's K range
// accumulated in FP32 by the matrix units. A step that opens a scale window stages it first and synchronizes before the
// decode.
template <typename T, int BITS, int G, bool P16 = false>
__global__ void __launch_bounds__(kWmmaThreads)
    hc_down_wmma_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, int64_t R,
                        int64_t d, int64_t Tn, float *partial) {
    using WCodes = WmmaWCodes<BITS, G, BN, P16>;
    __shared__ __attribute__((aligned(16))) uint16_t xs[BM * kWmmaLd], ws[BN * kWmmaLd];
    __shared__ uint16_t sw[BN * WCodes::kWin], mw[BN * WCodes::kWin];
    __shared__ int64_t xoff[BM];
    const int64_t K = kH * d, s = blockIdx.z, m0 = (int64_t)blockIdx.y * BM, n0 = (int64_t)blockIdx.x * BN;
    const int rows_x = (int)(Tn - m0 < BM ? Tn - m0 : BM), rows_w = (int)(R - n0 < BN ? R - n0 : BN);
    if (threadIdx.x < BM) xoff[threadIdx.x] = (m0 + threadIdx.x) * K + s * d;
    const int wave = threadIdx.x / 32, wm = wave / 4, wn = wave % 4;
    wmma_f32x8 acc[2][2] = {};
    lds_barrier();
    // Over the stream's K range [s d, (s + 1) d), software-pipelined two steps deep: two register sets (a, b) take
    // turns, so while a step's tiles are staged and multiplied the loads for the next two steps are in flight.
    WmmaXTile<T, BM, G, false> xa, xb;
    WCodes wa, wb;
    xa.fetch(x, xoff, rows_x, 0);
    wa.fetch(q, scale, minv, n0, rows_w, K, 0, s * d);
    if (kWmmaKC < d) {
        xb.fetch(x, xoff, rows_x, kWmmaKC);
        wb.fetch(q, scale, minv, n0, rows_w, K, kWmmaKC, s * d);
    }
    auto step = [&](WmmaXTile<T, BM, G, false> &xt, WCodes &wt, int64_t k0) {
        if (wt.win) {  // uniform: depends on k0 only
            wt.stage_window(sw, mw);
            lds_barrier();
        }
        xt.stage_f16(xs);
        wt.stage_f16(ws, sw, mw, k0);
        lds_barrier();
        if (k0 + 2 * kWmmaKC < d) {
            xt.fetch(x, xoff, rows_x, k0 + 2 * kWmmaKC);
            wt.fetch(q, scale, minv, n0, rows_w, K, k0 + 2 * kWmmaKC, s * d);
        }
        wmma_step_f16<2, 2>(xs, ws, wm * 32, wn * 32, acc);
        lds_barrier();
    };
    for (int64_t k0 = 0; k0 < d; k0 += 2 * kWmmaKC) {
        step(xa, wa, k0);
        if (k0 + kWmmaKC < d) step(xb, wb, k0 + kWmmaKC);
    }
    float *P = partial + s * Tn * R;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int64_t m = m0 + wm * 32 + i * 16 + wmma_c_row(v), n = n0 + wn * 32 + j * 16 + (int)threadIdx.x % 16;
                if (m < Tn && n < R) P[m * R + n] = acc[i][j][v];
            }
}

template <typename T, int BITS, int G, int BMT, bool P16 = false>
__global__ void __launch_bounds__(64)
    hc_down_wmma_small_m_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, int64_t R,
                                int64_t d, int64_t Tn, float *partial) {
    static_assert(BMT == 16 || BMT == 32, "small_m: BMT 16 or 32");
    constexpr int kSmallBN = 32, kSmallThreads = 64, TM = BMT / 16;
    using WCodes = WmmaWCodes<BITS, G, kSmallBN, P16, kSmallThreads>;
    __shared__ __attribute__((aligned(16))) uint16_t xs[BMT * kWmmaLd], ws[kSmallBN * kWmmaLd];
    __shared__ uint16_t sw[kSmallBN * WCodes::kWin], mw[kSmallBN * WCodes::kWin];
    __shared__ int64_t xoff[BMT];
    const int64_t K = kH * d, s = blockIdx.z, n0 = (int64_t)blockIdx.x * kSmallBN;
    const int rows_x = (int)(Tn < BMT ? Tn : BMT), rows_w = (int)(R - n0 < kSmallBN ? R - n0 : kSmallBN);
    if ((int)threadIdx.x < BMT) xoff[threadIdx.x] = (int64_t)threadIdx.x * K + s * d;
    const int wave = (int)threadIdx.x / 32;
    wmma_f32x8 acc[TM][1] = {};
    lds_barrier();
    WmmaXTile<T, BMT, G, false, kSmallThreads> xa, xb;
    WCodes wa, wb;
    xa.fetch(x, xoff, rows_x, 0);
    wa.fetch(q, scale, minv, n0, rows_w, K, 0, s * d);
    if (kWmmaKC < d) {
        xb.fetch(x, xoff, rows_x, kWmmaKC);
        wb.fetch(q, scale, minv, n0, rows_w, K, kWmmaKC, s * d);
    }
    auto step = [&](WmmaXTile<T, BMT, G, false, kSmallThreads> &xt, WCodes &wt, int64_t k0) {
        if (wt.win) {
            wt.stage_window(sw, mw);
            lds_barrier();
        }
        xt.stage_f16(xs);
        wt.stage_f16(ws, sw, mw, k0);
        lds_barrier();
        if (k0 + 2 * kWmmaKC < d) {
            xt.fetch(x, xoff, rows_x, k0 + 2 * kWmmaKC);
            wt.fetch(q, scale, minv, n0, rows_w, K, k0 + 2 * kWmmaKC, s * d);
        }
        wmma_step_f16<TM, 1>(xs, ws, 0, wave * 16, acc);
        lds_barrier();
    };
    for (int64_t k0 = 0; k0 < d; k0 += 2 * kWmmaKC) {
        step(xa, wa, k0);
        if (k0 + kWmmaKC < d) step(xb, wb, k0 + kWmmaKC);
    }
    float *P = partial + s * Tn * R;
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int64_t m = i * 16 + wmma_c_row(v), n = n0 + wave * 16 + (int)threadIdx.x % 16;
            if (m < Tn && n < R) P[m * R + n] = acc[i][0][v];
        }
}

// Fused 4-stream hc_down without DRAM partials: grid.z = 1; iterates s = 0..3, accumulates
// total[i][j][v] = fmaf(inv[m * 4 + s], acc[i][j][v], total[i][j][v]) in registers, and writes h / w_in directly.
template <typename T, int BITS, int G, bool P16 = false>
__global__ void __launch_bounds__(128)
    hc_down_wmma_fused_kernel(const T *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, int64_t R,
                              int64_t r, int64_t d, int64_t Tn, const float *inv, float *h, float *w_in) {
    constexpr int kDownBM = 32, kDownThreads = 128;
    using WCodes = WmmaWCodes<BITS, G, BN, P16, kDownThreads>;
    __shared__ __attribute__((aligned(16))) uint16_t xs[kDownBM * kWmmaLd], ws[BN * kWmmaLd];
    __shared__ uint16_t sw[BN * WCodes::kWin], mw[BN * WCodes::kWin];
    __shared__ int64_t xoff[kDownBM];
    const int64_t K = kH * d, m0 = (int64_t)blockIdx.y * kDownBM, n0 = (int64_t)blockIdx.x * BN;
    const int rows_x = (int)(Tn - m0 < kDownBM ? Tn - m0 : kDownBM), rows_w = (int)(R - n0 < BN ? R - n0 : BN);
    const int wn = (int)threadIdx.x / 32;

    wmma_f32x8 total[2][2] = {};
    __shared__ float sinv[kDownBM][kH];
    if ((int)threadIdx.x < rows_x * kH) {
        const int lr = (int)threadIdx.x / kH, ls = (int)threadIdx.x % kH;
        sinv[lr][ls] = inv[(m0 + lr) * kH + ls];
    }

    for (int s = 0; s < kH; ++s) {
        if ((int)threadIdx.x < kDownBM) xoff[threadIdx.x] = (m0 + threadIdx.x) * K + s * d;
        wmma_f32x8 acc[2][2] = {};
        lds_barrier();

        WmmaXTile<T, kDownBM, G, false, kDownThreads> xa, xb;
        WCodes wa, wb;
        xa.fetch(x, xoff, rows_x, 0);
        wa.fetch(q, scale, minv, n0, rows_w, K, 0, s * d);
        if (kWmmaKC < d) {
            xb.fetch(x, xoff, rows_x, kWmmaKC);
            wb.fetch(q, scale, minv, n0, rows_w, K, kWmmaKC, s * d);
        }
        auto step = [&](WmmaXTile<T, kDownBM, G, false, kDownThreads> &xt, WCodes &wt, int64_t k0) {
            if (wt.win) {
                wt.stage_window(sw, mw);
                lds_barrier();
            }
            xt.stage_f16(xs);
            wt.stage_f16(ws, sw, mw, k0);
            lds_barrier();
            if (k0 + 2 * kWmmaKC < d) {
                xt.fetch(x, xoff, rows_x, k0 + 2 * kWmmaKC);
                wt.fetch(q, scale, minv, n0, rows_w, K, k0 + 2 * kWmmaKC, s * d);
            }
            wmma_step_f16<2, 2>(xs, ws, 0, wn * 32, acc);
            lds_barrier();
        };
        for (int64_t k0 = 0; k0 < d; k0 += 2 * kWmmaKC) {
            step(xa, wa, k0);
            if (k0 + kWmmaKC < d) step(xb, wb, k0 + kWmmaKC);
        }

#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int lr = i * 16 + wmma_c_row(v);
                const float inv_val = (lr < rows_x) ? sinv[lr][s] : 0.f;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    total[i][j][v] = fmaf(inv_val, acc[i][j][v], total[i][j][v]);
                }
            }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int64_t m = m0 + i * 16 + wmma_c_row(v), n = n0 + wn * 32 + j * 16 + (int)threadIdx.x % 16;
                if (m < Tn && n < R) {
                    const float a = total[i][j][v];
                    const float z = a / (float)kH;
                    if (n < r) {
                        h[m * r + n] = z / (1.0f + expf(-z));
                    } else if (w_in != nullptr) {
                        w_in[m * kH + (n - r)] = 2.0f / (1.0f + expf(-z));
                    }
                }
            }
}

// a = sum_s inv[t, s] P_s[t, n] (s in order), then h = silu(a / H) for n < r, w_in = 2 sigmoid(a / H) after.
__global__ void __launch_bounds__(256)
    hc_down_epilogue_kernel(const float *partial, const float *inv, int64_t Tn, int64_t R, int64_t r, float *h,
                            float *w_in) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Tn * R) return;
    const int64_t t = i / R, n = i % R;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < kH; ++s) a = fmaf(inv[t * kH + s], partial[(s * Tn + t) * R + n], a);
    const float z = a / (float)kH;
    if (n < r) h[t * r + n] = z / (1.0f + expf(-z));
    else w_in[t * kH + (n - r)] = 2.0f / (1.0f + expf(-z));
}

// Up: block (j0 = 32 blockIdx.x, m0 = 64 blockIdx.y); local weight row lr -> stream lr / 32, position j0 + lr % 32,
// global row (lr / 32) d + j0 + lr % 32 of the chunk-major W_up [H d, r] (codes [K / 32][N] chunks, scales / mins
// [K / G][N]). Wave wn's 32 columns are stream wn. As WmmaWCodes: fetch the step's codes (and, when the step opens
// one, a window of kWin groups' scales / mins - consecutive lanes on consecutive rows, which the [K / G][N] layout
// makes coalesced) into registers; stage the window, then the codes dequantized to F16, into LDS.
template <int BITS, int G, int NT = kWmmaThreads>
struct UpCodes {
    static constexpr int kBytesPerChunk = 32 * BITS / 8, kLoadsPerChunk = kBytesPerChunk / 16;
    static constexpr int kLoadsPerRow = (kWmmaKC / 32) * kLoadsPerChunk, kCodesPerLoad = 16 * 8 / BITS;
    static constexpr int kLoads = BN * kLoadsPerRow / NT, kWin = 8, kWinLoads = BN * kWin / NT;
    static_assert(BN * kLoadsPerRow % NT == 0 && BN * kWin % NT == 0, "whole loads per thread");
    uint4 q[kLoads];
    uint16_t s[kWinLoads], m[kWinLoads];
    bool win = false;

    __device__ static int64_t row_of(int lr, int64_t d, int64_t j0) { return (int64_t)(lr / kUpJ) * d + j0 + lr % kUpJ; }
    __device__ void fetch(const uint8_t *codes, const uint16_t *scale, const uint16_t *minv, int64_t N, int64_t K,
                          int64_t d, int64_t j0, int64_t k0) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int l = (int)threadIdx.x + i * NT, lr = l / kLoadsPerRow, li = l % kLoadsPerRow;
            const int64_t k = k0 + (int64_t)li * kCodesPerLoad;
            q[i] = *reinterpret_cast<const uint4 *>(codes + ((k / 32) * N + row_of(lr, d, j0)) * kBytesPerChunk +
                                                     (k % 32) * BITS / 8);
        }
        win = k0 % G == 0 && (k0 / G) % kWin == 0;
        if (win) {
            const int64_t groups = K / G, g0 = k0 / G;
#pragma unroll
            for (int i = 0; i < kWinLoads; ++i) {
                const int e = (int)threadIdx.x + i * NT, lr = e % BN;
                const int64_t g = g0 + e / BN, at = g * N + row_of(lr, d, j0);
                const bool ok = g < groups;
                s[i] = ok ? scale[at] : (uint16_t)0, m[i] = ok ? minv[at] : (uint16_t)0;
            }
        }
    }
    __device__ void stage_window(uint16_t *sw, uint16_t *mw) const {
        if (win)
#pragma unroll
            for (int i = 0; i < kWinLoads; ++i) {
                const int e = (int)threadIdx.x + i * NT;
                sw[(e % BN) * kWin + e / BN] = s[i], mw[(e % BN) * kWin + e / BN] = m[i];
            }
    }
    // The step at k0: this thread's codes dequantized with their groups' scale / min from the staged window.
    __device__ void stage_f16(uint16_t *lds, const uint16_t *sw, const uint16_t *mw, int64_t k0) const {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int l = (int)threadIdx.x + i * NT, lr = l / kLoadsPerRow, kin = (l % kLoadsPerRow) * kCodesPerLoad;
            const int slot = (int)(((k0 + kin) / G) % kWin);  // a load's codes lie in one group (G >= 32)
            wmma_stage_codes_f16<BITS>(q[i], wmma_bf16_bits_to_f16x2(sw[lr * kWin + slot]),
                                       wmma_bf16_bits_to_f16x2(mw[lr * kWin + slot]), lds + lr * kWmmaLd + kin);
        }
    }
};

template <typename T, int BITS, int G, int BMT>
__global__ void __launch_bounds__(128)
    hc_up_wmma_small_m_kernel(const float *h, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                              const T *x, const float *norm_w, const float *inv, int64_t Tn, int64_t d,
                              int64_t r, T *u) {
    static_assert(BMT == 16 || BMT == 32, "small_m: BMT 16 or 32");
    constexpr int kUpSmallThreads = 128, TM = BMT / 16;
    constexpr int kTileBytes = (BMT + BN) * kWmmaLd * 2;
    constexpr int kContribBytes = kH * BMT * kUpJ * 4;
    constexpr int kSmemBytes = kTileBytes > kContribBytes ? kTileBytes : kContribBytes;
    __shared__ __attribute__((aligned(16))) unsigned char smem[kSmemBytes];
    uint16_t *xs = reinterpret_cast<uint16_t *>(smem), *ws = xs + BMT * kWmmaLd;
    float *contrib = reinterpret_cast<float *>(smem);
    __shared__ uint16_t sw[BN * UpCodes<BITS, G, kUpSmallThreads>::kWin],
        mw[BN * UpCodes<BITS, G, kUpSmallThreads>::kWin];
    __shared__ int64_t hoff[BMT];
    const int64_t j0 = (int64_t)blockIdx.x * kUpJ, N = kH * d;
    const int rows_x = (int)(Tn < BMT ? Tn : BMT);
    if ((int)threadIdx.x < BMT) hoff[threadIdx.x] = (int64_t)threadIdx.x * r;
    const int wn = (int)threadIdx.x / 32;  // 4 waves: one per stream 0..3
    wmma_f32x8 acc[TM][2] = {};
    lds_barrier();
    WmmaXTileF32ToF16<BMT, kUpSmallThreads> xt;
    UpCodes<BITS, G, kUpSmallThreads> wt;
    xt.fetch(h, hoff, rows_x, 0);
    wt.fetch(q, scale, minv, N, r, d, j0, 0);
    for (int64_t k0 = 0; k0 < r; k0 += kWmmaKC) {
        if (wt.win) {
            wt.stage_window(sw, mw);
            lds_barrier();
        }
        xt.stage_f16(xs);
        wt.stage_f16(ws, sw, mw, k0);
        lds_barrier();
        if (k0 + kWmmaKC < r) {
            xt.fetch(h, hoff, rows_x, k0 + kWmmaKC);
            wt.fetch(q, scale, minv, N, r, d, j0, k0 + kWmmaKC);
        }
        wmma_step_f16<TM, 2>(xs, ws, 0, wn * 32, acc);
        lds_barrier();
    }
    const int s = wn;
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int row = i * 16 + wmma_c_row(v), jj = j * 16 + (int)threadIdx.x % 16;
                const int64_t t = row, g = (int64_t)s * d + j0 + jj;
                float c = 0.f;
                if (t < Tn) {
                    const float z = 1.0f / (1.0f + expf(-acc[i][j][v]));
                    c = z * (to_f32(x[t * N + g]) * inv[t * kH + s] * (1.0f + norm_w[g]));
                }
                contrib[(s * BMT + row) * kUpJ + jj] = c;
            }
    lds_barrier();
    for (int i = (int)threadIdx.x; i < BMT * kUpJ; i += kUpSmallThreads) {
        const int row = i / kUpJ, jj = i % kUpJ;
        const int64_t t = row;
        if (t >= Tn) continue;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < kH; ++k) sum += contrib[(k * BMT + row) * kUpJ + jj];
        store(u, t * d + j0 + jj, sum / (float)kH);
    }
}

template <typename T, int BITS, int G>
__global__ void __launch_bounds__(kWmmaThreads)
    hc_up_wmma_kernel(const float *h, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, const T *x,
                      const float *norm_w, const float *inv, int64_t Tn, int64_t d, int64_t r, T *u) {
    // The tiles, then (after the last step) the per-stream contributions [H][BM][kUpJ] in the same LDS.
    __shared__ __attribute__((aligned(16))) unsigned char smem[kH * BM * kUpJ * 4];
    static_assert((BM + BN) * kWmmaLd * 2 <= kH * BM * kUpJ * 4, "tiles fit the contribution buffer");
    uint16_t *xs = reinterpret_cast<uint16_t *>(smem), *ws = xs + BM * kWmmaLd;
    float *contrib = reinterpret_cast<float *>(smem);
    __shared__ uint16_t sw[BN * UpCodes<BITS, G>::kWin], mw[BN * UpCodes<BITS, G>::kWin];
    __shared__ int64_t hoff[BM];
    const int64_t j0 = (int64_t)blockIdx.x * kUpJ, m0 = (int64_t)blockIdx.y * BM, N = kH * d;
    const int rows_x = (int)(Tn - m0 < BM ? Tn - m0 : BM);
    if (threadIdx.x < BM) hoff[threadIdx.x] = (m0 + threadIdx.x) * r;
    const int wave = threadIdx.x / 32, wm = wave / 4, wn = wave % 4;
    wmma_f32x8 acc[2][2] = {};
    lds_barrier();
    WmmaXTileF32ToF16<BM> xt;
    UpCodes<BITS, G> wt;
    xt.fetch(h, hoff, rows_x, 0);
    wt.fetch(q, scale, minv, N, r, d, j0, 0);
    for (int64_t k0 = 0; k0 < r; k0 += kWmmaKC) {
        if (wt.win) {  // uniform: depends on k0 only
            wt.stage_window(sw, mw);
            lds_barrier();
        }
        xt.stage_f16(xs);
        wt.stage_f16(ws, sw, mw, k0);
        lds_barrier();
        if (k0 + kWmmaKC < r) {
            xt.fetch(h, hoff, rows_x, k0 + kWmmaKC);
            wt.fetch(q, scale, minv, N, r, d, j0, k0 + kWmmaKC);
        }
        wmma_step_f16<2, 2>(xs, ws, wm * 32, wn * 32, acc);
        lds_barrier();
    }
    const int s = wn;  // this wave's columns are stream s
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int row = wm * 32 + i * 16 + wmma_c_row(v), jj = j * 16 + (int)threadIdx.x % 16;
                const int64_t t = m0 + row, g = (int64_t)s * d + j0 + jj;
                float c = 0.f;
                if (t < Tn) {
                    const float z = 1.0f / (1.0f + expf(-acc[i][j][v]));
                    c = z * (to_f32(x[t * N + g]) * inv[t * kH + s] * (1.0f + norm_w[g]));
                }
                contrib[(s * BM + row) * kUpJ + jj] = c;
            }
    lds_barrier();
    for (int i = (int)threadIdx.x; i < BM * kUpJ; i += kWmmaThreads) {
        const int row = i / kUpJ, jj = i % kUpJ;
        const int64_t t = m0 + row;
        if (t >= Tn) continue;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < kH; ++k) sum += contrib[(k * BM + row) * kUpJ + jj];
        store(u, t * d + j0 + jj, sum / (float)kH);
    }
}

// Up with KC = 64, 27,648 B LDS (<= 32 KiB -> 2 WG/CU on gfx1151): zero hoff/sw/mw LDS, 2-pass 32-row epilogue,
// exact RNE F32->F16 conversion and exact FMA-free epilogue sum matching hc_up_wmma_wide128_kernel bit-for-bit.
template <typename T, int BITS, int G>
__global__ void __launch_bounds__(kWmmaThreads)
    hc_up_wmma_kc64_occ_kernel(const float *h, const uint8_t *q, const uint16_t *scale, const uint16_t *minv,
                               const T *x, const float *norm_w, const float *inv, int64_t Tn, int64_t d,
                               int64_t r, T *u) {
    static_assert(BITS == 4 || BITS == 8, "hc_up_wmma_kc64_occ_kernel: Q4 or Q8");
    constexpr int KC = 64, LD = 72;
    constexpr int kTileElems = (BM + BN) * LD;       // 13824 uint16_t = 27648 B (<= 32768 B -> 2 WG/CU)
    constexpr int kContribElems = kH * 32 * kUpJ;    // 4096 floats = 16384 B <= 27648 B
    static_assert(kTileElems * 2 >= kContribElems * 4, "contrib fits in smem");
    __shared__ __attribute__((aligned(16))) uint16_t smem[kTileElems];
    uint16_t *xs = smem, *ws = smem + BM * LD;
    float *contrib = reinterpret_cast<float *>(smem);

    const int64_t j0 = (int64_t)blockIdx.x * kUpJ, m0 = (int64_t)blockIdx.y * BM, N = kH * d;
    const int rows_x = (int)(Tn - m0 < BM ? Tn - m0 : BM);
    const int wave = (int)threadIdx.x / 32, wm = wave / 4, wn = wave % 4;

    const int wr = (int)threadIdx.x & 127, kh = (int)threadIdx.x >> 7;
    const int s_w = wr / kUpJ, jj_w = wr % kUpJ;
    const int64_t grow = (int64_t)s_w * d + j0 + jj_w;

    constexpr int kBytesPerChunk = 32 * BITS / 8;  // 16 (Q4) or 32 (Q8)
    constexpr int kSegs = KC / 8;                  // 8
    constexpr int kXPasses = BM * kSegs / kWmmaThreads;  // 2
    uint32_t xb[kXPasses][4];
    uint4 qc0 = make_uint4(0, 0, 0, 0), qc1 = make_uint4(0, 0, 0, 0);
    uint16_t sb = 0, mb = 0;

    auto fetch = [&](int64_t k0) {
        const int64_t k_cur = k0 + kh * 32;
        const uint4 *qp = reinterpret_cast<const uint4 *>(q + ((k_cur / 32) * N + grow) * kBytesPerChunk);
        qc0 = qp[0];
        if constexpr (BITS == 8) qc1 = qp[1];
        if (k0 % G == 0) {
            const int64_t idx = (k_cur / G) * N + grow;
            sb = scale[idx];
            mb = minv[idx];
        }
#pragma unroll
        for (int pass = 0; pass < kXPasses; ++pass) {
            const int seg = (int)threadIdx.x + pass * kWmmaThreads, row = seg / kSegs;
            xb[pass][0] = xb[pass][1] = xb[pass][2] = xb[pass][3] = 0;
            if (row < rows_x) {
                const float *src = h + (m0 + row) * r + k0 + (seg % kSegs) * 8;
                const float4 f0 = reinterpret_cast<const float4 *>(src)[0], f1 = reinterpret_cast<const float4 *>(src)[1];
                xb[pass][0] = __builtin_bit_cast(uint32_t, wmma_f16x2{(_Float16)f0.x, (_Float16)f0.y});
                xb[pass][1] = __builtin_bit_cast(uint32_t, wmma_f16x2{(_Float16)f0.z, (_Float16)f0.w});
                xb[pass][2] = __builtin_bit_cast(uint32_t, wmma_f16x2{(_Float16)f1.x, (_Float16)f1.y});
                xb[pass][3] = __builtin_bit_cast(uint32_t, wmma_f16x2{(_Float16)f1.z, (_Float16)f1.w});
            }
        }
    };
    auto stage = [&]() {
#pragma unroll
        for (int pass = 0; pass < kXPasses; ++pass) {
            const int seg = (int)threadIdx.x + pass * kWmmaThreads;
            *reinterpret_cast<uint4 *>(xs + (seg / kSegs) * LD + (seg % kSegs) * 8) =
                make_uint4(xb[pass][0], xb[pass][1], xb[pass][2], xb[pass][3]);
        }
        const wmma_f16x2 sc = wmma_bf16_bits_to_f16x2(sb);
        const wmma_f16x2 mn = wmma_bf16_bits_to_f16x2(mb);
        uint16_t *wdst = ws + wr * LD + kh * 32;
        if constexpr (BITS == 8) {
            wmma_stage_codes_f16<8>(qc0, sc, mn, wdst);
            wmma_stage_codes_f16<8>(qc1, sc, mn, wdst + 16);
        } else {
            wmma_stage_codes_f16<4>(qc0, sc, mn, wdst);
        }
    };

    wmma_f32x8 acc[2][2] = {};
    fetch(0);
    for (int64_t k0 = 0; k0 < r; k0 += KC) {
        stage();
        lds_barrier();
        if (k0 + KC < r) fetch(k0 + KC);
#pragma unroll
        for (int kk = 0; kk < KC; kk += 16) {
            wmma_f16x16 a[2], b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) a[i] = wmma_load_rows_a16_f16(xs + (wm * 32 + 16 * i) * LD + kk, LD);
#pragma unroll
            for (int j = 0; j < 2; ++j) b[j] = wmma_load_rows_a16_f16(ws + (wn * 32 + 16 * j) * LD + kk, LD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) acc[i][j] = wmma_f16(a[i], b[j], acc[i][j]);
        }
        lds_barrier();
    }

    const int s = wn;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        lds_barrier();
        if (wm == half) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const int r32 = i * 16 + wmma_c_row(v);
                        const int jj = j * 16 + (int)threadIdx.x % 16;
                        contrib[(s * 32 + r32) * kUpJ + jj] = 1.0f / (1.0f + expf(-acc[i][j][v]));
                    }
        }
        lds_barrier();
        {
            const int r32 = (int)threadIdx.x / 8, jj0 = ((int)threadIdx.x % 8) * 4;
            const int64_t t = m0 + half * 32 + r32;
            if (t < Tn) {
                float sum[4] = {0.f};
#pragma unroll
                for (int k = 0; k < kH; ++k) {
                    const float inv_val = inv[t * kH + k];
                    const float4 nw4 = *reinterpret_cast<const float4 *>(norm_w + k * d + j0 + jj0);
                    const float nw[4] = {nw4.x, nw4.y, nw4.z, nw4.w};
                    const float4 z4 = *reinterpret_cast<const float4 *>(&contrib[(k * 32 + r32) * kUpJ + jj0]);
                    const float zv[4] = {z4.x, z4.y, z4.z, z4.w};
                    if constexpr (sizeof(T) == 2) {
                        const uint2 x_u2 = *reinterpret_cast<const uint2 *>(
                            reinterpret_cast<const uint16_t *>(x) + (t * N + k * d + j0 + jj0));
                        const uint16_t *xbp = reinterpret_cast<const uint16_t *>(&x_u2);
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float xf = to_f32(xbp[e]);
                            const float c = __fmul_rn(zv[e], xf * inv_val * (1.0f + nw[e]));
                            sum[e] = __fadd_rn(sum[e], c);
                        }
                    } else {
                        const float4 x4 = *reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(x) + (t * N + k * d + j0 + jj0));
                        const float xf[4] = {x4.x, x4.y, x4.z, x4.w};
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float c = __fmul_rn(zv[e], xf[e] * inv_val * (1.0f + nw[e]));
                            sum[e] = __fadd_rn(sum[e], c);
                        }
                    }
                }
                if constexpr (sizeof(T) == 2) {
                    uint2 u_u2;
                    uint16_t *ub = reinterpret_cast<uint16_t *>(&u_u2);
#pragma unroll
                    for (int e = 0; e < 4; ++e) ub[e] = wmma_f32_to_bf16(sum[e] / (float)kH);
                    *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(u) + t * d + j0 + jj0) = u_u2;
                } else {
                    *reinterpret_cast<float4 *>(reinterpret_cast<float *>(u) + t * d + j0 + jj0) =
                        make_float4(sum[0] / (float)kH, sum[1] / (float)kH, sum[2] / (float)kH, sum[3] / (float)kH);
                }
            }
        }
    }
}

struct QArrays {
    const uint8_t *q;
    const uint16_t *scale, *minv;
    int64_t N, K, G;
    WeightLayout layout = WeightLayout::RowMajor;
};

void check_common(const char *fn, int64_t T, int64_t H, int64_t d, const QArrays &w, Act act) {
    STRIX_CHECK(H == kH, fn, ": H = ", H, " streams, only ", kH, " is supported");
    STRIX_CHECK(T >= 1 && T <= kMaxTokens, fn, ": T = ", T, " tokens, expected 1..", kMaxTokens);
    STRIX_CHECK(d >= kWmmaKC && d % kWmmaKC == 0 && d <= (1 << 20), fn, ": d = ", d, ", expected a multiple of ",
                kWmmaKC, " up to 2^20");
    STRIX_CHECK(w.q != nullptr && w.scale != nullptr && w.minv != nullptr, fn, ": null weight pointer (q=",
                (const void *)w.q, ", scale=", w.scale, ", min=", w.minv, ")");
    STRIX_CHECK(w.G == 32 || w.G == 64 || w.G == 128, fn, ": group size ", w.G, " unsupported (32, 64 or 128)");
    STRIX_CHECK(w.K % w.G == 0, fn, ": K = ", w.K, " not a multiple of group size ", w.G);
    STRIX_CHECK(reinterpret_cast<uintptr_t>(w.q) % 16 == 0, fn, ": code array ", (const void *)w.q,
                " must be 16-byte aligned");
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    STRIX_CHECK(device_warp_size(kWmmaThreads) == 32, fn, ": needs wave32 (gfx11 WMMA)");
}

template <int BITS>
void mix_down(const void *x, const QArrays &w, int64_t T, int64_t H, int64_t d, int64_t r, bool inject, float eps,
              float *h, float *w_in, float *inv, float *ws, size_t ws_bytes, Act act, hipStream_t stream,
              bool inv_ready) {
    const char *fn = "hc_mix_down_wmma";
    check_common(fn, T, H, d, w, act);
    STRIX_CHECK(d % w.G == 0, fn, ": d = ", d, " not a multiple of group size ", w.G,
                " (each stream's K range must start a group)");
    const int64_t R = r + (inject ? H : 0);
    STRIX_CHECK(x != nullptr && h != nullptr && inv != nullptr && ws != nullptr, fn, ": null pointer (x=", x, ", h=",
                (void *)h, ", inv=", (void *)inv, ", ws=", (void *)ws, ")");
    STRIX_CHECK(inject == (w_in != nullptr), fn, ": w_in must be given exactly when inject (inject=", inject,
                ", w_in=", (void *)w_in, ")");
    STRIX_CHECK(r >= 1 && r <= 1024, fn, ": r = ", r, ", expected 1..1024");
    STRIX_CHECK(w.K == H * d && w.N == R, fn, ": weight [", w.N, ", ", w.K, "], expected [r", inject ? " + H" : "",
                " = ", R, ", H*d = ", H * d, "]");
    STRIX_CHECK(reinterpret_cast<uintptr_t>(x) % 16 == 0, fn, ": x ", x, " must be 16-byte aligned");
    STRIX_CHECK(std::isfinite(eps) && eps > 0.f, fn, ": eps must be finite and > 0, got ", eps);
    STRIX_CHECK(ws_bytes >= hc_wmma_workspace_bytes(T, H, R), fn, ": workspace of ", ws_bytes, " bytes, needs ",
                hc_wmma_workspace_bytes(T, H, R));
    dim3 grid((unsigned)((R + BN - 1) / BN), (unsigned)((T + BM - 1) / BM), (unsigned)H), block(kWmmaThreads);
    const unsigned epi_blocks = (unsigned)((T * R + 255) / 256);
    const int64_t total_2d_blocks = (int64_t)((R + BN - 1) / BN) * (int64_t)((T + BM - 1) / BM);
    const bool can_fuse = (total_2d_blocks >= 4 * (int64_t)device_mps());
    auto run = [&](auto tx, auto p16) {
        using TX = decltype(tx);
        constexpr bool P16 = decltype(p16)::value;
        const TX *xp = static_cast<const TX *>(x);
        if (can_fuse) {
            if (!inv_ready) hc_inv_kernel<TX><<<(unsigned)T, kInvThreads, 0, stream>>>(xp, d, eps, inv);
            dim3 grid_fused((unsigned)((R + BN - 1) / BN), (unsigned)((T + BM - 1) / BM), 1);
            switch (w.G) {
                case 32: hc_down_wmma_fused_kernel<TX, BITS, 32, P16><<<grid_fused, block, 0, stream>>>(xp, w.q, w.scale, w.minv, R, r, d, T, inv, h, w_in); break;
                case 64: hc_down_wmma_fused_kernel<TX, BITS, 64, P16><<<grid_fused, block, 0, stream>>>(xp, w.q, w.scale, w.minv, R, r, d, T, inv, h, w_in); break;
                default: hc_down_wmma_fused_kernel<TX, BITS, 128, P16><<<grid_fused, block, 0, stream>>>(xp, w.q, w.scale, w.minv, R, r, d, T, inv, h, w_in); break;
            }
            return;
        }
        if (!inv_ready) hc_inv_kernel<TX><<<(unsigned)T, kInvThreads, 0, stream>>>(xp, d, eps, inv);
        if (T <= 32) {
            constexpr int kSmallBN = 32;
            dim3 grid_small((unsigned)((R + kSmallBN - 1) / kSmallBN), 1, (unsigned)H), block_small(64);
            auto go_small = [&](auto bmt_c) {
                constexpr int BMT = decltype(bmt_c)::value;
                switch (w.G) {
                    case 32: hc_down_wmma_small_m_kernel<TX, BITS, 32, BMT, P16><<<grid_small, block_small, 0, stream>>>(xp, w.q, w.scale, w.minv, R, d, T, ws); break;
                    case 64: hc_down_wmma_small_m_kernel<TX, BITS, 64, BMT, P16><<<grid_small, block_small, 0, stream>>>(xp, w.q, w.scale, w.minv, R, d, T, ws); break;
                    default: hc_down_wmma_small_m_kernel<TX, BITS, 128, BMT, P16><<<grid_small, block_small, 0, stream>>>(xp, w.q, w.scale, w.minv, R, d, T, ws); break;
                }
            };
            if (T <= 16) go_small(std::integral_constant<int, 16>{});
            else go_small(std::integral_constant<int, 32>{});
        } else {
            switch (w.G) {
                case 32: hc_down_wmma_kernel<TX, BITS, 32, P16><<<grid, block, 0, stream>>>(xp, w.q, w.scale, w.minv, R, d, T, ws); break;
                case 64: hc_down_wmma_kernel<TX, BITS, 64, P16><<<grid, block, 0, stream>>>(xp, w.q, w.scale, w.minv, R, d, T, ws); break;
                default: hc_down_wmma_kernel<TX, BITS, 128, P16><<<grid, block, 0, stream>>>(xp, w.q, w.scale, w.minv, R, d, T, ws); break;
            }
        }
        hc_down_epilogue_kernel<<<epi_blocks, 256, 0, stream>>>(ws, inv, T, R, r, h, w_in);
    };
    auto go = [&](auto tx) {
        if (w.layout == WeightLayout::Panel16) run(tx, std::true_type{});
        else run(tx, std::false_type{});
    };
    if (act == Act::F32) go(float{});
    else go(uint16_t{});
    STRIX_HIP_CHECK_LAUNCH(fn, " Q", BITS, " ", act_name(act), " T=", T, " R=", R, " d=", d, " G=", w.G);
}

template <int BITS>
void mix_up(const float *h, const QArrays &w, const void *x, const float *norm_w, const float *inv, int64_t T,
            int64_t H, int64_t d, void *u, Act act, hipStream_t stream) {
    const char *fn = "hc_mix_up_wmma";
    check_common(fn, T, H, d, w, act);
    STRIX_CHECK(h != nullptr && x != nullptr && norm_w != nullptr && inv != nullptr && u != nullptr, fn,
                ": null pointer (h=", (const void *)h, ", x=", x, ", norm_w=", (const void *)norm_w, ", inv=",
                (const void *)inv, ", u=", u, ")");
    STRIX_CHECK(w.N == H * d, fn, ": W_up has ", w.N, " rows, expected H*d = ", H * d);
    STRIX_CHECK(w.K >= kWmmaKC && w.K % kWmmaKC == 0 && w.K <= 1024, fn, ": W_up K (the rank r) = ", w.K,
                ", expected a multiple of ", kWmmaKC, " up to 1024");
    STRIX_CHECK(reinterpret_cast<uintptr_t>(h) % 16 == 0, fn, ": h ", (const void *)h, " must be 16-byte aligned");
    const size_t es = act == Act::F32 ? 4 : 2;
    const auto ub = reinterpret_cast<uintptr_t>(u), xb = reinterpret_cast<uintptr_t>(x);
    STRIX_CHECK(ub + (uintptr_t)(T * d) * es <= xb || xb + (uintptr_t)(T * H * d) * es <= ub, fn,
                ": u overlaps the streams x");
    dim3 grid((unsigned)(d / kUpJ), (unsigned)((T + BM - 1) / BM)), block(kWmmaThreads);
    auto run = [&](auto tx) {
        using TX = decltype(tx);
        const TX *xp = static_cast<const TX *>(x);
        TX *up = static_cast<TX *>(u);
        if (T <= 32) {
            dim3 grid_small((unsigned)(d / kUpJ), 1), block_small(128);
            auto go_small = [&](auto bmt_c) {
                constexpr int BMT = decltype(bmt_c)::value;
                switch (w.G) {
                    case 32: hc_up_wmma_small_m_kernel<TX, BITS, 32, BMT><<<grid_small, block_small, 0, stream>>>(h, w.q, w.scale, w.minv, xp, norm_w, inv, T, d, w.K, up); break;
                    case 64: hc_up_wmma_small_m_kernel<TX, BITS, 64, BMT><<<grid_small, block_small, 0, stream>>>(h, w.q, w.scale, w.minv, xp, norm_w, inv, T, d, w.K, up); break;
                    default: hc_up_wmma_small_m_kernel<TX, BITS, 128, BMT><<<grid_small, block_small, 0, stream>>>(h, w.q, w.scale, w.minv, xp, norm_w, inv, T, d, w.K, up); break;
                }
            };
            if (T <= 16) go_small(std::integral_constant<int, 16>{});
            else go_small(std::integral_constant<int, 32>{});
        } else if (T >= 1024) {
            switch (w.G) {
                case 32: hc_up_wmma_kc64_occ_kernel<TX, BITS, 32><<<grid, block, 0, stream>>>(h, w.q, w.scale, w.minv, xp, norm_w, inv, T, d, w.K, up); break;
                case 64: hc_up_wmma_kc64_occ_kernel<TX, BITS, 64><<<grid, block, 0, stream>>>(h, w.q, w.scale, w.minv, xp, norm_w, inv, T, d, w.K, up); break;
                default: hc_up_wmma_kc64_occ_kernel<TX, BITS, 128><<<grid, block, 0, stream>>>(h, w.q, w.scale, w.minv, xp, norm_w, inv, T, d, w.K, up); break;
            }
        } else {
            switch (w.G) {
                case 32: hc_up_wmma_kernel<TX, BITS, 32><<<grid, block, 0, stream>>>(h, w.q, w.scale, w.minv, xp, norm_w, inv, T, d, w.K, up); break;
                case 64: hc_up_wmma_kernel<TX, BITS, 64><<<grid, block, 0, stream>>>(h, w.q, w.scale, w.minv, xp, norm_w, inv, T, d, w.K, up); break;
                default: hc_up_wmma_kernel<TX, BITS, 128><<<grid, block, 0, stream>>>(h, w.q, w.scale, w.minv, xp, norm_w, inv, T, d, w.K, up); break;
            }
        }
    };
    if (act == Act::F32) run(float{});
    else run(uint16_t{});
    STRIX_HIP_CHECK_LAUNCH(fn, " Q", BITS, " ", act_name(act), " T=", T, " d=", d, " r=", w.K, " G=", w.G);
}

}  // namespace

size_t hc_wmma_workspace_bytes(int64_t T, int64_t H, int64_t R) {
    STRIX_CHECK(T >= 1 && H >= 1 && R >= 1, "hc_wmma_workspace_bytes: T = ", T, ", H = ", H, ", R = ", R);
    return (size_t)(H * T * R) * 4;
}

void hc_mix_down_wmma(const void *x, const Q4DeviceView &w, int64_t T, int64_t H, int64_t d, int64_t r, bool inject,
                      float eps, float *h, float *w_in, float *inv, float *ws, size_t ws_bytes, Act act,
                      hipStream_t stream, bool inv_ready) {
    mix_down<4>(x, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, T, H, d, r, inject, eps, h, w_in, inv, ws, ws_bytes, act,
                stream, inv_ready);
}
void hc_mix_down_wmma(const void *x, const Q8DeviceView &w, int64_t T, int64_t H, int64_t d, int64_t r, bool inject,
                      float eps, float *h, float *w_in, float *inv, float *ws, size_t ws_bytes, Act act,
                      hipStream_t stream, bool inv_ready) {
    mix_down<8>(x, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, T, H, d, r, inject, eps, h, w_in, inv, ws, ws_bytes, act,
                stream, inv_ready);
}
void hc_mix_up_wmma(const float *h, const Q4ChunkMajorView &w, const void *x, const float *norm_w, const float *inv,
                    int64_t T, int64_t H, int64_t d, void *u, Act act, hipStream_t stream) {
    mix_up<4>(h, {w.q, w.scale, w.minv, w.N, w.K, w.G}, x, norm_w, inv, T, H, d, u, act, stream);
}
void hc_mix_up_wmma(const float *h, const Q8ChunkMajorView &w, const void *x, const float *norm_w, const float *inv,
                    int64_t T, int64_t H, int64_t d, void *u, Act act, hipStream_t stream) {
    mix_up<8>(h, {w.q, w.scale, w.minv, w.N, w.K, w.G}, x, norm_w, inv, T, H, d, u, act, stream);
}

}  // namespace strix::kernels

namespace strix::kernels {

void hc_inject_inv(void *x, const float *w_in, const void *y, int64_t T, int64_t H, int64_t d, float eps, float *inv,
                   Act act, hipStream_t stream) {
    const char *fn = "hc_inject_inv";
    STRIX_CHECK(H == kH, fn, ": H = ", H, " streams, only ", kH, " is supported");
    STRIX_CHECK(T >= 1 && T <= 0x7fffffff && d >= 1 && d <= (1 << 20), fn, ": T = ", T, ", d = ", d);
    STRIX_CHECK(x != nullptr && w_in != nullptr && y != nullptr && inv != nullptr, fn, ": null pointer (x=", x,
                ", w_in=", (const void *)w_in, ", y=", y, ", inv=", (void *)inv, ")");
    STRIX_CHECK(std::isfinite(eps) && eps > 0.f, fn, ": eps must be finite and > 0, got ", eps);
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    const size_t es = act == Act::F32 ? 4 : 2;
    const auto xb = reinterpret_cast<uintptr_t>(x), yb = reinterpret_cast<uintptr_t>(y);
    STRIX_CHECK(yb + (uintptr_t)(T * d) * es <= xb || xb + (uintptr_t)(T * H * d) * es <= yb, fn,
                ": y overlaps the streams x");
    if (act == Act::F32) {
        hc_inject_inv_kernel<float><<<(unsigned)T, kInvThreads, 0, stream>>>(static_cast<float *>(x), w_in,
                                                                             static_cast<const float *>(y), d, eps, inv);
    } else {
        hc_inject_inv_kernel<uint16_t><<<(unsigned)T, kInvThreads, 0, stream>>>(static_cast<uint16_t *>(x), w_in,
                                                                                static_cast<const uint16_t *>(y), d, eps,
                                                                                inv);
    }
    STRIX_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " T=", T, " d=", d);
}

}  // namespace strix::kernels
