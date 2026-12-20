#include "kernels/hc_wmma.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/wmma_gemm.hpp"

#include <cmath>
#include <cstdint>

namespace faf::kernels {

namespace {

constexpr int kH = 4;
constexpr int kInvThreads = 256;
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

    __shared__ float red[kH][kInvThreads];
    if constexpr (sizeof(T) == 2) {
        if ((d & 7) == 0 && reinterpret_cast<uintptr_t>(y) % 16 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0) {
            __shared__ __attribute__((aligned(16))) uint16_t smem[kH][2048];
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
        } else {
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
        }
        goto done_vec;
    }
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
done_vec:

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


}  // namespace

namespace detail {
void launch_hc_inv(const void *x, int64_t T, int64_t d, float eps, float *inv, Act act, hipStream_t stream) {
    if (act == Act::F32) {
        hc_inv_kernel<float><<<(unsigned)T, kInvThreads, 0, stream>>>(static_cast<const float *>(x), d, eps, inv);
    } else {
        hc_inv_kernel<uint16_t><<<(unsigned)T, kInvThreads, 0, stream>>>(static_cast<const uint16_t *>(x), d, eps, inv);
    }
}
void launch_hc_down_epilogue(const float *ws, const float *inv, int64_t T, int64_t R, int64_t r,
                             float *h, float *w_in, hipStream_t stream) {
    const unsigned epi_blocks = (unsigned)((T * R + 255) / 256);
    hc_down_epilogue_kernel<<<epi_blocks, 256, 0, stream>>>(ws, inv, T, R, r, h, w_in);
}
}  // namespace detail

size_t hc_wmma_workspace_bytes(int64_t T, int64_t H, int64_t R) {
    FAF_CHECK(T >= 1 && H >= 1 && R >= 1, "hc_wmma_workspace_bytes: T = ", T, ", H = ", H, ", R = ", R);
    return (size_t)(H * T * R) * 4;
}


void hc_inject_inv(void *x, const float *w_in, const void *y, int64_t T, int64_t H, int64_t d, float eps, float *inv,
                   Act act, hipStream_t stream) {
    const char *fn = "hc_inject_inv";
    FAF_CHECK(H == kH, fn, ": H = ", H, " streams, only ", kH, " is supported");
    FAF_CHECK(T >= 1 && T <= 0x7fffffff && d >= 1 && d <= (1 << 20), fn, ": T = ", T, ", d = ", d);
    FAF_CHECK(x != nullptr && w_in != nullptr && y != nullptr && inv != nullptr, fn, ": null pointer (x=", x,
                ", w_in=", (const void *)w_in, ", y=", y, ", inv=", (void *)inv, ")");
    FAF_CHECK(std::isfinite(eps) && eps > 0.f, fn, ": eps must be finite and > 0, got ", eps);
    FAF_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    const size_t es = act == Act::F32 ? 4 : 2;
    const auto xb = reinterpret_cast<uintptr_t>(x), yb = reinterpret_cast<uintptr_t>(y);
    FAF_CHECK(yb + (uintptr_t)(T * d) * es <= xb || xb + (uintptr_t)(T * H * d) * es <= yb, fn,
                ": y overlaps the streams x");
    if (act == Act::F32) {
        hc_inject_inv_kernel<float><<<(unsigned)T, kInvThreads, 0, stream>>>(static_cast<float *>(x), w_in,
                                                                             static_cast<const float *>(y), d, eps, inv);
    } else {
        hc_inject_inv_kernel<uint16_t><<<(unsigned)T, kInvThreads, 0, stream>>>(static_cast<uint16_t *>(x), w_in,
                                                                                static_cast<const uint16_t *>(y), d, eps,
                                                                                inv);
    }
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), " T=", T, " d=", d);
}

}  // namespace faf::kernels
