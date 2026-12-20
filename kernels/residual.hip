#include "kernels/residual.hpp"

#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"

#include <cstdint>

namespace faf::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int64_t kMaxElems = 1ll << 40;  // far above any real activation; catches a size mix-up

__global__ void __launch_bounds__(kThreads) add_f32(float *x, const float *y, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        x[i] += y[i];
}

__global__ void __launch_bounds__(kThreads) add_bf16(uint16_t *x, const uint16_t *y, int64_t n) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
        x[i] = f32_to_bf16_bits(bf16_bits_to_f32(x[i]) + bf16_bits_to_f32(y[i]));
}

}  // namespace

void residual_add(void *x, const void *y, int64_t n, Act act, hipStream_t stream) {
    FAF_CHECK(x != nullptr && y != nullptr, "residual_add: null pointer (x=", x, ", y=", y, ")");
    FAF_CHECK(n >= 1 && n <= kMaxElems, "residual_add: n = ", n, ", expected 1..", kMaxElems);
    FAF_CHECK(act == Act::F32 || act == Act::BF16, "residual_add: unsupported activation dtype ", (int)act);
    const int64_t es = act == Act::F32 ? 4 : 2;
    FAF_CHECK(reinterpret_cast<uintptr_t>(x) % es == 0 && reinterpret_cast<uintptr_t>(y) % es == 0,
                "residual_add: x = ", x, ", y = ", y, " not aligned to ", es, " bytes for ", act_name(act));
    const auto xb = reinterpret_cast<uintptr_t>(x), yb = reinterpret_cast<uintptr_t>(y);
    FAF_CHECK(x == y || xb + (uintptr_t)(n * es) <= yb || yb + (uintptr_t)(n * es) <= xb, "residual_add: y [", y,
                ", +", n * es, " B) partly overlaps x [", x, ", +", n * es, " B)");
    const int64_t blocks = (n + kThreads - 1) / kThreads;
    dim3 grid((unsigned)(blocks < 65535 * 16 ? blocks : 65535 * 16)), block(kThreads);
    if (act == Act::F32)
        add_f32<<<grid, block, 0, stream>>>(static_cast<float *>(x), static_cast<const float *>(y), n);
    else
        add_bf16<<<grid, block, 0, stream>>>(static_cast<uint16_t *>(x), static_cast<const uint16_t *>(y), n);
    FAF_HIP_CHECK_LAUNCH("residual_add ", act_name(act), " n=", n);
}

namespace {

template <typename T>
__launch_bounds__(256) __global__
void residual_add_out_kernel(const T *__restrict__ a, const T *__restrict__ b, T *__restrict__ out, int64_t N) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) store(out, i, load(a, i) + load(b, i));
}

template <typename T>
__launch_bounds__(256) __global__
void concat_last_dim_kernel(const T *__restrict__ a, const T *__restrict__ b, T *__restrict__ out, int64_t T_len,
                            int64_t D) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = T_len * 2 * D;
    if (idx >= total) return;
    const int64_t t = idx / (2 * D);
    const int64_t c = idx - t * (2 * D);
    out[idx] = (c < D) ? a[t * D + c] : b[t * D + (c - D)];
}

}  // namespace

void residual_add(const void *a, const void *b, void *out, int64_t N, Act act, hipStream_t stream) {
    if (N <= 0) return;
    const dim3 grid(static_cast<unsigned>((N + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(residual_add_out_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(a), static_cast<const uint16_t *>(b),
                           static_cast<uint16_t *>(out), N);
    } else {
        hipLaunchKernelGGL(residual_add_out_kernel<float>, grid, dim3(256), 0, stream,
                           static_cast<const float *>(a), static_cast<const float *>(b),
                           static_cast<float *>(out), N);
    }
    FAF_HIP_CHECK(hipGetLastError(), "residual_add launch");
}

void concat_last_dim(const void *a, const void *b, void *out, int64_t T, int64_t D, Act act, hipStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(static_cast<unsigned>((T * 2 * D + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(concat_last_dim_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(a), static_cast<const uint16_t *>(b),
                           static_cast<uint16_t *>(out), T, D);
    } else {
        hipLaunchKernelGGL(concat_last_dim_kernel<float>, grid, dim3(256), 0, stream,
                           static_cast<const float *>(a), static_cast<const float *>(b),
                           static_cast<float *>(out), T, D);
    }
    FAF_HIP_CHECK(hipGetLastError(), "concat_last_dim launch");
}

}  // namespace faf::kernels
