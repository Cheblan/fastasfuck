#include "kernels/clamped_relu2.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/math_utils.hpp"

namespace faf::kernels {

namespace {

template <typename T>
__launch_bounds__(256) __global__
void clamped_relu2_kernel(const T *__restrict__ x, T *__restrict__ out, int64_t N, float clamp_scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float v = load(x, i);
    const float c = clamp_scale * tanhf(v / clamp_scale);
    const float r = fmaxf(0.0f, c);
    store(out, i, r * r);
}

template <typename T>
__launch_bounds__(128) FAF_CUMODE __global__
void fwht128_out_clamped_relu2_fwht128_in_f16_kernel(const float *__restrict__ y_rot, const float *__restrict__ sv,
                                                     const float *__restrict__ next_su,
                                                     uint16_t *__restrict__ out_rot_f16, int64_t M, int64_t N,
                                                     float clamp_scale) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 4 + wave;
    const int64_t m = static_cast<int64_t>(blockIdx.y);
    if (m >= M || (b << 7) >= N) return;

    const int64_t d_base = (b << 7) + (lane << 2);
    const int64_t off = m * N + d_base;

    const float4 y4 = *reinterpret_cast<const float4 *>(y_rot + off);
    float v0 = y4.x, v1 = y4.y, v2 = y4.z, v3 = y4.w;
    fwht128_wave(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
    if (sv != nullptr) {
        const float4 sv4 = *reinterpret_cast<const float4 *>(sv + d_base);
        v0 *= sv4.x;
        v1 *= sv4.y;
        v2 *= sv4.z;
        v3 *= sv4.w;
    }

    auto act_fn = [&](float x) {
        x = as_stored<T>(x);
        const float c = clamp_scale * tanhf(x / clamp_scale);
        const float r = fmaxf(0.0f, c);
        return as_stored<T>(r * r);
    };
    v0 = act_fn(v0);
    v1 = act_fn(v1);
    v2 = act_fn(v2);
    v3 = act_fn(v3);

    if (next_su != nullptr) {
        const float4 su4 = *reinterpret_cast<const float4 *>(next_su + d_base);
        v0 *= su4.x;
        v1 *= su4.y;
        v2 *= su4.z;
        v3 *= su4.w;
    }
    fwht128_wave(v0, v1, v2, v3, lane);
    const uint64_t packed =
        static_cast<uint64_t>(fwht_f32_to_f16(v0 * kInvSqrt128)) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v1 * kInvSqrt128)) << 16) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v2 * kInvSqrt128)) << 32) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v3 * kInvSqrt128)) << 48);
    *reinterpret_cast<uint64_t *>(out_rot_f16 + off) = packed;
}

}  // namespace

void clamped_relu2(const void *x, void *out, int64_t N, float clamp_scale, Act act, hipStream_t stream) {
    if (N <= 0) return;
    const dim3 grid(static_cast<unsigned>((N + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(clamped_relu2_kernel<uint16_t>, grid, dim3(256), 0, stream, static_cast<const uint16_t *>(x),
                           static_cast<uint16_t *>(out), N, clamp_scale);
    } else {
        hipLaunchKernelGGL(clamped_relu2_kernel<float>, grid, dim3(256), 0, stream, static_cast<const float *>(x),
                           static_cast<float *>(out), N, clamp_scale);
    }
    FAF_HIP_CHECK(hipGetLastError(), "clamped_relu2 launch");
}

void fwht128_out_clamped_relu2_fwht128_in_f16(const float *y_rot, const float *sv, const float *next_su,
                                              uint16_t *out_rot_f16, int64_t M, int64_t N, float clamp_scale, Act act,
                                              hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    FAF_CHECK((N % 128) == 0, "fwht128_out_clamped_relu2_fwht128_in_f16: N must be multiple of 128");
    const dim3 grid(static_cast<unsigned>(((N / 128) + 3) / 4), static_cast<unsigned>(M));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(fwht128_out_clamped_relu2_fwht128_in_f16_kernel<uint16_t>, grid, dim3(128), 0, stream, y_rot,
                           sv, next_su, out_rot_f16, M, N, clamp_scale);
    } else {
        hipLaunchKernelGGL(fwht128_out_clamped_relu2_fwht128_in_f16_kernel<float>, grid, dim3(128), 0, stream, y_rot, sv,
                           next_su, out_rot_f16, M, N, clamp_scale);
    }
    FAF_HIP_CHECK(hipGetLastError(), "fwht128_out_clamped_relu2_fwht128_in_f16 launch");
}

}  // namespace faf::kernels
