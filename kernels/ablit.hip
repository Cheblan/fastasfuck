#include "kernels/ablit.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <cmath>
#include <cstdint>

namespace strix::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ inline float bf16_bits_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

__device__ inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ inline float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
}

template <typename T>
__global__ void __launch_bounds__(kThreads) ablit_project_kernel(T *y, const float *r, float w, int64_t D) {
    __shared__ float warp_sums[kWarps];
    __shared__ float s_scale;

    const int64_t row = (int64_t)blockIdx.x;
    T *row_y = y + row * D;

    float acc = 0.0f;
    for (int64_t d = (int64_t)threadIdx.x; d < D; d += kThreads) {
        const float yf = [&] {
            if constexpr (sizeof(T) == 2) return bf16_bits_to_f32(row_y[d]);
            else return row_y[d];
        }();
        acc = fmaf(yf, r[d], acc);
    }

    acc = warp_reduce_sum(acc);
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float total = (lane < kWarps) ? warp_sums[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_scale = w * total;
    }
    __syncthreads();

    const float scale = s_scale;
    for (int64_t d = (int64_t)threadIdx.x; d < D; d += kThreads) {
        if constexpr (sizeof(T) == 2) {
            const float yf = bf16_bits_to_f32(row_y[d]);
            row_y[d] = f32_to_bf16_bits(fmaf(-scale, r[d], yf));
        } else {
            row_y[d] = fmaf(-scale, r[d], row_y[d]);
        }
    }
}

}  // namespace

void ablit_project(void *y, const float *r, float w, int64_t T, int64_t D, Act act, hipStream_t stream) {
    if (w == 0.0f) return;
    STRIX_CHECK(y != nullptr && r != nullptr, "ablit_project: null pointer (y=", y, ", r=", (const void *)r, ")");
    STRIX_CHECK(std::isfinite(w), "ablit_project: non-finite w = ", w);
    STRIX_CHECK(T >= 1 && T <= 65535, "ablit_project: T = ", T, ", expected 1..65535");
    STRIX_CHECK(D >= 1 && D <= (1ll << 24), "ablit_project: D = ", D, ", expected 1..2^24");
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, "ablit_project: unsupported activation dtype ", (int)act);
    const size_t es = act == Act::F32 ? 4 : 2;
    STRIX_CHECK(reinterpret_cast<uintptr_t>(y) % es == 0 && reinterpret_cast<uintptr_t>(r) % 4 == 0,
                "ablit_project: unaligned pointer (y=", y, ", r=", (const void *)r, ")");

    dim3 grid((unsigned)T), block(kThreads);
    if (act == Act::F32)
        ablit_project_kernel<float><<<grid, block, 0, stream>>>(static_cast<float *>(y), r, w, D);
    else
        ablit_project_kernel<uint16_t><<<grid, block, 0, stream>>>(static_cast<uint16_t *>(y), r, w, D);
    STRIX_HIP_CHECK_LAUNCH("ablit_project ", act_name(act), " T=", T, " D=", D);
}

}  // namespace strix::kernels
