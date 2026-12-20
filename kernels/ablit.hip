#include "kernels/ablit.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"

#include <cmath>
#include <cstdint>

namespace faf::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ inline float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
ablit_project_kernel(T *y, const float *r, float w, int64_t D, bool positive_only) {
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
        if (lane == 0) s_scale = (positive_only && total <= 0.0f) ? 0.0f : (w * total);
    }
    __syncthreads();

    const float scale = s_scale;
    if (scale == 0.0f) return;
    for (int64_t d = (int64_t)threadIdx.x; d < D; d += kThreads) {
        if constexpr (sizeof(T) == 2) {
            const float yf = bf16_bits_to_f32(row_y[d]);
            row_y[d] = f32_to_bf16_bits(fmaf(-scale, r[d], yf));
        } else {
            row_y[d] = fmaf(-scale, r[d], row_y[d]);
        }
    }
}

// Fast register-cached BF16 path for D <= 4096 (<= 2 uint4 iterations per thread at kThreads = 256).
// Uses scalar variables (no local arrays) so LLVM keeps everything in VGPRs with 0 B scratch/private memory.
__global__ void __launch_bounds__(kThreads)
ablit_project_bf16_vec8_kernel(uint16_t *y, const float *r, float w, int64_t D, bool positive_only) {
    __shared__ float warp_sums[kWarps];
    __shared__ float s_scale;

    const int64_t row = (int64_t)blockIdx.x;
    uint16_t *row_y = y + row * D;
    const int64_t n_vec = D >> 3;
    auto *yv = reinterpret_cast<uint4 *>(row_y);
    const auto *rv = reinterpret_cast<const float4 *>(r);

    const int64_t v0 = (int64_t)threadIdx.x;
    const int64_t v1 = v0 + kThreads;
    const bool has0 = v0 < n_vec;
    const bool has1 = v1 < n_vec;

    uint4 y0{}, y1{};
    float4 r0l{}, r0h{}, r1l{}, r1h{};
    float acc = 0.0f;

    auto dot_vec8 = [&](const uint4 &y4, const float4 &rl, const float4 &rh) {
        const uint16_t *yp = reinterpret_cast<const uint16_t *>(&y4);
        acc = fmaf(bf16_bits_to_f32(yp[0]), rl.x, acc);
        acc = fmaf(bf16_bits_to_f32(yp[1]), rl.y, acc);
        acc = fmaf(bf16_bits_to_f32(yp[2]), rl.z, acc);
        acc = fmaf(bf16_bits_to_f32(yp[3]), rl.w, acc);
        acc = fmaf(bf16_bits_to_f32(yp[4]), rh.x, acc);
        acc = fmaf(bf16_bits_to_f32(yp[5]), rh.y, acc);
        acc = fmaf(bf16_bits_to_f32(yp[6]), rh.z, acc);
        acc = fmaf(bf16_bits_to_f32(yp[7]), rh.w, acc);
    };

    if (has0) {
        y0 = yv[v0];
        r0l = rv[v0 * 2];
        r0h = rv[v0 * 2 + 1];
        dot_vec8(y0, r0l, r0h);
    }
    if (has1) {
        y1 = yv[v1];
        r1l = rv[v1 * 2];
        r1h = rv[v1 * 2 + 1];
        dot_vec8(y1, r1l, r1h);
    }

    acc = warp_reduce_sum(acc);
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float total = (lane < kWarps) ? warp_sums[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) s_scale = (positive_only && total <= 0.0f) ? 0.0f : (w * total);
    }
    __syncthreads();

    const float scale = s_scale;
    if (scale == 0.0f) return;

    auto write_vec8 = [&](int64_t v, uint4 y4, const float4 &rl, const float4 &rh) {
        uint16_t *yp = reinterpret_cast<uint16_t *>(&y4);
        yp[0] = f32_to_bf16_bits(fmaf(-scale, rl.x, bf16_bits_to_f32(yp[0])));
        yp[1] = f32_to_bf16_bits(fmaf(-scale, rl.y, bf16_bits_to_f32(yp[1])));
        yp[2] = f32_to_bf16_bits(fmaf(-scale, rl.z, bf16_bits_to_f32(yp[2])));
        yp[3] = f32_to_bf16_bits(fmaf(-scale, rl.w, bf16_bits_to_f32(yp[3])));
        yp[4] = f32_to_bf16_bits(fmaf(-scale, rh.x, bf16_bits_to_f32(yp[4])));
        yp[5] = f32_to_bf16_bits(fmaf(-scale, rh.y, bf16_bits_to_f32(yp[5])));
        yp[6] = f32_to_bf16_bits(fmaf(-scale, rh.z, bf16_bits_to_f32(yp[6])));
        yp[7] = f32_to_bf16_bits(fmaf(-scale, rh.w, bf16_bits_to_f32(yp[7])));
        yv[v] = y4;
    };

    if (has0) write_vec8(v0, y0, r0l, r0h);
    if (has1) write_vec8(v1, y1, r1l, r1h);
}

}  // namespace

void ablit_project(void *y, const float *r, float w, int64_t T, int64_t D, Act act, hipStream_t stream,
                   bool positive_only) {
    if (w == 0.0f) return;
    FAF_CHECK(y != nullptr && r != nullptr, "ablit_project: null pointer (y=", y, ", r=", (const void *)r, ")");
    FAF_CHECK(std::isfinite(w), "ablit_project: non-finite w = ", w);
    FAF_CHECK(T >= 1 && T <= 65535, "ablit_project: T = ", T, ", expected 1..65535");
    FAF_CHECK(D >= 1 && D <= (1ll << 24), "ablit_project: D = ", D, ", expected 1..2^24");
    FAF_CHECK(act == Act::F32 || act == Act::BF16, "ablit_project: unsupported activation dtype ", (int)act);
    const size_t es = act == Act::F32 ? 4 : 2;
    FAF_CHECK(reinterpret_cast<uintptr_t>(y) % es == 0 && reinterpret_cast<uintptr_t>(r) % 4 == 0,
                "ablit_project: unaligned pointer (y=", y, ", r=", (const void *)r, ")");

    dim3 grid((unsigned)T), block(kThreads);
    if (act == Act::F32) {
        ablit_project_kernel<float><<<grid, block, 0, stream>>>(static_cast<float *>(y), r, w, D, positive_only);
    } else if (D <= 4096 && (D % 8) == 0 && reinterpret_cast<uintptr_t>(y) % 16 == 0 &&
               reinterpret_cast<uintptr_t>(r) % 16 == 0) {
        ablit_project_bf16_vec8_kernel<<<grid, block, 0, stream>>>(static_cast<uint16_t *>(y), r, w, D, positive_only);
    } else {
        ablit_project_kernel<uint16_t><<<grid, block, 0, stream>>>(static_cast<uint16_t *>(y), r, w, D, positive_only);
    }
    FAF_HIP_CHECK_LAUNCH("ablit_project ", act_name(act), " T=", T, " D=", D);
}

}  // namespace faf::kernels
