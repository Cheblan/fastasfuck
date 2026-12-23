// Device half of test_mistral5_kernels' check of the pair rule (kernels/moe_mxfp4_pairs.hiph) on V_DOT2_F32_BF16.

#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/math_utils.hpp"

#include <cstdint>

namespace {

__device__ __forceinline__ uint32_t next_random(uint32_t &state) {  // splitmix32
    uint32_t z = state += 0x9E3779B9u;
    z = (z ^ (z >> 16)) * 0x21F0AAADu;
    z = (z ^ (z >> 15)) * 0x735A2D97u;
    return z ^ (z >> 15);
}

// 16 random accumulators a thread: +0 and every normal exponent, all that a dot2 chain can hold besides Inf and NaN.
// count[0]: results that differ from the accumulator with two zero inputs, over the zeros' four sign pairs.
// count[1]: results that depend on the sign of a zero input's weight while its partner is nonzero.
// count[2]: results of a 16-step chain from +0 over products below 2^-124 that are -0 or denormal, which two zero
//           inputs would change. count[3]: its results that are +0.
__launch_bounds__(256) __global__ void dot2_zero_pair_kernel(uint32_t *count) {
    uint32_t state = (blockIdx.x * 256 + threadIdx.x) * 0x10001u, both = 0u, one = 0u, low = 0u, zero = 0u;
    float chain = 0.0f;
    for (int i = 0; i < 16; ++i) {
        uint32_t acc = next_random(state);
        if (((acc >> 23) & 0xFFu) % 255u == 0u) acc = 0u;
        const uint32_t w = (next_random(state) & 0x83FF83FFu) | 0x3C003C00u;  // two BF16 of either sign in [2^-7, 2)
        const float a = __uint_as_float(acc);
#pragma unroll
        for (uint32_t z = 0; z < 4; ++z) {
            both += __float_as_uint(faf::kernels::dot2(w, (z & 1u) << 15 | (z >> 1) << 31, a)) != acc;
        }
        const uint32_t x = (next_random(state) & 0x3FFu) | 0x3C00u;  // the even input; the odd one is +0
        const float near = __uint_as_float((acc & 0x807FFFFFu) | 0x3F000000u);
        one += __float_as_uint(faf::kernels::dot2(w, x, near)) !=
               __float_as_uint(faf::kernels::dot2(w ^ 0x80000000u, x, near));
        chain = faf::kernels::dot2(w, next_random(state) & 0x00FF00FFu, chain);
        const uint32_t c = __float_as_uint(chain);
        zero += c == 0u;
        low += c != 0u && ((c >> 23) & 0xFFu) == 0u;
    }
    atomicAdd(&count[0], both);
    atomicAdd(&count[1], one);
    atomicAdd(&count[2], low);
    atomicAdd(&count[3], zero);
}

}  // namespace

// Adds to count[0..3] over groups * 4096 accumulators.
void dot2_zero_pairs(int groups, uint32_t *count, hipStream_t stream) {
    hipLaunchKernelGGL(dot2_zero_pair_kernel, dim3(static_cast<unsigned>(groups)), dim3(256), 0, stream, count);
    FAF_HIP_CHECK(hipGetLastError(), "dot2_zero_pairs launch");
}
