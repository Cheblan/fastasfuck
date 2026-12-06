#pragma once

// Internal device helpers for Block-128 Fast Walsh-Hadamard Transform (FWHT-128)
// and activation bit conversions. Included by .hip files only.

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

constexpr int kFwhtBlockElems = 128;
constexpr float kInvSqrt128 = 0.08838834764831845f;  // 1 / sqrt(128)

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)

__device__ __forceinline__ float fwht_bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

__device__ __forceinline__ uint16_t fwht_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint16_t fwht_f32_to_f16(float f) {
    _Float16 h = (_Float16)f;
    uint16_t bits;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return bits;
}

__device__ __forceinline__ void fwht128_wave(float &v0, float &v1, float &v2, float &v3, int lane) {
    // Stage 0: stride 1
    {
        float a0 = v0 + v1, a1 = v0 - v1;
        float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0;
        v1 = a1;
        v2 = a2;
        v3 = a3;
    }
    // Stage 1: stride 2
    {
        float a0 = v0 + v2, a2 = v0 - v2;
        float a1 = v1 + v3, a3 = v1 - v3;
        v0 = a0;
        v1 = a1;
        v2 = a2;
        v3 = a3;
    }
    // Stages 2..6: strides 4..64 via Wave32 XOR shuffles across lanes
#pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        const bool hi = (lane & d) != 0;
        float o0 = __shfl_xor(v0, d, 32);
        float o1 = __shfl_xor(v1, d, 32);
        float o2 = __shfl_xor(v2, d, 32);
        float o3 = __shfl_xor(v3, d, 32);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
}

#endif

}  // namespace strix::kernels
