#pragma once

// Clamped squared-ReLU activation HIP kernels for mistral5.

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

// Elementwise clamped squared-ReLU: out[i] = relu(clamp_scale * tanh(x[i] / clamp_scale))^2
void clamped_relu2(const void *x, void *out, int64_t N, float clamp_scale, Act act, hipStream_t stream);

// Fused fwht128_out(y_rot, sv) -> clamped_relu2 -> fwht128_in_f16(next_su) between HT4 w1 and w2.
void fwht128_out_clamped_relu2_fwht128_in_f16(const float *y_rot, const float *sv, const float *next_su,
                                              uint16_t *out_rot_f16, int64_t M, int64_t N, float clamp_scale, Act act,
                                              hipStream_t stream);

}  // namespace faf::kernels
