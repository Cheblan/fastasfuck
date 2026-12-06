#pragma once

// Device-side LM-head LoRA arithmetic (kernels/logits_lora.hpp has the formula), shared by kernels/logits_lora.hip
// (whole rows) and kernels/draft2s.hip (the two-stage head's gathered candidates), so the delta a candidate gets is
// the one its full row would: the same fma chain over the same B row and z. The logit it is added to is each
// path's own - the gather's Q8 dot and linear_q8's sum in different FP32 orders (docs/CONFIGURATION.md 5.3) - so
// the two results agree to that rounding, not bit for bit.

#include "kernels/math_utils.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels::logits_lora_math {

// v + scale * dot(b_row, z_row): b_row = B's row of the token (BF16), z_row = A * h of the logits row (FP32).
__device__ __forceinline__ float add(float v, const uint16_t *b_row, const float *z_row, int rank, float scale) {
    float acc = 0.f;
    for (int j = 0; j < rank; ++j) acc = fmaf(bf16_bits_to_f32(b_row[j]), z_row[j], acc);
    return fmaf(scale, acc, v);
}

}  // namespace strix::kernels::logits_lora_math
