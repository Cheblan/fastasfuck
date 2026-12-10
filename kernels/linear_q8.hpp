#pragma once
// Q8-weight linear layer: y[M, N] = x[M, K] * dequant(W)^T, W in the Q8 layout (formats/q8.hpp), x/y F32 or BF16
// activations, FP32 accumulation. linear_q4's structure (kernels/linear_q4.hpp) at one code per byte: each lane
// loads 16 codes per 16-byte load (always within one group, G >= 32) and computes s * sum(x*q) + m * sum(x) per
// chunk; 1-8 waves per output row (split-K), partial sums meet in LDS; M == 1 has its own instantiation.
#include "kernels/types.hpp"
#include "runtime/q8_device.hpp"
#include "common/hip_runtime.hpp"
#include <cstdint>
namespace strix::kernels {
// Requires: q 16-byte aligned (so K % 16 == 0 rows stay aligned: implied by K % G == 0); x 16-byte aligned;
// y must not overlap x. out_act == act, or BF16 x -> F32 y (the accumulator stored unrounded).
void linear_q8(const void *x, const Q8DeviceView &w, void *y, int64_t M, Act act, hipStream_t stream);
void linear_q8(const void *x, const Q8DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream);

// Routed MoE expert kernels for Q8 weights (decode / MTP verify, mirroring kernels/linear_q4.hpp):
// w holds E stacked experts [E * N, K] (K % G == 0; Panel16 also requires N % 16 == 0 and K % 64 == 0).
// Out-of-range expert ids set err[0..2] and produce NaN for the affected slot / token row.
void linear_q8_experts_gather(const void *x, const Q8DeviceView &w, int64_t E, const int32_t *ids, int64_t M,
                              int64_t A, void *y, Act act, uint32_t *err, hipStream_t stream);
void linear_q8_experts_gather_swiglu(const void *x, const Q8DeviceView &w, int64_t E, const int32_t *ids, int64_t M,
                                     int64_t A, void *h, Act act, uint32_t *err, hipStream_t stream);
void linear_q8_experts_combine(const void *h, const Q8DeviceView &w, int64_t E, const int32_t *ids,
                               const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err,
                               hipStream_t stream);
}  // namespace strix::kernels
