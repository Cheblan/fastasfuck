#pragma once

// Residual add for the decoder layers:
// x = x + y in place, element-wise, FP32 add and one rounding to the
// activation dtype - the same values as transformers' add in either dtype.

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

// x, y: n elements of the activation dtype. y must not overlap x (except
// y == x, which doubles x).
void residual_add(void *x, const void *y, int64_t n, Act act, hipStream_t stream);

// Out-of-place elementwise residual add: out[i] = a[i] + b[i].
void residual_add(const void *a, const void *b, void *out, int64_t N, Act act, hipStream_t stream);

// Concatenate along last dim: out[t, 0..D-1] = a[t], out[t, D..2D-1] = b[t].
void concat_last_dim(const void *a, const void *b, void *out, int64_t T, int64_t D, Act act, hipStream_t stream);

}  // namespace faf::kernels
