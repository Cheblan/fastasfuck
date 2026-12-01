#pragma once

// Runtime refusal-direction rank-1 projection (no weight edits):
//   y[t, :] <- y[t, :] - w * r * (r . y[t, :])
// Applied in-place to sublayer outputs (mixer and MLP) before residual / HC injection.

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

void ablit_project(void *y, const float *r, float w, int64_t T, int64_t D, Act act, hipStream_t stream);

}  // namespace strix::kernels
