#pragma once

// Runtime refusal-direction rank-1 projection (no weight edits):
//   y[t, :] <- y[t, :] - w * r * (r . y[t, :])
// Applied in-place to sublayer outputs (mixer and MLP) before residual / HC injection.

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>
#include <vector>

namespace faf {

struct AblitSpec {
    int64_t hidden = 0;
    int64_t rank = 1;
    bool per_layer = false;
    bool positive_only = false;
    std::vector<float> attn_w;
    std::vector<float> mlp_w;
    std::vector<float> r;
};

namespace kernels {

void ablit_project(void *y, const float *r, float w, int64_t T, int64_t D, Act act, hipStream_t stream,
                   bool positive_only = false);

}  // namespace kernels
}  // namespace faf
