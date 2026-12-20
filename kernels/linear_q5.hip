#include "kernels/linear_q5.hpp"

#include "common/hip_check.hpp"
#include "kernels/linear_q_common.hpp"

#include <cstdint>

namespace faf::kernels {

void linear_q5(const void *x, const Q5DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    linear_q_dense<5>("linear_q5", x, w, y, M, act, out_act, stream);
}

}  // namespace faf::kernels
