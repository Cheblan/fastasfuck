#include "kernels/moe_grouped_impl.hiph"

namespace faf::kernels {

void linear_q4_experts_gather_grouped(const void *x, const Q4DeviceView &w, int64_t E, const void *ws,
                                      size_t ws_bytes, int64_t M, int64_t A, void *y, Act act, MoeMath math,
                                      hipStream_t stream) {
    experts_gather_grouped<4>("linear_q4_experts_gather_grouped", x, w, E, ws, ws_bytes, M, A, y, act, math, stream,
                              w.layout == WeightLayout::Panel16);
}


}  // namespace faf::kernels
