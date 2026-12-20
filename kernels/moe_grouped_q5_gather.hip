#include "kernels/moe_grouped_impl.hiph"

namespace faf::kernels {

void linear_q5_experts_gather_grouped(const void *x, const Q5DeviceView &w, int64_t E, const void *ws,
                                      size_t ws_bytes, int64_t M, int64_t A, void *y, Act act, MoeMath math,
                                      hipStream_t stream) {
    experts_gather_grouped<5>("linear_q5_experts_gather_grouped", x, {w.q, w.scale, w.minv, w.N, w.K, w.G}, E, ws,
                              ws_bytes, M, A, y, act, math, stream, w.layout == Q5Layout::Panel16);
}


}  // namespace faf::kernels
