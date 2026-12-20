#include "kernels/moe_grouped_impl.hiph"

namespace faf::kernels {

void linear_q5_experts_gather_grouped_swiglu(const void *x, const Q5DeviceView &w, int64_t E, const void *ws,
                                             size_t ws_bytes, int64_t M, int64_t A, void *h, Act act, MoeMath math,
                                             hipStream_t stream, bool h_f16, bool linear_h) {
    experts_gather_grouped_swiglu<5>("linear_q5_experts_gather_grouped_swiglu", x,
                                     {w.q, w.scale, w.minv, w.N, w.K, w.G}, E, ws, ws_bytes, M, A, h, act, math, stream,
                                     h_f16, w.layout == Q5Layout::Panel16, linear_h);
}


}  // namespace faf::kernels
