#include "kernels/moe_grouped_impl.hiph"

namespace faf::kernels {

void linear_q8_experts_combine_grouped(const void *h, const Q8DeviceView &w, int64_t E, const int32_t *ids,
                                       const float *coef, const void *ws, size_t ws_bytes, float *partial, int64_t M,
                                       int64_t A, void *y, Act act, MoeMath math, hipStream_t stream,
                                       const MoeSharedAdd *shared, bool h_f16, bool linear_h) {
    experts_combine_grouped<8>("linear_q8_experts_combine_grouped", h, {w.q, w.scale, w.minv, w.N, w.K, w.G}, E, ids,
                               coef, ws, ws_bytes, partial, M, A, y, act, math, stream, shared, h_f16,
                               w.layout == WeightLayout::Panel16, linear_h);
}


}  // namespace faf::kernels
