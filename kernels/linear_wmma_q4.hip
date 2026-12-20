#include "kernels/linear_wmma_impl.hiph"

namespace strix::kernels {

void linear_q4_wmma(const void *x, const Q4DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    linear_wmma<4>("linear_q4_wmma", x, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, y, M, act, out_act, stream);
}

void linear_q4_wmma_packed(const uint16_t *x_packed, const Q4DeviceView &w, void *y, int64_t M, Act out_act,
                           hipStream_t stream) {
    linear_wmma_packed<4>("linear_q4_wmma_packed", x_packed, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, y, M,
                          out_act, stream);
}

}  // namespace strix::kernels
