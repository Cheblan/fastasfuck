#include "kernels/linear_wmma_impl.hiph"

namespace strix::kernels {

void linear_q5_wmma(const void *x, const Q5DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    STRIX_CHECK(w.K % 64 == 0, "linear_q5_wmma: K = ", w.K, " is not a multiple of 64 (the Q5 layout's)");
    linear_wmma<5>("linear_q5_wmma", x, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, y, M, act, out_act, stream);
}

void linear_q5_wmma_packed(const uint16_t *x_packed, const Q5DeviceView &w, void *y, int64_t M, Act out_act,
                           hipStream_t stream) {
    STRIX_CHECK(w.K % 64 == 0, "linear_q5_wmma_packed: K = ", w.K, " is not a multiple of 64 (the Q5 layout's)");
    linear_wmma_packed<5>("linear_q5_wmma_packed", x_packed, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, y, M,
                          out_act, stream);
}

}  // namespace strix::kernels
