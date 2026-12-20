#include "kernels/linear_wmma_impl.hiph"

namespace strix::kernels {

void linear_q6_wmma(const void *x, const Q6DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    STRIX_CHECK(w.K % 64 == 0, "linear_q6_wmma: K = ", w.K, " is not a multiple of 64 (the Q6 layout's)");
    linear_wmma<6>("linear_q6_wmma", x, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, y, M, act, out_act, stream);
}

void linear_q6_wmma_packed(const uint16_t *x_packed, const Q6DeviceView &w, void *y, int64_t M, Act out_act,
                           hipStream_t stream) {
    STRIX_CHECK(w.K % 64 == 0, "linear_q6_wmma_packed: K = ", w.K, " is not a multiple of 64 (the Q6 layout's)");
    linear_wmma_packed<6>("linear_q6_wmma_packed", x_packed, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, y, M,
                          out_act, stream);
}

}  // namespace strix::kernels
