#include "kernels/hc_wmma_impl.hiph"

namespace faf::kernels {

void hc_mix_down_wmma(const void *x, const Q4DeviceView &w, int64_t T, int64_t H, int64_t d, int64_t r, bool inject,
                      float eps, float *h, float *w_in, float *inv, float *ws, size_t ws_bytes, Act act,
                      hipStream_t stream, bool inv_ready) {
    mix_down<4>(x, {w.q, w.scale, w.minv, w.N, w.K, w.G, w.layout}, T, H, d, r, inject, eps, h, w_in, inv, ws, ws_bytes, act,
                stream, inv_ready);
}

}  // namespace faf::kernels
