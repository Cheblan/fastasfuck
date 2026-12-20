#include "kernels/hc_wmma_impl.hiph"

namespace faf::kernels {

void hc_mix_up_wmma(const float *h, const Q4ChunkMajorView &w, const void *x, const float *norm_w, const float *inv,
                    int64_t T, int64_t H, int64_t d, void *u, Act act, hipStream_t stream) {
    mix_up<4>(h, {w.q, w.scale, w.minv, w.N, w.K, w.G}, x, norm_w, inv, T, H, d, u, act, stream);
}

}  // namespace faf::kernels
