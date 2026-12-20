#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/hc_wmma.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace strix;
using namespace strix::kernels;

template <typename T>
struct DevBuf {
    T *p = nullptr;
    explicit DevBuf(size_t n) { STRIX_HIP_CHECK(hipMalloc(&p, n * sizeof(T)), "hipMalloc"); }
    ~DevBuf() { if (p) (void)hipFree(p); }
};

static double bench_ms(hipEvent_t e0, hipEvent_t e1, int iters, auto fn) {
    fn();
    STRIX_HIP_CHECK(hipDeviceSynchronize(), "warmup");
    STRIX_HIP_CHECK(hipEventRecord(e0, nullptr), "e0");
    for (int i = 0; i < iters; ++i) fn();
    STRIX_HIP_CHECK(hipEventRecord(e1, nullptr), "e1");
    STRIX_HIP_CHECK(hipEventSynchronize(e1), "sync");
    float ms = 0.0f;
    STRIX_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    return (double)ms / iters;
}

int main() {
    hipEvent_t e0, e1;
    STRIX_HIP_CHECK(hipEventCreate(&e0), "ev0");
    STRIX_HIP_CHECK(hipEventCreate(&e1), "ev1");

    struct ModelShape {
        const char *name;
        int64_t T, H, d, r, G, layers;
    };
    const ModelShape shapes[] = {
        {"Qwen4   (T=8192, d=2048, r=256, Q8 G64)", 8192, 4, 2048, 256, 64, 40},
        {"Qwen3.8 (T=8192, d=2560, r=256, Q8 G64)", 8192, 4, 2560, 256, 64, 48},
    };
    const int iters = 10;

    for (const auto &s : shapes) {
        const int64_t K = s.H * s.d;
        const int64_t R_inj = s.r + s.H;
        const int64_t R_pad = (R_inj + 15) & ~15LL;
        const int64_t groups_down = K / s.G;
        const int64_t groups_up = s.r / s.G;

        DevBuf<uint16_t> x((size_t)(s.T * K));
        DevBuf<uint16_t> u((size_t)(s.T * s.d));
        DevBuf<uint16_t> y((size_t)(s.T * s.d));
        DevBuf<float> h((size_t)(s.T * s.r));
        DevBuf<float> w_in((size_t)(s.T * s.H));
        DevBuf<float> inv((size_t)(s.T * s.H));
        DevBuf<float> norm_w((size_t)K);
        DevBuf<float> ws(hc_wmma_workspace_bytes(s.T, s.H, R_inj) / 4);

        // Down Q8 Panel16
        DevBuf<uint8_t> dq((size_t)((R_pad / 16) * (K / 16) * 256));
        DevBuf<uint16_t> ds((size_t)(R_pad * groups_down)), dm((size_t)(R_pad * groups_down));
        // Up Q8 ChunkMajor
        DevBuf<uint8_t> uq((size_t)(K * s.r));
        DevBuf<uint16_t> us((size_t)(K * groups_up)), um((size_t)(K * groups_up));

        STRIX_HIP_CHECK(hipMemset(x.p, 0x3c, (size_t)(s.T * K) * 2), "mx");
        STRIX_HIP_CHECK(hipMemset(y.p, 0x3c, (size_t)(s.T * s.d) * 2), "my");
        STRIX_HIP_CHECK(hipMemset(h.p, 0x3c, (size_t)(s.T * s.r) * 4), "mh");
        STRIX_HIP_CHECK(hipMemset(w_in.p, 0x3f, (size_t)(s.T * s.H) * 4), "mw");
        STRIX_HIP_CHECK(hipMemset(inv.p, 0x3f, (size_t)(s.T * s.H) * 4), "mi");
        STRIX_HIP_CHECK(hipMemset(norm_w.p, 0x3f, (size_t)K * 4), "mn");
        STRIX_HIP_CHECK(hipMemset(dq.p, 0x33, dq.p ? (size_t)((R_pad / 16) * (K / 16) * 256) : 0), "mdq");
        STRIX_HIP_CHECK(hipMemset(ds.p, 0x3c, (size_t)(R_pad * groups_down) * 2), "mds");
        STRIX_HIP_CHECK(hipMemset(dm.p, 0x00, (size_t)(R_pad * groups_down) * 2), "mdm");
        STRIX_HIP_CHECK(hipMemset(uq.p, 0x33, (size_t)(K * s.r)), "muq");
        STRIX_HIP_CHECK(hipMemset(us.p, 0x3c, (size_t)(K * groups_up) * 2), "mus");
        STRIX_HIP_CHECK(hipMemset(um.p, 0x00, (size_t)(K * groups_up) * 2), "mum");

        const Q8DeviceView w_down_inj{dq.p, ds.p, dm.p, R_inj, K, s.G, WeightLayout::Panel16};
        const Q8DeviceView w_down_noinj{dq.p, ds.p, dm.p, s.r, K, s.G, WeightLayout::Panel16};
        const Q8ChunkMajorView w_up{uq.p, us.p, um.p, K, s.r, s.G};
        const size_t ws_bytes = hc_wmma_workspace_bytes(s.T, s.H, R_inj);

        const double ms_inv_down = bench_ms(e0, e1, iters, [&] {
            hc_mix_down_wmma(x.p, w_down_inj, s.T, s.H, s.d, s.r, true, 1e-6f, h.p, w_in.p, inv.p, ws.p, ws_bytes, Act::BF16, nullptr, false);
        });
        const double ms_down_inj = bench_ms(e0, e1, iters, [&] {
            hc_mix_down_wmma(x.p, w_down_inj, s.T, s.H, s.d, s.r, true, 1e-6f, h.p, w_in.p, inv.p, ws.p, ws_bytes, Act::BF16, nullptr, true);
        });
        const double ms_down_256 = bench_ms(e0, e1, iters, [&] {
            hc_mix_down_wmma(x.p, w_down_noinj, s.T, s.H, s.d, s.r, false, 1e-6f, h.p, nullptr, inv.p, ws.p, ws_bytes, Act::BF16, nullptr, true);
        });
        const double ms_up = bench_ms(e0, e1, iters, [&] {
            hc_mix_up_wmma(h.p, w_up, x.p, norm_w.p, inv.p, s.T, s.H, s.d, u.p, Act::BF16, nullptr);
        });
        const double ms_inject_inv = bench_ms(e0, e1, iters, [&] {
            hc_inject_inv(x.p, w_in.p, y.p, s.T, s.H, s.d, 1e-6f, inv.p, Act::BF16, nullptr);
        });

        const double x_mib = (double)(s.T * K * 2) / (1024.0 * 1024.0);
        const double calls = (double)(s.layers * 2);
        std::printf("\n=== %s (x=%.0f MiB) ===\n", s.name, x_mib);
        std::printf("  hc_inv (delta)          : %.3f ms (x%g = %.1f ms)\n", ms_inv_down - ms_down_inj, calls, (ms_inv_down - ms_down_inj) * calls);
        std::printf("  hc_down (R=260, inv_rdy): %.3f ms (x%g = %.1f ms)\n", ms_down_inj, calls, ms_down_inj * calls);
        std::printf("  hc_down (R=256, no w_in): %.3f ms (x%g = %.1f ms)  [delta=%.3f ms / %.1f ms/chunk!]\n",
                    ms_down_256, calls, ms_down_256 * calls, ms_down_inj - ms_down_256, (ms_down_inj - ms_down_256) * calls);
        std::printf("  hc_up (kc64_occ)        : %.3f ms (x%g = %.1f ms)\n", ms_up, calls, ms_up * calls);
        std::printf("  hc_mix total (down+up)  : %.3f ms (x%g = %.1f ms)\n", ms_down_inj + ms_up, calls, (ms_down_inj + ms_up) * calls);
        std::printf("  hc_inject_inv (outside) : %.3f ms (x%g = %.1f ms)\n", ms_inject_inv, calls, ms_inject_inv * calls);
        std::printf("  full (inj+down+up)      : %.3f ms (x%g = %.1f ms)\n", ms_inject_inv + ms_down_inj + ms_up, calls,
                    (ms_inject_inv + ms_down_inj + ms_up) * calls);

        for (int64_t ts : {int64_t(1536), int64_t(1408), int64_t(1344), int64_t(1280), int64_t(1216), int64_t(1152), int64_t(1088), int64_t(1024), int64_t(960), int64_t(896)}) {
            const double ms_strip = bench_ms(e0, e1, iters, [&] {
                for (int64_t t0 = 0; t0 < s.T; t0 += ts) {
                    const int64_t tn = (t0 + ts <= s.T) ? ts : (s.T - t0);
                    uint16_t *xs = x.p + t0 * K;
                    uint16_t *ys = y.p + t0 * s.d;
                    uint16_t *us_p = u.p + t0 * s.d;
                    float *hs = h.p + t0 * s.r;
                    float *ws_in = w_in.p + t0 * s.H;
                    float *invs = inv.p + t0 * s.H;
                    hc_inject_inv(xs, ws_in, ys, tn, s.H, s.d, 1e-6f, invs, Act::BF16, nullptr);
                    hc_mix_down_wmma(xs, w_down_inj, tn, s.H, s.d, s.r, true, 1e-6f, hs, ws_in, invs, ws.p, ws_bytes, Act::BF16, nullptr, true);
                    hc_mix_up_wmma(hs, w_up, xs, norm_w.p, invs, tn, s.H, s.d, us_p, Act::BF16, nullptr);
                }
            });
            const double ms_du = bench_ms(e0, e1, iters, [&] {
                for (int64_t t0 = 0; t0 < s.T; t0 += ts) {
                    const int64_t tn = (t0 + ts <= s.T) ? ts : (s.T - t0);
                    uint16_t *xs = x.p + t0 * K;
                    uint16_t *us_p = u.p + t0 * s.d;
                    float *hs = h.p + t0 * s.r;
                    float *ws_in = w_in.p + t0 * s.H;
                    float *invs = inv.p + t0 * s.H;
                    hc_mix_down_wmma(xs, w_down_inj, tn, s.H, s.d, s.r, true, 1e-6f, hs, ws_in, invs, ws.p, ws_bytes, Act::BF16, nullptr, true);
                    hc_mix_up_wmma(hs, w_up, xs, norm_w.p, invs, tn, s.H, s.d, us_p, Act::BF16, nullptr);
                }
            });
            std::printf("  strip T=%4lld: inj+d+u=%.3f ms (x%g=%.1f) | d+u=%.3f ms (x%g=%.1f)\n",
                        (long long)ts, ms_strip, calls, ms_strip * calls, ms_du, calls, ms_du * calls);
        }
    }
    return 0;
}
