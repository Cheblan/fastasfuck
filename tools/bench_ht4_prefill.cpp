#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/fwht.hpp"
#include "kernels/linear_ht4.hpp"

#include <cstdint>
#include <cstdio>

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

    const int64_t M = 8192;
    const int iters = 10;

    // 1. Standalone FWHT costs
    for (int64_t K : {2048LL, 4096LL, 5120LL, 6144LL}) {
        DevBuf<uint16_t> x(M * K), x_rot(M * K);
        DevBuf<float> su(K), y_f32(M * K);
        STRIX_HIP_CHECK(hipMemset(x.p, 0x3c, (size_t)(M * K) * 2), "memset");
        STRIX_HIP_CHECK(hipMemset(su.p, 0x3f, (size_t)K * 4), "memset");
        STRIX_HIP_CHECK(hipMemset(y_f32.p, 0x3f, (size_t)(M * K) * 4), "memset");
        double t_in = bench_ms(e0, e1, iters, [&] {
            fwht128_in_f16(x.p, su.p, x_rot.p, M, K, Act::BF16, nullptr);
        });
        double t_out = bench_ms(e0, e1, iters, [&] {
            fwht128_out(y_f32.p, su.p, x.p, M, K, Act::BF16, nullptr);
        });
        double bw_in = ((double)M * K * 4.0) / (t_in * 1e6);  // 2B read + 2B write
        std::printf("FWHT M=%lld K=%4lld | in_f16=%.3f ms (%.0f GB/s) | out_bf16=%.3f ms\n",
                    (long long)M, (long long)K, t_in, bw_in, t_out);
    }

    // 2. Path 3 (single dense HT4 projections, FusedOut=true vs raw) + FusedClampedRelu2Rot + Path 4 (SwiGLU)
    struct Case {
        const char *name;
        int64_t N, K;
        int kind;  // 0=from_rot, 1=raw, 2=clamped_relu2_rot, 3=swiglu_rot
    };
    const Case cases[] = {
        {"Path3 from_rot  (4096x4096)", 4096, 4096, 0},
        {"Path3 from_rot  (8192x4096)", 8192, 4096, 0},
        {"Path3 from_rot  (6144x4096)", 6144, 4096, 0},
        {"Path3 from_rot  (4096x6144)", 4096, 6144, 0},
        {"Path3 from_rot  (2048x4096)", 2048, 4096, 0},
        {"Path3 from_rot  (5120x4096)", 5120, 4096, 0},
        {"Path3 raw       (8192x4096)", 8192, 4096, 1},
        {"Path3 relu2_rot (2048x4096)", 2048, 4096, 2},
        {"Path3 relu2_rot (4096x4096)", 4096, 4096, 2},
        {"Path3 relu2_rot (11264x4096)", 11264, 4096, 2},
        {"Path3 from_rot  (4096x11264)", 4096, 11264, 0},
        {"Path4 swiglu    (I=4096,K=4096)", 8192, 4096, 3},
        {"Path4 swiglu    (I=8192,K=4096)", 16384, 4096, 3},
    };
    for (const auto &c : cases) {
        const size_t q_bytes = (size_t)c.N * (size_t)c.K / 2;  // 4 bits/elem packed
        DevBuf<uint8_t> dq(q_bytes);
        DevBuf<float> dsu(c.K), dsv(c.N), ddsu(c.N);
        DevBuf<uint16_t> dx_rot(M * c.K);
        DevBuf<uint16_t> dy_bf16(M * c.N);
        DevBuf<float> dy_f32(c.kind == 1 ? M * c.N : 16);
        STRIX_HIP_CHECK(hipMemset(dq.p, 0x33, q_bytes), "memset q");
        STRIX_HIP_CHECK(hipMemset(dsu.p, 0x3f, (size_t)c.K * 4), "memset su");
        STRIX_HIP_CHECK(hipMemset(dsv.p, 0x3f, (size_t)c.N * 4), "memset sv");
        STRIX_HIP_CHECK(hipMemset(ddsu.p, 0x3f, (size_t)c.N * 4), "memset dsu");
        STRIX_HIP_CHECK(hipMemset(dx_rot.p, 0x3c, (size_t)(M * c.K) * 2), "memset x");

        Ht4DeviceView w{dq.p, dsu.p, dsv.p, c.N, c.K};
        double ms = 0.0;
        if (c.kind == 0) {
            ms = bench_ms(e0, e1, iters, [&] {
                linear_ht4_from_rot(dx_rot.p, w, dy_bf16.p, nullptr, M, Act::BF16, nullptr);
            });
        } else if (c.kind == 1) {
            ms = bench_ms(e0, e1, iters, [&] {
                linear_ht4_raw_wmma(dx_rot.p, w, dy_f32.p, M, nullptr);
            });
        } else if (c.kind == 2) {
            ms = bench_ms(e0, e1, iters, [&] {
                linear_ht4_clamped_relu2_rot_from_rot(dx_rot.p, w, ddsu.p, dy_bf16.p, M, 7.0f, Act::BF16, nullptr);
            });
        } else {
            ms = bench_ms(e0, e1, iters, [&] {
                linear_ht4_swiglu_from_rot(dx_rot.p, w, dy_bf16.p, nullptr, M, Act::BF16, nullptr, ddsu.p, true);
            });
        }
        const double tflops = (2.0 * M * c.N * c.K) / (ms * 1e9);
        const double w_gb = ((double)q_bytes + (double)c.N * 4.0) / 1e9;
        std::printf("%-32s | %.3f ms | %5.1f TFLOPS | %.2f GB W\n", c.name, ms, tflops, w_gb);
    }
    return 0;
}
