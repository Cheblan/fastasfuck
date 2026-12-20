#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "formats/q4.hpp"
#include "formats/q8.hpp"
#include "kernels/linear_wmma.hpp"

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

int main() {
    struct Case { const char *name; int64_t M, N, K; int bits; int64_t G; };
    const Case cases[] = {
        {"in_proj (8192x2048 Q4 G64)", 8192, 8192, 2048, 4, 64},
        {"wide (12288x2048 Q4 G64)", 8192, 12288, 2048, 4, 64},
        {"out_proj (2048x4096 Q4 G64)", 8192, 2048, 4096, 4, 64},
        {"qkv (5120x2048 Q4 G64)", 8192, 5120, 2048, 4, 64},
        {"in_proj (8192x2048 Q5 G32)", 8192, 8192, 2048, 5, 32},
        {"out_proj (2048x4096 Q5 G32)", 8192, 2048, 4096, 5, 32},
        {"in_proj (8192x2048 Q6 G32)", 8192, 8192, 2048, 6, 32},
        {"out_proj (2048x4096 Q6 G32)", 8192, 2048, 4096, 6, 32},
        {"in_proj (8192x2048 Q8 G64)", 8192, 8192, 2048, 8, 64},
    };
    hipEvent_t e0, e1, e2;
    STRIX_HIP_CHECK(hipEventCreate(&e0), "ev0");
    STRIX_HIP_CHECK(hipEventCreate(&e1), "ev1");
    STRIX_HIP_CHECK(hipEventCreate(&e2), "ev2");

    for (const auto &c : cases) {
        const int64_t G = c.G, groups = c.K / G, N_pad = (c.N + 15) & ~15ll;
        const int64_t k_tiles = (c.bits == 8) ? (c.K / 16) : (c.K / 32);
        const int64_t tile_bytes = (c.bits == 5) ? 320 : (c.bits == 6 ? 384 : 256);
        const size_t q_bytes = (size_t)((N_pad / 16) * k_tiles * tile_bytes);
        DevBuf<uint8_t> dq(q_bytes);
        DevBuf<uint16_t> ds((size_t)(N_pad * groups)), dm((size_t)(N_pad * groups));
        DevBuf<uint16_t> dx((size_t)(c.M * c.K)), dxp((size_t)(c.M * c.K)), dy((size_t)(c.M * c.N));
        STRIX_HIP_CHECK(hipMemset(dq.p, 0x33, q_bytes), "memset q");
        STRIX_HIP_CHECK(hipMemset(ds.p, 0x3c, (size_t)(N_pad * groups) * 2), "memset s");
        STRIX_HIP_CHECK(hipMemset(dm.p, 0x00, (size_t)(N_pad * groups) * 2), "memset m");
        STRIX_HIP_CHECK(hipMemset(dx.p, 0x3c, (size_t)(c.M * c.K) * 2), "memset x");

        auto run_old = [&] {
            if (c.bits == 4) linear_q4_wmma(dx.p, {dq.p, ds.p, dm.p, c.N, c.K, G, WeightLayout::Panel16}, dy.p, c.M, Act::BF16, Act::BF16, nullptr);
            else if (c.bits == 5) linear_q5_wmma(dx.p, {dq.p, ds.p, dm.p, c.N, c.K, G, WeightLayout::Panel16}, dy.p, c.M, Act::BF16, Act::BF16, nullptr);
            else if (c.bits == 6) linear_q6_wmma(dx.p, {dq.p, ds.p, dm.p, c.N, c.K, G, WeightLayout::Panel16}, dy.p, c.M, Act::BF16, Act::BF16, nullptr);
            else linear_q8_wmma(dx.p, {dq.p, ds.p, dm.p, c.N, c.K, G, WeightLayout::Panel16}, dy.p, c.M, Act::BF16, Act::BF16, nullptr);
        };
        auto run_pack = [&] { linear_pack_x_f16(dx.p, dxp.p, c.M, c.K, Act::BF16, nullptr); };
        auto run_new = [&] {
            if (c.bits == 4) linear_q4_wmma_packed(dxp.p, {dq.p, ds.p, dm.p, c.N, c.K, G, WeightLayout::Panel16}, dy.p, c.M, Act::BF16, nullptr);
            else if (c.bits == 5) linear_q5_wmma_packed(dxp.p, {dq.p, ds.p, dm.p, c.N, c.K, G, WeightLayout::Panel16}, dy.p, c.M, Act::BF16, nullptr);
            else if (c.bits == 6) linear_q6_wmma_packed(dxp.p, {dq.p, ds.p, dm.p, c.N, c.K, G, WeightLayout::Panel16}, dy.p, c.M, Act::BF16, nullptr);
            else linear_q8_wmma_packed(dxp.p, {dq.p, ds.p, dm.p, c.N, c.K, G, WeightLayout::Panel16}, dy.p, c.M, Act::BF16, nullptr);
        };

        run_old(); run_pack(); run_new();
        STRIX_HIP_CHECK(hipDeviceSynchronize(), "warmup");

        const int iters = 10;
        STRIX_HIP_CHECK(hipEventRecord(e0, nullptr), "e0");
        for (int i = 0; i < iters; ++i) run_old();
        STRIX_HIP_CHECK(hipEventRecord(e1, nullptr), "e1");
        STRIX_HIP_CHECK(hipEventSynchronize(e1), "sync1");
        float ms_old = 0;
        STRIX_HIP_CHECK(hipEventElapsedTime(&ms_old, e0, e1), "el1");

        STRIX_HIP_CHECK(hipEventRecord(e0, nullptr), "e0");
        for (int i = 0; i < iters; ++i) { run_pack(); }
        STRIX_HIP_CHECK(hipEventRecord(e1, nullptr), "e1");
        for (int i = 0; i < iters; ++i) { run_new(); }
        STRIX_HIP_CHECK(hipEventRecord(e2, nullptr), "e2");
        STRIX_HIP_CHECK(hipEventSynchronize(e2), "sync2");
        float ms_pack = 0, ms_new = 0;
        STRIX_HIP_CHECK(hipEventElapsedTime(&ms_pack, e0, e1), "el_p");
        STRIX_HIP_CHECK(hipEventElapsedTime(&ms_new, e1, e2), "el_n");

        const double tflops_old = (2.0 * c.M * c.N * c.K) / ((ms_old / iters) * 1e9);
        const double tflops_new = (2.0 * c.M * c.N * c.K) / (((ms_pack + ms_new) / iters) * 1e9);
        std::printf("%-26s | old=%.3f ms (%.1f TF) | pack=%.3f + gemm=%.3f = %.3f ms (%.1f TF)\n",
                    c.name, ms_old / iters, tflops_old, ms_pack / iters, ms_new / iters,
                    (ms_pack + ms_new) / iters, tflops_new);
    }
    return 0;
}
