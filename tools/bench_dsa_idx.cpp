#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/dsa_indexer.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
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
    const int64_t H_idx = 4, D_idx = 128, topk = 2048;
    const int64_t max_qb = 256, T_total = 8192;
    const int64_t max_P = 32768;
    DevBuf<uint16_t> q(max_qb * H_idx * D_idx);
    DevBuf<uint16_t> k(max_P * D_idx);
    DevBuf<float> w(max_qb * H_idx);
    DevBuf<uint16_t> sc(max_qb * max_P);
    DevBuf<int32_t> out(max_qb * topk);
    DevBuf<uint8_t> ws(dsa_topk_workspace_bytes(max_qb));

    // Realistic varied BF16 inputs so topk hits real histogram spread (not 100% ties)
    std::mt19937 rng(42);
    std::uniform_int_distribution<uint16_t> u16(0x3800, 0x4200);
    std::vector<uint16_t> hq(max_qb * H_idx * D_idx), hk(max_P * D_idx);
    for (auto &v : hq) v = u16(rng);
    for (auto &v : hk) v = u16(rng);
    std::vector<float> hw(max_qb * H_idx, 0.25f);
    STRIX_HIP_CHECK(hipMemcpy(q.p, hq.data(), hq.size() * 2, hipMemcpyHostToDevice), "cq");
    STRIX_HIP_CHECK(hipMemcpy(k.p, hk.data(), hk.size() * 2, hipMemcpyHostToDevice), "ck");
    STRIX_HIP_CHECK(hipMemcpy(w.p, hw.data(), hw.size() * 4, hipMemcpyHostToDevice), "cw");

    hipEvent_t e0, e1;
    STRIX_HIP_CHECK(hipEventCreate(&e0), "e0");
    STRIX_HIP_CHECK(hipEventCreate(&e1), "e1");

    for (int64_t qb : {64LL, 256LL}) {
        std::printf("--- qb=%lld ---\n", (long long)qb);
        for (int64_t P : {8192LL, 16384LL, 24576LL, 32000LL}) {
            const int64_t pos0 = P - qb;
            dsa_indexer_scores_topk(q.p, k.p, w.p, out.p, sc.p, P, qb, pos0, H_idx, D_idx, topk, 1.0f, Act::BF16, nullptr, ws.p);
            STRIX_HIP_CHECK(hipDeviceSynchronize(), "wu");
            const int iters = 15;
            STRIX_HIP_CHECK(hipEventRecord(e0, nullptr), "e0");
            for (int i = 0; i < iters; ++i)
                dsa_indexer_scores_topk(q.p, k.p, w.p, out.p, sc.p, P, qb, pos0, H_idx, D_idx, topk, 1.0f, Act::BF16, nullptr, ws.p);
            STRIX_HIP_CHECK(hipEventRecord(e1, nullptr), "e1");
            STRIX_HIP_CHECK(hipEventSynchronize(e1), "s1");
            float ms_both = 0;
            STRIX_HIP_CHECK(hipEventElapsedTime(&ms_both, e0, e1), "el1");
            ms_both /= iters;

            STRIX_HIP_CHECK(hipEventRecord(e0, nullptr), "e0");
            for (int i = 0; i < iters; ++i)
                dsa_indexer_scores_topk(nullptr, k.p, w.p, out.p, sc.p, P, qb, pos0, H_idx, D_idx, topk, 1.0f, Act::BF16, nullptr, ws.p);
            STRIX_HIP_CHECK(hipEventRecord(e1, nullptr), "e1");
            STRIX_HIP_CHECK(hipEventSynchronize(e1), "s2");
            float ms_topk = 0;
            STRIX_HIP_CHECK(hipEventElapsedTime(&ms_topk, e0, e1), "el2");
            ms_topk /= iters;

            const float ms_scores = ms_both - ms_topk;
            const double est_6layers = 6.0 * ms_both * ((double)T_total / qb);
            std::printf("P=%5lld | total=%.3f ms (scores=%.3f, topk=%.3f) | 6L~%5.1f ms\n",
                        (long long)P, ms_both, ms_scores, ms_topk, est_6layers);
        }
    }
    return 0;
}
