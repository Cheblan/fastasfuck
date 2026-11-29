// QSA filter-topk bench at deep positions: the production tile T = 1024, k = 512, row stride 32768 blocks (a
// 128k context). ReLU-like scores unless FAF_QSA_UNIFORM: 3/4 exact zeros (order_key maps 0.0f to one key, so
// the bound ranks over many ties, as in a real forward). Checks the Filter path's sel / nsel against Row's and
// prints the bound's fallback count per call.
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/qsa_indexer.hpp"
#include "runtime/device_buffer.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strix;
using namespace strix::kernels;

int main() {
    const int64_t T = 1024, qsa_k = 512, ld = 32768;
    const bool uniform = std::getenv("FAF_QSA_UNIFORM") != nullptr;
    std::vector<float> h((size_t)T * ld);
    uint64_t s = 88172645463325252ull;
    for (auto &v : h) {  // xorshift64* -> [0, 1): ReLU'd scores are non-negative
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const float u = float((s * 2685821657736338717ull) >> 40) * (1.0f / float(1ull << 24));
        v = uniform || u >= 0.75f ? u : 0.0f;
    }
    DeviceBuffer<float> scores(h.size(), "scores");
    STRIX_HIP_CHECK(hipMemcpy(scores.get(), h.data(), h.size() * 4, hipMemcpyHostToDevice), "scores");
    std::vector<float>().swap(h);
    DeviceBuffer<int32_t> sf((size_t)T * qsa_k, "sf"), sr((size_t)T * qsa_k, "sr");
    DeviceBuffer<int32_t> nf(T, "nf"), nr(T, "nr");
    const size_t ws_bytes = qsa_topk_workspace_bytes(T);
    DeviceBuffer<uint8_t> ws(ws_bytes, "ws");
    hipStream_t stream = nullptr;
    hipEvent_t t0, t1;
    STRIX_HIP_CHECK(hipEventCreate(&t0), "t0");
    STRIX_HIP_CHECK(hipEventCreate(&t1), "t1");
    const char *band = std::getenv("FAF_QSA_FLUSH");  // flush MALL between calls when set
    DeviceBuffer<uint8_t> flush{(size_t)128 << 20, "flush"};
    auto run = [&](int64_t pos0, TopkPath path, int32_t *sel, int32_t *nsel, int iters) {
        double tot = 0;
        for (int i = -1; i < iters; ++i) {
            if (band) STRIX_HIP_CHECK(hipMemsetAsync(flush.get(), 0x5a, flush.size(), stream), "flush");
            STRIX_HIP_CHECK(hipEventRecord(t0, stream), "t0");
            qsa_topk(scores.get(), ld, T, pos0, qsa_k, sel, nsel, ws.get(), ws_bytes, stream, path);
            STRIX_HIP_CHECK(hipEventRecord(t1, stream), "t1");
            STRIX_HIP_CHECK(hipEventSynchronize(t1), "sync");
            float ms;
            STRIX_HIP_CHECK(hipEventElapsedTime(&ms, t0, t1), "el");
            if (i >= 0) tot += ms;
        }
        return tot / iters;
    };
    std::vector<int32_t> a((size_t)T * qsa_k), b((size_t)T * qsa_k), an(T), bn(T);
    // FNV-1a of the T bound words (the filter region's kFwBound slots) after a Filter call: old and new bound
    // kernels must hash the same on the same scores.
    auto bound_hash = [&]() {
        const int64_t kFwStride = 2 + 2 * 4096, kFwBound = 0;  // the .hip's file-local layout (kFilterCap 4096)
        std::vector<uint32_t> fw((size_t)T * kFwStride);
        const uint32_t *base = (const uint32_t *)ws.get() + ws_bytes / 4 - ((size_t)T * kFwStride + 1);
        STRIX_HIP_CHECK(hipMemcpy(fw.data(), base, fw.size() * 4, hipMemcpyDeviceToHost), "fw");
        uint64_t h = 1469598103934665603ull;
        for (int64_t t = 0; t < T; ++t) {
            const uint32_t v = fw[t * kFwStride + kFwBound];
            for (int i = 0; i < 4; ++i) h = (h ^ (v >> (8 * i) & 0xff)) * 1099511628211ull;
        }
        return h;
    };
    for (int64_t pos0 : {49152ll, 65536ll, 81920ll, 98304ll, 126976ll}) {
        const double f = run(pos0, TopkPath::Filter, sf.get(), nf.get(), 10);
        const uint64_t bh = bound_hash();
        const double r = run(pos0, TopkPath::Row, sr.get(), nr.get(), 5);
        const int64_t fb = qsa_topk_filter_fallbacks(ws.get(), ws_bytes, stream);
        STRIX_HIP_CHECK(hipMemcpy(a.data(), sf.get(), a.size() * 4, hipMemcpyDeviceToHost), "sf");
        STRIX_HIP_CHECK(hipMemcpy(an.data(), nf.get(), T * 4, hipMemcpyDeviceToHost), "nf");
        STRIX_HIP_CHECK(hipMemcpy(b.data(), sr.get(), b.size() * 4, hipMemcpyDeviceToHost), "sr");
        STRIX_HIP_CHECK(hipMemcpy(bn.data(), nr.get(), T * 4, hipMemcpyDeviceToHost), "nr");
        int64_t bad = 0;
        for (int64_t t = 0; t < T; ++t)
            if (an[t] != bn[t]) ++bad;
            else for (int64_t i = 0; i < std::min<int64_t>(an[t], qsa_k); ++i) bad += a[t * qsa_k + i] != b[t * qsa_k + i];
        std::printf("pos0=%6lld n=%6lld: filter %6.2f ms   row %6.2f ms   fallbacks %4lld   bound %016llx   sel vs row %s\n",
                    (long long)pos0, (long long)((pos0 + T) / kQsaBlock), f, r, (long long)fb, (unsigned long long)bh,
                    bad ? "DIFFERS" : "identical");
    }
    return 0;
}
