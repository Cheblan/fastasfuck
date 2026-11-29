// QSA filter-topk bench at deep positions: the production tile T = 1024, k = 512, row stride 32768 blocks (a
// 128k context). FAF_QSA_DATA picks the scores: relu (default, 3/4 exact zeros like a real forward), uniform,
// zeros, ties (all equal), neg (all negative: order_key maps them below every non-negative key). Checks the
// Filter path's sel / nsel against Row's and Split's at edge and deep positions and prints the bound's
// fallback count; times only the deep ones. FAF_QSA_FLUSH flushes MALL between calls.
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/qsa_indexer.hpp"
#include "runtime/device_buffer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strix;
using namespace strix::kernels;

int main() {
    const int64_t T = 1024, qsa_k = 512, ld = 32768;
    const char *mode = std::getenv("FAF_QSA_DATA");
    std::vector<float> h((size_t)T * ld);
    uint64_t s = 88172645463325252ull;
    for (auto &v : h) {  // xorshift64* -> u in [0, 1)
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const float u = float((s * 2685821657736338717ull) >> 40) * (1.0f / float(1ull << 24));
        if (!mode || !std::strcmp(mode, "relu")) v = u >= 0.75f ? u : 0.0f;
        else if (!std::strcmp(mode, "uniform")) v = u;
        else if (!std::strcmp(mode, "zeros")) v = 0.0f;
        else if (!std::strcmp(mode, "ties")) v = 0.37f;
        else if (!std::strcmp(mode, "neg")) v = -u;
        else { std::printf("unknown FAF_QSA_DATA %s\n", mode); return 1; }
    }
    DeviceBuffer<float> scores(h.size(), "scores");
    STRIX_HIP_CHECK(hipMemcpy(scores.get(), h.data(), h.size() * 4, hipMemcpyHostToDevice), "scores");
    std::vector<float>().swap(h);
    DeviceBuffer<int32_t> sf((size_t)T * qsa_k, "sf"), sr((size_t)T * qsa_k, "sr"), sp((size_t)T * qsa_k, "sp");
    DeviceBuffer<int32_t> nf(T, "nf"), nr(T, "nr"), np(T, "np");
    const size_t ws_bytes = qsa_topk_workspace_bytes(T);
    DeviceBuffer<uint8_t> ws(ws_bytes, "ws");
    hipStream_t stream = nullptr;
    hipEvent_t t0, t1;
    STRIX_HIP_CHECK(hipEventCreate(&t0), "t0");
    STRIX_HIP_CHECK(hipEventCreate(&t1), "t1");
    const char *band = std::getenv("FAF_QSA_FLUSH");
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
    // FNV-1a of the T bound words after a Filter call (the workspace's filter region; the .hip's layout with
    // kFilterCap 4096). Only meaningful where n > k so the bound kernel ran.
    auto bound_hash = [&]() {
        const int64_t kFwStride = 2 + 2 * 4096;
        std::vector<uint32_t> fw((size_t)T * kFwStride);
        const uint32_t *base = (const uint32_t *)ws.get() + ws_bytes / 4 - ((size_t)T * kFwStride + 1);
        STRIX_HIP_CHECK(hipMemcpy(fw.data(), base, fw.size() * 4, hipMemcpyDeviceToHost), "fw");
        uint64_t h = 1469598103934665603ull;
        for (int64_t t = 0; t < T; ++t) {
            const uint32_t v = fw[t * kFwStride];  // kFwBound = 0
            for (int i = 0; i < 4; ++i) h = (h ^ (v >> (8 * i) & 0xff)) * 1099511628211ull;
        }
        return h;
    };
    auto cmp = [&](int32_t *x, int32_t *xn, const int32_t *b_, const int32_t *bn_) {
        STRIX_HIP_CHECK(hipMemcpy(a.data(), x, a.size() * 4, hipMemcpyDeviceToHost), "cx");
        STRIX_HIP_CHECK(hipMemcpy(an.data(), xn, T * 4, hipMemcpyDeviceToHost), "cxn");
        int64_t bad = 0;
        for (int64_t t = 0; t < T; ++t)
            if (an[t] != bn_[t]) ++bad;
            else for (int64_t i = 0; i < std::min<int64_t>(an[t], qsa_k); ++i) bad += a[t * qsa_k + i] != b_[t * qsa_k + i];
        return bad;
    };
    // Reference: the Row path's exact top-k (its own full-row radix select), kept on the host.
    auto reference = [&](int64_t pos0) {
        run(pos0, TopkPath::Row, sr.get(), nr.get(), 1);
        STRIX_HIP_CHECK(hipMemcpy(b.data(), sr.get(), b.size() * 4, hipMemcpyDeviceToHost), "cs");
        STRIX_HIP_CHECK(hipMemcpy(bn.data(), nr.get(), T * 4, hipMemcpyDeviceToHost), "cn");
    };
    for (int64_t pos0 : {0ll, 2048ll, 49152ll, 65536ll, 81920ll, 98304ll, 126976ll}) {
        const bool timed = pos0 >= 49152;
        const double f = timed ? run(pos0, TopkPath::Filter, sf.get(), nf.get(), 10)
                               : (run(pos0, TopkPath::Filter, sf.get(), nf.get(), 1), 0.0);
        const uint64_t bh = timed ? bound_hash() : 0;
        reference(pos0);
        run(pos0, TopkPath::Split, sp.get(), np.get(), 1);
        const int64_t fb = qsa_topk_filter_fallbacks(ws.get(), ws_bytes, stream);
        const int64_t bf = cmp(sf.get(), nf.get(), b.data(), bn.data()), bp = cmp(sp.get(), np.get(), b.data(), bn.data());
        std::printf("pos0=%6lld n=%6lld: filter %6.2f ms   filter/row %s   split/row %s   fallbacks %4lld   bound %016llx\n",
                    (long long)pos0, (long long)((pos0 + T) / kQsaBlock), f, bf ? "DIFFERS" : "ok", bp ? "DIFFERS" : "ok",
                    (long long)fb, (unsigned long long)bh);
    }
    return 0;
}
