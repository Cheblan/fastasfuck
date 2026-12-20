#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace faf::runtime {

// Diagnostic only (FAF_DEBUG_UNIQ_EXPERTS=1): measures true unique routed experts per verify step
// (M = 2..16) to compare against the independent-uniform expectation E * (1 - (1 - k/E)^M).
inline void debug_count_uniq_experts(const char *tag, const int32_t *d_ids, int64_t T, int64_t top_k, int64_t E,
                                     hipStream_t stream) {
    static const bool enabled = [] {
        const char *e = std::getenv("FAF_DEBUG_UNIQ_EXPERTS");
        return e != nullptr && e[0] == '1';
    }();
    if (!enabled || T < 2 || T > 16 || E > 512 || top_k <= 0 || T * top_k > 256) return;

    int32_t h_ids[256];
    const size_t bytes = (size_t)(T * top_k) * sizeof(int32_t);
    if (hipMemcpyAsync(h_ids, d_ids, bytes, hipMemcpyDeviceToHost, stream) != hipSuccess) return;
    if (hipStreamSynchronize(stream) != hipSuccess) return;

    uint64_t mask[8] = {};
    int uniq = 0;
    for (int64_t i = 0; i < T * top_k; ++i) {
        const int32_t id = h_ids[i];
        if (id >= 0 && id < E) {
            const uint64_t bit = 1ull << (id & 63);
            if (!(mask[id >> 6] & bit)) {
                mask[id >> 6] |= bit;
                ++uniq;
            }
        }
    }

    static std::mutex mu;
    struct Stat {
        uint64_t calls = 0;
        uint64_t uniq_sum = 0;
    };
    static Stat stats[17];
    static uint64_t total_calls = 0;
    std::lock_guard<std::mutex> lk(mu);
    stats[T].calls += 1;
    stats[T].uniq_sum += (uint64_t)uniq;
    ++total_calls;
    if ((total_calls % 500) == 0) {
        std::fprintf(stderr, "[UNIQ_EXPERTS %s E=%lld k=%lld]", tag, (long long)E, (long long)top_k);
        for (int m = 2; m <= 16; ++m) {
            if (stats[m].calls > 0) {
                std::fprintf(stderr, " M=%d:%.1f(%llu)", m, (double)stats[m].uniq_sum / (double)stats[m].calls,
                             (unsigned long long)stats[m].calls);
            }
        }
        std::fprintf(stderr, "\n");
    }
}

}  // namespace faf::runtime
