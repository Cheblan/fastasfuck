#pragma once

#include "common/hip_check.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strix {

struct PrefillProfiler {
    enum Cat {
        kPleH2D = 0,
        kDenseLin = 1,
        kMoeGrouped = 2,
        kGdn = 3,
        kFlashAttn = 4,
        kKvWrite = 5,
        kHcMix = 6,
        kRouter = 7,
        kPleOps = 8,
        kIdxTopk = 9,
        kKvDequant = 10,
        kOther = 11,
        kNumCats = 12
    };
    bool enabled = false;
    const char *arch = "";
    int64_t T = 0;
    hipStream_t stream = nullptr;
    double ple_wait_ms = 0.0;
    std::chrono::steady_clock::time_point t_cpu0;

    struct Span {
        hipEvent_t ev_start = nullptr;
        hipEvent_t ev_stop = nullptr;
        Cat cat = kOther;
    };
    std::vector<Span> spans;
    hipEvent_t ev_fwd_start = nullptr;
    hipEvent_t ev_fwd_stop = nullptr;
    std::vector<hipEvent_t> pool;

    static bool env_on() {
        static const bool on = [] {
            const char *v = std::getenv("STRIX_PREFILL_PROFILE");
            return v && v[0] == '1';
        }();
        return on;
    }

    void begin(const char *arch_name, int64_t tokens, hipStream_t s) {
        enabled = env_on() && tokens >= 512;
        if (!enabled) return;
        arch = arch_name;
        T = tokens;
        stream = s;
        ple_wait_ms = 0.0;
        t_cpu0 = std::chrono::steady_clock::now();
        ev_fwd_start = alloc_ev();
        STRIX_HIP_CHECK(hipEventRecord(ev_fwd_start, stream), "prefill_profile fwd start");
    }

    hipEvent_t alloc_ev() {
        hipEvent_t ev = nullptr;
        STRIX_HIP_CHECK(hipEventCreate(&ev), "prefill_profile event create");
        pool.push_back(ev);
        return ev;
    }

    size_t push(Cat c) {
        if (!enabled) return 0;
        Span sp;
        sp.ev_start = alloc_ev();
        sp.ev_stop = alloc_ev();
        sp.cat = c;
        STRIX_HIP_CHECK(hipEventRecord(sp.ev_start, stream), "prefill_profile span start");
        spans.push_back(sp);
        return spans.size() - 1;
    }

    void pop(size_t idx) {
        if (!enabled) return;
        STRIX_HIP_CHECK(hipEventRecord(spans[idx].ev_stop, stream), "prefill_profile span stop");
    }

    void end_and_report() {
        if (!enabled) return;
        ev_fwd_stop = alloc_ev();
        STRIX_HIP_CHECK(hipEventRecord(ev_fwd_stop, stream), "prefill_profile fwd stop");
        STRIX_HIP_CHECK(hipStreamSynchronize(stream), "prefill_profile sync");
        float total_gpu_ms = 0.0f;
        STRIX_HIP_CHECK(hipEventElapsedTime(&total_gpu_ms, ev_fwd_start, ev_fwd_stop), "prefill_profile total");
        double cat_ms[kNumCats] = {};
        for (const auto &sp : spans) {
            float dt = 0.0f;
            STRIX_HIP_CHECK(hipEventElapsedTime(&dt, sp.ev_start, sp.ev_stop), "prefill_profile span");
            cat_ms[sp.cat] += (double)dt;
        }
        double accounted = 0.0;
        for (int c = 0; c < kOther; ++c) accounted += cat_ms[c];
        cat_ms[kOther] = std::max(0.0, (double)total_gpu_ms - accounted);
        const double wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
        const double denom = total_gpu_ms > 0.0f ? (double)total_gpu_ms : 1.0;
        const double pct = 100.0 / denom;
        std::fprintf(stderr,
                     "[PREFILL_PROFILE] arch=%s T=%lld wall=%.2fms gpu=%.2fms | ple_wait=%.2fms ple_h2d=%.2fms | "
                     "dense_lin=%.2fms (%.1f%%) moe_grouped=%.2fms (%.1f%%) "
                     "gdn=%.2fms (%.1f%%) flash_attn=%.2fms (%.1f%%) idx_topk=%.2fms (%.1f%%) kv_dq=%.2fms (%.1f%%) kv_write=%.2fms (%.1f%%) | "
                     "hc_mix=%.2fms (%.1f%%) router=%.2fms (%.1f%%) ple_ops=%.2fms (%.1f%%) other=%.2fms (%.1f%%)\n",
                     arch, (long long)T, wall_ms, (double)total_gpu_ms, ple_wait_ms, cat_ms[kPleH2D],
                     cat_ms[kDenseLin], cat_ms[kDenseLin] * pct,
                     cat_ms[kMoeGrouped], cat_ms[kMoeGrouped] * pct,
                     cat_ms[kGdn], cat_ms[kGdn] * pct,
                     cat_ms[kFlashAttn], cat_ms[kFlashAttn] * pct,
                     cat_ms[kIdxTopk], cat_ms[kIdxTopk] * pct,
                     cat_ms[kKvDequant], cat_ms[kKvDequant] * pct,
                     cat_ms[kKvWrite], cat_ms[kKvWrite] * pct,
                     cat_ms[kHcMix], cat_ms[kHcMix] * pct,
                     cat_ms[kRouter], cat_ms[kRouter] * pct,
                     cat_ms[kPleOps], cat_ms[kPleOps] * pct,
                     cat_ms[kOther], cat_ms[kOther] * pct);
        std::fflush(stderr);
        for (hipEvent_t ev : pool) (void)hipEventDestroy(ev);
        pool.clear();
        spans.clear();
        enabled = false;
    }

    ~PrefillProfiler() {
        for (hipEvent_t ev : pool) (void)hipEventDestroy(ev);
    }
};

struct PrefillSpanGuard {
    PrefillProfiler &p;
    size_t idx = 0;
    PrefillSpanGuard(PrefillProfiler &prof, PrefillProfiler::Cat c) : p(prof) {
        if (p.enabled) idx = p.push(c);
    }
    ~PrefillSpanGuard() {
        if (p.enabled) p.pop(idx);
    }
};

}  // namespace strix
