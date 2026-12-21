#pragma once

#include "common/hip_check.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace faf {

// Zero-overhead when FAF_PROFILE_VERIFY != 1.
// Uses a preallocated hipEvent_t pool (no hipEventCreate/Destroy per forward,
// no intermediate hipStreamSynchronize inside layers) and reports per-M
// averages across 6 non-overlapping buckets:
//   1_gdn_attn : GDN/GDP recurrence + Attention (incl. KV/QSA/DSA core)
//   2a_moe_gu  : Routed MoE gate_up (+ moe_dedup_small / route grouping)
//   2b_moe_dn  : Routed MoE down / combine
//   3_dense_hc : Total GPU - (1_gdn_attn + 2a_moe_gu + 2b_moe_dn + 4_head)
//   4_head     : lm_head_2s / full lm_head
//   5_sync_res : forward wall-vs-GPU sync overhead + resolve_verify / keep_verify
struct VerifyProfiler {
    enum Cat : uint8_t {
        kGdnAttn = 0,
        kMoeGu = 1,
        kMoeDn = 2,
        kHead = 3,
        kDenseLin = 4,
        kHcMix = 5,
        kNumTimedCats = 6,
    };

    static constexpr int kMaxM = 16;

    struct Span {
        hipEvent_t ev_start = nullptr;
        hipEvent_t ev_stop = nullptr;
        Cat cat = kGdnAttn;
    };

    struct Agg {
        uint64_t calls = 0;
        double gpu_ms = 0.0;
        double wall_ms = 0.0;
        double sync_ms = 0.0;
        double cat_ms[kNumTimedCats] = {};
    };

    struct ResolveAgg {
        uint64_t calls = 0;
        double ms = 0.0;
    };

    bool active = false;
    const char *arch = "";
    int64_t T = 0;
    hipStream_t stream = nullptr;
    std::chrono::steady_clock::time_point t_wall0;
    std::chrono::steady_clock::time_point t_pre_sync;

    std::vector<hipEvent_t> pool;
    size_t pool_used = 0;
    std::vector<Span> spans;
    hipEvent_t ev_fwd_start = nullptr;
    hipEvent_t ev_fwd_stop = nullptr;

    std::mutex mu;
    const char *agg_arch = "";
    std::array<Agg, kMaxM + 1> aggs{};
    ResolveAgg resolve_agg{};
    uint64_t total_calls = 0;

    static bool env_on() {
        static const bool on = [] {
            const char *v = std::getenv("FAF_PROFILE_VERIFY");
            return v != nullptr && v[0] == '1';
        }();
        return on;
    }

    static VerifyProfiler &instance() {
        static VerifyProfiler p;
        return p;
    }

    static bool should_profile(int64_t T) {
        return env_on() && T >= 1 && T <= kMaxM;
    }

    hipEvent_t next_ev() {
        if (pool_used < pool.size()) return pool[pool_used++];
        hipEvent_t ev = nullptr;
        FAF_HIP_CHECK(hipEventCreate(&ev), "verify_profile event create");
        pool.push_back(ev);
        ++pool_used;
        return ev;
    }

    void begin(const char *arch_name, int64_t tokens, hipStream_t s) {
        active = should_profile(tokens);
        if (!active) return;
        arch = arch_name;
        T = tokens;
        stream = s;
        pool_used = 0;
        spans.clear();
        t_wall0 = std::chrono::steady_clock::now();
        ev_fwd_start = next_ev();
        FAF_HIP_CHECK(hipEventRecord(ev_fwd_start, stream), "verify_profile fwd start");
    }

    size_t push(Cat c) {
        if (!active) return 0;
        Span sp;
        sp.ev_start = next_ev();
        sp.ev_stop = next_ev();
        sp.cat = c;
        FAF_HIP_CHECK(hipEventRecord(sp.ev_start, stream), "verify_profile span start");
        spans.push_back(sp);
        return spans.size() - 1;
    }

    void pop(size_t idx) {
        if (!active) return;
        FAF_HIP_CHECK(hipEventRecord(spans[idx].ev_stop, stream), "verify_profile span stop");
    }

    void mark_stop_before_sync() {
        if (!active) return;
        t_pre_sync = std::chrono::steady_clock::now();
        ev_fwd_stop = next_ev();
        FAF_HIP_CHECK(hipEventRecord(ev_fwd_stop, stream), "verify_profile fwd stop");
    }

    void finish_after_sync() {
        if (!active) return;
        const auto t_end = std::chrono::steady_clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(t_end - t_wall0).count();
        const double sync_tail_ms = std::chrono::duration<double, std::milli>(t_end - t_pre_sync).count();

        float total_gpu_ms = 0.0f;
        FAF_HIP_CHECK(hipEventElapsedTime(&total_gpu_ms, ev_fwd_start, ev_fwd_stop), "verify_profile total");

        double c_ms[kNumTimedCats] = {};
        for (const auto &sp : spans) {
            float dt = 0.0f;
            FAF_HIP_CHECK(hipEventElapsedTime(&dt, sp.ev_start, sp.ev_stop), "verify_profile span");
            c_ms[sp.cat] += (double)dt;
        }
        const double sync_ovh_ms = std::max(0.0, wall_ms - (double)total_gpu_ms);
        (void)sync_tail_ms;

        std::lock_guard<std::mutex> lk(mu);
        agg_arch = arch;
        Agg &a = aggs[(size_t)T];
        a.calls += 1;
        a.gpu_ms += (double)total_gpu_ms;
        a.wall_ms += wall_ms;
        a.sync_ms += sync_ovh_ms;
        for (int i = 0; i < kNumTimedCats; ++i) a.cat_ms[i] += c_ms[i];
        ++total_calls;
        active = false;
        if ((total_calls % 200) == 0) dump_locked();
    }

    void cancel() { active = false; }

    void record_resolve_ms(const char *arch_name, double ms) {
        if (!env_on()) return;
        std::lock_guard<std::mutex> lk(mu);
        agg_arch = arch_name;
        resolve_agg.calls += 1;
        resolve_agg.ms += ms;
    }

    void dump() {
        if (!env_on()) return;
        std::lock_guard<std::mutex> lk(mu);
        dump_locked();
    }

    void dump_locked() const {
        if (total_calls == 0) return;
        std::fprintf(stderr, "[VERIFY_PROFILE arch=%s calls=%llu", agg_arch, (unsigned long long)total_calls);
        if (resolve_agg.calls > 0) {
            std::fprintf(stderr, " resolve=%.3fms(%llu)", resolve_agg.ms / (double)resolve_agg.calls,
                         (unsigned long long)resolve_agg.calls);
        }
        std::fprintf(stderr, "]\n");
        for (int m = 1; m <= kMaxM; ++m) {
            const Agg &a = aggs[(size_t)m];
            if (a.calls == 0) continue;
            const double inv = 1.0 / (double)a.calls;
            const double gpu = a.gpu_ms * inv;
            const double wall = a.wall_ms * inv;
            const double sync = a.sync_ms * inv;
            const double gdn = a.cat_ms[kGdnAttn] * inv;
            const double mgu = a.cat_ms[kMoeGu] * inv;
            const double mdn = a.cat_ms[kMoeDn] * inv;
            const double hd = a.cat_ms[kHead] * inv;
            const double dl = a.cat_ms[kDenseLin] * inv;
            const double hc = a.cat_ms[kHcMix] * inv;
            const double other = std::max(0.0, gpu - (gdn + mgu + mdn + hd + dl + hc));
            const double pct = gpu > 0.0 ? 100.0 / gpu : 0.0;
            std::fprintf(stderr,
                         "  M=%-2d n=%-4llu gpu=%6.3fms wall=%6.3fms | "
                         "gdn_attn=%5.2f(%4.1f%%) moe_gu=%5.2f(%4.1f%%) moe_dn=%5.2f(%4.1f%%) "
                         "dense_lin=%5.2f(%4.1f%%) hc_mix=%5.2f(%4.1f%%) other=%5.2f(%4.1f%%) head=%5.2f(%4.1f%%) sync=%5.2fms\n",
                         m, (unsigned long long)a.calls, gpu, wall,
                         gdn, gdn * pct, mgu, mgu * pct, mdn, mdn * pct,
                         dl, dl * pct, hc, hc * pct, other, other * pct, hd, hd * pct, sync);
        }
        std::fflush(stderr);
    }

    ~VerifyProfiler() {
        if (env_on()) dump_locked();
        for (hipEvent_t ev : pool) (void)hipEventDestroy(ev);
    }
};

struct VerifySpanGuard {
    VerifyProfiler &p;
    size_t idx = 0;
    bool on = false;
    VerifySpanGuard(VerifyProfiler &prof, VerifyProfiler::Cat c) : p(prof), on(prof.active) {
        if (on) idx = p.push(c);
    }
    ~VerifySpanGuard() {
        if (on) p.pop(idx);
    }
};

}  // namespace faf
