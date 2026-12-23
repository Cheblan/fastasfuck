#pragma once

// ToolLoopGuard: detects exact periodic dead loops inside a single open tool call (e.g. a model stuck repeating the
// same token cycle inside JSON/bash arguments until the client times out). Unlike ThinkWatch (soft 25% 8-gram rate
// for prose nudges), a healthy write/edit tool call can share lots of boilerplate tokens, indentation, or JSON keys.
// So ToolLoopGuard only fires on strict byte-exact token periodicity, and only on a run longer than the periodic files a
// model may have to write (a C table of 512 zero bytes is 3,137 periodic tokens, 200 equal CSV rows are 2,001):
//   - inside one open call (caller calls reset() when leaving a call or advancing to the next call),
//   - past min_tokens (default 1536),
//   - there exists a period L in [1, max_period] (default 512) such that the trailing span of
//     max(min_run, min_cycles * L) tokens (default min_run 8192) satisfies tok[i] == tok[i - L] with zero mismatches.
// When triggered, the engine aborts generation with finish_reason="length" without closing the partial call, so the
// output parser safely drops the incomplete call instead of letting the client execute truncated garbage.

#include "common/check.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace faf {

class ToolLoopGuard {
public:
    static constexpr int64_t kCap = 8192;  // power of 2; holds max(min_run, min_cycles * max_period)
    static constexpr int64_t kMask = kCap - 1;

    struct Policy {
        int64_t min_tokens = 1536;  // no check before this many tokens in the current tool call
        int64_t min_run = 8192;     // minimum consecutive exact periodic tokens
        int64_t max_period = 512;   // maximum period length L checked
        int min_cycles = 4;         // minimum consecutive full copies of period L
        int64_t check_stride = 64;  // check periodicity once every N tokens past min_tokens
    };

    ToolLoopGuard() = default;
    explicit ToolLoopGuard(Policy p) : p_(p) {
        FAF_CHECK(p_.min_tokens >= 1, "ToolLoopGuard: min_tokens must be >= 1");
        FAF_CHECK(p_.min_run >= 2 && p_.min_run <= kCap, "ToolLoopGuard: min_run must be in [2, ", kCap, "]");
        FAF_CHECK(p_.max_period >= 1 && p_.max_period <= kCap / 2,
                  "ToolLoopGuard: max_period must be in [1, ", kCap / 2, "]");
        FAF_CHECK(p_.min_cycles >= 2, "ToolLoopGuard: min_cycles must be >= 2");
        FAF_CHECK((int64_t)p_.min_cycles * p_.max_period <= kCap,
                  "ToolLoopGuard: min_cycles * max_period must be <= ", kCap);
        FAF_CHECK(p_.check_stride >= 1, "ToolLoopGuard: check_stride must be >= 1");
    }

    void reset() {
        n_ = 0;
        hit_ = false;
        hit_period_ = 0;
        hit_run_ = 0;
    }

    // Feed one token generated inside the currently open tool call. Returns true once an exact dead loop is confirmed.
    bool observe(int32_t id) {
        if (hit_) return true;
        ring_[(size_t)(n_ & kMask)] = id;
        ++n_;
        if (n_ < p_.min_tokens) return false;
        if ((n_ - p_.min_tokens) % p_.check_stride != 0) return false;
        return check();
    }

    bool triggered() const { return hit_; }
    int64_t tokens() const { return n_; }
    int64_t period() const { return hit_period_; }
    int64_t run() const { return hit_run_; }

private:
    Policy p_;
    std::array<int32_t, kCap> ring_{};
    int64_t n_ = 0;
    bool hit_ = false;
    int64_t hit_period_ = 0;
    int64_t hit_run_ = 0;

    int32_t at_back(int64_t d) const { return ring_[(size_t)((n_ - 1 - d) & kMask)]; }

    bool check() {
        const int64_t avail = std::min<int64_t>(n_, kCap);
        for (int64_t L = 1; L <= p_.max_period; ++L) {
            const int64_t span = std::max<int64_t>(p_.min_run, (int64_t)p_.min_cycles * L);
            if (span > avail || span <= L) continue;
            const int64_t pairs = span - L;
            bool ok = true;
            for (int64_t j = 0; j < pairs; ++j) {
                if (at_back(j) != at_back(j + L)) {
                    // A tail this long with period L has no other period up to max_period that reaches further back.
                    if (j >= p_.max_period) return false;
                    ok = false;
                    break;
                }
            }
            if (ok) {
                hit_ = true;
                hit_period_ = L;
                hit_run_ = span;
                return true;
            }
        }
        return false;
    }
};

}  // namespace faf
