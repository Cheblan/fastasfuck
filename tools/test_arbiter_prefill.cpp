// GpuArbiter's ordering of waiting prefills (serve/seq_backend.hpp), host only: least attained service first, ties
// round-robin, a bounded number of passes, a fresh count per request, and no waiter left asleep.

#include "common/check.hpp"
#include "serve/seq_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif

namespace {

using namespace strix;
using namespace std::chrono_literals;

class FakeBackend : public LmBackend {
public:
    std::function<void(int seq)> on_forward;
    std::atomic<bool> broken{false};

    int n_seqs() const override { return 8; }
    int64_t capacity() const override { return 1 << 20; }
    int64_t max_chunk() const override { return 4096; }
    int64_t logits_row() const override { return 1; }
    int64_t pos() const override { return 0; }
    void reset() override { broken = false; }
    void reset(int) override {}
    std::vector<float> forward(const std::vector<int32_t> &, bool) override { return {}; }
    void save_snapshot(int) override {}
    int64_t snapshot_pos(int) const override { return -1; }
    bool can_restore_snapshot(int) const override { return false; }
    void restore_snapshot(int) override {}
    void export_snapshot(int, HostBuffer &, int64_t) override {}
    uint64_t snapshot_bytes(int, int64_t) const override { return 0; }
    void import_state(const HostBuffer &, int64_t, int64_t) override {}
    std::string state_fingerprint() const override { return "fake"; }
    std::string describe() const override { return "fake"; }
    LogitRows forward_rows(int seq, const std::vector<int32_t> &, int64_t, bool, int64_t, const LogitMasks *) override {
        if (on_forward) on_forward(seq);
        return {};
    }
    LogitRows forward_image_prefill(int seq, const std::vector<int32_t> &, const PrefillImage &,
                                    const std::vector<int64_t> &, int64_t, bool, int64_t, const LogitMasks *) override {
        if (on_forward) on_forward(seq);
        return {};
    }
    std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool, int64_t) override {
        return std::vector<LogitRows>(runs.size());
    }
    void keep_verify(int, int64_t, int32_t) override {}
    void drop_verify(int) override {}
    bool failed() const override { return broken; }
};

void prefill(SeqBackend &sb, int64_t n) { sb.forward_rows(std::vector<int32_t>((size_t)n, 1), 0, false, 0); }

void wait_for(const char *what, const std::function<bool()> &ok) {
    const auto end = std::chrono::steady_clock::now() + 10s;
    while (!ok()) {
        STRIX_CHECK(std::chrono::steady_clock::now() < end, "timed out waiting for ", what);
        std::this_thread::sleep_for(50us);
    }
}

// A watchdog: a hang anywhere ends the process with a message instead of stalling the run.
template <class F> void within(const char *what, std::chrono::seconds limit, F f) {
    std::future<void> done = std::async(std::launch::async, f);
    if (done.wait_for(limit) != std::future_status::ready) {
        std::fprintf(stderr, "  [FAIL] %s: not done after %lld s (deadlock or lost wakeup)\n", what,
                     (long long)limit.count());
        std::_Exit(1);
    }
    done.get();
}

// This thread and the ones it starts, on one CPU (Linux): a woken waiter then runs after its waker moved on.
struct OneCpu {
#ifdef __linux__
    cpu_set_t before;
    OneCpu() {
        STRIX_CHECK(sched_getaffinity(0, sizeof before, &before) == 0, "sched_getaffinity");
        int cpu = 0;
        while (!CPU_ISSET(cpu, &before)) ++cpu;
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpu, &one);
        STRIX_CHECK(sched_setaffinity(0, sizeof one, &one) == 0, "sched_setaffinity");
    }
    ~OneCpu() { sched_setaffinity(0, sizeof before, &before); }
#endif
};

struct Slots {
    FakeBackend be;
    GpuArbiter arb{be};
    std::vector<std::unique_ptr<SeqBackend>> s;
    std::mutex mu;
    std::vector<int> order;  // the seqs of the queued prefills, as their chunks ran
    std::vector<std::thread> threads;
    std::atomic<int> active{0};
    std::atomic<size_t> ran{0};
    std::atomic<bool> recording{false};
    Slots() {
        for (int k = 0; k < 8; ++k) s.push_back(std::make_unique<SeqBackend>(arb, k));
        be.on_forward = [this](int seq) {
            if (!recording) return;
            std::lock_guard<std::mutex> lock(mu);
            order.push_back(seq);
            ++ran;
        };
    }
    // The decode steps a prefill chunk waits for while seq 7 decodes (the default yield).
    void quantum() {
        for (int64_t i = 0; i < GpuArbiter::kDefaultPrefillYieldBatches; ++i) {
            s[7]->forward_verify_rows({1, 2}, 2, false, 0);
            s[7]->keep_verify();
        }
    }
    // Queues each seq's chunks (one thread a seq, in this order) behind a held GPU, then releases it.
    void queue(const std::vector<std::pair<int, std::vector<int64_t>>> &work) {
        if (arb.decoding_count()) quantum();
        std::atomic<bool> held{false}, release{false};
        std::thread blocker([&] {
            arb.run(6, GpuArbiter::Kind::Call, [&] {
                held = true;
                while (!release) std::this_thread::sleep_for(50us);
            });
        });
        wait_for("the held GPU", [&] { return held.load(); });
        recording = true;
        for (const auto &[seq, chunks] : work) {
            const int queued = arb.prefill_waiting_count();
            ++active;
            threads.emplace_back([this, seq = seq, chunks = chunks] {
                for (int64_t n : chunks) prefill(*s[(size_t)seq], n);
                --active;
            });
            wait_for("a queued prefill", [&] { return arb.prefill_waiting_count() == queued + 1; });
        }
        release = true;
        blocker.join();
        wait_for("the first pick", [&] { return ran > 0; });
    }
    // One pick at a time: seq 7 decodes, so every further prefill chunk takes a quantum of verify batches -
    // by then every unfinished prefill is queued again.
    std::vector<int> step_all() {
        while (active > 0) {
            wait_for("every prefill queued", [&] { return arb.prefill_waiting_count() == active; });
            if (active == 0) break;
            const size_t before = ran;
            quantum();
            wait_for("the next pick", [&] { return ran > before; });
        }
        for (std::thread &t : threads) t.join();
        threads.clear();
        return order;
    }
};

std::string str(const std::vector<int> &v) {
    std::string out;
    for (int x : v) out += std::to_string(x) + " ";
    return out;
}

void test_short_before_long() {
    Slots t;
    prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);  // seq 0: 8192 rows of a long prompt behind it
    t.arb.set_decoding(7, true);
    t.queue({{0, {4096, 4096}}, {1, {1024, 1024}}});
    const std::vector<int> got = t.step_all();
    STRIX_CHECK(got == (std::vector<int>{1, 1, 0, 0}), "short before long: ran ", str(got));
    std::printf("  [PASS] test_short_before_long\n");
}

// Without decoders the wake order of the waiters is the scheduler's: both queue orders, the same pick.
void expect_pick(const char *what, void (*history)(Slots &), int first, int second) {
    for (bool swap : {false, true}) {
        Slots t;
        history(t);
        t.queue({{swap ? second : first, {1024}}, {swap ? first : second, {1024}}});
        for (std::thread &th : t.threads) th.join();
        t.threads.clear();
        STRIX_CHECK(t.order == (std::vector<int>{first, second}), what, ": ran ", str(t.order));
    }
}

void test_short_first_without_decoders() {
    expect_pick("no decoders", [](Slots &t) { prefill(*t.s[0], 4096); }, 1, 0);
    std::printf("  [PASS] test_short_first_without_decoders\n");
}

void test_image_rows_count() {
    expect_pick("image rows count", [](Slots &t) {
        t.s[0]->forward_image_prefill(std::vector<int32_t>(4096, 1), PrefillImage{}, {}, 0, false, 0);
        prefill(*t.s[1], 1024);
    }, 1, 0);
    std::printf("  [PASS] test_image_rows_count\n");
}

void test_ties_round_robin() {
    Slots t;
    t.arb.set_decoding(7, true);
    t.queue({{0, {1024, 1024, 1024}}, {1, {1024, 1024, 1024}}});
    const std::vector<int> got = t.step_all();
    STRIX_CHECK(got.size() == 6, "ties: ran ", str(got));
    for (size_t i = 1; i < got.size(); ++i) STRIX_CHECK(got[i] != got[i - 1], "ties must alternate: ran ", str(got));
    std::printf("  [PASS] test_ties_round_robin\n");
}

void test_pass_bound() {
    Slots t;
    for (int i = 0; i < 4; ++i) prefill(*t.s[0], 4096);
    t.arb.set_decoding(7, true);
    t.queue({{0, {1024}}, {1, std::vector<int64_t>(10, 256)}});
    const std::vector<int> got = t.step_all();
    STRIX_CHECK(got == (std::vector<int>{1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1}), "4 passes, then it goes: ran ", str(got));
    std::printf("  [PASS] test_pass_bound\n");
}

void test_pass_bound_several_waiting() {
    Slots t;
    for (int k = 0; k < 3; ++k)
        for (int i = 0; i < 4; ++i) prefill(*t.s[(size_t)k], 4096);
    t.arb.set_decoding(7, true);
    t.queue({{0, {1024}}, {1, {1024}}, {2, {1024}}, {3, std::vector<int64_t>(8, 256)}});
    const std::vector<int> got = t.step_all();
    for (int k = 0; k < 3; ++k) {
        const size_t passes = (size_t)(std::find(got.begin(), got.end(), k) - got.begin());
        STRIX_CHECK(passes <= 4, "seq ", k, " was passed over ", passes, " times: ran ", str(got));
    }
    STRIX_CHECK(got[0] == 3 && got[1] == 3, "the short one still leads: ran ", str(got));
    std::printf("  [PASS] test_pass_bound_several_waiting\n");
}

void test_new_request_starts_at_zero() {
    expect_pick("a new request has no attained rows", [](Slots &t) {
        prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);  // a request cancelled mid-prefill: no decode, no reset
        t.s[0]->begin_request();
        prefill(*t.s[1], 2048);
    }, 0, 1);
    std::printf("  [PASS] test_new_request_starts_at_zero\n");
}

// A decoding slot's own long forward must not yield to a prefill that waits for decode batches: only that slot
// can run them.
void test_no_yield_to_a_gated_prefill() {
    Slots t;
    prefill(*t.s[0], 4096);
    t.arb.set_decoding(0, true);
    std::thread other([&] { prefill(*t.s[1], 256); });
    wait_for("the gated prefill", [&] { return t.arb.prefill_waiting_count() == 1; });
    within("a decoding slot's forward beside a gated prefill", 5s, [&] { prefill(*t.s[0], 1024); });
    t.arb.set_decoding(0, false);
    within("the gated prefill once decode ends", 5s, [&] { other.join(); });
    std::printf("  [PASS] test_no_yield_to_a_gated_prefill\n");
}

// A failed call, reset at once: the prefills it leaves behind are refused one by one, and each that leaves must wake
// the ones that yielded to it (nothing else happens on the arbiter afterwards). On one CPU the reset is done before the
// waiters look again.
void test_refused_prefill_wakes_the_rest() {
    const OneCpu pin;
    for (int round = 0; round < 200; ++round) {
        Slots t;
        prefill(*t.s[1], 4096);
        std::atomic<bool> held{false}, release{false};
        std::thread failing([&] {
            try {
                t.arb.run(0, GpuArbiter::Kind::Call, [&] {
                    held = true;
                    while (!release) std::this_thread::sleep_for(50us);
                    t.be.broken = true;
                    throw std::runtime_error("injected");
                });
            } catch (const std::runtime_error &) {
                t.arb.reset(0);
            }
        });
        wait_for("the held GPU", [&] { return held.load(); });
        std::vector<std::thread> waiters;
        for (int seq : {1, 2}) {  // seq 1 first: it wakes first, and yields to seq 2 (fewer rows)
            waiters.emplace_back([&t, seq] {
                try {
                    prefill(*t.s[(size_t)seq], 1024);
                } catch (const std::exception &) {
                }
            });
            wait_for("a queued prefill", [&] { return t.arb.prefill_waiting_count() == seq; });
        }
        release = true;
        within("the refused prefills", 5s, [&] {
            failing.join();
            for (std::thread &w : waiters) w.join();
        });
    }
    std::printf("  [PASS] test_refused_prefill_wakes_the_rest\n");
}

// Slots doing random requests at once - prefill chunks, decode steps with their own long forwards, failures and
// resets, cancelled requests - under the watchdog.
void test_stress() {
    for (uint32_t seed = 1; seed <= 3; ++seed) {
        FakeBackend be;
        GpuArbiter arb(be);
        std::atomic<uint32_t> calls{0};
        std::atomic<int> chunks{0}, failures{0};
        be.on_forward = [&](int) {
            const uint32_t n = ++calls;
            std::this_thread::sleep_for(std::chrono::microseconds(n % 7 * 10));
            if (n % 97 == seed) {
                be.broken = true;
                ++failures;
                throw std::runtime_error("injected");
            }
        };
        within("the stress run", 120s, [&] {
            std::vector<std::thread> threads;
            for (int seq = 0; seq < 6; ++seq)
                threads.emplace_back([&, seq] {
                    std::mt19937 rng(seed * 100 + (uint32_t)seq);
                    SeqBackend sb(arb, seq);
                    const int64_t sizes[] = {64, 200, 1024, 4096};
                    for (int request = 0; request < 60; ++request) {
                        try {
                            if (sb.stale()) sb.reset();
                            sb.begin_request();
                            for (int c = 1 + (int)(rng() % 8); c > 0; --c, ++chunks) prefill(sb, sizes[rng() % 4]);
                            if (rng() % 2) continue;  // cancelled during prefill, or no decode
                            sb.set_decoding(true);
                            for (int step = 1 + (int)(rng() % 6); step > 0; --step) {
                                sb.forward_verify_rows({1, 2}, 2, false, 0);
                                if (rng() % 4) sb.keep_verify();
                                else sb.drop_verify();
                                if (rng() % 8 == 0) prefill(sb, 200);
                            }
                            sb.set_decoding(false);
                        } catch (const std::exception &) {  // an injected failure, here or on another slot
                            sb.set_decoding(false);
                            sb.reset();
                        }
                    }
                });
            for (std::thread &th : threads) th.join();
        });
        STRIX_CHECK(chunks > 0 && failures > 0, "stress: ", chunks.load(), " chunks, ", failures.load(), " failures");
        std::printf("  [PASS] test_stress seed %u (%d prefill chunks, %d injected failures)\n", seed, chunks.load(),
                    failures.load());
    }
}

}  // namespace

int main(int argc, char **argv) {
    std::printf("Running arbiter prefill tests...\n");
    const std::vector<std::pair<std::string, void (*)()>> tests = {
        {"short_before_long", test_short_before_long},
        {"short_first_without_decoders", test_short_first_without_decoders},
        {"image_rows_count", test_image_rows_count},
        {"ties_round_robin", test_ties_round_robin},
        {"pass_bound", test_pass_bound},
        {"pass_bound_several_waiting", test_pass_bound_several_waiting},
        {"new_request_starts_at_zero", test_new_request_starts_at_zero},
        {"no_yield_to_a_gated_prefill", test_no_yield_to_a_gated_prefill},
        {"refused_prefill_wakes_the_rest", test_refused_prefill_wakes_the_rest},
        {"stress", test_stress},
    };
    for (const auto &[name, test] : tests) {
        if (argc > 1 && name != argv[1]) continue;
        try {
            test();
        } catch (const std::exception &e) {
            std::printf("  [FAIL] %s: %s\n", name.c_str(), e.what());
            std::fflush(stdout);
            std::_Exit(1);  // the failed test's threads are still queued
        }
    }
    std::printf("All arbiter prefill tests passed!\n");
    return 0;
}
