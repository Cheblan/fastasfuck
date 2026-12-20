// GpuArbiter's ordering of waiting prefills (serve/seq_backend.hpp), host only: least attained service first, ties
// round-robin, a bounded number of passes, a fresh count per request, the bounded hold for a slot between two chunks,
// and no waiter left asleep.

#include "common/check.hpp"
#include "serve/seq_backend.hpp"
#include "tools/test_support.hpp"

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

using namespace faf;
using namespace std::chrono_literals;

class FakeBackend : public test_support::StubLmBackend {
public:
    std::function<void(int seq)> on_forward, on_snapshot;
    std::function<void(size_t runs)> on_keep_batch;
    std::atomic<bool> broken{false};

    int n_seqs() const override { return 8; }
    int64_t capacity() const override { return 1 << 20; }
    int64_t max_chunk() const override { return 4096; }
    int64_t logits_row() const override { return 1; }
    void reset() override { broken = false; }
    void reset(int) override {}
    using test_support::StubLmBackend::save_snapshot;
    void save_snapshot(int seq, int) override {
        if (on_snapshot) on_snapshot(seq);
    }
    Top2 forward_mtp_top2(int, int32_t, int64_t, float) override { return {}; }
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
    void keep_verify_batch(const std::vector<VerifyResolve> &runs) override {
        if (on_keep_batch) on_keep_batch(runs.size());
    }
    void drop_verify(int) override {}
    bool failed() const override { return broken; }
};

void prefill(SeqBackend &sb, int64_t n) { sb.forward_rows(std::vector<int32_t>((size_t)n, 1), 0, false, 0); }

double ms_of(const std::function<void()> &f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void wait_for(const char *what, const std::function<bool()> &ok) {
    const auto end = std::chrono::steady_clock::now() + 10s;
    while (!ok()) {
        FAF_CHECK(std::chrono::steady_clock::now() < end, "timed out waiting for ", what);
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
        FAF_CHECK(sched_getaffinity(0, sizeof before, &before) == 0, "sched_getaffinity");
        int cpu = 0;
        while (!CPU_ISSET(cpu, &before)) ++cpu;
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpu, &one);
        FAF_CHECK(sched_setaffinity(0, sizeof one, &one) == 0, "sched_setaffinity");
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
    std::chrono::microseconds gap{0};            // host time between a queued thread's calls
    std::chrono::microseconds snapshot_cost{0};  // what its snapshot saves take on the GPU
    Slots() {
        for (int k = 0; k < 8; ++k) s.push_back(std::make_unique<SeqBackend>(arb, k));
        be.on_forward = [this](int seq) { record(seq); };
        be.on_snapshot = [this](int seq) {
            std::this_thread::sleep_for(snapshot_cost);
            record(seq);
        };
    }
    void record(int seq) {
        if (!recording) return;
        std::lock_guard<std::mutex> lock(mu);
        order.push_back(seq);
        ++ran;
    }
    std::vector<int> finish() {
        for (std::thread &t : threads) t.join();
        threads.clear();
        return order;
    }
    // The decode steps a prefill chunk waits for while seq 7 decodes (the default yield).
    void quantum() {
        for (int64_t i = 0; i < GpuArbiter::kDefaultPrefillYieldBatches; ++i) {
            s[7]->forward_verify_rows({1, 2}, 2, false, 0);
            s[7]->keep_verify();
        }
    }
    // Queues each seq's chunks (one thread a seq, in this order) behind a held GPU, then releases it. A "chunk" of 0
    // rows is a snapshot save.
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
                for (size_t i = 0; i < chunks.size(); ++i) {
                    if (i) std::this_thread::sleep_for(gap);
                    if (chunks[i]) prefill(*s[(size_t)seq], chunks[i]);
                    else s[(size_t)seq]->save_snapshot(0);
                }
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
        return finish();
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
    FAF_CHECK(got == (std::vector<int>{1, 1, 0, 0}), "short before long: ran ", str(got));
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
        FAF_CHECK(t.order == (std::vector<int>{first, second}), what, ": ran ", str(t.order));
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
    FAF_CHECK(got.size() == 6, "ties: ran ", str(got));
    for (size_t i = 1; i < got.size(); ++i) FAF_CHECK(got[i] != got[i - 1], "ties must alternate: ran ", str(got));
    std::printf("  [PASS] test_ties_round_robin\n");
}

void test_pass_bound() {
    Slots t;
    for (int i = 0; i < 4; ++i) prefill(*t.s[0], 4096);
    t.arb.set_decoding(7, true);
    t.queue({{0, {1024}}, {1, std::vector<int64_t>(10, 256)}});
    const std::vector<int> got = t.step_all();
    FAF_CHECK(got == (std::vector<int>{1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1}), "4 passes, then it goes: ran ", str(got));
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
        FAF_CHECK(passes <= 4, "seq ", k, " was passed over ", passes, " times: ran ", str(got));
    }
    FAF_CHECK(got[0] == 3 && got[1] == 3, "the short one still leads: ran ", str(got));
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

// A full-size chunk can be queued before another slot switches from prefill to decode.
void test_recheck_shared_chunk() {
    Slots t;
    std::atomic<bool> held{false}, release{false};
    std::thread blocker([&] {
        t.arb.run(6, GpuArbiter::Kind::Call, [&] {
            held = true;
            while (!release) std::this_thread::sleep_for(50us);
        });
    });
    wait_for("the held GPU", [&] { return held.load(); });
    bool ran = false;
    LogitRows out;
    std::thread queued([&] {
        ran = t.s[1]->try_prefill(std::vector<int32_t>(8192, 1), 0, false, 0, nullptr, 1024, out);
    });
    wait_for("the full chunk", [&] { return t.arb.prefill_waiting_count() == 1; });
    t.arb.set_decoding(7, true);
    release = true;
    blocker.join();
    within("recheck the queued chunk", 5s, [&] { queued.join(); });
    FAF_CHECK(!ran, "ran a stale full prefill beside a decoder");
    within("retry the shared chunk without a wasted turn", 5s, [&] {
        FAF_CHECK(t.s[1]->try_prefill(std::vector<int32_t>(1024, 1), 0, false, 0, nullptr, 1024, out),
                    "shared chunk declined");
    });
    t.arb.set_decoding(7, false);
    std::printf("  [PASS] test_recheck_shared_chunk\n");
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
    [[maybe_unused]] const OneCpu pin;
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
        std::this_thread::sleep_for(3ms);  // seq 1's hold is over: its deadline would wake the waiters by itself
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

// Without decoders only the hold keeps a pick open for the slot that just ran: the short prompt runs through while the
// long one waits. The scheduler can keep a thread away longer than the hold, hence a few tries; without a hold every
// try fails (the long prompt takes the GPU during the 500 us host gap).
void test_short_runs_back_to_back() {
    const std::vector<int> want{1, 1, 1, 0};
    std::vector<int> got;
    for (int attempt = 0; attempt < 5 && got != want; ++attempt) {
        Slots t;
        prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);
        t.gap = 500us;
        t.queue({{0, {4096}}, {1, {1024, 1024, 1024}}});
        got = t.finish();
    }
    FAF_CHECK(got == want, "back to back: ran ", str(got));
    std::printf("  [PASS] test_short_runs_back_to_back\n");
}

// The holder never comes back (a request cancelled mid-prefill, or one that ends without decoding): nothing notifies,
// the hold ends by the clock. Later rounds arrive in the hold's last microseconds, where deciding and sleeping on two
// clock readings would sleep for good.
void test_hold_expires_unsignalled() {
    Slots t;
    prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);
    double longest = 0;
    within("a prefill held for a slot that is gone", 60s, [&] {
        for (int i = 0; i < 3000; ++i) {
            t.s[1]->begin_request();
            prefill(*t.s[1], 256);  // seq 1 holds: seq 0 has more rows
            if (i >= 20) {
                const auto until = std::chrono::steady_clock::now() +
                                   std::chrono::duration<double>(GpuArbiter::kPrefillHoldSeconds) -
                                   std::chrono::nanoseconds(i % 600 * 50);
                while (std::chrono::steady_clock::now() < until) {}
            }
            const double ms = ms_of([&] { prefill(*t.s[0], 1024); });
            if (i < 20) longest = std::max(longest, ms);
        }
    });
    FAF_CHECK(longest > 1.0, "nothing was held: the longest wait was ", longest, " ms");
    std::printf("  [PASS] test_hold_expires_unsignalled\n");
}

// What shows the holder is not coming back ends the hold at once, for a prefill already asleep on it. The quickest of
// a few tries: one still held would sleep until the deadline every time.
void test_hold_ends_early() {
    const std::pair<const char *, void (*)(Slots &)> ends[] = {
        {"set_decoding", [](Slots &t) { t.s[1]->set_decoding(true), t.s[1]->set_decoding(false); }},
        {"begin_request", [](Slots &t) { t.s[1]->begin_request(); }},
        {"reset", [](Slots &t) { t.s[1]->reset(); }},
    };
    for (const auto &[what, end] : ends) {
        double quickest = 1e9;
        for (int i = 0; i < 10; ++i) {
            Slots t;
            prefill(*t.s[0], 4096);
            prefill(*t.s[1], 256);
            std::atomic<bool> done{false};
            std::thread held([&] { prefill(*t.s[0], 1024), done = true; });
            wait_for("the held prefill", [&] { return done || t.arb.prefill_waiting_count() == 1; });
            const bool lapsed = done;  // the hold ran out before this thread looked: this try shows nothing
            const double ms = ms_of([&] { end(t), held.join(); });
            if (!lapsed) quickest = std::min(quickest, ms);
        }
        FAF_CHECK(quickest < 1e9, what, ": the hold ran out before it could be ended, every try");
        FAF_CHECK(quickest < 1.0, what, " leaves the hold on: ", quickest, " ms");
    }
    // A failed call ends it as well: no slot continues its prefill across a failure.
    double quickest = 1e9;
    for (int i = 0; i < 5; ++i) {
        Slots t;
        prefill(*t.s[0], 4096);
        prefill(*t.s[1], 256);
        try {
            t.arb.run(2, GpuArbiter::Kind::Call, [&] {
                t.be.broken = true;
                throw std::runtime_error("injected");
            });
        } catch (const std::runtime_error &) {
        }
        t.s[0]->reset();  // the whole backend; seq 1 has not reset yet
        quickest = std::min(quickest, ms_of([&] { prefill(*t.s[0], 1024); }));
    }
    FAF_CHECK(quickest < 1.0, "a failed call leaves the hold on: ", quickest, " ms");
    std::printf("  [PASS] test_hold_ends_early\n");
}

// While a hold is on, nothing but a prefill outside decode with more rows than the holder waits for it.
void test_only_prefills_are_held() {
    const std::pair<const char *, void (*)(Slots &)> others[] = {
        {"the holder's next chunk", [](Slots &t) { prefill(*t.s[1], 1024); }},
        {"a prefill with fewer rows", [](Slots &t) { prefill(*t.s[2], 1024); }},
        {"a short forward", [](Slots &t) { prefill(*t.s[0], 64); }},
        {"a snapshot", [](Slots &t) { t.s[0]->save_snapshot(0); }},
        {"a hint", [](Slots &t) { t.arb.run(0, GpuArbiter::Kind::Hint, [] {}); }},
        {"a draft", [](Slots &t) { t.s[0]->forward_mtp_top2(1, 0); }},
        {"a verify and its resolution",
         [](Slots &t) { t.s[0]->forward_verify_rows({1, 2}, 2, false, 0), t.s[0]->keep_verify(); }},
        {"a decoding slot's long forward", [](Slots &t) {
             t.s[0]->set_decoding(true);
             prefill(*t.s[0], 1024);
             t.s[0]->set_decoding(false);
         }},
    };
    for (const auto &[what, call] : others) {
        double quickest = 1e9;
        for (int i = 0; i < 5; ++i) {
            Slots t;
            prefill(*t.s[0], 4096);
            prefill(*t.s[1], 256);
            quickest = std::min(quickest, ms_of([&] { call(t); }));
        }
        FAF_CHECK(quickest < 1.0, what, " waited for the hold: ", quickest, " ms");
    }
    std::printf("  [PASS] test_only_prefills_are_held\n");
}

// Between two chunks the engine saves a snapshot, and a prompt's tail may be a short forward: the holder's own calls
// stop the hold's clock, so one that outlasts the hold still does not let the long prompt in.
void test_holder_calls_stop_the_hold_clock() {
    const std::vector<int> want{1, 1, 1, 1, 0};
    std::vector<int> got;
    for (int attempt = 0; attempt < 5 && got != want; ++attempt) {
        Slots t;
        prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);
        t.gap = 200us, t.snapshot_cost = 5ms;
        t.queue({{0, {4096}}, {1, {1024, 0, 64, 1024}}});
        got = t.finish();
    }
    FAF_CHECK(got == want, "the holder's snapshot and short forward: ran ", str(got));
    std::printf("  [PASS] test_holder_calls_stop_the_hold_clock\n");
}

// ... but give it no new time: the host time between them adds up to kPrefillHoldSeconds and no more. A late wake of
// seq 0 lets a few more calls through, hence a few tries; with new time at every call seq 0 runs after all 101.
void test_holder_calls_do_not_extend_the_hold() {
    std::vector<int64_t> calls(101, 64);
    calls[0] = 1024;
    long at = (long)calls.size();
    for (int attempt = 0; attempt < 5 && at > 8; ++attempt) {
        Slots t;
        prefill(*t.s[0], 4096), prefill(*t.s[0], 4096);
        t.gap = 500us;
        t.queue({{0, {1024}}, {1, calls}});
        const std::vector<int> got = t.finish();
        at = (long)(std::find(got.begin(), got.end(), 0) - got.begin());
    }
    FAF_CHECK(at <= 8, "seq 0 ran only after ", at, " of the holder's calls, 500 us apart");
    std::printf("  [PASS] test_holder_calls_do_not_extend_the_hold\n");
}

void test_pass_bound_with_holds() {
    long most = 0;
    for (int attempt = 0; attempt < 5 && most < 4; ++attempt) {
        Slots t;
        for (int i = 0; i < 4; ++i) prefill(*t.s[0], 4096);
        t.gap = 100us;
        t.queue({{0, {1024}}, {1, std::vector<int64_t>(10, 256)}});
        const std::vector<int> got = t.finish();
        const long passes = (long)(std::find(got.begin(), got.end(), 0) - got.begin());
        FAF_CHECK(passes <= 4, "passed over ", passes, " times: ran ", str(got));
        most = std::max(most, passes);
    }
    FAF_CHECK(most == 4, "the holder got at most ", most, " turns in a row");
    std::printf("  [PASS] test_pass_bound_with_holds\n");
}

// Five waiting at once have no turn to give away: no hold, so one of them takes the GPU while the holder is on the host
// (held, the holder would come back to all five and could pass one a fifth time). The scheduler can keep all five away
// for the holder's 500 us, and six waiting are beyond the pass bound: such a try shows nothing. With a hold every try
// is one.
void test_no_hold_when_a_turn_is_due() {
    std::atomic<bool> one_ran{false};
    for (int attempt = 0; attempt < 5 && !one_ran; ++attempt) {
        Slots t;
        for (int k = 0; k < 5; ++k) prefill(*t.s[(size_t)k], 4096);
        std::atomic<bool> held{false}, release{false};
        t.be.on_snapshot = [&](int) {
            held = true;
            while (!release) std::this_thread::sleep_for(50us);
        };
        std::thread holder([&] {
            prefill(*t.s[5], 256);     // seq 5 holds ...
            t.s[5]->save_snapshot(0);  // ... and its hold is still on as this returns
            std::this_thread::sleep_for(500us);
            one_ran = t.ran > 0;
            for (int i = 0; i < 3; ++i) {
                prefill(*t.s[5], 256);
                std::this_thread::sleep_for(500us);
            }
        });
        wait_for("the holder's snapshot", [&] { return held.load(); });
        t.recording = true;
        for (int k = 0; k < 5; ++k) {
            t.threads.emplace_back([&t, k] { prefill(*t.s[(size_t)k], 1024); });
            wait_for("a queued prefill", [&] { return t.arb.prefill_waiting_count() == k + 1; });
        }
        release = true;
        holder.join();
        const std::vector<int> got = t.finish();
        for (int k = 0; one_ran && k < 5; ++k) {
            const long passes = (long)(std::find(got.begin(), got.end(), k) - got.begin());
            FAF_CHECK(passes <= 4, "seq ", k, " was passed over ", passes, " times: ran ", str(got));
        }
    }
    FAF_CHECK(one_ran, "a turn was due, yet no waiting prefill ran while seq 5 was away");
    std::printf("  [PASS] test_no_hold_when_a_turn_is_due\n");
}

// resolve_verify's batch is no call of run(): the batch itself has to wake the prefill behind it. A few tries for the
// two resolutions to land in one batch.
void test_batched_resolve_wakes_a_prefill() {
    size_t batched = 0;
    for (int attempt = 0; attempt < 5 && batched != 2; ++attempt) {
        Slots t;
        t.be.on_keep_batch = [&](size_t runs) {
            std::this_thread::sleep_for(1ms);  // the prefill, woken as the resolutions queued, is asleep again
            batched = runs;
        };
        std::atomic<bool> held{false}, release{false}, resolve{false};
        std::atomic<int> verified{0};
        std::thread blocker([&] {
            t.arb.run(6, GpuArbiter::Kind::Call, [&] {
                held = true;
                while (!release) std::this_thread::sleep_for(50us);
            });
        });
        wait_for("the held GPU", [&] { return held.load(); });
        std::vector<std::thread> decoders;
        for (int seq : {1, 2}) {
            t.arb.set_decoding(seq, true);
            decoders.emplace_back([&, seq] {
                t.s[(size_t)seq]->forward_verify_rows({1, 2}, 2, false, 0);
                ++verified;
                while (!resolve) std::this_thread::sleep_for(50us);
                t.s[(size_t)seq]->keep_verify();
            });
        }
        std::this_thread::sleep_for(5ms);  // both verifies are pending: one batch
        release = true;
        blocker.join();
        wait_for("both verifies", [&] { return verified == 2; });
        t.arb.set_decoding(1, false), t.arb.set_decoding(2, false);  // no verify quantum: only the resolutions are left
        std::thread waiting([&] { prefill(*t.s[0], 1024); });
        wait_for("the waiting prefill", [&] { return t.arb.prefill_waiting_count() == 1; });
        resolve = true;
        within("a prefill behind a batched resolve", 5s, [&] {
            waiting.join();
            for (std::thread &d : decoders) d.join();
        });
    }
    FAF_CHECK(batched == 2, "the two resolutions never ran as one batch");
    std::printf("  [PASS] test_batched_resolve_wakes_a_prefill\n");
}

// Slots doing random requests at once - prefill chunks, decode steps with their own long forwards, failures and
// resets, cancelled requests, host gaps on both sides of the hold - under the watchdog.
void test_stress() {
    for (uint32_t seed = 1; seed <= 3; ++seed) {
        FakeBackend be;
        GpuArbiter arb(be);
        std::atomic<uint32_t> calls{0};
        std::atomic<int> chunks{0}, failures{0}, batches{0};
        be.on_forward = [&](int) {
            const uint32_t n = ++calls;
            std::this_thread::sleep_for(std::chrono::microseconds(n % 7 * 10));
            if (n % 97 == seed) {
                be.broken = true;
                ++failures;
                throw std::runtime_error("injected");
            }
        };
        be.on_keep_batch = [&](size_t) {
            if (++batches % 31 == (int)seed) {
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
                            for (int c = 1 + (int)(rng() % 8); c > 0; --c, ++chunks) {
                                prefill(sb, sizes[rng() % 4]);
                                if (rng() % 8 == 0) sb.save_snapshot(0);
                                if (rng() % 4 == 0)
                                    std::this_thread::sleep_for(std::chrono::microseconds(rng() % 3000));
                            }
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
        // How many resolves batch, if any, is the scheduler's choice: batched_resolve_wakes_a_prefill covers that path.
        FAF_CHECK(chunks > 0 && failures > 0, "stress: ", chunks.load(), " chunks, ", failures.load(), " failures");
        std::printf("  [PASS] test_stress seed %u (%d prefill chunks, %d batched resolves, %d injected failures)\n",
                    seed, chunks.load(), batches.load(), failures.load());
    }
}

void test_staggered_verifies_coalesce() {
    struct CoalesceBackend : public FakeBackend {
        std::mutex mu;
        std::vector<size_t> batch_sizes;
        std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool, int64_t) override {
            std::this_thread::sleep_for(5ms);
            {
                std::lock_guard<std::mutex> lk(mu);
                batch_sizes.push_back(runs.size());
            }
            return std::vector<LogitRows>(runs.size());
        }
    } be;
    GpuArbiter arb(be);
    std::vector<std::thread> ths;
    for (int s = 0; s < 4; ++s) {
        ths.emplace_back([&, s] {
            SeqBackend sb(arb, s);
            sb.set_decoding(true);
            if (s >= 2) std::this_thread::sleep_for(2ms);
            for (int step = 0; step < 6; ++step) {
                (void)sb.forward_verify_rows({1}, 1, false, 0);
                std::this_thread::sleep_for(200us);
                sb.keep_verify();
            }
            sb.set_decoding(false);
        });
    }
    for (auto &t : ths) t.join();
    bool saw_full_4 = false;
    {
        std::lock_guard<std::mutex> lk(be.mu);
        for (size_t i = 1; i < be.batch_sizes.size(); ++i) {
            if (be.batch_sizes[i] == 4) saw_full_4 = true;
        }
        FAF_CHECK(saw_full_4, "staggered 2+2 decoding slots must coalesce to batch_size=4");
    }
    std::printf("  [PASS] test_staggered_verifies_coalesce (batches=%zu)\n", be.batch_sizes.size());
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
        {"recheck_shared_chunk", test_recheck_shared_chunk},
        {"no_yield_to_a_gated_prefill", test_no_yield_to_a_gated_prefill},
        {"refused_prefill_wakes_the_rest", test_refused_prefill_wakes_the_rest},
        {"short_runs_back_to_back", test_short_runs_back_to_back},
        {"hold_expires_unsignalled", test_hold_expires_unsignalled},
        {"hold_ends_early", test_hold_ends_early},
        {"only_prefills_are_held", test_only_prefills_are_held},
        {"holder_calls_stop_the_hold_clock", test_holder_calls_stop_the_hold_clock},
        {"holder_calls_do_not_extend_the_hold", test_holder_calls_do_not_extend_the_hold},
        {"pass_bound_with_holds", test_pass_bound_with_holds},
        {"no_hold_when_a_turn_is_due", test_no_hold_when_a_turn_is_due},
        {"batched_resolve_wakes_a_prefill", test_batched_resolve_wakes_a_prefill},
        {"stress", test_stress},
        {"staggered_verifies_coalesce", test_staggered_verifies_coalesce},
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
