// The real GpuArbiter / SeqBackend over a fake backend whose calls sleep for what they cost on the 35B (published
// numbers: a prefill chunk of n tokens 58 + 0.297 n ms, a verify batch 45.4 ms): what the order of concurrent
// prefills does to each prompt's completion and to the decoding slots. Host only, no model, no randomness.
//
//   bench_arbiter_prefill [--scale F] [--trials N] [--gap-us N] [--only <scenario letters>] [--continue-decoding]
//
// --scale shrinks the modelled costs (the arbiter's own millisecond waits do not scale with it). --gap-us is the
// host time a slot spends between its prefill chunks, as the engine does: while it lasts the slot waits for nothing.
// A decoding slot spends 2 ms on the host between steps (sampling, drafting); with none, a verify would always be
// pending and the arbiter would never let a prefill in.
// Without --continue-decoding a finished prompt disappears. With it, it decodes as the decoding slots do until the
// last prompt is prefilled, as in the server: those still prefilling then take shared chunks and wait for verify
// batches, so a prompt that finishes sooner also slows them sooner.
// Prefill chunks as Engine::run cuts them: 4096 tokens, 1024 while another slot decodes.

#include "common/check.hpp"
#include "serve/seq_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strix;
using Clock = std::chrono::steady_clock;

constexpr int64_t kChunk = 4096, kSharedChunk = 1024;
constexpr double kPrefillBaseMs = 58.0, kPrefillTokenMs = 0.297, kVerifyMs = 45.4;
constexpr int kDecoders = 3;  // seqs 4..6; the prefills are seqs 0..3
constexpr double kDecodeHostMs = 2.0;

double g_scale = 1.0;
int g_gap_us = 200;
bool g_continue_decoding = false;

void sleep_ms(double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); }

class SleepingBackend : public LmBackend {
public:
    std::mutex mu;
    std::condition_variable cv;
    int64_t rows0 = 0;  // prefill rows seq 0 has started

    int n_seqs() const override { return 8; }
    int64_t capacity() const override { return 1 << 20; }
    int64_t max_chunk() const override { return kChunk; }
    int64_t logits_row() const override { return 1; }
    int64_t pos() const override { return 0; }
    void reset() override {}
    std::vector<float> forward(const std::vector<int32_t> &, bool) override { return {}; }
    void save_snapshot(int) override {}
    int64_t snapshot_pos(int) const override { return -1; }
    bool can_restore_snapshot(int) const override { return false; }
    void restore_snapshot(int) override {}
    void export_snapshot(int, HostBuffer &, int64_t) override {}
    uint64_t snapshot_bytes(int, int64_t) const override { return 0; }
    void import_state(const HostBuffer &, int64_t, int64_t) override {}
    std::string state_fingerprint() const override { return "sleeping"; }
    std::string describe() const override { return "sleeping"; }
    LogitRows forward_rows(int seq, const std::vector<int32_t> &ids, int64_t, bool, int64_t,
                           const LogitMasks *) override {
        if (seq == 0) {
            std::lock_guard<std::mutex> lock(mu);
            rows0 += (int64_t)ids.size();
            cv.notify_all();
        }
        sleep_ms(g_scale * (kPrefillBaseMs + kPrefillTokenMs * (double)ids.size()));
        return {};
    }
    std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool, int64_t) override {
        sleep_ms(g_scale * kVerifyMs);
        return std::vector<LogitRows>(runs.size());
    }
    void keep_verify(int, int64_t, int32_t) override {}
    Top2 forward_mtp_top2(int, int32_t, int64_t, float) override { return {}; }  // a free draft (decode_step)
};

// One decode step of a slot. With --continue-decoding it starts with a draft, free here: a draft waits for the GPU, so
// no verify is queued behind a running batch. With bare verifies a slot that joins the decoders late can stay out of
// turn with them: the two groups then alternate for good, and as a verify is always pending, no prefill runs again.
// That is older than the prefill ordering (5c8d14f does it too). The engine sends bare verifies as well (a step with no
// draft; the cost gate may stop before the first draft call), so a server may reach it; not reproduced against it.
void decode_step(SeqBackend &sb) {
    if (g_continue_decoding) sb.forward_mtp_top2(1, 0, 1.0f);
    sb.forward_verify_rows({1, 2, 3, 4}, 4, false, 0);
    sb.keep_verify();
}

struct Prompt {
    const char *name;
    int64_t tokens;
    double at_ms;          // arrival after the start (scaled), or
    int64_t after_rows0;   // > 0: it arrives while seq 0's chunk that passes this row is on the GPU
};

struct Scenario {
    char id;
    const char *what;
    int decoders;
    std::vector<Prompt> prompts;
};

struct Run {
    std::vector<double> latency_s;  // per prompt: arrival to its last chunk
    double makespan_s = 0;
    int64_t steps = 0;       // decode steps of all decoding slots within the makespan
    double worst_gap_ms = 0;  // the longest a decoding slot waited from one step to the next
    int64_t finished_steps = 0;  // --continue-decoding: decode steps of the prompts that finished before the last
};

Run run(const Scenario &sc) {
    SleepingBackend be;
    GpuArbiter arb(be);
    std::atomic<bool> stop{false};
    std::vector<std::vector<Clock::time_point>> ticks((size_t)sc.decoders);
    std::vector<std::thread> decoders, prefills;
    std::atomic<int> warm{0}, unfinished{(int)sc.prompts.size()};
    std::atomic<int64_t> finished_steps{0};
    for (int d = 0; d < sc.decoders; ++d) arb.set_decoding(4 + d, true);
    for (int d = 0; d < sc.decoders; ++d)
        decoders.emplace_back([&, d] {
            SeqBackend sb(arb, 4 + d);
            for (int64_t n = 0; !stop; ++n) {
                decode_step(sb);
                ticks[(size_t)d].push_back(Clock::now());
                if (n == 3) ++warm;
                sleep_ms(kDecodeHostMs);
            }
            arb.set_decoding(4 + d, false);
        });
    while (warm < sc.decoders) sleep_ms(1);

    Run r;
    r.latency_s.assign(sc.prompts.size(), 0.0);
    std::vector<Clock::time_point> arrived(sc.prompts.size()), done(sc.prompts.size());
    const Clock::time_point t0 = Clock::now();
    for (size_t i = 0; i < sc.prompts.size(); ++i)
        prefills.emplace_back([&, i] {
            const Prompt &p = sc.prompts[i];
            if (p.after_rows0 > 0) {
                std::unique_lock<std::mutex> lock(be.mu);
                be.cv.wait(lock, [&] { return be.rows0 > p.after_rows0; });
            } else {
                sleep_ms(g_scale * p.at_ms);
            }
            SeqBackend sb(arb, (int)i);
            arrived[i] = Clock::now();
            for (int64_t pos = 0; pos < p.tokens;) {
                const auto step = [&] { return arb.others_decoding((int)i) ? kSharedChunk : kChunk; };
                const int64_t n = std::min(p.tokens - pos, step());
                pos += n;
                if (pos < p.tokens) sb.set_lookahead(std::vector<int32_t>((size_t)std::min(p.tokens - pos, step()), 1));
                sb.forward_rows(std::vector<int32_t>((size_t)n, 1), pos == p.tokens ? 1 : 0, false, 0);
                if (pos < p.tokens) std::this_thread::sleep_for(std::chrono::microseconds(g_gap_us));
            }
            done[i] = Clock::now();
            if (--unfinished == 0 || !g_continue_decoding) return;
            sb.set_decoding(true);
            for (; unfinished > 0; ++finished_steps) {
                decode_step(sb);
                sleep_ms(kDecodeHostMs);
            }
            sb.set_decoding(false);
        });
    for (std::thread &t : prefills) t.join();
    stop = true;
    for (std::thread &t : decoders) t.join();
    r.finished_steps = finished_steps;

    const auto secs = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };
    const Clock::time_point first = *std::min_element(arrived.begin(), arrived.end());
    const Clock::time_point last = *std::max_element(done.begin(), done.end());
    r.makespan_s = secs(last - first);
    for (size_t i = 0; i < sc.prompts.size(); ++i) r.latency_s[i] = secs(done[i] - arrived[i]);
    for (const auto &tk : ticks) {
        Clock::time_point prev = t0;
        for (const Clock::time_point &t : tk) {
            if (t < first) prev = t;
            if (t < first || t > last) continue;
            ++r.steps;
            r.worst_gap_ms = std::max(r.worst_gap_ms, 1e3 * secs(t - prev));
            prev = t;
        }
    }
    return r;
}

void report(char id, const std::string &metric, const std::vector<double> &v) {
    double mean = 0, var = 0;
    for (double x : v) mean += x / (double)v.size();
    for (double x : v) var += (x - mean) * (x - mean) / (double)std::max<size_t>(1, v.size() - 1);
    std::printf("%c\t%s\t%.3f\t%.3f\n", id, metric.c_str(), mean, std::sqrt(var));
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char **argv) {
    int trials = 3;
    std::string only;
    for (int i = 1; i < argc; ++i) {
        const std::string opt = argv[i];
        if (opt == "--continue-decoding") {
            g_continue_decoding = true;
            continue;
        }
        STRIX_CHECK(i + 1 < argc, "unknown option or no value: ", opt);
        const char *value = argv[++i];
        if (opt == "--scale") g_scale = std::stod(value);
        else if (opt == "--trials") trials = std::stoi(value);
        else if (opt == "--gap-us") g_gap_us = std::stoi(value);
        else if (opt == "--only") only = value;
        else STRIX_FAIL("unknown option ", opt);
    }
    const std::vector<Prompt> late2k = {{"64k", 65536, 0, 0}, {"2k", 2048, 0, 32768}};
    const std::vector<Prompt> late16k = {{"64k", 65536, 0, 0}, {"16k", 16384, 0, 32768}};
    const std::vector<Prompt> four = {{"32k", 32768, 0, 0}, {"16k", 16384, 20, 0}, {"4k", 4096, 40, 0},
                                      {"2k", 2048, 60, 0}};
    const std::vector<Scenario> scenarios = {
        {'a', "64k cold, 2k arrives mid-way, 3 decoding", kDecoders, late2k},
        {'b', "64k cold, 2k arrives mid-way, no decoders", 0, late2k},
        {'c', "32k/16k/4k/2k, no decoders", 0, four},
        {'d', "64k alone", 0, {{"64k", 65536, 0, 0}}},
        {'e', "64k cold, 16k arrives mid-way, no decoders", 0, late16k},
        {'f', "64k cold, 16k arrives mid-way, 3 decoding", kDecoders, late16k},
        {'g', "32k/16k/4k/2k, 3 decoding", kDecoders, four},
    };
    std::printf("# bench_arbiter_prefill: scale %.3g, %d trials, gap %d us%s\n", g_scale, trials, g_gap_us,
                g_continue_decoding ? ", finished prompts go on decoding" : "");
    run({'w', "warmup", kDecoders, {{"4k", 4096, 0, 0}, {"2k", 2048, 0, 0}}});  // untimed
    for (const Scenario &sc : scenarios) {
        if (!only.empty() && only.find(sc.id) == std::string::npos) continue;
        std::printf("# %c: %s\n", sc.id, sc.what);
        std::vector<Run> runs;
        for (int t = 0; t < trials; ++t) runs.push_back(run(sc));
        const auto column = [&](const auto &get) {
            std::vector<double> v;
            for (const Run &r : runs) v.push_back(get(r));
            return v;
        };
        for (size_t i = 0; i < sc.prompts.size(); ++i)
            report(sc.id, std::string(sc.prompts[i].name) + " done (s)", column([&](const Run &r) { return r.latency_s[i]; }));
        report(sc.id, "makespan (s)", column([](const Run &r) { return r.makespan_s; }));
        if (g_continue_decoding)
            report(sc.id, "steps by finished prompts", column([](const Run &r) { return (double)r.finished_steps; }));
        if (sc.decoders) {
            report(sc.id, "decode steps", column([](const Run &r) { return (double)r.steps; }));
            report(sc.id, "worst step gap (ms)", column([](const Run &r) { return r.worst_gap_ms; }));
        }
    }
    return 0;
}
