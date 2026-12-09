// The real PromptCache's resume points on synthetic agent traces (host only, no model): what a client's edit of its
// history costs - the tokens before the edit that must be prefilled again, e - max(best_point, system prompt) for an
// edit at e: with no point the engine still resumes at the system prompt's end (its System snapshot or entry). Its
// Turn and Checkpoint entries are not modelled.
//
//   bench_resume_points [--seeds N] [--threads N]
//
// The traces save what the engine saves (serve/engine.cpp, "Resume points first"): after a request whose last message
// is the user's, the points at that message's start (past the system prompt) and at the reply's start; after a tool
// result only the latter. Styles: "chat" = every request a user turn, two points each; "agent" = one user turn in
// eight, the rest tool results.
// Workloads: "one" conversation grown to 200k tokens; "four" conversations at once, with short throwaway subagent
// conversations taking one request in five.
// Edits are drawn near the tip (the last 5k tokens), uniformly over the history, or deep (its first half).
// Mode "edit" also draws them in bands behind the tip (5-10k up to 50-80k, where an agent that prunes old tool output
// edits), only in conversations whose whole band lies past the system prompt.
// "probe": every request asks what an edit would cost and nothing changes. "edit": one request in eight does edit - it
// drops an old tool output (the history from e on is new), resumes at the point (with_point) and goes on, the old
// branch left behind. "rewrite": each user turn strips a reminder from the previous user message (what engine.cpp's
// checkpoint comment describes), so every one leaves a short branch; measured as "probe".
// Fixed seeds, the traces independent of what the cache keeps; per seed the mean and p95, then mean and std over the
// seeds. Public PromptCache API only: the same file builds against the trees before and after a retention change.

#include "common/check.hpp"
#include "serve/prompt_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strix;

constexpr int64_t kSystem = 12000, kSubSystem = 6000, kCap = 200000, kWarm = 20000, kHeader = 4, kNearTip = 5000;
constexpr int64_t kReminder = 100;  // "rewrite": what the next user turn strips from the previous user message
constexpr int kFourRequests = 320;  // "four": the main conversations' requests in a run
constexpr int kDepths = 3, kRows = 8;  // the three depths every mode draws, then mode "edit"'s bands
const char *const kEdits[kRows] = {"tip", "uniform", "deep", "5-10k", "10-20k", "20-30k", "30-50k", "50-80k"};
constexpr int64_t kBandEnds[] = {5000, 10000, 20000, 30000, 50000, 80000};  // band i: [end i, end i + 1) from the tip
enum Mode { kProbe, kEdit, kRewrite };
const char *const kModes[3] = {"probe", "edit", "rewrite"};

struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t seed) : g(seed) {}
    int64_t in(int64_t lo, int64_t hi) { return lo + (int64_t)(g() % (uint64_t)(hi - lo)); }  // [lo, hi)
    int64_t size(double lo, double hi) { return (int64_t)(lo * std::pow(hi / lo, (double)(g() >> 11) * 0x1p-53)); }
};

struct Conv {
    std::vector<int32_t> tokens;  // the history so far
    int64_t system = 0, user_end = 0;  // user_end: where the last user message ends
    int requests = 0;
};

Conv conversation(int64_t system, int32_t first_id) {
    Conv c;
    c.system = system;
    for (int64_t i = 0; i < system; ++i) c.tokens.push_back(first_id + (int32_t)i);
    return c;
}

void append(std::vector<int32_t> &t, int64_t n, int32_t &id) {  // content never seen before
    while (n-- > 0) t.push_back(id++);
}

// The client changed its history: `dropped` tokens less, and everything from `at` on is new.
void rewrite(Conv &c, int64_t at, int64_t dropped, int32_t &id) {
    const int64_t len = (int64_t)c.tokens.size() - std::min(dropped, (int64_t)c.tokens.size() - at - 1);
    c.tokens.resize((size_t)at);
    append(c.tokens, len - at, id);
}

// One request: the message, what the engine saves, the reply. edit_at >= 0: the client just rewrote its history from
// there; returns the tokens before edit_at to prefill again (else -1).
int64_t request(PromptCache &cache, Conv &c, bool user, Rng &trace, int32_t &id, int64_t edit_at) {
    const int64_t ust = (int64_t)c.tokens.size();
    append(c.tokens, user ? trace.size(100, 4000) : trace.size(500, 8000), id);
    const int64_t cut = (int64_t)c.tokens.size();
    if (user) c.user_end = cut;
    append(c.tokens, kHeader, id);  // the generation prompt
    int64_t redo = -1;
    if (edit_at >= 0) {
        const int64_t k = cache.best_point(c.tokens, (int64_t)c.tokens.size() - 1);
        if (k > 0) STRIX_CHECK(cache.with_point(c.tokens, k, [](const HostBuffer &) {}), "point at ", k, " gone");
        redo = edit_at - std::max(k, c.system);
    }
    const auto save = [&](int64_t n) {  // Engine::save_point: one held already is not put again
        std::vector<int32_t> key(c.tokens.begin(), c.tokens.begin() + n);
        if (cache.best_point(key, n) != n) cache.put_point(std::move(key), HostBuffer(1));
    };
    if (user && ust > c.system) save(ust);
    save(cut);
    append(c.tokens, trace.size(100, 2000), id);  // the reply
    ++c.requests;
    return redo;
}

struct Cell {
    bool four;
    Mode mode;
    int user_every;  // 1: chat; 8: agent
    int edit;        // kEdit: the depth drawn (else all three are probed)
    int max_points;
};

void run(const Cell &cell, uint64_t seed, std::array<std::vector<int64_t>, kRows> &samples) {
    PromptCache::Options o;
    o.disk = false;
    o.max_points = cell.max_points;
    o.ram_margin = 1 << 20;
    o.ram_watch_seconds = 60;
    o.prefault = false;
    o.mem_available = [] { return 1ull << 40; };
    PromptCache cache("", 0, "bench-resume-points", o);
    Rng trace(seed * 2), edits(seed * 2 + 1);
    int32_t id = 10000000;
    std::vector<Conv> convs(cell.four ? 4 : 1, conversation(kSystem, 0));
    Conv sub = conversation(kSubSystem, 1000000);
    int64_t sub_requests = trace.in(3, 8);
    for (int done = 0; cell.four ? done < kFourRequests : (int64_t)convs[0].tokens.size() < kCap;) {
        if (cell.four && trace.in(0, 5) == 0) {  // a subagent: its task, then tool results; then the next one
            request(cache, sub, sub.requests == 0, trace, id, -1);
            if (sub.requests == sub_requests) sub = conversation(kSubSystem, 1000000), sub_requests = trace.in(3, 8);
            continue;
        }
        Conv &c = convs[cell.four ? (size_t)trace.in(0, 4) : 0];
        if ((int64_t)c.tokens.size() >= kCap) c = conversation(kSystem, 0);  // that one is over: a new one
        const int64_t len = (int64_t)c.tokens.size();
        const bool warm = len > c.system + kWarm;
        const bool fits = cell.edit < kDepths || len - kBandEnds[cell.edit - kDepths + 1] >= c.system;
        const auto edit_point = [&](int d) {
            if (d >= kDepths) return edits.in(len - kBandEnds[d - kDepths + 1], len - kBandEnds[d - kDepths]);
            if (d == 0) return edits.in(std::max(c.system, len - kNearTip), len);
            return edits.in(c.system, d == 1 ? len : c.system + (len - c.system) / 2);
        };
        if (cell.mode != kEdit && warm)
            for (int d = 0; d < kDepths; ++d) {
                const int64_t e = edit_point(d);
                samples[(size_t)d].push_back(e - std::max(cache.best_point(c.tokens, e), c.system));
            }
        const bool user = c.requests % cell.user_every == 0;
        const int64_t at = cell.mode == kEdit && warm && fits && edits.in(0, 8) == 0 ? edit_point(cell.edit) : -1;
        if (at >= 0) rewrite(c, at, trace.size(500, 8000), id);
        if (cell.mode == kRewrite && user && c.user_end > 0) rewrite(c, c.user_end - kReminder, kReminder, id);
        const int64_t redo = request(cache, c, user, trace, id, at);
        if (at >= 0) samples[(size_t)cell.edit].push_back(redo);
        ++done;
    }
}

struct MeanStd {
    double mean, std;
};

MeanStd mean_std(const std::vector<double> &v) {
    double m = 0, s = 0;
    for (const double x : v) m += x / (double)v.size();
    for (const double x : v) s += (x - m) * (x - m);
    return {m, v.size() > 1 ? std::sqrt(s / (double)(v.size() - 1)) : 0};
}

// The cell's TSV lines (one an edit depth or band), in thousands of tokens.
std::string measure(const Cell &cell, int seeds) {
    std::array<std::vector<double>, kRows> means, p95s;
    std::array<size_t, kRows> count{};
    for (int seed = 1; seed <= seeds; ++seed) {
        std::array<std::vector<int64_t>, kRows> samples;
        const int runs = cell.four ? 2 : 8;
        for (int r = 0; r < runs; ++r) run(cell, (uint64_t)(seed * 100 + r), samples);
        for (size_t d = 0; d < kRows; ++d) {
            std::vector<int64_t> &v = samples[d];
            if (v.empty()) continue;
            std::sort(v.begin(), v.end());
            double sum = 0;
            for (const int64_t x : v) sum += (double)x;
            means[d].push_back(sum / (double)v.size() / 1e3);
            p95s[d].push_back((double)v[(v.size() * 95 + 99) / 100 - 1] / 1e3);
            count[d] += v.size();
        }
    }
    std::string out;
    for (size_t d = 0; d < kRows; ++d) {
        if (means[d].empty()) continue;
        const MeanStd m = mean_std(means[d]), p = mean_std(p95s[d]);
        char line[200];
        std::snprintf(line, sizeof line, "%s\t%s\t%s\t%s\t%d\t%zu\t%.2f\t%.2f\t%.2f\t%.2f\n",
                      cell.four ? "four" : "one", cell.user_every == 1 ? "chat" : "agent", kModes[cell.mode],
                      kEdits[d], cell.max_points, count[d] / (size_t)seeds, m.mean, m.std, p.mean, p.std);
        out += line;
    }
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    int seeds = 10, threads = 12;
    for (int i = 1; i < argc; i += 2) {
        STRIX_CHECK(i + 1 < argc, "usage: bench_resume_points [--seeds N] [--threads N]");
        if (!std::strcmp(argv[i], "--seeds")) seeds = std::stoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--threads")) threads = std::stoi(argv[i + 1]);
        else STRIX_CHECK(false, "unknown option ", argv[i]);
    }
    STRIX_CHECK(seeds >= 1 && threads >= 1, "--seeds and --threads must be >= 1");
    std::vector<Cell> cells;
    for (const bool four : {false, true})
        for (const int user_every : {1, 8})
            for (const int max_points : {16, 32}) {
                cells.push_back({four, kProbe, user_every, 0, max_points});
                for (int edit = 0; edit < kDepths; ++edit) cells.push_back({four, kEdit, user_every, edit, max_points});
                cells.push_back({four, kRewrite, user_every, 0, max_points});
            }
    for (const bool four : {false, true})  // the bands last: the rows above stay where they were
        for (const int user_every : {1, 8})
            for (const int max_points : {16, 32})
                for (int band = kDepths; band < kRows; ++band)
                    cells.push_back({four, kEdit, user_every, band, max_points});
    // The cells are independent and nothing is timed: they run in parallel and print in order.
    std::vector<std::string> out(cells.size());
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < cells.size();) out[i] = measure(cells[i], seeds);
        });
    for (std::thread &t : pool) t.join();
    std::printf("workload\tstyle\tmode\tedit\tpoints\tsamples\tmean_k\tmean_std\tp95_k\tp95_std\n");
    for (const std::string &s : out) std::fputs(s.c_str(), stdout);
    return 0;
}
