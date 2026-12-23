// Leviathan speculative sampling (serve/sampler.hpp sample_draft_cands / verify_leviathan): the output distribution
// must equal the target sampler's exactly, for any draft distribution q, any draft temperature, top_k / top_p.
// Checked statistically: for each scenario, sample_draft_cands + verify_leviathan run N times, and the empirical
// output distribution must match the independently built truncated target distribution p (TVD + chi-square).

#include "common/check.hpp"
#include "serve/openai.hpp"
#include "serve/responses_api.hpp"
#include "serve/sampler.hpp"
#include "serve/seq_backend.hpp"
#include "serve/unicode.hpp"
#include "tools/test_support.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

using faf::LogitRows;
using faf::Sampler;
using faf::SamplingParams;

constexpr int64_t kN = 200000;  // draws per scenario
constexpr int64_t kCands = 20;  // Sampler::kCandidates

// A candidate row (what kernels/logits_topk gives the sampler): ids 1..m ascending, values descending.
LogitRows cand_row(const std::vector<float> &v, const std::vector<int32_t> &id) {
    LogitRows l;
    l.rows = 1, l.row = 248320, l.cands = kCands;
    l.cand_v = v;
    l.cand_id = id;
    l.nan = {0};
    return l;
}

// Independent oracle: the top-k/top-p truncated distribution over a candidate row (the probe's build_top_dist for
// candidates) - deliberately not the sampler's own code, so a bug in trunc_dist_from_cands cannot hide.
struct Dist {
    std::vector<int32_t> id;
    std::vector<double> p;
};

Dist oracle_dist(const std::vector<float> &v, const std::vector<int32_t> &id, double temp, int64_t top_k,
                 double top_p, int64_t n_valid = 248320) {
    std::vector<std::pair<float, int32_t>> valid;
    for (size_t i = 0; i < v.size(); ++i) {
        if (id[i] == INT32_MAX && v[i] == -std::numeric_limits<float>::infinity()) continue;
        if (id[i] < 0 || id[i] >= n_valid || v[i] == -std::numeric_limits<float>::infinity()) continue;
        valid.emplace_back(v[i], id[i]);
    }
    const auto better = [](const std::pair<float, int32_t> &a, const std::pair<float, int32_t> &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    };
    std::sort(valid.begin(), valid.end(), better);
    if (top_k > 0 && valid.size() > (size_t)top_k) valid.resize((size_t)top_k);

    Dist d;
    const double top = (double)valid[0].first / temp;
    std::vector<double> raw(valid.size());
    double sum = 0;
    for (size_t i = 0; i < valid.size(); ++i) {
        raw[i] = std::exp((double)valid[i].first / temp - top);
        sum += raw[i];
    }
    size_t keep = valid.size();
    if (top_p < 1) {
        double acc = 0;
        for (size_t i = 0; i < valid.size(); ++i) {
            acc += raw[i] / sum;
            if (acc >= top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double kept = 0;
    for (size_t i = 0; i < keep; ++i) kept += raw[i];
    d.id.resize(keep);
    d.p.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        d.id[i] = valid[i].second;
        d.p[i] = raw[i] / kept;
    }
    return d;
}

// One scenario: target logits (with optional padding tail) + draft logits; runs the pair N times.
struct Scenario {
    const char *name;
    std::vector<float> target_v;   // 20 (or fewer real + padding) candidate logits, descending
    std::vector<int32_t> target_id;
    std::vector<float> draft_v;
    std::vector<int32_t> draft_id;
    double t_target, t_draft;
    int64_t top_k;
    double top_p;
    int64_t n_valid = 248320;
};

void run_scenario(const Scenario &s) {
    LogitRows tgt = cand_row(s.target_v, s.target_id);
    tgt.row = s.n_valid;
    const LogitRows drf = cand_row(s.draft_v, s.draft_id);
    Sampler sampler(SamplingParams{s.t_target, s.top_k, s.top_p, 1234}, s.n_valid);
    std::vector<double> count((size_t)s.n_valid, 0);
    double accepted = 0;
    for (int64_t i = 0; i < kN; ++i) {
        Sampler::TruncDist q;
        const int32_t d = sampler.sample_draft_cands(drf.cand_v.data(), drf.cand_id.data(), drf.cands, false,
                                                      s.t_draft, &q);
        FAF_CHECK(d >= 0 && d < s.n_valid, s.name, ": draft token ", d, " outside [0, ", s.n_valid, ")");
        const int32_t out = sampler.verify_leviathan(tgt, 0, d, q);
        FAF_CHECK(out >= 0 && out < s.n_valid, s.name, ": output token ", out, " outside [0, ", s.n_valid, ")");
        accepted += (out == d);
        count[(size_t)out] += 1.0;
    }
    // The truncated target distribution, from the oracle.
    const Dist p = oracle_dist(s.target_v, s.target_id, s.t_target, s.top_k, s.top_p, s.n_valid);
    double tvd = 0, chi2 = 0, support_draws = 0;
    for (size_t i = 0; i < p.id.size(); ++i) {
        const double emp = count[(size_t)p.id[i]] / (double)kN;
        support_draws += count[(size_t)p.id[i]];
        tvd += std::fabs(emp - p.p[i]);
        const double exp_n = p.p[i] * (double)kN;
        const double diff = count[(size_t)p.id[i]] - exp_n;
        chi2 += diff * diff / exp_n;
    }
    FAF_CHECK((int64_t)support_draws == kN, s.name, ": drew outside target support (", kN - (int64_t)support_draws, ")");
    tvd *= 0.5;
    // E[TVD] ~ sqrt((k-1)/(4N)) per draw set; 0.02 is far above any honest deviation at k <= 20, N = 2e5.
    // chi2: k-1 + 5*sqrt(2(k-1)) is a ~5-sigma bound.
    const double chi2_max = (double)p.id.size() - 1.0 + 5.0 * std::sqrt(2.0 * ((double)p.id.size() - 1.0));
    FAF_CHECK(tvd < 0.02, s.name, ": TVD to the target distribution ", tvd, ", expected < 0.02");
    FAF_CHECK(chi2 < chi2_max, s.name, ": chi-square ", chi2, ", expected < ", chi2_max);
    // Acceptance rate ~ sum(min(p, q)) (the Leviathan bound) - loose check (draft support may differ).
    std::printf("%-28s TVD %.5f  chi2 %6.1f (max %.1f)  accept %.3f\n", s.name, tvd, chi2, chi2_max,
                accepted / (double)kN);
}

std::vector<float> ramp(int64_t n, double top_logit, double decay) {
    std::vector<float> v((size_t)n);
    for (int64_t i = 0; i < n; ++i) v[(size_t)i] = (float)(top_logit - decay * (double)i);
    return v;
}

std::vector<int32_t> ids_from(int64_t n, int32_t base) {
    std::vector<int32_t> id((size_t)n);
    for (int64_t i = 0; i < n; ++i) id[(size_t)i] = base + (int32_t)i;
    return id;
}

// Independent oracle over a FULL row (any top_k / top_p / min_p): softmax over every finite logit at T, sort, the best
// top_k (0 = all), min_p relative to the top token, then the top-p prefix, renormalized. Penalties: applied by the
// caller to `x` before (the oracle sees the row the sampler draws from).
Dist oracle_full(const std::vector<float> &x, double temp, int64_t top_k, double top_p, double min_p) {
    std::vector<std::pair<float, int32_t>> c;
    for (size_t i = 0; i < x.size(); ++i)
        if (x[i] > -std::numeric_limits<float>::infinity()) c.emplace_back(x[i], (int32_t)i);
    std::sort(c.begin(), c.end(), [](const auto &a, const auto &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    if (top_k > 0 && c.size() > (size_t)top_k) c.resize((size_t)top_k);
    const double top = (double)c[0].first / temp;
    std::vector<double> raw;
    std::vector<int32_t> ids;
    for (const auto &[v, id] : c) {
        const double pr = std::exp((double)v / temp - top);
        if (min_p > 0 && pr < min_p) break;
        raw.push_back(pr), ids.push_back(id);
    }
    double sum = 0;
    for (double r : raw) sum += r;
    size_t keep = raw.size();
    if (top_p < 1) {
        double acc = 0;
        for (size_t i = 0; i < raw.size(); ++i) {
            acc += raw[i] / sum;
            if (acc >= top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double kept = 0;
    for (size_t i = 0; i < keep; ++i) kept += raw[i];
    Dist d;
    for (size_t i = 0; i < keep; ++i) d.id.push_back(ids[i]), d.p.push_back(raw[i] / kept);
    return d;
}

// Leviathan on full rows: target = a full logits row (top_k off / > 20, top_p alone, min_p, penalties), draft = the
// head's 20 candidates at a cooler temperature. Output must be the oracle's distribution; the bonus path (sample() on
// the same full row) too.
struct FullScenario {
    const char *name;
    std::vector<float> row;  // n_valid logits
    std::vector<float> draft_v;
    std::vector<int32_t> draft_id;
    double temp, t_draft;
    int64_t top_k;
    double top_p, min_p;
    std::vector<int32_t> observed;  // tokens fed to observe() before (penalties)
    double presence = 0.0;
};

std::string format_check_against(const char *name, const std::vector<double> &count, int64_t n_draws, const Dist &p) {
    double tvd = 0, chi2 = 0, inside = 0, pool_e = 0, pool_o = 0;
    int64_t cells = 0;
    for (size_t i = 0; i < p.id.size(); ++i) {
        const double o = count[(size_t)p.id[i]], e = p.p[i] * (double)n_draws;
        inside += o;
        tvd += std::fabs(o / (double)n_draws - p.p[i]);
        if (e < 5) {
            pool_e += e, pool_o += o;
            continue;
        }
        chi2 += (o - e) * (o - e) / e, ++cells;
    }
    if (pool_e > 0) chi2 += (pool_o - pool_e) * (pool_o - pool_e) / std::max(pool_e, 1.0), ++cells;
    FAF_CHECK((int64_t)inside == n_draws, name, ": drew outside the target support (", n_draws - (int64_t)inside, ")");
    tvd *= 0.5;
    const double dof = std::max<double>(1.0, (double)cells - 1.0);
    const double chi2_max = dof + 5.0 * std::sqrt(2.0 * dof);
    const double tvd_max = std::max(0.02, 3.0 * std::sqrt((double)p.id.size() / (4.0 * (double)n_draws)));
    FAF_CHECK(tvd < tvd_max, name, ": TVD ", tvd, ", expected < ", tvd_max);
    FAF_CHECK(chi2 < chi2_max, name, ": chi-square ", chi2, ", expected < ", chi2_max);
    char buf[256];
    std::snprintf(buf, sizeof buf, "%-28s TVD %.5f  chi2 %6.1f (max %.1f)  support %zu\n", name, tvd, chi2, chi2_max,
                  p.id.size());
    return std::string(buf);
}

void run_tasks_parallel(const std::vector<std::function<void()>> &tasks) {
    if (tasks.empty()) return;
    const size_t n_threads = std::min<size_t>(tasks.size(), std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    if (n_threads <= 1) {
        for (const auto &fn : tasks) fn();
        return;
    }
    std::atomic<size_t> next{0};
    std::mutex err_mu;
    std::exception_ptr first_err;
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (size_t t = 0; t < n_threads; ++t) {
        pool.emplace_back([&] {
            for (;;) {
                const size_t idx = next.fetch_add(1);
                if (idx >= tasks.size()) break;
                try {
                    tasks[idx]();
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            }
        });
    }
    for (auto &th : pool) th.join();
    if (first_err) std::rethrow_exception(first_err);
}

struct FullScenarioResult {
    std::string lev_line;
    std::string smp_line;
    double accept = 0.0;
};

void enqueue_full_scenario(std::vector<std::function<void()>> &tasks, FullScenario s, FullScenarioResult &res) {
    auto shared = std::make_shared<FullScenario>(std::move(s));
    const int64_t n = (int64_t)shared->row.size();
    SamplingParams sp{shared->temp, shared->top_k, shared->top_p, 4321};
    sp.min_p = shared->min_p;
    sp.presence_penalty = shared->presence;
    std::vector<float> pen = shared->row;  // the oracle's row: the presence penalty on observed ids
    for (int32_t t : shared->observed)
        if (std::isfinite(pen[(size_t)t])) pen[(size_t)t] = (float)((double)shared->row[(size_t)t] - shared->presence);
    auto oracle = std::make_shared<Dist>(oracle_full(pen, shared->temp, shared->top_k, shared->top_p, shared->min_p));
    auto tgt = std::make_shared<LogitRows>(LogitRows::from_full(shared->row, n));
    tasks.push_back([shared, sp, n, oracle, tgt, &res] {
        Sampler sampler(sp, n);
        for (int32_t t : shared->observed) sampler.observe(t);
        std::vector<double> lev((size_t)n, 0);
        double accepted = 0;
        for (int64_t i = 0; i < kN; ++i) {
            Sampler::TruncDist q;
            const int32_t d = sampler.sample_draft_cands(shared->draft_v.data(), shared->draft_id.data(),
                                                         (int64_t)shared->draft_v.size(), false, shared->t_draft, &q);
            const int32_t out = sampler.verify_leviathan(*tgt, 0, d, q);
            FAF_CHECK(out >= 0 && out < n, shared->name, ": output token ", out);
            accepted += (out == d);
            lev[(size_t)out] += 1;
        }
        res.lev_line = format_check_against(shared->name, lev, kN, *oracle);
        res.accept = accepted / (double)kN;
    });
    tasks.push_back([shared, sp, n, oracle, tgt, &res] {
        Sampler bonus(sp, n);
        for (int32_t t : shared->observed) bonus.observe(t);
        std::vector<double> smp((size_t)n, 0);
        for (int64_t i = 0; i < kN; ++i) smp[(size_t)bonus.sample(*tgt, 0)] += 1;
        const std::string sname = std::string(shared->name) + " (sample)";
        res.smp_line = format_check_against(sname.c_str(), smp, kN, *oracle);
    });
}

// A deterministic full row of n logits: a peaked head over a long noisy tail (an LM's shape).
std::vector<float> lm_row(int64_t n, uint64_t seed, double head, double spread) {
    std::mt19937_64 g(seed);
    std::normal_distribution<double> nd(0.0, spread);
    std::vector<float> x((size_t)n);
    for (int64_t i = 0; i < n; ++i) x[(size_t)i] = (float)nd(g);
    for (int64_t i = 0; i < 8; ++i) x[(size_t)(i * 37 % n)] = (float)(head - 0.6 * (double)i);
    return x;
}

// The draft head's 20 candidates: the row's own best 20 ids, perturbed.
void head_cands(const std::vector<float> &x, uint64_t seed, std::vector<float> *v, std::vector<int32_t> *id) {
    std::vector<int32_t> order(x.size());
    for (size_t i = 0; i < x.size(); ++i) order[i] = (int32_t)i;
    std::partial_sort(order.begin(), order.begin() + kCands, order.end(),
                      [&](int32_t a, int32_t b) { return x[(size_t)a] != x[(size_t)b] ? x[(size_t)a] > x[(size_t)b] : a < b; });
    std::mt19937_64 g(seed);
    std::normal_distribution<double> nd(0.0, 0.7);
    std::vector<std::pair<float, int32_t>> c;
    for (int64_t i = 0; i < kCands; ++i) c.emplace_back((float)(x[(size_t)order[(size_t)i]] + nd(g)), order[(size_t)i]);
    std::sort(c.begin(), c.end(), [](const auto &a, const auto &b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    v->clear(), id->clear();
    for (const auto &[cv, ci] : c) v->push_back(cv), id->push_back(ci);
}

class MixedDraftMockBackend final : public faf::test_support::StubLmBackend {
public:
    explicit MixedDraftMockBackend(int n) : n_(n) {}
    int64_t capacity() const override { return 1024; }
    std::string describe() const override { return "mixed_mock"; }
    bool has_mtp() const override { return true; }
    bool supports_draft_cands() const override { return true; }
    int n_seqs() const override { return n_; }
    std::string state_fingerprint() const override { return "mixed_mock"; }

    std::vector<faf::Top2> forward_mtp_top2_batch(const std::vector<MtpDraftRun> &runs) override {
        std::vector<faf::Top2> out;
        out.reserve(runs.size());
        for (const auto &r : runs) {
            out.push_back(faf::Top2{100 + r.seq, 6.0f, 4.0f, false, 0.85f});
        }
        return out;
    }

    std::vector<MtpDraftCands> forward_mtp_cands_batch(const std::vector<MtpDraftRun> &runs) override {
        ++cands_batches;
        std::vector<MtpDraftCands> out;
        out.reserve(runs.size());
        for (const auto &r : runs) {
            if (r.n_valid > 0) seen_n_valid = r.n_valid;
            MtpDraftCands c{};
            c.best = 200 + r.seq, c.best_v = 8.0f, c.second_v = 7.0f, c.nan = false, c.p_top1 = 0.65f;
            for (int64_t i = 0; i < MtpDraftCands::kCands; ++i) {
                c.id[i] = 200 + r.seq + (int32_t)i;
                c.v[i] = 8.0f - 0.1f * (float)i;
            }
            out.push_back(c);
        }
        return out;
    }

    std::atomic<int64_t> cands_batches{0};
    std::atomic<int64_t> seen_n_valid{0};

private:
    int n_;
};

}  // namespace

int main() {
    // Compare full-word masking and the partial tail against scalar bias-then-mask semantics.
    {
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for (int width : {1, 31, 32, 33, 63, 64, 65, 127}) {
            std::vector<float> data(3 * width);
            const float values[] = {-0.0f, 0.0f, 1.25f, -inf, nan, inf, -2.0f};
            for (size_t i = 0; i < data.size(); ++i) data[i] = values[i % std::size(values)];
            auto rows = LogitRows::from_full(data, width);
            faf::LogitMasks masks;
            masks.rows = rows.rows;
            masks.words = (width + 31) / 32 + 1;  // extra padding word per row
            auto bias = std::make_shared<faf::LogitBias>();
            bias->id = {width - 1};
            bias->v = {-1.5f};
            masks.bias = bias;
            for (uint32_t word : {0u, UINT32_MAX, 0x80000005u})
                masks.bits.insert(masks.bits.end(), masks.words, word);
            for (int r = 0; r < rows.rows; ++r) {
                data[r * width + width - 1] -= 1.5f;
                for (int i = 0; i < width; ++i) {
                    float &v = data[r * width + i];
                    if (!((masks.row(r)[i / 32] >> (i % 32)) & 1u) && !std::isnan(v)) v = -inf;
                }
            }
            faf::apply_masks(rows, masks);
            FAF_CHECK(std::memcmp(rows.full.data(), data.data(), data.size() * sizeof(float)) == 0,
                        "apply_masks: changed row bytes at width ", width);
        }
        std::printf("%-28s ok\n", "full-row apply_masks");
    }
    // Full-row guards report the original argmax, including ties, before masking every banned id.
    {
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const auto check = [&](std::vector<float> row, std::vector<int32_t> ids) {
            const auto n = row.size();
            auto rows = LogitRows::from_full(std::vector<float>(2 * n, 7.0f), n);
            std::copy(row.begin(), row.end(), rows.full.begin() + n);
            auto expected = rows.full;
            const int32_t best = (int32_t)(std::max_element(row.begin(), row.end()) - row.begin());
            for (int32_t id : ids) expected[n + id] = -inf;
            const bool hit = std::find(ids.begin(), ids.end(), best) != ids.end();
            FAF_CHECK(faf::ban_tokens(rows, 1, ids) == hit, "ban_tokens: wrong top flag");
            FAF_CHECK(std::memcmp(rows.full.data(), expected.data(), expected.size() * sizeof(float)) == 0,
                        "ban_tokens: changed row bytes");
        };
        check({1}, {0});
        check({1, 3, 3, 3}, {3, 1, 1});
        check({1, 3, 3, 3}, {3, 2});
        check({-inf, -inf}, {1});
        check({-0.0f, 0.0f, -inf}, {2, 0});
        check({1, inf, 3, inf}, {3, 2});
        check({1, 2, inf}, {0, 1});
        check({nan, 3, 4}, {0});
        check({nan, 3, 4}, {2});
        check({1, nan, 3}, {1, 2});
        check({1, nan, 3}, {1});
        std::printf("%-28s ok\n", "full-row ban_tokens");
    }
    // 1. Peaked target, flat draft: most drafts accepted; output = p.
    run_scenario({"peaked target / flat draft", ramp(kCands, 20.0, 1.5), ids_from(kCands, 100),
                  ramp(kCands, 12.0, 0.4), ids_from(kCands, 100), 1.0, 0.7, 20, 0.95});
    // 2. Flat <think>-style fork: three near-equal heads, the case argmax drafting lost ~60% on.
    {
        std::vector<float> t = ramp(kCands, 10.0, 0.0);
        t[0] = 10.0f, t[1] = 9.95f, t[2] = 9.9f, t[3] = 6.0f;
        for (int64_t i = 4; i < kCands; ++i) t[(size_t)i] = (float)(6.0 - 0.5 * (double)(i - 3));
        std::vector<float> q = t;
        q[0] += 0.3f;
        run_scenario({"flat fork (3 heads)", t, ids_from(kCands, 500), q, ids_from(kCands, 500), 1.0, 0.7, 20,
                      0.95});
    }
    // 3. top_p truncates p to a few ids; the draft still proposes all 20.
    {
        std::vector<float> t = ramp(kCands, 12.0, 0.8);  // top_p 0.95 keeps ~6
        run_scenario({"top-p truncates p", t, ids_from(kCands, 7), ramp(kCands, 12.0, 0.6), ids_from(kCands, 7), 0.6,
                      0.42, 20, 0.95});
    }
    // 4. Disjoint supports: every draft rejected, output still = p (residual = p when q misses p's ids).
    run_scenario({"disjoint supports", ramp(kCands, 14.0, 0.9), ids_from(kCands, 1000), ramp(kCands, 14.0, 0.9),
                  ids_from(kCands, 2000), 1.0, 0.7, 20, 0.95});
    // 5. q == p at equal temperature: acceptance 100%, output = d.
    {
        Sampler sampler(SamplingParams{1.0, 20, 0.95, 7}, 248320);
        const LogitRows r = cand_row(ramp(kCands, 11.0, 0.5), ids_from(kCands, 42));
        double acc = 0;
        for (int64_t i = 0; i < 20000; ++i) {
            Sampler::TruncDist q;
            const int32_t d = sampler.sample_draft_cands(r.cand_v.data(), r.cand_id.data(), r.cands, false, 1.0, &q);
            acc += (sampler.verify_leviathan(r, 0, d, q) == d);
        }
        FAF_CHECK(acc > 19990, "q == p: acceptance ", acc, ", expected ~20000");
        std::printf("%-28s accept %.5f\n", "q == p accepts always", acc / 20000.0);
    }
    // 6. Masked row (padding tail): p over the real candidates only; padding never drawn.
    {
        std::vector<float> t = ramp(5, 13.0, 0.7);
        std::vector<int32_t> tid = ids_from(5, 31);
        for (int64_t i = 5; i < kCands; ++i) t.push_back(-std::numeric_limits<float>::infinity()), tid.push_back(INT32_MAX);
        run_scenario({"masked row (15 padded)", t, tid, ramp(kCands, 13.0, 0.5), ids_from(kCands, 31), 1.0, 0.7, 20,
                      0.95});
    }
    // 7. Same seed, same sequence (RNG determinism of the pair).
    {
        const LogitRows t = cand_row(ramp(kCands, 10.0, 0.4), ids_from(kCands, 3));
        const LogitRows d = cand_row(ramp(kCands, 10.0, 0.9), ids_from(kCands, 3));
        std::vector<int32_t> a, b;
        for (auto *out : {&a, &b}) {
            Sampler s(SamplingParams{1.0, 20, 0.95, 99}, 248320);
            for (int64_t i = 0; i < 500; ++i) {
                Sampler::TruncDist q;
                const int32_t dt = s.sample_draft_cands(d.cand_v.data(), d.cand_id.data(), d.cands, false, 0.7, &q);
                out->push_back(s.verify_leviathan(t, 0, dt, q));
            }
        }
        FAF_CHECK(a == b, "same seed: the two runs differ");
        std::printf("%-28s ok\n", "seed determinism");
    }
    // 8. Masked row with top_p = 1.0: trailing padding (-inf, INT32_MAX) must not enter TruncDist or emit INT32_MAX.
    {
        std::vector<float> t = ramp(5, 13.0, 0.7);
        std::vector<int32_t> tid = ids_from(5, 31);
        for (int64_t i = 5; i < kCands; ++i) t.push_back(-std::numeric_limits<float>::infinity()), tid.push_back(INT32_MAX);
        run_scenario({"masked row top_p=1.0", t, tid, t, tid, 1.0, 0.7, 20, 1.0});
    }
    // 9. Unsorted / v[0]=-inf target after guard(): must not crash or mis-truncate top_p.
    {
        std::vector<float> t = ramp(kCands, 11.0, 0.4);
        std::vector<int32_t> tid = ids_from(kCands, 70);
        t[0] = -std::numeric_limits<float>::infinity();  // e.g. guard() masked top token
        t[4] = 12.5f;                                    // non-zero slot higher than remaining v[1]
        run_scenario({"guard v[0]=-inf unsorted", t, tid, ramp(kCands, 11.0, 0.4), ids_from(kCands, 70), 1.0, 0.8, 20,
                      0.95});
    }
    // 10. Residual trailing zero probability: q has huge mass on p.id.back() so res.back() == 0.0; verify fallback.
    {
        std::vector<float> t = {10.0f, 9.5f, 9.0f, 8.0f};
        std::vector<int32_t> tid = {10, 11, 12, 13};
        for (int64_t i = 4; i < kCands; ++i) t.push_back(-std::numeric_limits<float>::infinity()), tid.push_back(INT32_MAX);
        std::vector<float> qv = t;
        qv[3] = 16.0f;  // token 13 dominates q -> q(13) >> p(13), so res[3] == 0.0 and rejections happen often
        run_scenario({"residual trailing zero", t, tid, qv, tid, 1.0, 1.0, 4, 1.0});
    }
    // 11. Out-of-vocab draft ids (>= n_valid): unfiltered draft head padding must be stripped before drafting.
    {
        constexpr int64_t kNV = 248077;
        std::vector<float> qv = ramp(kCands, 15.0, 0.3);
        std::vector<int32_t> qid = ids_from(kCands, 100);
        qid[0] = 248100;
        qid[1] = 248200;
        qid[2] = 248319;
        run_scenario({"out-of-vocab draft ids", ramp(kCands, 12.0, 0.4), ids_from(kCands, 100), qv, qid, 1.0, 0.7, 20,
                      0.95, kNV});
    }
    // 12. top_k = 1 at T = 1.0: must deterministically emit target_id[0] for matching and disjoint drafts.
    {
        const LogitRows tgt = cand_row(ramp(kCands, 12.0, 0.5), ids_from(kCands, 600));
        const LogitRows drf_same = cand_row(ramp(kCands, 10.0, 0.5), ids_from(kCands, 600));
        const LogitRows drf_diff = cand_row(ramp(kCands, 10.0, 0.5), ids_from(kCands, 900));
        Sampler sampler(SamplingParams{1.0, 1, 0.95, 55}, 248320);
        for (const auto *drf : {&drf_same, &drf_diff}) {
            for (int i = 0; i < 1000; ++i) {
                Sampler::TruncDist q;
                const int32_t d = sampler.sample_draft_cands(drf->cand_v.data(), drf->cand_id.data(), drf->cands, false,
                                                             0.7, &q);
                const int32_t out = sampler.verify_leviathan(tgt, 0, d, q);
                FAF_CHECK(out == 600, "top_k=1 expected 600, got ", out);
            }
        }
        std::printf("%-28s ok\n", "top_k=1 T=1.0 deterministic");
    }
    // 13. GpuArbiter mixed concurrency: 2 slots calling draft_cands + 2 calling draft_top2 simultaneously.
    {
        MixedDraftMockBackend be(4);
        faf::GpuArbiter arb(be);
        for (int s = 0; s < 4; ++s) arb.set_decoding(s, true);
        std::vector<std::thread> ths;
        for (int s = 0; s < 4; ++s) {
            ths.emplace_back([&, s] {
                const bool want_c = (s % 2 == 0);
                for (int i = 0; i < 200; ++i) {
                    if (want_c) {
                        const auto c = arb.draft_cands(s, 10 + i, 0, 1.0f, 248077);
                        FAF_CHECK(c.best == 200 + s && c.id[0] == 200 + s, "mixed cands seq mismatch for slot ", s);
                    } else {
                        const auto t = arb.draft_top2(s, 10 + i, 0, 1.0f);
                        FAF_CHECK((t.best == 100 + s) || (t.best == 200 + s), "mixed top2 seq mismatch for slot ", s);
                    }
                }
            });
        }
        for (auto &th : ths) th.join();
        for (int s = 0; s < 4; ++s) arb.set_decoding(s, false);
        FAF_CHECK(be.cands_batches.load() > 0 && be.seen_n_valid.load() == 248077,
                    "mixed arbiter failed to run cands batch or propagate n_valid");
        std::printf("%-28s ok (%lld mixed batches)\n", "GpuArbiter mixed draft",
                    (long long)be.cands_batches.load());
    }
    // 14. Entropy confidence (evaluated at request T) and counterfactual overlap.
    {
        Sampler s20(SamplingParams{1.0, 20, 1.0, 7}, 248320);
        // Sharp logit peak -> confidence near 1.0
        std::vector<float> v_sharp = ramp(kCands, 0.0, 1.0);
        v_sharp[0] = 30.0f;
        const std::vector<int32_t> id20 = ids_from(kCands, 100);
        const float u_sharp = s20.draft_entropy_confidence(v_sharp.data(), id20.data(), kCands, false);
        FAF_CHECK(u_sharp > 0.99f, "sharp peak entropy conf expected > 0.99, got ", u_sharp);

        // 2-way fork (0.50 / 0.50) vs smeared tail (0.50 + 19 equal tails) at identical p_top1 = 0.50
        std::vector<float> v_fork(kCands, -30.0f);
        v_fork[0] = 10.0f;
        v_fork[1] = 10.0f;
        std::vector<float> v_smear(kCands, static_cast<float>(10.0 - std::log(19.0)));
        v_smear[0] = 10.0f;
        const float u_fork = s20.draft_entropy_confidence(v_fork.data(), id20.data(), kCands, false);
        const float u_smear = s20.draft_entropy_confidence(v_smear.data(), id20.data(), kCands, false);
        FAF_CHECK(std::abs(u_fork - 0.50f) < 0.01f, "2-way fork exp(-H) expected 0.50, got ", u_fork);
        FAF_CHECK(u_smear > 0.09f && u_smear < 0.14f, "smeared tail exp(-H) expected ~0.115, got ", u_smear);
        FAF_CHECK(u_fork > u_smear + 0.35f, "exp(-H) must separate 2-way fork from smeared tail");

        // Uniform distribution over 20 -> 1/20 = 0.05; top_k=1 -> 1.0
        std::vector<float> v_unif(kCands, 5.0f);
        const float u_unif = s20.draft_entropy_confidence(v_unif.data(), id20.data(), kCands, false);
        FAF_CHECK(std::abs(u_unif - 0.05f) < 0.01f, "uniform exp(-H) expected 0.05, got ", u_unif);
        Sampler s1(SamplingParams{1.0, 1, 0.95, 7}, 248320);
        FAF_CHECK(s1.draft_entropy_confidence(v_unif.data(), id20.data(), kCands, false) == 1.0f,
                    "top_k=1 must return 1.0");

        // verify_leviathan out_p + counterfactual overlap invariance
        Sampler::TruncDist p_row, q;
        const LogitRows tgt = cand_row(v_fork, id20);
        const int32_t d = s20.sample_draft_cands(v_fork.data(), id20.data(), kCands, false, 0.7, &q);
        (void)s20.verify_leviathan(tgt, 0, d, q, &p_row);
        const double ov_same = s20.overlap_with_draft_at_temp(p_row, v_fork.data(), id20.data(), kCands, 1.0);
        const double ov_smear = s20.overlap_with_draft_at_temp(p_row, v_smear.data(), id20.data(), kCands, 1.0);
        FAF_CHECK(std::abs(ov_same - 1.0) < 1e-9, "exact fork self-overlap expected 1.0, got ", ov_same);
        FAF_CHECK(ov_smear < ov_same - 0.3, "smeared overlap expected noticeably lower than exact fork");
        std::printf("%-28s ok (fork=%.2f vs smear=%.2f)\n", "entropy conf + cf overlap", u_fork, u_smear);
    }
    // 15. Presence, frequency, and repetition penalties on full logits, candidate rows, and verify_leviathan.
    {
        SamplingParams sp{0.0, 20, 1.0, 42, /*presence=*/1.5, /*frequency=*/0.5, /*repetition=*/1.2};
        Sampler spen(sp, 32);
        std::vector<float> full(32, 0.0f);
        full[5] = 4.0f;
        full[6] = 3.5f;
        FAF_CHECK(spen.sample(full) == 5, "first draw picks highest logit 5");
        spen.observe(5);  // 5 -> 4.0/1.2 - 1.5 - 0.5 = 1.333 < 3.5 (token 6)
        FAF_CHECK(spen.sample(full) == 6, "full-row penalties demote repeated token 5 below 6");

        std::vector<float> cv(kCands, -10.0f);
        cv[0] = 4.0f;
        cv[1] = 3.5f;
        FAF_CHECK(!spen.takes_candidates(), "penalties require full logits (takes_candidates() == false)");
        // Tiny repetition_penalty (1e-40) must clamp cleanly instead of overflowing float to +inf / NaN.
        SamplingParams sp_tiny{0.8, 20, 1.0, 7, 0.0, 0.0, 1e-40};
        Sampler s_tiny(sp_tiny, 32);
        s_tiny.observe(5);
        const int32_t tok_tiny = s_tiny.sample(full);
        FAF_CHECK(tok_tiny >= 0 && tok_tiny < 32, "tiny repetition_penalty must not crash or produce NaN");

        // Sliding window penalty_last_n: eviction, frequency decrement, invalid-id ignore, and reset_history().
        {
            SamplingParams sw;
            sw.temperature = 0.0;
            sw.presence_penalty = 1.0;
            sw.penalty_last_n = 2;
            Sampler sw_s(sw, 16);
            std::vector<float> l(16, -10.0f);
            l[1] = 5.0f;
            l[2] = 4.5f;
            l[3] = 4.5f;
            sw_s.observe(1);   // window: [1] -> l[1]=4.0 < 4.5
            sw_s.observe(-1);  // out-of-vocab ignored
            sw_s.observe(16);  // out-of-vocab ignored
            FAF_CHECK(sw_s.sample(l) == 2, "window [1]: token 1 must be penalized below 2");
            sw_s.observe(2);   // window: [1, 2] -> l[1]=4.0, l[2]=3.5, l[3]=4.5
            FAF_CHECK(sw_s.sample(l) == 3, "window [1, 2]: token 3 must win");
            sw_s.observe(3);   // window: [2, 3] -> token 1 evicted (l[1]=5.0 again)
            FAF_CHECK(sw_s.sample(l) == 1, "window [2, 3]: evicted token 1 must be unpenalized");

            // Frequency count decrements accurately instead of erasing on partial eviction.
            SamplingParams sf;
            sf.temperature = 0.0;
            sf.frequency_penalty = 1.0;
            sf.penalty_last_n = 3;
            Sampler sf_s(sf, 16);
            std::vector<float> lf(16, -10.0f);
            lf[1] = 5.0f;
            lf[2] = 4.5f;
            sf_s.observe(1);
            sf_s.observe(1);
            sf_s.observe(3);   // window: [1, 1, 3] -> count(1)=2 => 5-2=3 < 4.5
            FAF_CHECK(sf_s.sample(lf) == 2, "freq window [1,1,3]: count(1)=2 demotes 1 below 2");
            sf_s.observe(4);   // window: [1, 3, 4] -> count(1)=1 => 5-1=4 < 4.5
            FAF_CHECK(sf_s.sample(lf) == 2, "freq window [1,3,4]: count(1)=1 still demotes 1 below 2");
            sf_s.observe(5);   // window: [3, 4, 5] -> count(1)=0 => 5 > 4.5
            FAF_CHECK(sf_s.sample(lf) == 1, "freq window [3,4,5]: count(1)=0 restores 1");

            sf_s.reset_history();
            FAF_CHECK(sf_s.sample(lf) == 1, "reset_history must clear counts and window");
            sf_s.observe(1);
            FAF_CHECK(sf_s.sample(lf) == 2, "after reset_history, window starts empty");
        }
        std::printf("%-28s ok\n", "penalties (full + clamp + win)");
    }
    // 16. min_p filtering on top_k > 0, top_k == 0 (sample_all), and verify_leviathan.
    {
        // Logits: id 1 = 10.0, id 2 = 0.0 -> exp(0 - 10) = 4.54e-5 < min_p 0.1 -> only id 1 survives.
        SamplingParams sp_k;
        sp_k.temperature = 1.0;
        sp_k.top_k = 20;
        sp_k.top_p = 1.0;
        sp_k.min_p = 0.1;
        sp_k.seed = 123;
        Sampler sk(sp_k, 32);
        std::vector<float> full(32, 0.0f);
        full[1] = 10.0f;
        for (int i = 0; i < 64; ++i) FAF_CHECK(sk.sample(full) == 1, "min_p top_k=20 must filter tail");

        SamplingParams sp_all = sp_k;
        sp_all.top_k = 0;
        Sampler sall(sp_all, 32);
        for (int i = 0; i < 64; ++i) FAF_CHECK(sall.sample(full) == 1, "min_p top_k=0 must filter tail");

        std::vector<float> cv(kCands, 0.0f);
        cv[0] = 10.0f;
        std::vector<int32_t> cid = ids_from(kCands, 0);
        cid[0] = 1;
        cid[1] = 0;
        const LogitRows crow = cand_row(cv, cid);
        Sampler::TruncDist q, p_out;
        const int32_t d = sk.sample_draft_cands(cv.data(), cid.data(), kCands, false, 1.0, &q);
        FAF_CHECK(d == 1 && q.id.size() == 1, "min_p draft trunc_dist must keep only id 1");
        (void)sk.verify_leviathan(crow, 0, d, q, &p_out);
        FAF_CHECK(p_out.id.size() == 1 && p_out.id[0] == 1, "min_p verify_leviathan must keep only id 1");
        std::printf("%-28s ok\n", "min_p (top_k/all/lev)");
    }
    // The first k equal winners have unit weights. Later ties must lose, including in the tail.
    {
        constexpr int k = 65, n = k + 7 * 64 + 5;
        std::vector<float> logits(n + 1, -std::numeric_limits<float>::infinity());
        for (int i = k; i < n; i += 2) logits[i] = (i & 2) ? -0.0f : 0.0f;
        logits[n] = std::numeric_limits<float>::quiet_NaN();  // outside the vocabulary
        Sampler s(SamplingParams{1.0, k, 1.0, 42}, n);
        std::mt19937_64 rng(42);
        for (int i : {0, k - 1, k, k + 3 * 64, k + 6 * 64, n - 1}) {
            auto bad = logits;
            bad[i] = std::numeric_limits<float>::quiet_NaN();
            bool threw = false;
            try { (void)s.sample(bad); }
            catch (const faf::Error &) { threw = true; }
            FAF_CHECK(threw, "large top-k: missed NaN at ", i);
        }
        for (int i = 0; i < 512; ++i) {
            const int rank = (int)std::uniform_real_distribution<double>(0, k)(rng);
            float margin = -1;
            FAF_CHECK(s.sample(logits, &margin) == k + 2 * rank && margin == 0,
                        "large top-k: incorrect tie order, margin or RNG advance");
        }
        logits[n - 1] = 100.0f;
        float margin = -1;
        FAF_CHECK(s.sample(logits, &margin) == n - 1 && margin == 100.0f, "large top-k: lost tail winner");
        std::printf("%-28s ok\n", "large top-k");
    }
    // 16b. Leviathan on FULL rows: no top_k binding - top_k off / > 20, top_p alone, min_p, penalties, masked ids.
    {
        std::vector<std::function<void()>> tasks;
        std::vector<FullScenarioResult> results(6);
        std::vector<float> dv;
        std::vector<int32_t> di;
        {
            const auto x = lm_row(4096, 1, 9.0, 1.5);
            head_cands(x, 11, &dv, &di);
            enqueue_full_scenario(tasks, {"full: T1 min_p 0.005", x, dv, di, 1.0, 0.8, 0, 1.0, 0.005, {}}, results[0]);
        }
        {
            const auto x = lm_row(4096, 2, 10.0, 1.5);
            head_cands(x, 12, &dv, &di);
            enqueue_full_scenario(tasks, {"full: top_p 0.9 only", x, dv, di, 0.8, 0.6, 0, 0.9, 0.0, {}}, results[1]);
        }
        {
            const auto x = lm_row(4096, 3, 8.0, 1.2);
            head_cands(x, 13, &dv, &di);
            enqueue_full_scenario(tasks, {"full: top_k 50", x, dv, di, 0.7, 0.6, 50, 0.95, 0.0, {}}, results[2]);
        }
        {
            const auto x = lm_row(2048, 4, 8.0, 1.0);
            head_cands(x, 14, &dv, &di);
            enqueue_full_scenario(tasks, {"full: all off", x, dv, di, 1.0, 0.8, 0, 1.0, 0.0, {}}, results[3]);
        }
        {
            const auto x = lm_row(4096, 5, 9.0, 1.5);
            head_cands(x, 15, &dv, &di);
            enqueue_full_scenario(
                tasks, {"full: presence penalty", x, dv, di, 1.0, 0.8, 0, 1.0, 0.01, {di[0], di[1], di[0]}, 1.5},
                results[4]);
        }
        {
            auto x = lm_row(4096, 6, 9.0, 1.5);
            head_cands(x, 16, &dv, &di);  // drafts from the unmasked row: it proposes ids the target masked out
            for (int k = 0; k < 3; ++k) x[(size_t)di[(size_t)k]] = -std::numeric_limits<float>::infinity();
            enqueue_full_scenario(tasks, {"full: masked top-3", x, dv, di, 1.0, 0.8, 0, 0.95, 0.0, {}}, results[5]);
        }
        run_tasks_parallel(tasks);
        for (const auto &r : results) {
            std::fputs(r.lev_line.c_str(), stdout);
            std::fputs(r.smp_line.c_str(), stdout);
            std::printf("%-28s accept %.3f\n", "", r.accept);
        }
    }
    // 16c. Shortlist rows (the 2-stage head's exact gathered logits, unsorted + padded): where shortlist_covers says
    // they hold the params' support, Leviathan and sample() on them must match the FULL row's oracle - also after
    // the guards ban up to three of the best ids.
    {
        constexpr int64_t kNV = 4096, kCap = 512;
        auto x = lm_row(kNV, 21, 12.0, 1.5);
        std::vector<float> dv;
        std::vector<int32_t> di;
        head_cands(x, 31, &dv, &di);
        // The shortlist: the best kCap ids of the row (what a perfect preview gathers), shuffled, then padding.
        std::vector<int32_t> order(kNV);
        for (int64_t i = 0; i < kNV; ++i) order[(size_t)i] = (int32_t)i;
        std::partial_sort(order.begin(), order.begin() + 400, order.end(),
                          [&](int32_t a, int32_t b) { return x[(size_t)a] > x[(size_t)b]; });
        order.resize(400);
        std::shuffle(order.begin(), order.end(), std::mt19937_64(5));
        const auto make_sl = [&](const std::vector<float> &row) {
            LogitRows l;
            l.rows = 1, l.row = kNV, l.cands = kCap, l.shortlist = true, l.nan = {0};
            l.cand_v.assign(kCap, -std::numeric_limits<float>::infinity());
            l.cand_id.assign(kCap, INT32_MAX);
            for (size_t i = 0; i < order.size(); ++i) l.cand_v[i] = row[(size_t)order[i]], l.cand_id[i] = order[i];
            return l;
        };
        SamplingParams sp{1.0, 0, 1.0, 77};
        sp.min_p = 0.005;
        LogitRows sl = make_sl(x);
        FAF_CHECK(faf::shortlist_covers(sp, sl.cand_v.data(), sl.cand_id.data(), kCap, kNV),
                    "shortlist must cover min_p 0.005 on a peaked row");
        // The guard bans the three best ids on both the shortlist row and the full row.
        std::vector<int32_t> best3(order.begin(), order.end());
        std::partial_sort(best3.begin(), best3.begin() + 3, best3.end(),
                          [&](int32_t a, int32_t b) { return x[(size_t)a] > x[(size_t)b]; });
        best3.resize(3);
        std::vector<std::function<void()>> sl_tasks;
        std::vector<std::string> sl_lines(4);
        for (int banned = 0; banned <= 1; ++banned) {
            auto row = std::make_shared<LogitRows>(make_sl(x));
            std::vector<float> fx = x;
            if (banned) {
                faf::ban_tokens(*row, 0, best3);
                for (int32_t b : best3) fx[(size_t)b] = -std::numeric_limits<float>::infinity();
            }
            auto oracle = std::make_shared<Dist>(oracle_full(fx, 1.0, 0, 1.0, 0.005));
            const int idx_base = banned * 2;
            sl_tasks.push_back([row, sp, dv, di, oracle, banned, idx_base, &sl_lines] {
                Sampler s(sp, kNV);
                std::vector<double> lev(kNV, 0);
                for (int64_t i = 0; i < kN; ++i) {
                    Sampler::TruncDist q;
                    const int32_t d = s.sample_draft_cands(dv.data(), di.data(), (int64_t)dv.size(), false, 0.8, &q);
                    lev[(size_t)s.verify_leviathan(*row, 0, d, q)] += 1;
                }
                sl_lines[idx_base] =
                    format_check_against(banned ? "shortlist lev (3 banned)" : "shortlist lev", lev, kN, *oracle);
            });
            sl_tasks.push_back([row, sp, oracle, banned, idx_base, &sl_lines] {
                Sampler b(sp, kNV);
                std::vector<double> smp(kNV, 0);
                for (int64_t i = 0; i < kN; ++i) smp[(size_t)b.sample(*row, 0)] += 1;
                sl_lines[idx_base + 1] =
                    format_check_against(banned ? "shortlist sample (3 banned)" : "shortlist sample", smp, kN, *oracle);
            });
        }
        run_tasks_parallel(sl_tasks);
        for (const auto &ln : sl_lines) std::fputs(ln.c_str(), stdout);
        // A flat row: more than kShortlistSupport tokens within -ln(min_p) of the top - not covered (full rows then).
        std::vector<float> flat(kNV, 0.0f);
        for (int64_t i = 0; i < 200; ++i) flat[(size_t)i] = 5.0f - 0.01f * (float)i;
        std::vector<int32_t> fid(kCap, INT32_MAX);
        std::vector<float> fv(kCap, -std::numeric_limits<float>::infinity());
        for (int64_t i = 0; i < 300; ++i) fid[(size_t)i] = (int32_t)i, fv[(size_t)i] = flat[(size_t)i];
        FAF_CHECK(!faf::shortlist_covers(sp, fv.data(), fid.data(), kCap, kNV), "flat row must not be covered");
        // Preview cutoff close to the min_p boundary must reject (falls back to full row).
        FAF_CHECK(!faf::shortlist_covers(sp, sl.cand_v.data(), sl.cand_id.data(), kCap, kNV, /*preview_cutoff=*/6.0f),
                    "close preview cutoff must reject");
        FAF_CHECK(faf::shortlist_covers(sp, sl.cand_v.data(), sl.cand_id.data(), kCap, kNV, /*preview_cutoff=*/-5.0f),
                    "low preview cutoff must accept");
        SamplingParams sp_k = sp;
        sp_k.min_p = 0.0, sp_k.top_k = 40;
        FAF_CHECK(faf::shortlist_covers(sp_k, fv.data(), fid.data(), kCap, kNV), "top_k 40 is covered");
        sp_k.top_k = 0, sp_k.top_p = 0.9;
        FAF_CHECK(!faf::shortlist_covers(sp_k, fv.data(), fid.data(), kCap, kNV), "top_p alone is never covered");

        // Non-encouraging penalties keep shortlist active at T > 0; encouraging penalties and T == 0 fall back.
        {
            SamplingParams sp_pen = sp;
            sp_pen.presence_penalty = 0.5;
            sp_pen.frequency_penalty = 0.25;
            sp_pen.repetition_penalty = 1.1;
            sp_pen.penalty_last_n = 256;
            Sampler s_pen(sp_pen, kNV);
            FAF_CHECK(s_pen.shortlist_may_cover(), "non-encouraging penalties at T>0 keep shortlist active");
            FAF_CHECK(s_pen.shortlist_covers(sl.cand_v.data(), sl.cand_id.data(), kCap),
                      "non-encouraging penalties shortlist_covers must accept peaked row");
            s_pen.observe(best3[0]);
            FAF_CHECK(s_pen.shortlist_covers(sl.cand_v.data(), sl.cand_id.data(), kCap),
                      "post-penalty shortlist_covers must accept peaked row");

            for (void (*mut)(SamplingParams &) : {
                     +[](SamplingParams &p) { p.presence_penalty = -0.1; },
                     +[](SamplingParams &p) { p.frequency_penalty = -0.1; },
                     +[](SamplingParams &p) { p.repetition_penalty = 0.9; },
                     +[](SamplingParams &p) { p.temperature = 0.0; },
                 }) {
                SamplingParams bad = sp_pen;
                mut(bad);
                Sampler s_bad(bad, kNV);
                FAF_CHECK(!s_bad.shortlist_may_cover(), "encouraging penalty or T==0 must disable shortlist");
            }
        }
        std::printf("%-28s ok\n", "shortlist_covers rules");
    }
    // 16d. min_p cuts candidate rows before the sort: ids and probabilities must equal, bit for bit, those of sorting
    // the whole row first (the oracle), in rows with ties, logits on the cut, padding, -inf and out-of-vocab ids.
    {
        constexpr int32_t kNV = 4096;
        const float inf = std::numeric_limits<float>::infinity();
        std::mt19937_64 g(16);
        const auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(g); };
        std::vector<int32_t> order = ids_from(kNV, 0);
        size_t given = 0, kept = 0;
        for (int it = 0; it < 1500; ++it) {
            SamplingParams sp{uni(0.05, 2.0), it % 3 ? 0 : 1 + it % 64, it % 4 ? 1.0 : uni(0.3, 1.0), 1};
            sp.presence_penalty = it % 5 ? 0.0 : 1.5;
            const double t_draft = uni(0.05, 2.0), top = it % 4 ? uni(-20.0, 40.0) : (double)(g() % 40) / 4;
            sp.min_p = it % 4 ? std::pow(10.0, -uni(0.0, 4.0))  // else logit 0 is exactly on the cut
                              : std::exp(-top / (it % 8 ? sp.temperature : t_draft));
            const int64_t sizes[] = {1, 2, 20, 300, 2048};
            LogitRows l;
            l.rows = 1, l.row = kNV, l.cands = sizes[g() % std::size(sizes)], l.shortlist = true, l.nan = {0};
            Sampler s(sp, kNV);
            std::vector<float> x((size_t)kNV, -inf), pen = x;
            std::shuffle(order.begin(), order.end(), g);
            for (int64_t i = 0; i < l.cands; ++i) {
                int32_t id = order[(size_t)i];
                float v = (float)(top - uni(0.0, 1.0) * uni(0.0, 30.0));
                if (it % 4 < 2) v = std::round(v * 4) / 4;  // ties
                if (i == l.cands / 2) v = (float)top;
                else if (i % 8 == 1) v = -inf;
                else if (i % 8 == 2) v = -inf, id = INT32_MAX;
                else if (i % 8 == 3) v = (float)top + 1, id += kNV;
                l.cand_v.push_back(v), l.cand_id.push_back(id);
                if (id >= kNV) continue;
                if (g() % 4 == 0) s.observe(id);
                x[(size_t)id] = v, pen[(size_t)id] = s.penalize_logit(id, v);
            }
            Sampler::TruncDist p, q{{0}, {1.0}};
            (void)s.verify_leviathan(l, 0, 0, q, &p);
            const Dist op = oracle_full(pen, sp.temperature, sp.top_k, sp.top_p, sp.min_p);
            FAF_CHECK(p.id == op.id && p.p == op.p, "min_p candidate row ", it, ": kept ", p.id.size(), " of ",
                        l.cands, ", the oracle ", op.id.size(), ", or other probabilities");
            given += (size_t)l.cands, kept += p.id.size();
            if (l.cands < kCands) continue;
            (void)s.sample_draft_cands(l.cand_v.data(), l.cand_id.data(), l.cands, false, t_draft, &q);
            const Dist oq = oracle_full(x, t_draft, sp.top_k, sp.top_p, sp.min_p);
            FAF_CHECK(q.id == oq.id && q.p == oq.p, "min_p draft row ", it, ": kept ", q.id.size(), " of ", l.cands,
                        ", the oracle ", oq.id.size(), ", or other probabilities");
        }
        // A NaN or +inf far down the row and a row without a finite logit still throw.
        SamplingParams sp{1.0, 0, 1.0, 1};
        sp.min_p = 0.1;
        for (const std::vector<float> &v : {std::vector<float>{10, 0, std::numeric_limits<float>::quiet_NaN()},
                                            std::vector<float>{10, 0, inf}, std::vector<float>{-inf, -inf, -inf}}) {
            LogitRows l;
            l.rows = 1, l.row = kNV, l.cands = 3, l.shortlist = true, l.nan = {0}, l.cand_v = v, l.cand_id = {5, 6, 7};
            bool threw = false;
            try { (void)Sampler(sp, kNV).sample(l, 0); }
            catch (const faf::Error &) { threw = true; }
            FAF_CHECK(threw, "min_p candidate row: accepted ", v[2], " as the last logit of a row led by ", v[0]);
        }
        std::printf("%-28s ok (kept %zu of %zu)\n", "min_p candidate rows", kept, given);
    }
    // 17. Sampler::compute_logprob exactness + penalties interaction.
    {
        SamplingParams sp;
        sp.temperature = 1.0;
        sp.top_k = 20;
        sp.top_p = 1.0;
        sp.presence_penalty = 1.0;
        Sampler s(sp, 8);
        std::vector<float> row_vals{1.0f, 3.0f, 2.0f, 0.0f, -1.0f, -2.0f, -3.0f, -4.0f};
        LogitRows lr = LogitRows::from_full(row_vals, 8);
        const faf::TokenLogprob lp0 = s.compute_logprob(lr, 0, 1, 3);
        double sum_exp = 0.0;
        for (float v : row_vals) sum_exp += std::exp((double)v - 3.0);
        const double lse = 3.0 + std::log(sum_exp);
        const double expected_lp1 = 3.0 - lse;
        FAF_CHECK(std::abs((double)lp0.logprob - expected_lp1) < 1e-5, "logprob mismatch");
        FAF_CHECK(lp0.top.size() == 3 && lp0.top[0].id == 1 && lp0.top[1].id == 2 && lp0.top[2].id == 0,
                    "top_logprobs descending order");
        s.observe(1);  // presence_penalty 1.0 reduces id 1 logit from 3.0 to 2.0 (tied with id 2; tie breaks lower id 1)
        const faf::TokenLogprob lp1 = s.compute_logprob(lr, 0, 2, 2);
        FAF_CHECK(lp1.top.size() == 2 && std::abs(lp1.top[0].logprob - lp1.top[1].logprob) < 1e-6,
                    "presence_penalty reflected in compute_logprob");
        // Masked row: only 2 of 8 tokens finite, top_k=5 -> must return only 2 finite entries (no -inf).
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> masked_vals{ninf, 2.0f, ninf, 1.0f, ninf, ninf, ninf, ninf};
        LogitRows mlr = LogitRows::from_full(masked_vals, 8);
        const faf::TokenLogprob lpm = s.compute_logprob(mlr, 0, 1, 5);
        FAF_CHECK(lpm.top.size() == 2 && std::isfinite(lpm.top[0].logprob) && std::isfinite(lpm.top[1].logprob),
                    "masked compute_logprob must skip -inf entries");
        const double psum = std::exp((double)lpm.top[0].logprob) + std::exp((double)lpm.top[1].logprob);
        FAF_CHECK(std::abs(psum - 1.0) < 1e-5, "masked compute_logprob probabilities must sum to 1.0");
        std::printf("%-28s ok (lp1=%.4f)\n", "compute_logprob", lp0.logprob);
    }
    // Compare against an explicitly penalized second row. Cross a 64-logit block and leave NaNs in padding.
    {
        constexpr int n = 131, stride = 136;
        SamplingParams sp;
        sp.temperature = 0;
        sp.presence_penalty = 0.5;
        sp.frequency_penalty = 0.25;
        sp.repetition_penalty = 2;
        Sampler s(sp, n);
        for (int id : {-1, 0, 0, 64, 65, 130, n}) s.observe(id);
        std::vector<float> raw(2 * stride, std::numeric_limits<float>::quiet_NaN());
        std::fill_n(raw.begin() + stride, n, -std::numeric_limits<float>::infinity());
        raw[stride] = 6;
        raw[stride + 64] = -1;
        raw[stride + 80] = 2;
        raw[stride + 130] = 4;
        const auto rows = LogitRows::from_full(raw, stride);
        auto adjusted = rows;
        adjusted.full[stride] = 2;  // ties id 80
        adjusted.full[stride + 64] = -2.75f;
        adjusted.full[stride + 130] = 1.25f;
        const Sampler ref(SamplingParams{}, n);
        auto check = [&](const LogitRows &expected) {
            for (int k : {0, 2, 5}) {
                const auto a = s.compute_logprob(rows, 1, 64, k);
                const auto b = ref.compute_logprob(expected, 1, 64, k);
                FAF_CHECK(a.logprob == b.logprob && a.top.size() == b.top.size(), "chosen logprob / top size");
                for (size_t i = 0; i < a.top.size(); ++i)
                    FAF_CHECK(a.top[i].id == b.top[i].id && a.top[i].logprob == b.top[i].logprob,
                                "top logprob mismatch at ", i);
            }
        };
        check(adjusted);
        FAF_CHECK(s.sample(rows, 1) == 0, "greedy must keep the lower id on a penalty tie");
        // Reuse sample()'s scratch for a different row and history, then return to the original row.
        auto other = rows;
        other.full[stride + 80] = 4;
        s.observe(80);
        const Sampler &reader = s;
        const auto fresh = reader.compute_logprob(other, 1, 80, 1);
        const auto reused = s.compute_logprob(other, 1, 80, 1);
        FAF_CHECK(reused.logprob == fresh.logprob && reused.top.size() == 1 && reused.top[0].id == 0,
                    "logprobs must refresh both logits and penalties");
        adjusted.full[stride + 80] = 0.25f;
        check(adjusted);
        s.reset_history();
        check(rows);
        FAF_CHECK(rows.full[stride] == 6 && rows.full[stride + 64] == -1, "input row modified");
    }
    // 18. OpenAI & Responses API parsing for logprobs, top_logprobs, min_p, n, echo, stream_options.
    {
        SamplingParams def;
        const auto chat_body = faf::json::Value::parse(
            R"({"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":5,"min_p":0.08,"n":3,"stream_options":{"include_usage":false}})");
        const faf::ChatRequest cr = faf::parse_chat_request(chat_body, def);
        FAF_CHECK(cr.logprobs && cr.top_logprobs == 5 && std::abs(cr.sampling.min_p - 0.08) < 1e-9 &&
                        cr.n == 3 && !cr.stream_include_usage,
                    "parse_chat_request new OpenAI fields");

        const auto cmpl_body = faf::json::Value::parse(
            R"({"prompt":"hello","logprobs":4,"echo":true,"min_p":0.05,"n":2})");
        const faf::CompletionRequest lr = faf::parse_completion_request(cmpl_body, def);
        FAF_CHECK(lr.logprobs.has_value() && *lr.logprobs == 4 && lr.echo && lr.n == 2 &&
                        std::abs(lr.sampling.min_p - 0.05) < 1e-9,
                    "parse_completion_request new OpenAI fields");
        const auto cmpl_lp0 = faf::parse_completion_request(
            faf::json::Value::parse(R"({"prompt":"hi","logprobs":0})"), def);
        FAF_CHECK(cmpl_lp0.logprobs.has_value() && *cmpl_lp0.logprobs == 0,
                    "completions logprobs=0 must stay enabled");

        const auto resp_body = faf::json::Value::parse(
            R"({"input":"hi","min_p":0.1,"presence_penalty":0.5,"frequency_penalty":0.25,"repetition_penalty":1.1,"penalty_last_n":256})");
        const faf::ResponsesRequest rr = faf::parse_responses_request(resp_body, def);
        FAF_CHECK(std::abs(rr.sampling.min_p - 0.1) < 1e-9 &&
                        std::abs(rr.sampling.presence_penalty - 0.5) < 1e-9 &&
                        std::abs(rr.sampling.frequency_penalty - 0.25) < 1e-9 &&
                        std::abs(rr.sampling.repetition_penalty - 1.1) < 1e-9 &&
                        rr.sampling.penalty_last_n == 256,
                    "parse_responses_request sampling parity");

        const auto expect_400 = [&](const char *js) {
            bool threw = false;
            try {
                (void)faf::parse_chat_request(faf::json::Value::parse(js), def);
            } catch (const faf::ApiError &e) {
                threw = (e.status == 400);
            }
            FAF_CHECK(threw, "expected 400 for: ", js);
        };
        expect_400(R"({"messages":[{"role":"user","content":"hi"}],"top_logprobs":5})");
        expect_400(R"({"messages":[{"role":"user","content":"hi"}],"n":17})");
        expect_400(R"({"messages":[{"role":"user","content":"hi"}],"min_p":1.5})");
        expect_400(R"({"messages":[{"role":"user","content":"hi"}],"penalty_last_n":-1})");
        expect_400(R"({"messages":[{"role":"user","content":"hi"}],"penalty_last_n":1048577})");
        expect_400(R"({"messages":[{"role":"user","content":"hi"}],"tool_choice":"required"})");

        const auto chat_pen = faf::parse_chat_request(
            faf::json::Value::parse(R"({"messages":[{"role":"user","content":"hi"}],"penalty_last_n":512})"), def);
        FAF_CHECK(chat_pen.sampling.penalty_last_n == 512, "parse_chat_request penalty_last_n");
        bool resp_bad_pln = false;
        try {
            (void)faf::parse_responses_request(
                faf::json::Value::parse(R"({"input":"hi","penalty_last_n":-1})"), def);
        } catch (const faf::ApiError &e) {
            resp_bad_pln = (e.status == 400);
        }
        FAF_CHECK(resp_bad_pln, "responses negative penalty_last_n must throw 400");

        // tool_choice required / named / parallel_tool_calls + "none" tool name sentinel collision
        const auto tc_req = faf::parse_chat_request(
            faf::json::Value::parse(
                R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f1"}}],"tool_choice":"required","parallel_tool_calls":false})"),
            def);
        FAF_CHECK(tc_req.tool_choice_required && tc_req.tool_choice_name == "f1" && !tc_req.parallel_tool_calls,
                    "tool_choice required + parallel_tool_calls=false");
        const auto tc_none_name = faf::parse_chat_request(
            faf::json::Value::parse(
                R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"none"}}],"tool_choice":{"type":"function","function":{"name":"none"}}})"),
            def);
        FAF_CHECK(tc_none_name.tool_choice_required && tc_none_name.tool_choice_name == "none" &&
                        !tc_none_name.tools.is_null(),
                    "named tool 'none' must not collide with string 'none'");
        const auto tc_named = faf::parse_chat_request(
            faf::json::Value::parse(
                R"({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f1"}}],"tool_choice":{"type":"function","function":{"name":"f1"}}})"),
            def);
        FAF_CHECK(tc_named.tool_choice_required && tc_named.tool_choice_name == "f1", "named tool_choice");

        // responses int64 overflow -> ApiError 400 (not uncaught Error 500)
        bool threw_400 = false;
        try {
            (void)faf::parse_responses_request(
                faf::json::Value::parse(R"({"input":"hi","seed":99999999999999999999})"), def);
        } catch (const faf::ApiError &e) {
            threw_400 = (e.status == 400);
        }
        FAF_CHECK(threw_400, "responses int64 overflow must throw ApiError 400");

        // completions batch, token-id prompts, best_of, suffix
        const auto cmpl_batch = faf::parse_completion_request(
            faf::json::Value::parse(R"({"prompt":["a","b"],"suffix":"c","best_of":2,"n":1})"), def);
        FAF_CHECK(cmpl_batch.prompts.size() == 2 && cmpl_batch.suffix == "c" && cmpl_batch.best_of == 2,
                    "completions batch + suffix + best_of");
        const auto cmpl_ids =
            faf::parse_completion_request(faf::json::Value::parse(R"({"prompt":[[1,2],[3,4,5]]})"), def);
        FAF_CHECK(cmpl_ids.prompts.size() == 2 && cmpl_ids.prompts[0].is_tokens &&
                        cmpl_ids.prompts[1].tokens.size() == 3,
                    "completions token-id batch");

        // responses text.format + stop + logit_bias
        const auto resp_ext = faf::parse_responses_request(
            faf::json::Value::parse(
                R"({"input":"hi","stop":["END"],"logit_bias":{"42":-5.0},"text":{"format":{"type":"json_schema","name":"out","schema":{"type":"object"}}}})"),
            def);
        FAF_CHECK(resp_ext.stop.size() == 1 && resp_ext.stop[0] == "END" && resp_ext.logit_bias &&
                        resp_ext.logit_bias->id[0] == 42 &&
                        resp_ext.text_format == faf::ResponsesRequest::TextFormat::JsonSchema &&
                        resp_ext.text_schema_name == "out",
                    "responses text.format + stop + logit_bias");
        std::printf("%-28s ok\n", "OpenAI/Responses parsing");
    }
    // 19. ResponseStore response_json + erase.
    {
        faf::ResponseStore rs(8, 1 << 20);
        faf::StoredResponse sr;
        sr.id = "resp_1";
        sr.tokens = {1, 2, 3};
        sr.prompt_tokens = {1, 2, 3};
        sr.response_json = R"({"id":"resp_1"})";
        rs.put(sr);
        FAF_CHECK(rs.size() == 1 && rs.get("resp_1")->response_json == R"({"id":"resp_1"})", "ResponseStore get");
        FAF_CHECK(rs.erase("resp_1") && !rs.erase("resp_1") && !rs.get("resp_1").has_value() && rs.size() == 0,
                    "ResponseStore erase");
        // Oversized entry must not wipe existing entries
        faf::ResponseStore rs_small(8, 512);
        rs_small.put(sr);
        faf::StoredResponse big;
        big.id = "resp_big";
        big.response_json = std::string(1024, 'x');
        rs_small.put(big);
        FAF_CHECK(rs_small.size() == 1 && rs_small.get("resp_1").has_value(),
                    "oversized ResponseStore::put must not wipe existing entries");
        std::printf("%-28s ok\n", "ResponseStore erase");
    }
    // 20. Strict UTF-8 sanitization in unicode::replace_invalid_utf8.
    {
        const std::string rep = "\xEF\xBF\xBD";
        FAF_CHECK(faf::unicode::replace_invalid_utf8("Привет🚀") == "Привет🚀", "valid UTF-8 preserved");
        FAF_CHECK(faf::unicode::replace_invalid_utf8("\xC0\x80") == rep + rep, "overlong rejected");
        FAF_CHECK(faf::unicode::replace_invalid_utf8("\xED\xA0\x80") == rep + rep + rep, "surrogate rejected");
        FAF_CHECK(faf::unicode::replace_invalid_utf8("\xF5\x80\x80\x80") == rep + rep + rep + rep, ">U+10FFFF rejected");
        std::printf("%-28s ok\n", "replace_invalid_utf8 strict");
    }
    // 21. /v1/completions EOS logprobs emission and text_logprobs_json special-token keys.
    {
        faf::test_support::TempDir tmp("leviathan", "eos_lp");
        const std::string tok_path = faf::test_support::write_synthetic_tokenizer("leviathan_eos_lp");
        const faf::Tokenizer tok(tok_path);
        const int32_t eot_id = tok.id_of("<|endoftext|>");
        const int32_t im_end_id = tok.id_of("<|im_end|>");
        const int32_t ok_id = tok.encode("ok")[0];

        std::vector<faf::TokenLogprob> lps(1);
        lps[0].id = im_end_id;
        lps[0].logprob = -0.1f;
        lps[0].top = {{im_end_id, -0.1f}, {eot_id, -2.5f}, {ok_id, -3.0f}};
        int64_t off = 0;
        const auto j = faf::text_logprobs_json(lps, tok, off);
        FAF_CHECK(j.find("tokens")->as_array("t")[0].as_string("s") == "<|im_end|>",
                    "text_logprobs_json must preserve <|im_end|>");
        const auto *top0 = j.find("top_logprobs")->as_array("tl")[0].find("<|endoftext|>");
        FAF_CHECK(top0 && std::abs(top0->as_double("eot") - (-2.5)) < 1e-4,
                    "text_logprobs_json top_logprobs must preserve <|endoftext|>");

        class EosBackend final : public faf::test_support::StubLmBackend {
        public:
            explicit EosBackend(int32_t vocab, int32_t pick) : vocab_(vocab), pick_(pick) {}
            int64_t logits_row() const override { return vocab_; }
            std::vector<float> forward(const std::vector<int32_t> &, bool) override {
                std::vector<float> l((size_t)vocab_, -10.0f);
                l[(size_t)pick_] = 5.0f;
                return l;
            }
        private:
            int32_t vocab_, pick_;
        };
        EosBackend be(tok.size(), im_end_id);
        faf::Engine::Options opts;
        faf::Engine eng(be, tok, opts);
        faf::GenerationRequest req;
        req.prompt = {ok_id};
        req.max_tokens = 1;
        req.sampling.temperature = 0.0;
        req.parser.thinking = false;
        req.parser.trim_ws = false;
        req.logprobs = true;
        req.top_logprobs = 5;
        req.raw_completion = true;
        struct TestSink final : faf::GenerationSink {
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;
            faf::GenerationResult res;
            std::vector<faf::OutputEvent> evs;
            void on_start() override {}
            void on_events(std::vector<faf::OutputEvent> &e) override {
                std::lock_guard<std::mutex> lk(mu);
                evs.insert(evs.end(), e.begin(), e.end());
            }
            void on_done(const faf::GenerationResult &r) override {
                std::lock_guard<std::mutex> lk(mu);
                res = r;
                done = true;
                cv.notify_all();
            }
            bool cancelled() override { return false; }
        };
        auto sink = std::make_shared<TestSink>();
        eng.submit(std::move(req), sink);
        std::vector<faf::TokenLogprob> got_lps;
        std::string got_text;
        {
            std::unique_lock<std::mutex> lk(sink->mu);
            FAF_CHECK(sink->cv.wait_for(lk, std::chrono::seconds(5), [&] { return sink->done; }),
                        "EOS completion timed out");
            FAF_CHECK(sink->res.finish_reason == "stop", "expected stop finish_reason");
            for (const auto &ev : sink->evs) {
                if (ev.is_text()) {
                    got_text += ev.text;
                    got_lps.insert(got_lps.end(), ev.logprobs.begin(), ev.logprobs.end());
                }
            }
        }
        FAF_CHECK(got_text.empty() && got_lps.size() == 1 && got_lps[0].id == im_end_id &&
                        got_lps[0].top.size() == 5 && got_lps[0].top[0].id == im_end_id,
                    "raw_completion must emit EOS logprobs even when text is empty");

        // Sub-case: user stop string ("END") stripped from text must not emit logprob for the stop token.
        class StopStrBackend final : public faf::test_support::StubLmBackend {
        public:
            StopStrBackend(int32_t vocab, int32_t t0, int32_t t1) : vocab_(vocab), t0_(t0), t1_(t1) {}
            int64_t logits_row() const override { return vocab_; }
            std::vector<float> forward(const std::vector<int32_t> &, bool) override {
                std::vector<float> l((size_t)vocab_, -10.0f);
                l[(size_t)(step_++ == 0 ? t0_ : t1_)] = 5.0f;
                return l;
            }
        private:
            int32_t vocab_, t0_, t1_;
            int step_ = 0;
        };
        const std::vector<int32_t> bang_ids = tok.encode("!");
        FAF_CHECK(bang_ids.size() == 1, "synthetic tokenizer '!' must be 1 token");
        StopStrBackend sbe(tok.size(), ok_id, bang_ids[0]);
        faf::Engine seng(sbe, tok, opts);
        faf::GenerationRequest sreq;
        sreq.prompt = {ok_id};
        sreq.max_tokens = 4;
        sreq.sampling.temperature = 0.0;
        sreq.parser.thinking = false;
        sreq.parser.trim_ws = false;
        sreq.parser.stop = {"!"};
        sreq.logprobs = true;
        sreq.top_logprobs = 5;
        sreq.raw_completion = true;
        auto ssink = std::make_shared<TestSink>();
        seng.submit(std::move(sreq), ssink);
        std::vector<faf::TokenLogprob> s_lps;
        std::string s_text;
        {
            std::unique_lock<std::mutex> lk(ssink->mu);
            FAF_CHECK(ssink->cv.wait_for(lk, std::chrono::seconds(5), [&] { return ssink->done; }),
                        "stop-string completion timed out");
            FAF_CHECK(ssink->res.finish_reason == "stop", "expected stop finish_reason on stop string");
            for (const auto &ev : ssink->evs) {
                if (ev.is_text()) {
                    s_text += ev.text;
                    s_lps.insert(s_lps.end(), ev.logprobs.begin(), ev.logprobs.end());
                }
            }
        }
        FAF_CHECK(s_text == tok.decode({ok_id}) && s_lps.size() == 1 && s_lps[0].id == ok_id,
                    "stop-string token must not emit logprob when stripped from text (got text='", s_text,
                    "', lps=", s_lps.size(), ")");
        std::printf("%-28s ok\n", "EOS completion logprobs");
    }
    std::printf("test_leviathan_sampler: all pass\n");
    return 0;
}
