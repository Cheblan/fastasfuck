#pragma once

// Next-token sampling on the host from one row of FP32 logits, in the
// order transformers' generate applies its warpers: temperature, then top-k, then top-p (nucleus), then a draw
// from the renormalized distribution. temperature 0 = greedy (argmax, lowest id on a tie). Only ids below
// `n_valid` can come out: the LM head is padded past the tokenizer's vocabulary (248320 rows, 248077 tokens), and a
// padding row must never be sampled.

#include <cstdint>
#include <memory>
#include <random>
#include <unordered_map>
#include <vector>

namespace faf {

struct SamplingParams {
    double temperature = 1.0;         // >= 0
    int64_t top_k = 20;               // 0 = off
    double top_p = 0.95;              // (0, 1]
    uint64_t seed = 0;
    double presence_penalty = 0.0;    // [-2, 2]
    double frequency_penalty = 0.0;   // [-2, 2]
    double repetition_penalty = 1.0;  // (0, 2], 1.0 = off
    double min_p = 0.0;               // [0, 1], 0.0 = off
    bool has_penalties() const {
        return presence_penalty != 0.0 || frequency_penalty != 0.0 || repetition_penalty != 1.0;
    }
};

struct TokenLogprobEntry {
    int32_t id = -1;
    float logprob = 0.0f;
};

struct TokenLogprob {
    int32_t id = -1;
    float logprob = 0.0f;
    std::vector<TokenLogprobEntry> top;  // sorted descending by logprob, size <= top_logprobs
};

// The largest logit (lowest id on a tie) and the runner-up's value (-inf if n == 1; equal to the best on a tie) over
// x[0, n), and whether any of it is NaN. Skips 64-logit blocks with nothing above the runner-up, branch-free.
struct Top2 {
    int32_t best = 0;
    float best_v = 0, second_v = 0;
    bool nan = false;
    float p_top1 = 0.0f;
};
Top2 top2(const float *x, int64_t n);

// A forward's logits as the sampler takes them: `rows` rows of full logits (`row` floats each), or each row's top
// `cands` candidates - value descending, the lower id first on a tie (kernels/logits_topk) - with a per-row NaN flag.
struct LogitRows {
    int64_t rows = 0, row = 0;        // full rows: row = floats per row
    std::vector<float> full;          // [rows, row]; empty for candidates
    int64_t cands = 0;                // candidates per row; 0 = full rows
    std::vector<float> cand_v;        // [rows, cands]
    std::vector<int32_t> cand_id;     // [rows, cands]
    std::vector<uint8_t> nan;         // [rows]
    // Candidate rows that are a 2-stage head's exact shortlist (unsorted, padded with (-inf, INT32_MAX)) a backend
    // checked against the request's params (shortlist_covers): they hold every token those params can draw.
    bool shortlist = false;
    bool empty() const { return rows == 0; }
    static LogitRows from_full(std::vector<float> logits, int64_t row);  // logits.size() a multiple of row
    LogitRows row_of(int64_t r) const;                                  // one row, either kind
};

// A request's logit_bias (OpenAI's request field: token id -> bias in [-100, 100]), added to every logits row the
// request samples from, before anything else looks at the row - top-k, the structured-output mask, temperature. It is
// an addition, as OpenAI defines it: -100 makes a token all but impossible (e^-100 against the rest), +100 all but
// certain; a structured-output mask still wins (a disallowed id stays out whatever its bias, and a row whose allowed
// ids are all biased down still samples among them). MTP drafts come from the unbiased head: a draft the biased row
// would not pick is rejected at the verify, so the output is the biased model's either way.
struct LogitBias {
    static constexpr double kMax = 100;  // |bias| bound (OpenAI's)
    std::vector<int32_t> id;  // ascending, unique
    std::vector<float> v;     // [id.size()]: finite, non-zero, |v| <= kMax
    bool empty() const { return id.empty(); }
    // ids below n_valid (the tokenizer's size) and the rest of the contract above; throws naming where and the entry.
    void check(int64_t n_valid, const char *where) const;
};

// What a backend applies to a forward's logits rows before it hands them back: a request's logit bias (every row) and
// per-row allowed-token masks (structured output, response_format): bit (id % 32) of word (id / 32) of row r set = id
// allowed. A backend gives back only allowed ids - candidates from the allowed ids alone (kernels/logits_topk's mask),
// full rows with every disallowed logit set to -inf - and every biased logit with its bias added (kernels/logits_bias
// before the top-k; on the host for full rows). rows == 0: no masks, only the bias.
struct LogitMasks {
    int64_t rows = 0, words = 0;  // words per row: >= ceil(logits row / 32)
    std::vector<uint32_t> bits;   // [rows, words]
    std::shared_ptr<const LogitBias> bias;  // null or empty: none
    // Not a mask: the request's sampling params when it asks for shortlist rows (Engine, for a backend whose
    // supports_shortlist()): the backend returns the 2-stage head's exact shortlist where it covers them
    // (shortlist_covers), full rows otherwise. Null: plain candidates / full rows as `cands` says.
    std::shared_ptr<const SamplingParams> shortlist;
    const class Sampler *shortlist_sampler = nullptr;  // live Sampler (holds gen_counts_) valid during synchronous call
    bool has_bits() const { return rows > 0; }
    bool has_bias() const { return bias != nullptr && !bias->empty(); }
    bool empty() const { return !has_bits() && !has_bias(); }
    const uint32_t *row(int64_t r) const;  // checked
    // Masks (when has_bits()): rows and width fit the forward (want_rows logits rows of logits_row ids); the bias
    // (already checked whole at submit): its ids inside the row.
    void check(int64_t want_rows, int64_t logits_row, const char *where) const;
};
// Full rows: every biased logit gets its bias, then every logit whose id the row's mask disallows becomes -inf
// (candidate rows: refused - their backend applies both before reducing).
void apply_masks(LogitRows &rows, const LogitMasks &masks);
// Takes ids out of row r after the forward (the think-block guard, Engine::Options::think_end_guard): full rows get
// -inf there; candidate rows drop them and end in padding (-inf, INT32_MAX) - top-k then draws from one fewer
// candidate per removed id (the row's 21st-best is not there to move up; after top-p 0.95 its share is nearly always
// cut anyway). Returns whether one of ids was the row's top token (it would most likely have been sampled).
bool ban_tokens(LogitRows &rows, int64_t r, const std::vector<int32_t> &ids);

// Shortlist rows (LogitRows::shortlist): the 2-stage LM head gathers exact logits for ~1.5-2K ids its preview ranks
// highest. They hold everything `p` can draw when the truncation is narrow: min_p > 0 (every token within
// -T ln(min_p) nats of the top) or a top_k, with at most kShortlistSupport such tokens - the same recall the 20-token
// candidate path relies on, at 64. Counted from the 4th-best token, so the engine's guards banning up to three of the
// best ids (ban_tokens: the two end ids and a call opener) cannot lower the cut below what was checked. Requires T > 0 and no penalties.
constexpr int64_t kShortlistSupport = 64;
bool shortlist_covers(const SamplingParams &p, const float *v, const int32_t *id, int64_t m, int64_t n_valid,
                      float preview_cutoff = -1e30f, float preview_margin = 2.0f);

class Sampler {
public:
    static constexpr int64_t kCandidates = 20;  // what sample_candidates needs a row (kernels::kLogitCands)

    Sampler(const SamplingParams &p, int64_t n_valid);  // throws on out-of-range params
    void observe(int32_t token_id);
    void reset_history();
    int32_t sample(const std::vector<float> &logits, float *out_margin = nullptr);
    int32_t sample(const float *logits, size_t size, float *out_margin = nullptr);
    // Row r of either kind.
    int32_t sample(const LogitRows &logits, int64_t r, float *out_margin = nullptr);
    // Whether a row's top kCandidates hold everything these params can draw: greedy, or top_k in 1..kCandidates (no
    // penalties). Anything else - top_k off or above kCandidates, penalties - takes full rows.
    bool takes_candidates() const;
    // Whether shortlist rows can serve these params (they may still fall back to full rows, per row): T > 0,
    // non-encouraging penalties (rep >= 1, pres >= 0, freq >= 0), and min_p > 0 or top_k in 1..kShortlistSupport.
    bool shortlist_may_cover() const;
    // Exact post-penalty coverage check over gathered shortlist rows (with ban_tokens margin of 3 top tokens).
    bool shortlist_covers(const float *v, const int32_t *id, int64_t m, float preview_cutoff = -1e30f,
                          float preview_margin = 2.0f) const;
    bool has_penalties() const { return p_.has_penalties(); }
    float penalize_logit(int32_t id, float logit) const { return penalize(id, logit); }
    // sample() from a row's top candidates (v / id, m of them, sorted as in LogitRows; m >= kCandidates or every
    // valid id) and whether the row had a NaN: the same result, margin, errors and random draws as sample() on the
    // whole row. Requires takes_candidates(). A masked row (structured output) may end in padding entries
    // (-inf, INT32_MAX) when fewer ids are allowed than candidates: they carry no probability, as the -inf logits of
    // the same row masked in full do.
    int32_t sample_candidates(const float *v, const int32_t *id, int64_t m, bool nan, float *out_margin = nullptr);

    // A top-k/top-p truncated distribution over candidate ids: the renormalized softmax sample() draws from, in
    // candidate order, summing to 1. Leviathan speculative sampling (Leviathan et al. 2023) needs both sides:
    // q from the MTP head's candidates, p from a verify row.
    struct TruncDist {
        std::vector<int32_t> id;
        std::vector<double> p;
    };
    // Sample d ~ q from a candidate row at `temp` - the draft temperature, which may differ from the request's -
    // putting q into *q. q only has to be a distribution (any top_k / top_p / min_p: the MTP head's candidates are
    // always enough for a proposal); requires temp > 0.
    int32_t sample_draft_cands(const float *v, const int32_t *id, int64_t m, bool nan, double temp, TruncDist *q);
    // Leviathan's verify step for one draft token d proposed with distribution q (from sample_draft_cands): accept d
    // with probability min(1, p(d)/q(d)), p = row r's distribution at the request's temperature - the row as the
    // sampler takes it, after any guard/mask, exactly what sample() would draw from; on rejection draw from
    // norm(max(0, p - q)). Either row kind: candidate rows (requires takes_candidates(), which is when they hold all
    // of p) or full rows (any top_k / top_p / min_p / penalties). If out_p is non-null, writes p for counterfactual
    // draft diagnostics.
    int32_t verify_leviathan(const LogitRows &l, int64_t r, int32_t d, const TruncDist &q,
                             TruncDist *out_p = nullptr);

    // Effective-support confidence exp(-H(q)) = 1 / N_eff in [0, 1] evaluated at the request's temperature
    // (decoupled from any dynamic draft temperature scaling). Aligns with p_top1 on clean forks (0.50 on 50/50)
    // while pushing smeared tails to low bins. Returns 1.0 when top_k == 1 and 0.0 if the row contains NaN.
    float draft_entropy_confidence(const float *v, const int32_t *id, int64_t m, bool nan) const;

    // Counterfactual TVD overlap sum_x min(p(x), q_temp(x)) between target distribution p and the truncated draft
    // distribution re-normalized at `draft_temp`.
    double overlap_with_draft_at_temp(const TruncDist &p, const float *draft_v, const int32_t *draft_id,
                                      int64_t draft_m, double draft_temp) const;

    // Exact log-softmax logprob for `chosen_id` and top `top_k` tokens from full logits row `r` (respecting active
    // penalties at the current gen_counts_ state). Requires l.cands == 0.
    // Decode reuses sample()'s penalty buffer. Const callers keep independent scratch for concurrent reads.
    TokenLogprob compute_logprob(const LogitRows &l, int64_t r, int32_t chosen_id, int top_k);
    TokenLogprob compute_logprob(const LogitRows &l, int64_t r, int32_t chosen_id, int top_k) const;

private:
    SamplingParams p_;
    int64_t n_valid_;
    std::mt19937_64 rng_;
    std::vector<std::pair<float, int32_t>> cand_;
    std::vector<float> pen_buf_;
    std::unordered_map<int32_t, int32_t> gen_counts_;
    TokenLogprob compute_logprob_impl(const LogitRows &l, int64_t r, int32_t chosen_id, int top_k,
                                     std::vector<float> &scratch) const;
    const float *penalized_row(const float *logits, std::vector<float> &scratch) const;
    float apply_penalty(float logit, int32_t count) const;
    float penalize(int32_t id, float logit) const;
    static constexpr int64_t kSmallK = 64;  // top-k up to this: the one-pass sorted list
    // Full rows: tokens more than this many nats below the top (at the temperature) are left out of the softmax -
    // all of them together hold < n * e^-50 (~5e-17) of the mass, below the normalizer's double rounding.
    static constexpr double kTailNats = 50.0;
    int32_t sample_all(const float *logits, float *out_margin);  // top_k off
    int32_t sample_large_k(const float *logits, int64_t k, float *out_margin);
    int32_t draw_from_candidates(int64_t k);
    int32_t draw_from(const TruncDist &d);  // one uniform draw
    // The top-k/top-p/min-p truncated distribution over a candidate row at `temp` (no draw): softmax over the row's
    // candidates (the best top_k of them; all for top_k 0), then min-p, then the top-p prefix, renormalized. Padding
    // candidates (-inf, INT32_MAX) carry no probability.
    TruncDist trunc_dist_from_cands(const float *v, const int32_t *id, int64_t m, double temp,
                                    bool apply_pen = true) const;
    // The same distribution over a full row (x: the n_valid logits, penalties already applied) at the request's
    // temperature - exactly what sample() draws from for that row, any top_k / top_p / min_p.
    TruncDist trunc_dist_row(const float *x) const;
};

}  // namespace faf
