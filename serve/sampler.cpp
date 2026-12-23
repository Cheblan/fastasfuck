#include "serve/sampler.hpp"

#include "common/check.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>

namespace faf {

Sampler::Sampler(const SamplingParams &p, int64_t n_valid) : p_(p), n_valid_(n_valid), rng_(p.seed) {
    FAF_CHECK(std::isfinite(p.temperature) && p.temperature >= 0 && p.temperature <= 100,
                "Sampler: temperature ", p.temperature, ", expected 0..100");
    FAF_CHECK(p.top_k >= 0, "Sampler: top_k ", p.top_k, ", expected >= 0 (0 = off)");
    FAF_CHECK(std::isfinite(p.top_p) && p.top_p > 0 && p.top_p <= 1, "Sampler: top_p ", p.top_p, ", expected (0, 1]");
    FAF_CHECK(std::isfinite(p.presence_penalty) && p.presence_penalty >= -2.0 && p.presence_penalty <= 2.0,
                "Sampler: presence_penalty ", p.presence_penalty, ", expected [-2, 2]");
    FAF_CHECK(std::isfinite(p.frequency_penalty) && p.frequency_penalty >= -2.0 && p.frequency_penalty <= 2.0,
                "Sampler: frequency_penalty ", p.frequency_penalty, ", expected [-2, 2]");
    FAF_CHECK(std::isfinite(p.repetition_penalty) && p.repetition_penalty > 0.0 && p.repetition_penalty <= 2.0,
                "Sampler: repetition_penalty ", p.repetition_penalty, ", expected (0, 2]");
    FAF_CHECK(p.penalty_last_n >= 0 && p.penalty_last_n <= (1 << 20),
                "Sampler: penalty_last_n ", p.penalty_last_n, ", expected [0, 1048576]");
    FAF_CHECK(std::isfinite(p.min_p) && p.min_p >= 0.0 && p.min_p <= 1.0,
                "Sampler: min_p ", p.min_p, ", expected [0, 1]");
    FAF_CHECK(n_valid >= 1, "Sampler: n_valid ", n_valid, ", expected >= 1");
}

void Sampler::observe(int32_t token_id) {
    if (!p_.has_penalties() || token_id < 0 || token_id >= n_valid_) return;
    ++gen_counts_[token_id];
    if (p_.penalty_last_n > 0) {
        pen_window_.push_back(token_id);
        while ((int64_t)pen_window_.size() > p_.penalty_last_n) {
            const int32_t old = pen_window_.front();
            pen_window_.pop_front();
            const auto it = gen_counts_.find(old);
            if (it != gen_counts_.end() && --it->second <= 0) gen_counts_.erase(it);
        }
    }
}

void Sampler::reset_history() {
    gen_counts_.clear();
    pen_window_.clear();
}

float Sampler::penalize(int32_t id, float logit) const {
    const auto it = gen_counts_.find(id);
    return it == gen_counts_.end() ? logit : apply_penalty(logit, it->second);
}

float Sampler::apply_penalty(float logit, int32_t count) const {
    if (!std::isfinite(logit) || count <= 0) return logit;
    double v = (double)logit;
    if (p_.repetition_penalty != 1.0)
        v = (v > 0.0) ? (v / p_.repetition_penalty) : (v * p_.repetition_penalty);
    if (p_.presence_penalty != 0.0) v -= p_.presence_penalty;
    if (p_.frequency_penalty != 0.0) v -= p_.frequency_penalty * (double)count;
    if (!std::isfinite(v) || v > 1e30) return 1e30f;
    if (v < -1e30) return -1e30f;
    return (float)v;
}

// Only observed ids can change. Keep unpenalized rows zero-copy and leave the caller's logits intact.
const float *Sampler::penalized_row(const float *logits, std::vector<float> &scratch) const {
    if (gen_counts_.empty()) return logits;
    scratch.assign(logits, logits + n_valid_);
    for (const auto &[id, count] : gen_counts_)
        if (id >= 0 && id < n_valid_) scratch[(size_t)id] = apply_penalty(logits[id], count);
    return scratch.data();
}

int32_t Sampler::sample(const std::vector<float> &logits, float *out_margin) {
    return sample(logits.data(), logits.size(), out_margin);
}

LogitRows LogitRows::from_full(std::vector<float> logits, int64_t row) {
    FAF_CHECK(row >= 1 && logits.size() % (size_t)row == 0, "LogitRows::from_full: ", logits.size(),
                " logits are not whole rows of ", row);
    LogitRows l;
    l.rows = (int64_t)logits.size() / row, l.row = row, l.full = std::move(logits);
    return l;
}

const uint32_t *LogitMasks::row(int64_t r) const {
    FAF_CHECK(r >= 0 && r < rows && bits.size() == (size_t)(rows * words), "LogitMasks::row: row ", r, " of ", rows,
                " (", bits.size(), " words for ", rows, " rows of ", words, ")");
    return bits.data() + r * words;
}

LogitMasks LogitMasks::slice_row(int64_t r) const {
    LogitMasks out;
    out.bias = bias;
    if (has_bits()) {
        const uint32_t *src = row(r);
        out.rows = 1;
        out.words = words;
        out.bits.assign(src, src + words);
    }
    return out;
}

void LogitBias::check(int64_t n_valid, const char *where) const {
    FAF_CHECK(v.size() == id.size(), where, ": logit bias of ", id.size(), " ids and ", v.size(), " values");
    for (size_t i = 0; i < id.size(); ++i) {
        FAF_CHECK(id[i] >= 0 && id[i] < n_valid, where, ": logit bias entry ", i, " is token id ", id[i],
                    ", expected 0..", n_valid - 1);
        FAF_CHECK(i == 0 || id[i] > id[i - 1], where, ": logit bias ids not ascending and unique at entry ", i, " (",
                    id[i - 1], " then ", id[i], ")");
        FAF_CHECK(std::isfinite(v[i]) && v[i] != 0 && std::fabs(v[i]) <= kMax, where, ": logit bias of token ", id[i],
                    " is ", v[i], ", expected a non-zero value in [-", kMax, ", ", kMax, "]");
    }
}

void LogitMasks::check(int64_t want_rows, int64_t logits_row, const char *where) const {
    if (rows != 0 || words != 0 || !bits.empty()) {  // any mask data: it must be whole
        FAF_CHECK(rows == want_rows, where, ": ", rows, " mask rows for ", want_rows, " logits rows");
        FAF_CHECK(words * 32 >= logits_row, where, ": mask rows of ", words, " words cover ", words * 32,
                    " ids, the logits row has ", logits_row);
        FAF_CHECK(bits.size() == (size_t)(rows * words), where, ": ", bits.size(), " mask words for ", rows,
                    " rows of ", words);
    }
    // The bias was checked whole at submit (LogitBias::check) and is immutable; per forward only that it fits the row
    // (ids ascending: the last is the largest) - this runs on every sampled forward.
    if (has_bias())
        FAF_CHECK(bias->v.size() == bias->id.size() && bias->id.back() < logits_row, where, ": logit bias of ",
                    bias->id.size(), " ids / ", bias->v.size(), " values, largest id ", bias->id.back(),
                    ", the logits row has ", logits_row);
}

void apply_masks(LogitRows &l, const LogitMasks &masks) {
    FAF_CHECK(l.cands == 0, "apply_masks: candidate rows (", l.cands, " a row) are masked by their backend, before "
                "they are reduced - only full rows here");
    masks.check(l.rows, l.row, "apply_masks");
    FAF_CHECK(l.full.size() == (size_t)(l.rows * l.row), "apply_masks: ", l.full.size(), " floats for ", l.rows,
                " rows of ", l.row);
    if (masks.has_bias())
        for (int64_t r = 0; r < l.rows; ++r) {
            float *x = l.full.data() + r * l.row;
            for (size_t i = 0; i < masks.bias->id.size(); ++i) x[masks.bias->id[i]] += masks.bias->v[i];
        }
    if (!masks.has_bits()) return;
    for (int64_t r = 0; r < l.rows; ++r) {
        const uint32_t *m = masks.row(r);
        float *x = l.full.data() + r * l.row;
        // Skip fully allowed words. Fixed-size blocks let the compiler vectorize mixed masks.
        // Preserve NaNs even on disallowed ids so sampling still reports a corrupt row.
        int64_t i = 0;
        for (; i + 32 <= l.row; i += 32) {
            const uint32_t allowed = m[i >> 5];
            if (allowed == UINT32_MAX) continue;
            for (int j = 0; j < 32; ++j)
                if (!((allowed >> j) & 1u) && x[i + j] == x[i + j])
                    x[i + j] = -std::numeric_limits<float>::infinity();
        }
        for (; i < l.row; ++i)
            if (!((m[i >> 5] >> (i & 31)) & 1u) && x[i] == x[i]) x[i] = -std::numeric_limits<float>::infinity();
    }
}

LogitRows LogitRows::row_of(int64_t r) const {
    FAF_CHECK(r >= 0 && r < rows, "LogitRows::row_of: row ", r, " of ", rows);
    if (row_uncovered.size() == (size_t)rows && row_uncovered[(size_t)r] && fallback_row) {
        return fallback_row(r);
    }
    LogitRows o;
    o.rows = 1, o.row = row, o.cands = cands, o.shortlist = shortlist;
    if (cands == 0) {
        FAF_CHECK(full.size() == (size_t)(rows * row), "LogitRows::row_of: ", full.size(), " floats for ", rows,
                    " rows of ", row);
        o.full.assign(full.begin() + r * row, full.begin() + (r + 1) * row);
    } else {
        FAF_CHECK(cand_v.size() == (size_t)(rows * cands) && cand_id.size() == cand_v.size() && nan.size() == (size_t)rows,
                    "LogitRows::row_of: candidate arrays ", cand_v.size(), " / ", cand_id.size(), " / ", nan.size(),
                    " for ", rows, " rows of ", cands);
        o.cand_v.assign(cand_v.begin() + r * cands, cand_v.begin() + (r + 1) * cands);
        o.cand_id.assign(cand_id.begin() + r * cands, cand_id.begin() + (r + 1) * cands);
        o.nan = {nan[(size_t)r]};
    }
    return o;
}

Top2 top2(const float *x, int64_t n) {
    FAF_CHECK(x != nullptr && n >= 1, "top2: ", n, " logits at ", (const void *)x, ", expected >= 1");
    Top2 t;
    t.best_v = x[0], t.second_v = -std::numeric_limits<float>::infinity(), t.nan = x[0] != x[0];
    auto consider = [&](int64_t i) {
        const float v = x[i];
        t.nan |= v != v;
        if (v > t.best_v) t.second_v = t.best_v, t.best_v = v, t.best = (int32_t)i;
        else if (v > t.second_v) t.second_v = v;
    };
    constexpr int64_t kBlock = 64;
    int64_t i = 1;
    for (; i < std::min<int64_t>(n, kBlock); ++i) consider(i);
    for (; i + kBlock <= n; i += kBlock) {
        const float thr = t.second_v;
        int hit = 0;
        for (int64_t j = 0; j < kBlock; ++j) hit |= (x[i + j] > thr) | (x[i + j] != x[i + j]);
        if (hit)
            for (int64_t j = 0; j < kBlock; ++j) consider(i + j);
    }
    for (; i < n; ++i) consider(i);
    return t;
}

int32_t Sampler::sample(const float *logits, size_t size, float *out_margin) {
    FAF_CHECK(logits != nullptr, "Sampler::sample: null logits");
    FAF_CHECK((int64_t)size >= n_valid_, "Sampler::sample: ", size, " logits, expected >= ", n_valid_);
    const int64_t n = n_valid_;
    logits = penalized_row(logits, pen_buf_);
    if (p_.temperature == 0) {
        const Top2 t = top2(logits, n);
        FAF_CHECK(!t.nan, "Sampler::sample: NaN logit(s) in the row of ", n);
        if (out_margin) *out_margin = (n > 1) ? (t.best_v - t.second_v) : std::numeric_limits<float>::infinity();
        return t.best;
    }
    // Candidates, sorted by logit descending; ties keep the lower id first (as a full sort would).
    const auto better = [](const std::pair<float, int32_t> &a, const std::pair<float, int32_t> &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    };
    const int64_t k = p_.top_k > 0 ? std::min<int64_t>(p_.top_k, n) : n;
    if (k == n) return sample_all(logits, out_margin);
    if (k > kSmallK) return sample_large_k(logits, k, out_margin);
    // Top-k in one pass over the row: the best max(k, 2) so far (2 for the margin), sorted. Once the list is full, a
    // logit enters only if it beats the last one - ids ascend, so an equal logit never does and the lower id stays
    // ahead. Replaces filling and partial-sorting all 248,320 candidates per row.
    const size_t m = (size_t)std::min<int64_t>(n, std::max<int64_t>(k, 2));
    cand_.clear();
    bool nan = false;
    auto consider = [&](int64_t i) {
        const float v = logits[i];
        if (cand_.size() == m) {
            if (!(v > cand_.back().first)) {
                nan |= v != v;
                return;
            }
            cand_.pop_back();
        } else if (v != v) {
            nan = true;
            return;
        }
        const std::pair<float, int32_t> c{v, (int32_t)i};
        cand_.insert(std::upper_bound(cand_.begin(), cand_.end(), c, better), c);
    };
    // Blocks of 64: a branch-free (vectorized) test whether anything in the block could enter - above the last
    // candidate, or NaN - and the element loop only for those blocks. Past the first few blocks almost none can.
    constexpr int64_t kBlock = 64;
    int64_t i = 0;
    for (; i < std::min<int64_t>(n, (int64_t)m); ++i) consider(i);  // fill the list first
    // The list can only be empty if every one of the leading m logits was NaN - the case the check after the
    // loops exists for. Read it here instead: cand_.back() below (and cand_[0] / [1]) would otherwise run on an
    // empty vector.
    FAF_CHECK(!cand_.empty(), "Sampler::sample: NaN logit(s) in the row of ", n, " (all ", m,
                " of the leading logits the candidate list starts from)");
    for (; i + kBlock <= n; i += kBlock) {
        const float thr = cand_.back().first;
        const float *b = logits + i;
        int hit = 0;
        for (int64_t j = 0; j < kBlock; ++j) hit |= (b[j] > thr) | (b[j] != b[j]);
        if (hit)
            for (int64_t j = 0; j < kBlock; ++j) consider(i + j);
    }
    for (; i < n; ++i) consider(i);
    FAF_CHECK(!nan, "Sampler::sample: NaN logit(s) in the row of ", n);
    if (out_margin) {
        *out_margin = (n > 1) ? (cand_[0].first - cand_[1].first) : std::numeric_limits<float>::infinity();
    }
    cand_.resize((size_t)k);
    return draw_from_candidates(k);
}

bool ban_tokens(LogitRows &l, int64_t r, const std::vector<int32_t> &ids) {
    FAF_CHECK(r >= 0 && r < l.rows, "ban_tokens: row ", r, " of ", l.rows);
    FAF_CHECK(!ids.empty(), "ban_tokens: no ids");
    const auto banned = [&](int32_t id) { return std::find(ids.begin(), ids.end(), id) != ids.end(); };
    if (l.cands == 0) {
        FAF_CHECK(l.full.size() == (size_t)(l.rows * l.row), "ban_tokens: ", l.full.size(), " floats for ", l.rows,
                    " rows of ", l.row);
        float *x = l.full.data() + r * l.row;
        // Only the best banned id can be the original argmax. Stop at the first logit that beats it
        // (a tie also wins to its left). Like max_element, keep a leading NaN and ignore later NaNs.
        int32_t best = -1;
        for (const int32_t id : ids) {
            FAF_CHECK(id >= 0 && id < l.row, "ban_tokens: id ", id, ", expected 0..", l.row - 1);
            if (!std::isnan(x[id]) && (best < 0 || x[id] > x[best] || (x[id] == x[best] && id < best)))
                best = id;
        }
        const bool top = std::isnan(x[0]) ? banned(0) :
            best >= 0 && std::none_of(x, x + best, [v = x[best]](float a) { return a >= v; }) &&
            std::none_of(x + best + 1, x + l.row, [v = x[best]](float a) { return a > v; });
        for (const int32_t id : ids) x[id] = -std::numeric_limits<float>::infinity();
        return top;
    }
    FAF_CHECK(l.cand_v.size() == (size_t)(l.rows * l.cands) && l.cand_id.size() == l.cand_v.size(),
                "ban_tokens: candidate arrays ", l.cand_v.size(), " / ", l.cand_id.size(), " for ", l.rows, " rows of ",
                l.cands);
    float *v = l.cand_v.data() + r * l.cands;
    int32_t *id = l.cand_id.data() + r * l.cands;
    const bool top = banned(id[0]);
    int64_t w = 0;
    for (int64_t i = 0; i < l.cands; ++i)
        if (!banned(id[i])) v[w] = v[i], id[w] = id[i], ++w;
    for (; w < l.cands; ++w) v[w] = -std::numeric_limits<float>::infinity(), id[w] = INT32_MAX;
    return top;
}

bool Sampler::takes_candidates() const {
    if (n_valid_ < kCandidates || p_.has_penalties()) return false;
    return p_.temperature == 0 || (p_.top_k >= 1 && p_.top_k <= kCandidates);
}

bool Sampler::shortlist_may_cover() const {
    if (p_.temperature <= 0) return false;
    if (p_.repetition_penalty < 1.0 || p_.presence_penalty < 0.0 || p_.frequency_penalty < 0.0) return false;
    return p_.min_p > 0.0 || (p_.top_k >= 1 && p_.top_k <= kShortlistSupport);
}

bool Sampler::shortlist_covers(const float *v, const int32_t *id, int64_t m, float preview_cutoff,
                               float preview_margin) const {
    if (!shortlist_may_cover() || m < 1) return false;
    const bool pen = p_.has_penalties() && !gen_counts_.empty();
    const bool has_u = std::isfinite(preview_cutoff) && preview_cutoff > -1e29f;
    const double u_out = has_u ? ((double)preview_cutoff + (double)preview_margin) : -1e30;

    // Collect valid post-penalty logits. Non-encouraging penalties (rep>=1, pres>=0, freq>=0) can only lower
    // logits (apply_penalty(v) <= v for all finite v), so any token outside the shortlist still has L'_j <= L_j <= u_out.
    // Keep room for up to 3 top tokens banned by engine guards (ban_tokens).
    constexpr int64_t kBanGuard = 3;
    std::vector<float> vals;
    vals.reserve((size_t)m);
    for (int64_t i = 0; i < m; ++i) {
        if (id[i] < 0 || id[i] >= n_valid_ || !(v[i] > -std::numeric_limits<float>::infinity())) continue;
        if (v[i] != v[i]) return false;  // NaN: let the full row report it
        vals.push_back(pen ? penalize(id[i], v[i]) : v[i]);
    }
    if (vals.empty()) return false;

    const int64_t need_ref = std::min<int64_t>((int64_t)vals.size(), kBanGuard + 1);
    const int64_t need_k = (p_.top_k > 0) ? (p_.top_k + kBanGuard) : 0;
    if (need_k > (int64_t)vals.size()) return false;  // fewer unbanned candidates possible than top_k

    const int64_t part = std::max<int64_t>(need_ref, need_k);
    if (part < (int64_t)vals.size()) {
        std::nth_element(vals.begin(), vals.begin() + part - 1, vals.end(), std::greater<float>());
        std::sort(vals.begin(), vals.begin() + part, std::greater<float>());
    } else {
        std::sort(vals.begin(), vals.end(), std::greater<float>());
    }

    const float ref = vals[(size_t)(need_ref - 1)];  // 4th-best post-penalty (or last if <4)
    if (!std::isfinite(ref)) return false;

    const bool has_minp = p_.min_p > 0.0;
    const double cut = has_minp ? ((double)ref + p_.temperature * (std::log(p_.min_p) - 1e-3)) : -1e30;
    const double kth = (p_.top_k > 0) ? (double)vals[(size_t)(need_k - 1)] : -1e30;

    // Strict '>' prevents tie-breaking mismatches with lower token IDs outside the shortlist.
    if (has_u) {
        if (p_.top_k > 0) {
            const double guard = has_minp ? std::max(kth, cut) : kth;
            if (!(guard > u_out)) return false;
        } else {
            if (!(cut > u_out)) return false;
        }
    }

    int64_t support = (int64_t)vals.size();
    if (has_minp) {
        support = 0;
        for (float x : vals)
            if ((double)x >= cut) ++support;
    }
    if (p_.top_k > 0) support = std::min<int64_t>(support, p_.top_k);
    return support <= kShortlistSupport;
}

float decode_thr24(int32_t thr24) {
    const uint32_t k = (static_cast<uint32_t>(thr24) << 8) | 0xFFu;
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
    float out = -1e30f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

bool cand_guard_covered(const SamplingParams &p, const float *v, const int32_t *id, int64_t m, int64_t n_valid,
                        float preview_cutoff, float preview_margin) {
    if (m < 1 || !v || !id) return false;
    if (!std::isfinite(preview_cutoff) || preview_cutoff <= -1e29f) return true;
    const float top0 = v[0];
    if (id[0] < 0 || id[0] >= n_valid || !std::isfinite(top0)) return false;
    double z_floor = (double)top0;
    if (p.temperature > 0.0 && p.top_k >= 1) {
        const int64_t idx = std::min<int64_t>(p.top_k, m) - 1;
        if (id[idx] < 0 || id[idx] >= n_valid || !std::isfinite(v[idx])) return false;
        z_floor = (double)v[idx];
        if (p.min_p > 0.0) {
            const double cut = (double)top0 + p.temperature * std::log(p.min_p);
            if (cut > z_floor) z_floor = cut;
        }
    }
    return (z_floor - (double)preview_cutoff) > (double)preview_margin;
}

Lm2SGuardStats &lm2s_guard_stats() {
    static Lm2SGuardStats s;
    return s;
}

bool shortlist_covers(const SamplingParams &p, const float *v, const int32_t *id, int64_t m, int64_t n_valid,
                      float preview_cutoff, float preview_margin) {
    if (p.temperature <= 0 || p.has_penalties() || m < 1) return false;
    if (p.min_p <= 0.0) return p.top_k >= 1 && p.top_k <= kShortlistSupport;
    // The best four finite logits (the 4th is the reference: up to three of the best may get banned).
    constexpr int kRef = 4;
    float best[kRef];
    std::fill(best, best + kRef, -std::numeric_limits<float>::infinity());
    for (int64_t i = 0; i < m; ++i) {
        if (id[i] < 0 || id[i] >= n_valid || !(v[i] > -std::numeric_limits<float>::infinity())) continue;
        if (v[i] != v[i]) return false;  // NaN: let the full row report it
        float x = v[i];
        for (int k = 0; k < kRef; ++k)
            if (x > best[k]) std::swap(x, best[k]);
    }
    const float ref = std::isfinite(best[kRef - 1]) ? best[kRef - 1] : best[0];
    if (!std::isfinite(ref)) return false;
    // Every token at or above ref + T ln(min_p) (with the candidate path's margin) can be drawn; count them.
    const double cut = (double)ref + p.temperature * (std::log(p.min_p) - 1e-3);
    // Reject if the Q4 preview cutoff sits too close to the min_p boundary (prevents preview tail misses).
    if (std::isfinite(preview_cutoff) && preview_cutoff > -1e29f && (double)preview_cutoff + preview_margin >= cut)
        return false;
    int64_t support = 0;
    for (int64_t i = 0; i < m; ++i)
        if (id[i] >= 0 && id[i] < n_valid && (double)v[i] >= cut) ++support;
    if (p.top_k > 0) support = std::min<int64_t>(support, p.top_k);
    return support <= kShortlistSupport;
}

int32_t Sampler::sample(const LogitRows &l, int64_t r, float *out_margin) {
    FAF_CHECK(r >= 0 && r < l.rows, "Sampler::sample: row ", r, " of ", l.rows);
    if (l.cands == 0) {
        FAF_CHECK(l.full.size() == (size_t)(l.rows * l.row), "Sampler::sample: ", l.full.size(), " floats for ",
                    l.rows, " rows of ", l.row);
        return sample(l.full.data() + r * l.row, (size_t)l.row, out_margin);
    }
    FAF_CHECK(l.cand_v.size() == (size_t)(l.rows * l.cands) && l.cand_id.size() == l.cand_v.size() &&
                    l.nan.size() == (size_t)l.rows,
                "Sampler::sample: candidate arrays ", l.cand_v.size(), " / ", l.cand_id.size(), " / ", l.nan.size(),
                " for ", l.rows, " rows of ", l.cands);
    if (l.shortlist) {  // an exact shortlist covering these params (checked by the backend): its truncated softmax
        FAF_CHECK(p_.temperature > 0, "Sampler::sample: shortlist rows for temperature ", p_.temperature);
        FAF_CHECK(!l.nan[(size_t)r], "Sampler::sample: NaN logit(s) in the row of ", n_valid_);
        const float *v = l.cand_v.data() + r * l.cands;
        const int32_t *id = l.cand_id.data() + r * l.cands;
        const bool pen = p_.has_penalties() && !gen_counts_.empty();
        if (out_margin) {
            float a = -std::numeric_limits<float>::infinity(), b = a;
            for (int64_t i = 0; i < l.cands; ++i)
                if (id[i] >= 0 && id[i] < n_valid_) {
                    const float x = pen ? penalize(id[i], v[i]) : v[i];
                    if (x > a) b = a, a = x;
                    else if (x > b) b = x;
                }
            *out_margin = a - b;
        }
        return draw_from(trunc_dist_from_cands(v, id, l.cands, p_.temperature, /*apply_pen=*/true));
    }
    return sample_candidates(l.cand_v.data() + r * l.cands, l.cand_id.data() + r * l.cands, l.cands, l.nan[(size_t)r] != 0,
                             out_margin);
}

int32_t Sampler::sample_candidates(const float *v, const int32_t *id, int64_t m, bool nan, float *out_margin) {
    FAF_CHECK(v != nullptr && id != nullptr, "Sampler::sample_candidates: null candidates");
    FAF_CHECK(takes_candidates(), "Sampler::sample_candidates: temperature ", p_.temperature, ", top_k ", p_.top_k,
                " need the whole row (candidates serve greedy or top_k 1..", kCandidates, ")");
    const int64_t n = n_valid_;
    FAF_CHECK(m >= std::min<int64_t>(n, kCandidates), "Sampler::sample_candidates: ", m, " candidates, expected >= ",
                std::min<int64_t>(n, kCandidates));
    // The full row's checks, in the same order: NaN anywhere in the row, then the top logit (draw_from_candidates).
    FAF_CHECK(!nan, "Sampler::sample: NaN logit(s) in the row of ", n);
    // Real candidates first, then (masked rows only) padding (-inf, INT32_MAX) to the end.
    bool padding = false;
    for (int64_t i = 0; i < std::min<int64_t>(m, kCandidates); ++i) {
        const bool pad = id[i] == INT32_MAX && v[i] == -std::numeric_limits<float>::infinity();
        FAF_CHECK(pad || (!padding && id[i] >= 0 && id[i] < n), "Sampler::sample_candidates: candidate ", i,
                    " has id ", id[i], " (value ", v[i], "), expected 0..", n - 1,
                    padding ? " - a real candidate after padding" : "");
        padding |= pad;
    }
    FAF_CHECK(id[0] != INT32_MAX, "Sampler::sample_candidates: the row has no candidate at all (every id masked)");
    if (p_.has_penalties() && !gen_counts_.empty()) {
        const auto better = [](const std::pair<float, int32_t> &a, const std::pair<float, int32_t> &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        };
        cand_.clear();
        cand_.reserve((size_t)m);
        for (int64_t i = 0; i < m; ++i) {
            if (id[i] == INT32_MAX && v[i] == -std::numeric_limits<float>::infinity()) break;
            cand_.emplace_back(penalize(id[i], v[i]), id[i]);
        }
        std::sort(cand_.begin(), cand_.end(), better);
        if (p_.temperature == 0) {
            if (out_margin) {
                const float second = cand_.size() > 1 ? cand_[1].first : -std::numeric_limits<float>::infinity();
                *out_margin = (n > 1) ? (cand_[0].first - second) : std::numeric_limits<float>::infinity();
            }
            return cand_[0].second;
        }
        const int64_t k = std::min<int64_t>(p_.top_k, std::min<int64_t>(n, (int64_t)cand_.size()));
        if (out_margin) {
            const float second = cand_.size() > 1 ? cand_[1].first : -std::numeric_limits<float>::infinity();
            *out_margin = (n > 1) ? (cand_[0].first - second) : std::numeric_limits<float>::infinity();
        }
        cand_.resize((size_t)k);
        return draw_from_candidates(k);
    }
    if (p_.temperature == 0) {
        if (out_margin) *out_margin = (n > 1) ? (v[0] - v[1]) : std::numeric_limits<float>::infinity();
        return id[0];
    }
    const int64_t k = std::min<int64_t>(p_.top_k, n);
    const size_t keep = (size_t)std::min<int64_t>(n, std::max<int64_t>(k, 2));  // as sample(): the margin needs 2
    cand_.resize(keep);
    for (size_t i = 0; i < keep; ++i) cand_[i] = {v[i], id[i]};
    if (out_margin) *out_margin = (n > 1) ? (cand_[0].first - cand_[1].first) : std::numeric_limits<float>::infinity();
    cand_.resize((size_t)k);
    return draw_from_candidates(k);
}

// Softmax at the temperature over cand_[0, k) (sorted), top-p, then the draw.
int32_t Sampler::draw_from_candidates(int64_t k) {
    FAF_CHECK(std::isfinite(cand_[0].first), "Sampler::sample: top logit is ", cand_[0].first);
    // Softmax at the temperature over the kept set.
    std::vector<double> prob((size_t)k);
    const double top = cand_[0].first / p_.temperature;
    double sum = 0;
    for (int64_t i = 0; i < k; ++i) {
        FAF_CHECK(!std::isnan(cand_[(size_t)i].first), "Sampler::sample: NaN logit for token ", cand_[(size_t)i].second);
        prob[(size_t)i] = std::exp(cand_[(size_t)i].first / p_.temperature - top);
        sum += prob[(size_t)i];
    }
    // Min-p: keep prefix whose probability relative to the top token (prob[0] == 1.0) is >= min_p.
    int64_t k_eff = k;
    if (p_.min_p > 0.0) {
        int64_t m_keep = 1;
        double m_sum = prob[0];
        for (int64_t i = 1; i < k; ++i) {
            if (prob[(size_t)i] < p_.min_p) break;
            m_sum += prob[(size_t)i];
            m_keep = i + 1;
        }
        k_eff = m_keep;
        sum = m_sum;
    }
    // Top-p: the smallest prefix whose probability reaches top_p (at least one token).
    int64_t keep = k_eff;
    if (p_.top_p < 1) {
        double acc = 0;
        for (int64_t i = 0; i < k_eff; ++i) {
            acc += prob[(size_t)i] / sum;
            if (acc >= p_.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double kept = 0;
    for (int64_t i = 0; i < keep; ++i) kept += prob[(size_t)i];
    const double r = std::uniform_real_distribution<double>(0, kept)(rng_);
    double acc = 0;
    for (int64_t i = 0; i < keep; ++i) {
        acc += prob[(size_t)i];
        if (r < acc) return cand_[(size_t)i].second;
    }
    return cand_[(size_t)(keep - 1)].second;
}

// A candidate row's top-k/top-p/min-p truncated distribution at `temp`: filters padding/out-of-vocab entries and
// sorts finite candidates descending (matching Sampler::sample) so guard(ban_tokens)/unsorted/padded rows stay exact.
// top_k 0 (or above the row) keeps every candidate: exact for a target p only when takes_candidates() (the callers'
// contract), and always a valid proposal q.
Sampler::TruncDist Sampler::trunc_dist_from_cands(const float *v, const int32_t *id, int64_t m, double temp,
                                                 bool apply_pen) const {
    FAF_CHECK(temp > 0, "Sampler::trunc_dist_from_cands: temperature ", temp, ", expected > 0");
    FAF_CHECK(v != nullptr && id != nullptr && m >= 1, "Sampler::trunc_dist_from_cands: ", m, " candidates");
    const int64_t n = n_valid_;
    const int64_t k = p_.top_k > 0 ? std::min<int64_t>(p_.top_k, n) : n;

    const bool do_pen = apply_pen && p_.has_penalties() && !gen_counts_.empty();
    std::vector<std::pair<float, int32_t>> valid;
    valid.reserve((size_t)m);
    for (int64_t i = 0; i < m; ++i) {
        FAF_CHECK(!std::isnan(v[i]), "Sampler::trunc_dist_from_cands: NaN logit for token ", id[i]);
        if (id[i] == INT32_MAX && v[i] == -std::numeric_limits<float>::infinity()) continue;
        if (id[i] < 0 || id[i] >= n) continue;
        if (v[i] == -std::numeric_limits<float>::infinity()) continue;
        FAF_CHECK(std::isfinite(v[i]), "Sampler::trunc_dist_from_cands: non-finite logit ", v[i], " for token ",
                    id[i]);
        valid.emplace_back(do_pen ? penalize(id[i], v[i]) : v[i], id[i]);
    }
    FAF_CHECK(!valid.empty(), "Sampler::trunc_dist_from_cands: no valid candidates");
    // As in trunc_dist_row, a logit prefilter first: min_p keeps only a few of a shortlist row's 1.5-2K candidates.
    if (p_.min_p > 0.0) {
        float top = valid[0].first;
        for (const auto &c : valid) top = std::max(top, c.first);
        const double lo = (double)top - temp * (1e-3 - std::log(p_.min_p));
        std::erase_if(valid, [lo](const auto &c) { return (double)c.first < lo; });
    }

    const auto better = [](const std::pair<float, int32_t> &a, const std::pair<float, int32_t> &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    };
    std::sort(valid.begin(), valid.end(), better);
    if (valid.size() > (size_t)k) valid.resize((size_t)k);

    const int64_t keep_in = (int64_t)valid.size();
    std::vector<double> prob((size_t)keep_in);
    const double top = (double)valid[0].first / temp;
    double sum = 0;
    for (int64_t i = 0; i < keep_in; ++i) {
        prob[(size_t)i] = std::exp((double)valid[(size_t)i].first / temp - top);
        sum += prob[(size_t)i];
    }
    FAF_CHECK(sum > 0, "Sampler::trunc_dist_from_cands: every candidate underflowed at temperature ", temp);
    int64_t k_eff = keep_in;
    if (p_.min_p > 0.0) {
        int64_t m_keep = 1;
        double m_sum = prob[0];
        for (int64_t i = 1; i < keep_in; ++i) {
            if (prob[(size_t)i] < p_.min_p) break;
            m_sum += prob[(size_t)i];
            m_keep = i + 1;
        }
        k_eff = m_keep;
        sum = m_sum;
    }
    int64_t keep = k_eff;
    if (p_.top_p < 1) {
        double acc = 0;
        for (int64_t i = 0; i < k_eff; ++i) {
            acc += prob[(size_t)i] / sum;
            if (acc >= p_.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double kept = 0;
    for (int64_t i = 0; i < keep; ++i) kept += prob[(size_t)i];
    TruncDist d;
    d.id.resize((size_t)keep);
    d.p.resize((size_t)keep);
    for (int64_t i = 0; i < keep; ++i) {
        d.id[(size_t)i] = valid[(size_t)i].second;
        d.p[(size_t)i] = prob[(size_t)i] / kept;
    }
    return d;
}

int32_t Sampler::sample_draft_cands(const float *v, const int32_t *id, int64_t m, bool nan, double temp,
                                     TruncDist *q) {
    FAF_CHECK(v != nullptr && id != nullptr && q != nullptr, "Sampler::sample_draft_cands: null argument");
    FAF_CHECK(temp > 0, "Sampler::sample_draft_cands: draft temperature ", temp, ", expected > 0");
    const int64_t n = n_valid_;
    FAF_CHECK(m >= std::min<int64_t>(n, kCandidates), "Sampler::sample_draft_cands: ", m, " candidates, expected >= ",
                std::min<int64_t>(n, kCandidates));
    FAF_CHECK(!nan, "Sampler::sample_draft_cands: NaN logit(s) in the row of ", n);
    TruncDist d = trunc_dist_from_cands(v, id, m, temp, /*apply_pen=*/false);
    *q = std::move(d);
    const double u = std::uniform_real_distribution<double>(0, 1)(rng_);
    double acc = 0;
    size_t last_pos = 0;
    for (size_t i = 0; i < q->p.size(); ++i) {
        if (q->p[i] > 0.0) last_pos = i;
        acc += q->p[i];
        if (u < acc) return q->id[i];
    }
    return q->id[last_pos];
}

namespace {

double trunc_prob_of(const Sampler::TruncDist &dist, int32_t tok) {
    for (size_t i = 0; i < dist.id.size(); ++i) {
        if (dist.id[i] == tok) return dist.p[i];
    }
    return 0.0;
}

}  // namespace

int32_t Sampler::verify_leviathan(const LogitRows &l, int64_t r, int32_t d, const TruncDist &q, TruncDist *out_p) {
    FAF_CHECK(p_.temperature > 0, "Sampler::verify_leviathan: temperature ", p_.temperature, ", expected > 0");
    FAF_CHECK(r >= 0 && r < l.rows, "Sampler::verify_leviathan: row ", r, " of ", l.rows);
    TruncDist p;
    if (l.cands == 0) {  // a full row: p over every token, any top_k / top_p / min_p / penalties
        FAF_CHECK(l.full.size() == (size_t)(l.rows * l.row) && l.row >= n_valid_, "Sampler::verify_leviathan: ",
                    l.full.size(), " floats for ", l.rows, " rows of ", l.row, " (n_valid ", n_valid_, ")");
        p = trunc_dist_row(penalized_row(l.full.data() + r * l.row, pen_buf_));
    } else {
        // Candidate rows hold all of p only when the params cut it to them (top_k 1..20, no penalties); every other
        // request verifies on full rows (Engine asks for them whenever takes_candidates() is false).
        FAF_CHECK(takes_candidates() || l.shortlist, "Sampler::verify_leviathan: candidate rows for top_k ", p_.top_k,
                    " (penalties ", p_.has_penalties() ? "on" : "off", ") - those params need full rows");
        FAF_CHECK(l.cand_v.size() == (size_t)(l.rows * l.cands) && l.cand_id.size() == l.cand_v.size() &&
                        l.nan.size() == (size_t)l.rows,
                    "Sampler::verify_leviathan: candidate arrays ", l.cand_v.size(), " / ", l.cand_id.size(), " / ",
                    l.nan.size(), " for ", l.rows, " rows of ", l.cands);
        FAF_CHECK(!l.nan[(size_t)r], "Sampler::verify_leviathan: NaN logit(s) in row ", r);
        p = trunc_dist_from_cands(l.cand_v.data() + r * l.cands, l.cand_id.data() + r * l.cands, l.cands,
                                  p_.temperature);
    }
    if (out_p) *out_p = p;
    const double pd = trunc_prob_of(p, d), qd = trunc_prob_of(q, d);
    FAF_CHECK(qd > 0, "Sampler::verify_leviathan: draft token ", d, " has q = 0 (outside the proposal's support)");
    if (pd >= qd || std::uniform_real_distribution<double>(0, 1)(rng_) < pd / qd) return d;
    // Rejected: draw from norm(max(0, p - q)). q's ids outside p's support carry no residual mass (p = 0 there), so
    // iterating p's support is exact. A zero residual (numerically) means p and q agreed to the last bit: draw p.
    std::vector<double> res(p.id.size());
    double sum = 0;
    size_t last_res_pos = 0;
    for (size_t i = 0; i < p.id.size(); ++i) {
        res[i] = std::max(0.0, p.p[i] - trunc_prob_of(q, p.id[i]));
        if (res[i] > 0.0) last_res_pos = i;
        sum += res[i];
    }
    if (sum <= 1e-15) {
        const double u = std::uniform_real_distribution<double>(0, 1)(rng_);
        double acc = 0;
        size_t last_p_pos = 0;
        for (size_t i = 0; i < p.id.size(); ++i) {
            if (p.p[i] > 0.0) last_p_pos = i;
            acc += p.p[i];
            if (u < acc) return p.id[i];
        }
        return p.id[last_p_pos];
    }
    const double u = std::uniform_real_distribution<double>(0, sum)(rng_);
    double acc = 0;
    for (size_t i = 0; i < p.id.size(); ++i) {
        acc += res[i];
        if (u < acc) return p.id[i];
    }
    return p.id[last_res_pos];
}

float Sampler::draft_entropy_confidence(const float *v, const int32_t *id, int64_t m, bool nan) const {
    if (nan) return 0.0f;
    FAF_CHECK(v != nullptr && id != nullptr, "Sampler::draft_entropy_confidence: null argument");
    FAF_CHECK(p_.temperature > 0.0, "Sampler::draft_entropy_confidence: requires temperature > 0");
    if (p_.top_k == 1 || n_valid_ <= 1) return 1.0f;
    const TruncDist q = trunc_dist_from_cands(v, id, m, p_.temperature, /*apply_pen=*/false);
    double H = 0.0;
    for (double pr : q.p) {
        if (pr > 0.0) H -= pr * std::log(pr);
    }
    return static_cast<float>(std::clamp(std::exp(-H), 0.0, 1.0));
}

double Sampler::overlap_with_draft_at_temp(const TruncDist &p, const float *draft_v, const int32_t *draft_id,
                                           int64_t draft_m, double draft_temp) const {
    if (draft_temp <= 0.0 || p.id.empty() || !draft_v || !draft_id) return 0.0;
    const TruncDist q = trunc_dist_from_cands(draft_v, draft_id, draft_m, draft_temp, /*apply_pen=*/false);
    double ov = 0.0;
    for (size_t i = 0; i < p.id.size(); ++i) {
        const double qi = trunc_prob_of(q, p.id[i]);
        if (qi > 0.0) ov += std::min(p.p[i], qi);
    }
    return ov;
}

// Above kSmallK, partition up to 2k candidates at a time. The kth logit is a lower bound on
// the final cutoff. Later ids lose ties, so only strictly better logits can enter.
int32_t Sampler::sample_large_k(const float *logits, int64_t k, float *out_margin) {
    const int64_t n = n_valid_;
    const auto better = [](const std::pair<float, int32_t> &a, const std::pair<float, int32_t> &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    };
    const int64_t batch = std::min(n, 2 * k);
    cand_.resize((size_t)batch);
    bool nan = false;
    for (int64_t i = 0; i < batch; ++i) {
        nan |= logits[i] != logits[i];
        cand_[(size_t)i] = {logits[i], (int32_t)i};
    }
    FAF_CHECK(!nan, "Sampler::sample: NaN logit(s) in the row of ", n);
    auto trim = [&] {
        std::nth_element(cand_.begin(), cand_.begin() + k - 1, cand_.end(), better);
        cand_.resize((size_t)k);
    };
    trim();
    auto consider = [&](int64_t i) {
        const float v = logits[i];
        nan |= v != v;
        if (!(v > cand_[(size_t)k - 1].first)) return;
        cand_.emplace_back(v, (int32_t)i);
        if (cand_.size() == (size_t)batch) trim();
    };
    constexpr int64_t kBlock = 64;
    int64_t i = batch;
    for (; i + kBlock <= n; i += kBlock) {
        const float thr = cand_[(size_t)k - 1].first;
        int hit = 0;
        for (int64_t j = 0; j < kBlock; ++j) hit |= (logits[i + j] > thr) | (logits[i + j] != logits[i + j]);
        if (hit)
            for (int64_t j = 0; j < kBlock; ++j) consider(i + j);
    }
    for (; i < n; ++i) consider(i);
    FAF_CHECK(!nan, "Sampler::sample: NaN logit(s) in the row of ", n);
    if (cand_.size() > (size_t)k) trim();
    std::sort(cand_.begin(), cand_.end(), better);
    if (out_margin) *out_margin = cand_[0].first - cand_[1].first;  // k > kSmallK >= 2
    return draw_from_candidates(k);
}

// The truncated distribution over a full row: the tokens that can carry probability (min_p cuts below min_p x the top
// exactly; otherwise everything within kTailNats of the top), the best top_k of them, then min-p, then the top-p
// prefix - the order draw_from_candidates applies them in. Only the steps that need it sort: top_k off with top_p 1
// keeps the scan's id order (a draw's distribution does not depend on it).
Sampler::TruncDist Sampler::trunc_dist_row(const float *x) const {
    const int64_t n = n_valid_;
    const double T = p_.temperature;
    FAF_CHECK(x != nullptr && T > 0, "Sampler::trunc_dist_row: temperature ", T, ", expected > 0");
    float top = -std::numeric_limits<float>::infinity();
    bool nan = false;
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        nan |= v != v;
        top = v > top ? v : top;
    }
    FAF_CHECK(!nan, "Sampler::sample: NaN logit(s) in the row of ", n);
    FAF_CHECK(std::isfinite(top), "Sampler::sample: top logit is ", top);
    // A logit prefilter with a margin; min_p is then checked on the probability itself, as the candidate path does.
    double nats = kTailNats;
    if (p_.min_p > 0.0) nats = std::min(nats, -std::log(p_.min_p));
    const double lo = (double)top - T * (nats + 1e-3);
    std::vector<std::pair<float, int32_t>> c;
    for (int64_t i = 0; i < n; ++i)
        if ((double)x[i] >= lo) c.emplace_back(x[i], (int32_t)i);
    const auto better = [](const std::pair<float, int32_t> &a, const std::pair<float, int32_t> &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    };
    if (p_.top_k > 0 && (size_t)p_.top_k < c.size()) {
        std::partial_sort(c.begin(), c.begin() + p_.top_k, c.end(), better);
        c.resize((size_t)p_.top_k);
    } else if (p_.top_k > 0 || p_.top_p < 1) {
        std::sort(c.begin(), c.end(), better);
    }
    const double t_top = (double)top / T;
    TruncDist d;
    d.id.reserve(c.size());
    d.p.reserve(c.size());
    double sum = 0;
    for (const auto &[v, id] : c) {
        const double pr = std::exp((double)v / T - t_top);  // relative to the top token (1.0)
        if (p_.min_p > 0.0 && pr < p_.min_p) continue;
        d.id.push_back(id);
        d.p.push_back(pr);
        sum += pr;
    }
    FAF_CHECK(!d.id.empty() && sum > 0, "Sampler::trunc_dist_row: no token left at temperature ", T);
    if (p_.top_p < 1) {  // sorted here: the smallest prefix reaching top_p (at least one token)
        double acc = 0;
        size_t keep = d.p.size();
        for (size_t i = 0; i < d.p.size(); ++i) {
            acc += d.p[i] / sum;
            if (acc >= p_.top_p) {
                keep = i + 1;
                break;
            }
        }
        d.id.resize(keep), d.p.resize(keep);
        sum = 0;
        for (double pr : d.p) sum += pr;
    }
    for (double &pr : d.p) pr /= sum;
    return d;
}

int32_t Sampler::draw_from(const TruncDist &d) {
    const double u = std::uniform_real_distribution<double>(0, 1)(rng_);
    double acc = 0;
    size_t last = 0;
    for (size_t i = 0; i < d.p.size(); ++i) {
        if (d.p[i] > 0.0) last = i;
        acc += d.p[i];
        if (u < acc) return d.id[i];
    }
    return d.id[last];
}

// top_k off: the full row's truncated distribution (trunc_dist_row - the same one verify_leviathan checks drafts
// against), then one draw. Only tokens near the top are exponentiated: a peaked row touches a handful of the 248,320.
int32_t Sampler::sample_all(const float *logits, float *out_margin) {
    const int64_t n = n_valid_;
    if (out_margin) {
        const Top2 t = top2(logits, n);
        *out_margin = (n > 1) ? (t.best_v - t.second_v) : std::numeric_limits<float>::infinity();
    }
    return draw_from(trunc_dist_row(logits));
}

TokenLogprob Sampler::compute_logprob(const LogitRows &l, int64_t r, int32_t chosen_id, int top_k) {
    return compute_logprob_impl(l, r, chosen_id, top_k, pen_buf_);
}

TokenLogprob Sampler::compute_logprob(const LogitRows &l, int64_t r, int32_t chosen_id, int top_k) const {
    std::vector<float> scratch;
    return compute_logprob_impl(l, r, chosen_id, top_k, scratch);
}

TokenLogprob Sampler::compute_logprob_impl(const LogitRows &l, int64_t r, int32_t chosen_id, int top_k,
                                         std::vector<float> &scratch) const {
    FAF_CHECK(l.cands == 0, "Sampler::compute_logprob: requires full logits row");
    FAF_CHECK(r >= 0 && r < l.rows, "Sampler::compute_logprob: row ", r, " of ", l.rows);
    FAF_CHECK(l.full.size() == (size_t)(l.rows * l.row), "Sampler::compute_logprob: ", l.full.size(),
                " floats for ", l.rows, " rows of ", l.row);
    const int64_t n = n_valid_;
    FAF_CHECK(l.row >= n, "Sampler::compute_logprob: row width ", l.row, ", expected >= ", n);
    FAF_CHECK(chosen_id >= 0 && chosen_id < n, "Sampler::compute_logprob: chosen_id ", chosen_id,
                " out of range [0, ", n, ")");
    // Apply history once, before the max, log-sum-exp and optional top-logprobs scans.
    const float *logits = penalized_row(l.full.data() + r * l.row, scratch);
    const Top2 t = top2(logits, n);
    FAF_CHECK(!t.nan, "Sampler::compute_logprob: NaN logit(s) in row ", r);
    const float max_v = t.best_v;
    FAF_CHECK(std::isfinite(max_v), "Sampler::compute_logprob: non-finite max logit ", max_v);

    double sum_exp = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > -std::numeric_limits<float>::infinity()) sum_exp += std::exp((double)v - (double)max_v);
    }
    const double lse = (double)max_v + std::log(sum_exp);

    TokenLogprob out;
    out.id = chosen_id;
    const float v_chosen = logits[chosen_id];
    out.logprob = !std::isfinite(v_chosen) ? -1e30f : (float)((double)v_chosen - lse);
    if (!std::isfinite(out.logprob)) out.logprob = -1e30f;

    if (top_k > 0) {
        const size_t m = (size_t)std::min<int64_t>(top_k, n);
        const auto better = [](const std::pair<float, int32_t> &a, const std::pair<float, int32_t> &b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        };
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(m);
        for (int64_t i = 0; i < n; ++i) {
            const float v = logits[i];
            if (!std::isfinite(v)) continue;
            if (top.size() == m) {
                if (!(v > top.back().first)) continue;
                top.pop_back();
            }
            const std::pair<float, int32_t> c{v, (int32_t)i};
            top.insert(std::upper_bound(top.begin(), top.end(), c, better), c);
        }
        out.top.reserve(top.size());
        for (const auto &[v, tid] : top) {
            float lp = (float)((double)v - lse);
            if (!std::isfinite(lp)) lp = -1e30f;
            out.top.push_back(TokenLogprobEntry{tid, lp});
        }
    }
    return out;
}

}  // namespace faf
