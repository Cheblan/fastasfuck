#include "serve/mistral5_backend.hpp"

#include "common/check.hpp"
#include "serve/qwen_session_backend.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>

namespace faf {

Mistral5Backend::Mistral5Backend(const Mistral5Model &model, int64_t capacity, int64_t chunk, bool use_mtp,
                                 int64_t n_seqs, int64_t pool_capacity, bool kv_q8)
    : model_(model), n_seqs_(n_seqs), mtp_(use_mtp && model.has_mtp()) {
    session_ = std::make_unique<Mistral5Session>(model_, capacity, chunk, n_seqs_, mtp_, pool_capacity, kv_q8);
    snapshots_.resize(static_cast<size_t>(n_seqs_));
    snap_valid_.resize(static_cast<size_t>(n_seqs_));
    for (int64_t s = 0; s < n_seqs_; ++s) {
        snapshots_[static_cast<size_t>(s)].reserve(4);
        snap_valid_[static_cast<size_t>(s)].assign(4, false);
        for (int i = 0; i < 4; ++i) {
            snapshots_[static_cast<size_t>(s)].push_back(session_->make_snapshot(static_cast<int>(s)));
        }
    }
}

void Mistral5Backend::set_ablit(const AblitSpec &spec) {
    ablit_ = spec;
    session_->set_ablit(*ablit_);
}

void Mistral5Backend::clear_ablit() {
    ablit_.reset();
    session_->clear_ablit();
}

void Mistral5Backend::reset() {
    session_->reset_all();
    for (auto &sv : snap_valid_) std::fill(sv.begin(), sv.end(), false);
}

void Mistral5Backend::reset(int seq) {
    check_seq(seq, "reset");
    session_->reset(seq);
    auto &sv = snap_valid_[static_cast<size_t>(seq)];
    std::fill(sv.begin(), sv.end(), false);
}

void Mistral5Backend::prepare_candidates(int64_t n_valid, const LogitMasks *masks, int64_t n_logits, bool shortlist) {
    const bool bits = masks != nullptr && masks->has_bits();
    std::vector<kernels::LogitBiasEntry> bias;
    if (masks != nullptr && masks->has_bias()) {
        const LogitBias &b = *masks->bias;
        bias.reserve(b.id.size());
        for (size_t i = 0; i < b.id.size(); ++i) {
            bias.push_back({0, static_cast<int32_t>(n_logits), b.id[i], b.v[i]});
        }
    }
    session_->want_candidates(n_valid, bits ? masks->bits.data() : nullptr, bits ? masks->rows : 0,
                              bits ? masks->words : 0, bias.empty() ? nullptr : bias.data(),
                              static_cast<int64_t>(bias.size()), shortlist);
}

bool Mistral5Backend::shortlist_rows(const SamplingParams &p, int64_t at, int64_t rows, int64_t n_valid,
                                     LogitRows &out, const Sampler *sampler) const {
    const auto &c = session_->candidates();
    if (c.sl_cap == 0) return false;  // the forward took the full-row head (masks, bias, FP32)
    const int64_t cap = c.sl_cap;
    FAF_CHECK(at >= 0 && at + rows <= c.rows && c.sl_cnt.size() == static_cast<size_t>(c.rows) &&
                    c.sl_v.size() == static_cast<size_t>(c.rows * cap),
                "Mistral5Backend: shortlist rows [", at, ", ", at + rows, ") of ", c.rows);
    out = LogitRows{};
    out.rows = rows, out.row = logits_row(), out.cands = cap, out.shortlist = true;
    out.cand_v.assign(static_cast<size_t>(rows * cap), -std::numeric_limits<float>::infinity());
    out.cand_id.assign(static_cast<size_t>(rows * cap), INT32_MAX);
    out.nan.assign(static_cast<size_t>(rows), 0);
    out.row_uncovered.assign(static_cast<size_t>(rows), 0);
    bool all_ok = true;
    auto &gs = lm2s_guard_stats();
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t src = at + r;
        const int64_t n = std::min<int64_t>(c.sl_cnt[static_cast<size_t>(src)], cap);
        std::copy_n(c.sl_v.begin() + src * cap, n, out.cand_v.begin() + r * cap);
        std::copy_n(c.sl_id.begin() + src * cap, n, out.cand_id.begin() + r * cap);
        float preview_cutoff = -1e30f;
        if (static_cast<size_t>(src) < c.sl_thr24.size())
            preview_cutoff = decode_thr24(c.sl_thr24[static_cast<size_t>(src)]);
        const float preview_margin =
            (c.sl_has_guard && static_cast<size_t>(src) < c.sl_x_perp.size())
                ? (c.sl_guard_m0 + c.sl_guard_kappa * c.sl_x_perp[static_cast<size_t>(src)])
                : 2.0f;
        gs.rows_checked.fetch_add(1, std::memory_order_relaxed);
        const bool ok =
            (c.nan[static_cast<size_t>(src)] == 0) &&
            (sampler ? sampler->shortlist_covers(out.cand_v.data() + r * cap, out.cand_id.data() + r * cap, cap,
                                                 preview_cutoff, preview_margin)
                     : shortlist_covers(p, out.cand_v.data() + r * cap, out.cand_id.data() + r * cap, cap, n_valid,
                                        preview_cutoff, preview_margin));
        if (!ok) {
            gs.rows_uncovered.fetch_add(1, std::memory_order_relaxed);
            out.row_uncovered[static_cast<size_t>(r)] = 1;
            all_ok = false;
        }
    }
    return all_ok;
}

namespace {

// FAF_SHORTLIST_AUDIT=1: every shortlist answer is checked against the full row - a token the request could draw
// (at or above the top + T ln(min_p), or in the top_k) missing from the shortlist is a recall miss. Diagnostic only.
bool shortlist_audit_on() {
    static const bool on = [] {
        const char *e = std::getenv("FAF_SHORTLIST_AUDIT");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

void shortlist_audit(const LogitRows &sl, const std::vector<float> &full, int64_t at, int64_t vocab,
                     const SamplingParams &p, int64_t n_valid) {
    static std::atomic<int64_t> rows_seen{0}, rows_missed{0}, tokens_missed{0};
    bool any_miss = false;
    for (int64_t r = 0; r < sl.rows; ++r) {
        const float *x = full.data() + (at + r) * vocab;
        float top = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < n_valid; ++i) top = std::max(top, x[i]);
        std::vector<int32_t> have(sl.cand_id.begin() + r * sl.cands, sl.cand_id.begin() + (r + 1) * sl.cands);
        std::sort(have.begin(), have.end());
        std::vector<int32_t> need;  // what the request can draw from the full row
        if (p.min_p > 0) {
            const double cut = (double)top + p.temperature * std::log(p.min_p);
            for (int64_t i = 0; i < n_valid; ++i)
                if ((double)x[i] >= cut) need.push_back((int32_t)i);
        }
        if (p.top_k > 0) {
            std::vector<int32_t> ord(static_cast<size_t>(n_valid));
            for (int64_t i = 0; i < n_valid; ++i) ord[static_cast<size_t>(i)] = (int32_t)i;
            const int64_t k = std::min<int64_t>(p.top_k, n_valid);
            std::partial_sort(ord.begin(), ord.begin() + k, ord.end(),
                              [&](int32_t a, int32_t b) { return x[a] != x[b] ? x[a] > x[b] : a < b; });
            ord.resize(static_cast<size_t>(k));
            if (p.min_p > 0) {  // both: the intersection
                std::sort(ord.begin(), ord.end());
                std::vector<int32_t> both;
                std::set_intersection(need.begin(), need.end(), ord.begin(), ord.end(), std::back_inserter(both));
                need.swap(both);
            } else {
                need.swap(ord);
            }
        }
        int64_t miss = 0;
        for (int32_t i : need)
            if (!std::binary_search(have.begin(), have.end(), i)) ++miss;
        ++rows_seen;
        if (miss) ++rows_missed, tokens_missed += miss;
        any_miss |= miss > 0;
    }
    const int64_t seen = rows_seen.load();
    if (any_miss || seen % 512 < (int64_t)sl.rows)
        std::fprintf(stderr, "[shortlist-audit] rows %lld, rows with a miss %lld, tokens missed %lld\n",
                     (long long)seen, (long long)rows_missed.load(), (long long)tokens_missed.load());
}

}  // namespace

LogitRows Mistral5Backend::shortlist_or_full(const LogitMasks &masks, int64_t at, int64_t rows, int64_t n_valid,
                                             std::vector<float> &full) {
    const SamplingParams &p = *masks.shortlist;
    LogitRows l;
    const bool all_ok = shortlist_rows(p, at, rows, n_valid, l, masks.shortlist_sampler);
    if (l.cands > 0) {
        if (all_ok) {
            if (shortlist_audit_on()) {
                if (full.empty()) full = session_->last_full_logits();
                shortlist_audit(l, full, at, logits_row(), p, n_valid);
            }
            return l;
        }
        if (rows > 1 && full.empty()) {
            // Lazy per-row fallback: only rows actually reached during speculative verify invoke full Q8.
            const LogitMasks masks_copy = masks;
            const int64_t row_w = logits_row();
            l.fallback_row = [this, at, masks_copy, row_w](int64_t r) {
                lm2s_guard_stats().rows_fallback.fetch_add(1, std::memory_order_relaxed);
                LogitRows f;
                f.rows = 1, f.row = row_w;
                f.full = session_->last_full_logits_slice(at + r, 1);
                apply_masks(f, masks_copy.slice_row(r));
                return f;
            };
            return l;
        }
    }
    lm2s_guard_stats().rows_fallback.fetch_add(static_cast<uint64_t>(rows), std::memory_order_relaxed);
    LogitRows f;
    f.rows = rows, f.row = logits_row();
    if (!full.empty()) {
        f.full.assign(full.begin() + at * f.row, full.begin() + (at + rows) * f.row);
    } else {
        // Compute only the failing slice [at, at+rows) instead of all verify rows.
        f.full = session_->last_full_logits_slice(at, rows);
    }
    apply_masks(f, masks);
    return f;
}

LogitRows Mistral5Backend::candidate_rows(int64_t rows, int64_t at, int64_t n_valid, const LogitMasks *masks) {
    const auto &c = session_->candidates();
    constexpr int64_t K = kernels::kLogitCands;
    FAF_CHECK(at >= 0 && at + rows <= c.rows && c.cand.size() == static_cast<size_t>(c.rows * K) &&
                  c.nan.size() == static_cast<size_t>(c.rows),
              "Mistral5Backend: candidate row mismatch");
    LogitRows l;
    l.rows = rows;
    l.row = logits_row();
    l.cands = K;
    l.cand_v.resize(static_cast<size_t>(rows * K));
    l.cand_id.resize(static_cast<size_t>(rows * K));
    l.nan.resize(static_cast<size_t>(rows));
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t src = at + r;
        for (int64_t k = 0; k < K; ++k) {
            l.cand_v[static_cast<size_t>(r * K + k)] = c.cand[static_cast<size_t>(src * K + k)].v;
            l.cand_id[static_cast<size_t>(r * K + k)] = c.cand[static_cast<size_t>(src * K + k)].id;
        }
        l.nan[static_cast<size_t>(r)] = c.nan[static_cast<size_t>(src)] != 0;
    }
    if (masks && masks->cand_guard && c.sl_has_guard) {
        auto &gs = lm2s_guard_stats();
        l.row_uncovered.assign(static_cast<size_t>(rows), 0);
        bool any_bad = false;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t src = at + r;
            const float thr =
                (static_cast<size_t>(src) < c.sl_thr24.size()) ? decode_thr24(c.sl_thr24[static_cast<size_t>(src)]) : -1e30f;
            const float xp = (static_cast<size_t>(src) < c.sl_x_perp.size()) ? c.sl_x_perp[static_cast<size_t>(src)] : 0.0f;
            const float margin = c.sl_guard_m0 + c.sl_guard_kappa * xp;
            gs.rows_checked.fetch_add(1, std::memory_order_relaxed);
            const bool ok = (l.nan[static_cast<size_t>(r)] == 0) &&
                            cand_guard_covered(*masks->cand_guard, l.cand_v.data() + r * K, l.cand_id.data() + r * K,
                                               K, n_valid > 0 ? n_valid : l.row, thr, margin);
            if (!ok) {
                gs.rows_uncovered.fetch_add(1, std::memory_order_relaxed);
                l.row_uncovered[static_cast<size_t>(r)] = 1;
                any_bad = true;
            }
        }
        if (any_bad) {
            if (rows == 1) {
                gs.rows_fallback.fetch_add(1, std::memory_order_relaxed);
                LogitRows f;
                f.rows = 1, f.row = l.row;
                f.full = session_->last_full_logits_slice(at, 1);
                apply_masks(f, *masks);
                return f;
            }
            const LogitMasks masks_copy = *masks;
            const int64_t row_w = l.row;
            l.fallback_row = [this, at, masks_copy, row_w](int64_t r) {
                lm2s_guard_stats().rows_fallback.fetch_add(1, std::memory_order_relaxed);
                LogitRows f;
                f.rows = 1, f.row = row_w;
                f.full = session_->last_full_logits_slice(at + r, 1);
                apply_masks(f, masks_copy.slice_row(r));
                return f;
            };
        }
    }
    return l;
}

LogitRows Mistral5Backend::forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool cands,
                                        int64_t n_valid, const LogitMasks *masks) {
    check_seq(seq, "forward_rows");
    if (masks != nullptr) masks->check(n_logits, logits_row(), "Mistral5Backend::forward_rows");
    if (!cands || n_logits == 0) {
        LogitRows l = LogitRows::from_full(session_->forward(ids, n_logits, seq), logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    const bool sl = masks != nullptr && masks->shortlist != nullptr;
    prepare_candidates(n_valid, masks, n_logits, sl);
    session_->forward(ids, n_logits, seq);
    if (sl) {
        std::vector<float> full;
        return shortlist_or_full(*masks, 0, n_logits, n_valid, full);
    }
    return candidate_rows(n_logits, 0, n_valid, masks);
}

LogitRows Mistral5Backend::forward_image_prefill(int seq, const std::vector<int32_t> &ids, const PrefillImage &image,
                                                 const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                                 int64_t n_valid, const LogitMasks *masks) {
    (void)pos3;
    check_seq(seq, "forward_image_prefill");
    FAF_CHECK(model_.has_vision(), "Mistral5Backend::forward_image_prefill: loaded without vision.faf");
    if (masks != nullptr) masks->check(n_logits, logits_row(), "Mistral5Backend::forward_image_prefill");
    FAF_CHECK(!image.prefill.pixel_values.empty(),
                "Mistral5Backend::forward_image_prefill: empty pixel_values at row ", image.row_start);
    ImageInput in;
    in.pixel_values = image.prefill.pixel_values;
    in.grid_t = image.prefill.grid_t;
    in.grid_h = image.prefill.grid_h;
    in.grid_w = image.prefill.grid_w;
    if (!cands || n_logits == 0 || (masks != nullptr && masks->shortlist != nullptr)) {  // one row: full is fine
        LogitRows l = LogitRows::from_full(session_->forward_image(ids, in, n_logits, seq), logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    prepare_candidates(n_valid, masks, n_logits);
    session_->forward_image(ids, in, n_logits, seq);
    return candidate_rows(n_logits);
}

BackendStats Mistral5Backend::backend_stats() const {
    BackendStats s;
    const auto vs = session_->vision_stats();
    s.vision_images = vs.images;
    s.vision_patches = vs.patches;
    s.vision_merged_tokens = vs.merged;
    s.vision_tower_seconds = static_cast<double>(vs.total_ns) * 1e-9;
    s.vision_tower_max_seconds = static_cast<double>(vs.max_ns) * 1e-9;
    return s;
}

Top2 Mistral5Backend::forward_mtp_top2(int seq, int32_t token_id, int64_t step, float inv_T) {
    check_seq(seq, "forward_mtp_top2");
    const auto t = session_->forward_mtp_top2(seq, token_id, step, inv_T);
    return {t.best, t.best_v, t.second_v, t.nan, t.p_top1};
}

LmBackend::MtpDraftCands Mistral5Backend::forward_mtp_cands(int seq, int32_t token_id, int64_t step, float inv_T,
                                                              int64_t n_valid) {
    check_seq(seq, "forward_mtp_cands");
    const auto c = session_->forward_mtp_cands(seq, token_id, step, inv_T, n_valid);
    MtpDraftCands out;
    out.best = c.best;
    out.best_v = c.best_v;
    out.second_v = c.second_v;
    out.nan = c.nan;
    out.p_top1 = c.p_top1;
    for (int64_t i = 0; i < MtpDraftCands::kCands; ++i) {
        out.id[i] = c.id[i];
        out.v[i] = c.v[i];
    }
    return out;
}

std::vector<Top2> Mistral5Backend::forward_mtp_top2_batch(const std::vector<MtpDraftRun> &runs) {
    if (runs.size() == 1) {
        const auto &r = runs.front();
        return {forward_mtp_top2(r.seq, r.token_id, r.step, r.inv_T)};
    }
    std::vector<Mistral5Session::MtpDraftRun> batch;
    for (const auto &r : runs) batch.push_back({r.seq, r.token_id, r.step, r.inv_T, r.n_valid});
    std::vector<Top2> out;
    for (const auto &t : session_->forward_mtp_top2_batch(batch))
        out.push_back({t.best, t.best_v, t.second_v, t.nan, t.p_top1});
    return out;
}

std::vector<LmBackend::MtpDraftCands> Mistral5Backend::forward_mtp_cands_batch(const std::vector<MtpDraftRun> &runs) {
    if (runs.size() == 1) {
        const auto &r = runs.front();
        return {forward_mtp_cands(r.seq, r.token_id, r.step, r.inv_T, r.n_valid)};
    }
    std::vector<Mistral5Session::MtpDraftRun> batch;
    for (const auto &r : runs) batch.push_back({r.seq, r.token_id, r.step, r.inv_T, r.n_valid});
    std::vector<MtpDraftCands> out;
    for (const auto &t : session_->forward_mtp_cands_batch(batch)) {
        auto &c = out.emplace_back();
        c.best = t.best;
        c.best_v = t.best_v;
        c.second_v = t.second_v;
        c.nan = t.nan;
        c.p_top1 = t.p_top1;
        std::copy_n(t.id, MtpDraftCands::kCands, c.id);
        std::copy_n(t.v, MtpDraftCands::kCands, c.v);
    }
    return out;
}

std::vector<LogitRows> Mistral5Backend::verify_batch(const std::vector<VerifyRun> &runs, bool cands, int64_t n_valid) {
    FAF_CHECK(!runs.empty() && runs.size() <= static_cast<size_t>(n_seqs_), "invalid Mistral 5 verify batch");
    std::vector<Mistral5Session::BatchRun> batch;
    std::vector<kernels::LogitBiasEntry> bias;
    LogitMasks masks;
    int64_t rows = 0;
    bool any_shortlist = false;
    for (const auto &r : runs) {
        check_seq(r.seq, "verify_batch");
        const int64_t n = static_cast<int64_t>(r.ids.size());
        FAF_CHECK(n > 0 && rows + n <= max_verify_rows(), "Mistral5Backend: invalid verify row count");
        if (r.masks) {
            r.masks->check(n, logits_row(), "Mistral5Backend::verify_batch");
            if (r.masks->has_bits()) masks.words = std::max(masks.words, r.masks->words);
            if (cands && r.masks->has_bias()) {
                const auto &b = *r.masks->bias;
                for (size_t i = 0; i < b.id.size(); ++i)
                    bias.push_back({static_cast<int32_t>(rows), static_cast<int32_t>(n), b.id[i], b.v[i]});
            }
        }
        batch.push_back({r.seq, r.ids});
        rows += n;
        any_shortlist |= r.masks != nullptr && r.masks->shortlist != nullptr;
    }
    if (cands) {
        if (masks.words) {
            masks.rows = rows;
            masks.bits.assign(rows * masks.words, ~0u);
            int64_t at = 0;
            for (const auto &r : runs) {
                if (r.masks && r.masks->has_bits()) {
                    for (int64_t i = 0; i < r.masks->rows; ++i)
                        std::copy_n(r.masks->row(i), r.masks->words, masks.bits.begin() + (at + i) * masks.words);
                }
                at += static_cast<int64_t>(r.ids.size());
            }
        }
        session_->want_candidates(n_valid, masks.bits.data(), masks.rows, masks.words, bias.data(), bias.size(),
                                  any_shortlist);
    }

    auto logits = session_->forward_batch_verify(batch);
    try {
        std::vector<float> full;  // the exact rows, fetched once if a shortlist run does not cover
        if (runs.size() == 1) {
            const auto &r0 = runs.front();
            LogitRows l = !cands ? LogitRows::from_full(std::move(logits), logits_row())
                          : (r0.masks && r0.masks->shortlist) ? shortlist_or_full(*r0.masks, 0, rows, n_valid, full)
                                                              : candidate_rows(rows, 0, n_valid, r0.masks);
            if (!cands && r0.masks) apply_masks(l, *r0.masks);
            std::vector<LogitRows> out;
            out.push_back(std::move(l));
            return out;
        }
        std::vector<LogitRows> out;
        out.reserve(runs.size());
        std::vector<int64_t> run_at;
        run_at.reserve(runs.size());
        int64_t at = 0;
        for (const auto &r : runs) {
            run_at.push_back(at);
            auto &l = out.emplace_back();
            l.rows = static_cast<int64_t>(r.ids.size());
            l.row = logits_row();
            if (cands && r.masks && r.masks->shortlist) {
                l = shortlist_or_full(*r.masks, at, l.rows, n_valid, full);
            } else if (cands) {
                l = candidate_rows(l.rows, at, n_valid, r.masks);
            } else {
                l.full.assign(logits.begin() + at * l.row, logits.begin() + (at + l.rows) * l.row);
                if (r.masks) apply_masks(l, *r.masks);
            }
            at += l.rows;
        }
        // Coalesce guaranteed-reached row 0 fallbacks across slots into a single full Q8 lm_head pass (weight-bandwidth
        // bound: M=4 costs ~0.4% more than M=1, vs k * 3.6 ms). Tail rows j > 0 stay lazy.
        if (cands && full.empty()) {
            std::vector<size_t> bad0;
            for (size_t i = 0; i < out.size(); ++i) {
                if (out[i].cands > 0 && !out[i].row_uncovered.empty() && out[i].row_uncovered[0] != 0 &&
                    out[i].fallback_row) {
                    bad0.push_back(i);
                }
            }
            if (bad0.size() >= 2) {
                int64_t lo = run_at[bad0.front()], hi = lo;
                for (size_t i : bad0) {
                    lo = std::min(lo, run_at[i]);
                    hi = std::max(hi, run_at[i]);
                }
                const int64_t row_w = logits_row();
                const std::vector<float> slice = session_->last_full_logits_slice(lo, hi - lo + 1);
                for (size_t i : bad0) {
                    auto pre = std::make_shared<LogitRows>();
                    pre->rows = 1;
                    pre->row = row_w;
                    const int64_t off = (run_at[i] - lo) * row_w;
                    pre->full.assign(slice.begin() + off, slice.begin() + off + row_w);
                    if (runs[i].masks) apply_masks(*pre, runs[i].masks->slice_row(0));
                    lm2s_guard_stats().rows_fallback.fetch_add(1, std::memory_order_relaxed);
                    auto inner = std::move(out[i].fallback_row);
                    out[i].fallback_row = [pre, inner = std::move(inner)](int64_t r) {
                        if (r == 0) return *pre;
                        return inner(r);
                    };
                }
            }
        }
        return out;
    } catch (...) {
        for (const auto &r : runs) {
            try {
                session_->drop_verify(r.seq);
            } catch (...) {
            }
        }
        throw;
    }
}

void Mistral5Backend::keep_verify_batch(const std::vector<VerifyResolve> &runs) {
    std::vector<Mistral5Session::KeepRun> batch;
    batch.reserve(runs.size());
    for (const auto &r : runs) batch.push_back({r.seq, r.rows, r.drop});
    session_->keep_verify_batch(batch);
}

void Mistral5Backend::keep_verify(int seq, int64_t rows, int32_t carry) {
    check_seq(seq, "keep_verify");
    (void)carry;
    session_->keep_verify(seq, rows);
}

void Mistral5Backend::drop_verify(int seq) {
    check_seq(seq, "drop_verify");
    session_->drop_verify(seq);
}

void Mistral5Backend::save_snapshot(int seq, int slot) {
    check_seq(seq, "save_snapshot");
    FAF_CHECK(slot >= 0 && slot < 4, "Mistral5Backend: invalid snapshot slot ", slot);
    session_->save_snapshot(snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)], seq);
    snap_valid_[static_cast<size_t>(seq)][static_cast<size_t>(slot)] = true;
}

int64_t Mistral5Backend::snapshot_pos(int seq, int slot) const {
    check_seq(seq, "snapshot_pos");
    if (slot < 0 || slot >= 4 || !snap_valid_[static_cast<size_t>(seq)][static_cast<size_t>(slot)]) return -1;
    return snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)].pos;
}

bool Mistral5Backend::can_restore_snapshot(int seq, int slot) const {
    check_seq(seq, "can_restore_snapshot");
    return slot >= 0 && slot < 4 && snap_valid_[static_cast<size_t>(seq)][static_cast<size_t>(slot)] &&
           session_->can_restore_snapshot(snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)], seq);
}

void Mistral5Backend::restore_snapshot(int seq, int slot) {
    check_seq(seq, "restore_snapshot");
    FAF_CHECK(can_restore_snapshot(seq, slot), "Mistral5Backend: cannot restore slot ", slot);
    session_->restore_snapshot(snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)], seq);
}

void Mistral5Backend::export_snapshot(int seq, int slot, HostBuffer &out, int64_t from) {
    check_seq(seq, "export_snapshot");
    FAF_CHECK(can_restore_snapshot(seq, slot), "Mistral5Backend::export_snapshot: slot ", slot, " of seq ", seq,
                " is not valid");
    const auto &s = snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)];
    out.resize(session_->state_bytes(s.pos, from));
    session_->export_state(seq, s, out.data(), out.size(), from);
}

uint64_t Mistral5Backend::snapshot_bytes(int seq, int slot, int64_t from) const {
    check_seq(seq, "snapshot_bytes");
    FAF_CHECK(can_restore_snapshot(seq, slot), "Mistral5Backend::snapshot_bytes: slot ", slot, " of seq ", seq,
                " is not valid");
    const auto &s = snapshots_[static_cast<size_t>(seq)][static_cast<size_t>(slot)];
    return static_cast<uint64_t>(session_->state_bytes(s.pos, from));
}

void Mistral5Backend::import_state(int seq, const HostBuffer &state, int64_t n, int64_t from) {
    check_seq(seq, "import_state");
    session_->import_state(seq, state.data(), state.size(), n, from);
    auto &sv = snap_valid_[static_cast<size_t>(seq)];
    std::fill(sv.begin(), sv.end(), false);
}

std::string Mistral5Backend::state_fingerprint() const {
    const FafFile &f = model_.weights().file();
    std::string sig;
    for (const auto &t : f.tensors()) {
        sig += t.name;
        sig.push_back(static_cast<char>(t.encoding));
        for (const auto &c : t.components) {
            sig.push_back(static_cast<char>(c.role));
            sig.append(reinterpret_cast<const char *>(&c.bytes), sizeof(c.bytes));
            sig.append(reinterpret_cast<const char *>(&c.hash), sizeof(c.hash));
        }
    }
    const uint64_t wh = faf_hash64(sig.data(), sig.size());
    const auto &meta = f.meta();
    const std::string pack = meta.count("pack") ? meta.at("pack") : "near-native";
    // Precision: another setting builds another state. The defaults are named too: entries from before this tag carry
    // none and may hold any precision.
    const std::string prec = describe_precision(session_->attention_precision(), session_->gdp_precision());
    char buf[224];
    const int n = std::snprintf(buf, sizeof buf, "mistral5-state-v1 %s w-%016llx %s %s B%lld%s%s %s%s", pack.c_str(),
                                static_cast<unsigned long long>(wh), kernels::act_name(model_.act()),
                                session_->kv_q8() ? "kv-q8" : "kv-bf16",
                                static_cast<long long>(model_.dims().n_blocks), mtp_ ? " mtp" : "",
                                model_.has_vision() ? " vis" : "", prec.c_str(),
                                ablit_ ? " uncensor" : "");
    FAF_CHECK(n > 0 && n < static_cast<int>(sizeof buf), "Mistral5Backend::state_fingerprint overflow");
    std::string out(buf);
    if (ablit_) {
        char ubuf[32];
        std::snprintf(ubuf, sizeof ubuf, "-%016llx", static_cast<unsigned long long>(ablit_fingerprint(*ablit_)));
        out += ubuf;
    }
    return out;
}

std::string Mistral5Backend::describe() const {
    const FafFile &f = model_.weights().file();
    const auto &meta = f.meta();
    const std::string pack = meta.count("pack") ? meta.at("pack") : "near-native";
    std::string s = "Mistral5Backend (" + pack + ", " + std::to_string(model_.dims().n_blocks) + " blocks, layout " +
                    f.summarize_layout() + ", " +
                    std::to_string(n_seqs_) + " seqs, cap=" + std::to_string(capacity()) + ", kv=" +
                    (session_->kv_q8() ? "q8" : "bf16") + ", mtp=" + (mtp_ ? "on" : "off");
    if (mtp_ && model_.has_draft_head_2s()) s += ", 2s-pca";
    if (mtp_ && !draft_vocab_filter_.empty()) s += ", filter=" + draft_vocab_filter_;
    if (model_.has_lm_head_2s()) s += ", lm_head_2s";
    if (model_.has_vision()) s += ", vision";
    if (ablit_) s += ", uncensor";
    s += ")";
    return s;
}

float Mistral5Backend::mtp_draft_extra_ms(int64_t pos) const {
    const auto &dm = model_.dims();
    if (pos <= dm.dsa_topk) return 0.0f;
    const float elem_b = (model_.act() == kernels::Act::BF16) ? 2.0f : 4.0f;
    const float kidx_bytes = static_cast<float>(pos) * static_cast<float>(dm.idx_dim) * elem_b;
    constexpr float kIdxBwBytesPerMs = 180.0e6f;
    return 0.04f + (kidx_bytes + static_cast<float>(pos) * 4.5f) / kIdxBwBytesPerMs;
}

float Mistral5Backend::mtp_verify_extra_ms(int64_t pos, int64_t rows) const {
    const auto &dm = model_.dims();
    if (pos <= dm.dsa_topk || rows <= 0) return 0.0f;
    const float elem_b = (model_.act() == kernels::Act::BF16) ? 2.0f : 4.0f;
    const float kidx_bytes = static_cast<float>(pos) * static_cast<float>(dm.idx_dim) * elem_b;
    constexpr float kIdxBwBytesPerMs = 180.0e6f;
    const float n_layers = static_cast<float>(dm.n_dsa);
    const float n_passes = static_cast<float>((rows + 15) / 16);
    return n_layers * (n_passes * (kidx_bytes / kIdxBwBytesPerMs) +
                       static_cast<float>(rows) * (0.015f + (static_cast<float>(pos) * 1.1f) / kIdxBwBytesPerMs));
}

}  // namespace faf
