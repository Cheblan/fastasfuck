#include "serve/builtin_ablit_presets.hpp"
#include "serve/qwen_session_backend.hpp"
#include "serve/qwen4exp_backend.hpp"
#include "serve/qwen4moe_backend.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/log.hpp"
#include "formats/faf.hpp"
#include "formats/safetensors.hpp"
#include "runtime/ngram_table.hpp"
#include "serve/json.hpp"

#include <algorithm>
#include <climits>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace faf {

template <typename Traits>
QwenSessionBackend<Traits>::QwenSessionBackend(const typename Traits::Model &model, int64_t capacity, int64_t chunk, bool use_mtp,
                                 int64_t mtp_vocab, const PrecisionOptions &precision, KvFormat kv, int64_t n_seqs,
                                 int64_t pool_capacity)
    : model_(model),
      capacity_(capacity),
      chunk_(chunk),
      mtp_(use_mtp && model.has_mtp()),
      mtp_vocab_(mtp_vocab),
      precision_(precision),
      kv_(kv),
      n_seqs_(n_seqs),
      pool_capacity_(pool_capacity) {
    FAF_CHECK(mtp_vocab >= 0, Traits::kClassName, ": mtp_vocab ", mtp_vocab, ", expected >= 0 (0 = the whole vocabulary)");
    build_session();
}

template <typename Traits>
void QwenSessionBackend<Traits>::build_session() {
    FAF_CHECK(session_ == nullptr && snapshots_.empty(), Traits::kClassName, "::build_session: a session (",
                session_ != nullptr, ") or its snapshots (", snapshots_.size(), ") are still there");
    session_ = std::make_unique<typename Traits::Session>(model_, capacity_, chunk_, PrefillMath::WmmaBf16, mtp_, kv_, n_seqs_,
                                                 pool_capacity_);
    for (int k = 0; k < (int)n_seqs_; ++k) {  // each conversation's own snapshot slots (a snapshot belongs to one state)
        snapshots_.emplace_back();
        for (int i = 0; i < 4; ++i) snapshots_.back().push_back(session_->make_snapshot(k));
    }
    session_->set_precision(precision_);
    if (mtp_vocab_ > 0) session_->set_mtp_vocab(mtp_vocab_);
    if (ablit_) session_->set_ablit(*ablit_);
}

template <typename Traits>
void QwenSessionBackend<Traits>::set_ablit(const AblitSpec &spec) {
    ablit_ = spec;
    session_->set_ablit(*ablit_);
}

template <typename Traits>
void QwenSessionBackend<Traits>::clear_ablit() {
    ablit_.reset();
    session_->clear_ablit();
}

template <typename Traits>
typename Traits::Snapshot &QwenSessionBackend<Traits>::snap(int seq, int slot) {
    check_seq(seq, "snapshot");
    FAF_CHECK(slot == kTurnSlot || slot == kSystemSlot || slot == kDraftSlot || slot == kUserSlot,
                Traits::kClassName, ": snapshot slot ", slot, " of seq ", seq);
    return snapshots_[(size_t)seq][(size_t)slot];
}
template <typename Traits>
const typename Traits::Snapshot &QwenSessionBackend<Traits>::snap(int seq, int slot) const {
    check_seq(seq, "snapshot");
    FAF_CHECK(slot == kTurnSlot || slot == kSystemSlot || slot == kDraftSlot || slot == kUserSlot,
                Traits::kClassName, ": snapshot slot ", slot, " of seq ", seq);
    return snapshots_[(size_t)seq][(size_t)slot];
}

// The n-gram table's counters exist only for rows read from a table file: a model with no rows at all (no PLE layer,
// so ngram_rows() would throw) and a checkpoint-shard source have none (upstream PR #35).
template <typename Traits>
const NgramTableRows *QwenSessionBackend<Traits>::ngram_table() const {
    if (!model_.has_ngram_rows()) return nullptr;
    return dynamic_cast<const NgramTableRows *>(&model_.ngram_rows());
}

template <typename PleStats>
static void fill_ple_stats(BackendStats &s, const PleStats &p) {
    s.ple_gathers = p.gathers, s.ple_waits = p.waits;
    s.ple_gather_seconds = p.gather_seconds, s.ple_wait_seconds = p.wait_seconds;
    s.ple_wait_max_seconds = p.wait_max_seconds;
    s.ple_prefetches = p.prefetches, s.ple_prefetch_skipped = p.prefetch_skipped, s.ple_prefetch_seconds = p.prefetch_seconds;
    s.ngram_rows_requested = p.rows_requested, s.ngram_rows_unique = p.rows_unique;
    s.ngram_rows_cached = p.rows_cached, s.ngram_rows_read = p.rows_read;
    s.ngram_rows_prefetched = p.rows_prefetched, s.ngram_rows_deduped = p.rows_deduped;
}

template <typename Traits>
BackendStats QwenSessionBackend<Traits>::backend_stats() const {
    BackendStats s;
    fill_ple_stats(s, session_->ple_stats());
    const typename Traits::Session::VisionStats v = session_->vision_stats();
    s.vision_images = v.images, s.vision_patches = v.patches, s.vision_merged_tokens = v.merged_tokens;
    s.vision_tower_seconds = v.tower_seconds, s.vision_tower_max_seconds = v.tower_max_seconds;
    if (const NgramTableRows *t = ngram_table()) {
        s.ngram_in_ram = t->in_ram() ? 1 : 0;
        s.ngram_resident_bytes = t->resident_bytes();
    }
    return s;
}

template <typename Traits>
BackendStats QwenSessionBackend<Traits>::backend_stats(int seq) const {
    BackendStats s = backend_stats();
    fill_ple_stats(s, session_->ple_stats(seq));
    return s;
}

template <typename Traits>
void QwenSessionBackend<Traits>::export_snapshot(int seq, int slot, HostBuffer &out, int64_t from) {
    const typename Traits::Snapshot &s = snap(seq, slot);
    FAF_CHECK(s.pos() >= 1, Traits::kClassName, "::export_snapshot: slot ", slot, " of seq ", seq, " was never saved");
    out.resize(session_->state_bytes(s.pos(), from));
    session_->export_state(seq, s, out.data(), out.size(), from);
}

template <typename Traits>
uint64_t QwenSessionBackend<Traits>::snapshot_bytes(int seq, int slot, int64_t from) const {
    const typename Traits::Snapshot &s = snap(seq, slot);
    FAF_CHECK(s.pos() >= 1, Traits::kClassName, "::snapshot_bytes: slot ", slot, " of seq ", seq, " was never saved");
    return (uint64_t)session_->state_bytes(s.pos(), from);
}

template <typename Traits>
void QwenSessionBackend<Traits>::import_state(int seq, const HostBuffer &state, int64_t n, int64_t from) {
    session_->import_state(seq, state.data(), state.size(), n, from);
}

template <typename Traits>
std::string QwenSessionBackend<Traits>::state_fingerprint() const {
    const FafFile &f = model_.weights().file();
    // The layout string is long; its hash keeps the fingerprint short (the header holds < 192 chars).
    const std::string &layout = f.meta("layout");
    // v2: the MTP head's state follows the trunk's when MTP is on ("mtp" - a state from a session without it lacks it).
    // YaRN: the K caches and indexer block keys hold keys rotated with the factor's table, so a state is only valid
    // under the same factor (" yarn<f>"; nothing without YaRN, so the plain entries stay valid).
    char yarn[32] = "";
    if (model_.dims().yarn_factor > 1.0f) std::snprintf(yarn, sizeof yarn, " yarn%g", (double)model_.dims().yarn_factor);
    // Precision: a state built with a non-exact step is not the one the exact math builds (" gdn=fast"; nothing when
    // all exact, so the existing entries stay valid).
    const std::string prec = session_->precision().exact() ? std::string() : " " + session_->precision().describe();
    // Calibrated weights (GPTQ/prebuilt): share source_fingerprint & layout with RTN weights, so tag .pcache
    // entries by prebuilt_fingerprint whenever present (older uncalibrated .faf files omit it cleanly).
    std::string cal;
    if (auto it = f.meta().find("prebuilt_fingerprint"); it != f.meta().end() && !it->second.empty() && it->second != "none")
        cal = " cal-" + it->second;
    std::string unc;
    if (ablit_) {
        char ubuf[32];
        std::snprintf(ubuf, sizeof ubuf, " uncensor-%016llx", (unsigned long long)ablit_fingerprint(*ablit_));
        unc = ubuf;
    }
    // 8-bit K/V (" kv8"): another state layout - a BF16 entry is dropped at load, never misread (nothing for the
    // activation dtype's K/V, so those entries stay valid).
    char buf[224];
    const int n = std::snprintf(buf, sizeof buf, "%s-state-v2 %s layout-%016llx %s L%lld%s%s%s%s%s%s",
                                Traits::kArchName, f.meta("source_fingerprint").c_str(), (unsigned long long)faf_hash64(layout.data(), layout.size()),
                                kernels::act_name(model_.act()), (long long)model_.dims().layers,
                                session_->has_mtp() ? " mtp" : "", yarn, prec.c_str(),
                                session_->kv_format() == KvFormat::Q8 ? " kv8" : "", cal.c_str(), unc.c_str());
    FAF_CHECK(n > 0 && n < (int)sizeof buf, Traits::kClassName, "::state_fingerprint: ", n, " characters, expected < ", sizeof buf);
    return buf;
}

template <typename Traits>
std::string QwenSessionBackend<Traits>::describe() const {
    const FafFile &f = model_.weights().file();
    return std::string(Traits::kArchName) + ", " + std::to_string(model_.dims().layers) + " layers, layout " + f.summarize_layout() + ", " +
           kernels::act_name(model_.act()) + ", capacity " + std::to_string(capacity()) + ", chunk " +
           std::to_string(max_chunk()) + ", precision " + session_->precision().describe() + ", kv " +
           kv_format_name(session_->kv_format()) +
           (has_mtp() ? [&] {
               const bool compact = !model_.compact_to_vocab().empty();
               std::string s = ", mtp (draft vocabulary ";
               if (compact) {
                   s += std::to_string(model_.compact_to_vocab().size()) + "/" + std::to_string(model_.dims().vocab);
               } else {
                   s += std::to_string(session_->mtp_vocab());
               }
               if (!draft_vocab_filter_.empty()) s += ", filter=" + draft_vocab_filter_;
               if (model_.has_draft_head_2s()) s += ", 2s-pca";
               s += ")";
               return s;
           }() : std::string()) +
           (model_.has_lm_head_2s() ? ", lm_head_2s" : "") +
           (model_.has_lm_head_lora() ? ", lm_head_lora r" + std::to_string(model_.lm_head_lora().rank) : std::string()) +
           (ablit_.has_value() ? ", uncensor" : "") +
           (model_.has_vision() ? ", vision tower on" : "") + [&] {
               const NgramTableRows *t = ngram_table();
               if (!t) return std::string();
               if (t->in_ram()) {
                   char b[64];
                   std::snprintf(b, sizeof b, ", PLE table resident %.2f GiB",
                                 (double)t->resident_bytes() / (double)(1ull << 30));
                   return std::string(b);
               }
               return ", n-gram row cache " + std::to_string(t->cache_rows()) + " rows";
           }();
}

namespace {

// A request's logit bias as kernel entries over rows [row0, row0 + rows) of a forward's logits (none if masks has none).
void append_bias(std::vector<kernels::LogitBiasEntry> &out, const LogitMasks *masks, int64_t row0, int64_t rows) {
    if (masks == nullptr || !masks->has_bias()) return;
    FAF_CHECK(row0 >= 0 && rows >= 1 && row0 + rows <= INT32_MAX, "QwenSessionBackend: logit bias rows ", row0, "+",
                rows, ", expected inside 0..", INT32_MAX);
    const LogitBias &b = *masks->bias;
    out.reserve(out.size() + b.id.size());
    for (size_t i = 0; i < b.id.size(); ++i) out.push_back({(int32_t)row0, (int32_t)rows, b.id[i], b.v[i]});
}

}  // namespace

template <typename Traits>
void QwenSessionBackend<Traits>::want_candidates(int64_t n_valid, const LogitMasks *masks,
                                      const std::vector<kernels::LogitBiasEntry> &bias, bool shortlist) {
    const bool bits = masks != nullptr && masks->has_bits();
    session_->want_candidates(n_valid, bits ? masks->bits.data() : nullptr, bits ? masks->rows : 0,
                              bits ? masks->words : 0, bias.empty() ? nullptr : bias.data(), (int64_t)bias.size(),
                              shortlist);
}

template <typename Traits>
void QwenSessionBackend<Traits>::want_candidates(int64_t n_valid, const LogitMasks *masks, int64_t n_logits,
                                                 bool shortlist) {
    std::vector<kernels::LogitBiasEntry> bias;
    append_bias(bias, masks, 0, n_logits);
    want_candidates(n_valid, masks, bias, shortlist);
}

namespace {

bool qwen_shortlist_audit_on() {
    static const bool on = [] {
        const char *e = std::getenv("FAF_SHORTLIST_AUDIT");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// Separates Q4->Q8 preview_margin misses (raw logit > u_out) from true penalty formula misses (must be 0).
void qwen_shortlist_audit(const char *cls, const LogitRows &sl, const std::vector<float> &full, int64_t at,
                          int64_t vocab, const SamplingParams &p, int64_t n_valid, const Sampler *sampler,
                          const std::vector<int32_t> &thr24) {
    static std::atomic<int64_t> rows_seen{0}, rows_missed{0}, formula_miss{0}, margin_miss{0};
    const bool pen = sampler && sampler->has_penalties();
    bool any_miss = false;
    for (int64_t r = 0; r < sl.rows; ++r) {
        const float *raw = full.data() + (at + r) * vocab;
        std::vector<float> x((size_t)n_valid);
        for (int64_t i = 0; i < n_valid; ++i) x[(size_t)i] = pen ? sampler->penalize_logit((int32_t)i, raw[i]) : raw[i];
        float preview_cutoff = -1e30f;
        if ((size_t)(at + r) < thr24.size()) {
            const uint32_t k = ((uint32_t)thr24[(size_t)(at + r)] << 8) | 0xFFu;
            const uint32_t u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
            std::memcpy(&preview_cutoff, &u, sizeof(preview_cutoff));
        }
        const double u_out = (double)preview_cutoff + 2.0;

        float top = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < n_valid; ++i) top = std::max(top, x[(size_t)i]);
        std::vector<int32_t> have(sl.cand_id.begin() + r * sl.cands, sl.cand_id.begin() + (r + 1) * sl.cands);
        std::sort(have.begin(), have.end());
        std::vector<int32_t> need;
        if (p.min_p > 0.0) {
            const double cut = (double)top + p.temperature * std::log(p.min_p);
            for (int64_t i = 0; i < n_valid; ++i)
                if ((double)x[(size_t)i] >= cut) need.push_back((int32_t)i);
        }
        if (p.top_k > 0) {
            std::vector<int32_t> ord((size_t)n_valid);
            for (int64_t i = 0; i < n_valid; ++i) ord[(size_t)i] = (int32_t)i;
            const int64_t k = std::min<int64_t>(p.top_k, n_valid);
            std::partial_sort(ord.begin(), ord.begin() + k, ord.end(),
                              [&](int32_t a, int32_t b) { return x[(size_t)a] != x[(size_t)b] ? x[(size_t)a] > x[(size_t)b] : a < b; });
            ord.resize((size_t)k);
            if (p.min_p > 0.0) {
                std::sort(ord.begin(), ord.end());
                std::vector<int32_t> both;
                std::set_intersection(need.begin(), need.end(), ord.begin(), ord.end(), std::back_inserter(both));
                need.swap(both);
            } else {
                need.swap(ord);
            }
        }
        int64_t f_miss = 0, m_miss = 0;
        for (int32_t i : need) {
            if (!std::binary_search(have.begin(), have.end(), i)) {
                if ((double)raw[i] > u_out) ++m_miss;
                else ++f_miss;
            }
        }
        ++rows_seen;
        if (f_miss || m_miss) {
            ++rows_missed;
            formula_miss += f_miss;
            margin_miss += m_miss;
            any_miss = true;
        }
    }
    const int64_t seen = rows_seen.load();
    if (any_miss || seen % 512 < (int64_t)sl.rows)
        std::fprintf(stderr, "[shortlist-audit %s] rows %lld, missed_rows %lld, formula_miss %lld, margin_miss %lld\n",
                     cls, (long long)seen, (long long)rows_missed.load(),
                     (long long)formula_miss.load(), (long long)margin_miss.load());
}

}  // namespace

template <typename Traits>
bool QwenSessionBackend<Traits>::shortlist_rows(const SamplingParams &p, int64_t at, int64_t rows, int64_t n_valid,
                                                LogitRows &out, const Sampler *sampler) const {
    const auto &c = session_->candidates();
    if (c.sl_cap == 0) return false;
    const int64_t cap = c.sl_cap;
    out = LogitRows{};
    out.rows = rows, out.row = logits_row(), out.cands = cap, out.shortlist = true;
    out.cand_v.assign((size_t)(rows * cap), -std::numeric_limits<float>::infinity());
    out.cand_id.assign((size_t)(rows * cap), INT32_MAX);
    out.nan.assign((size_t)rows, 0);
    out.row_uncovered.assign((size_t)rows, 0);
    bool all_ok = true;
    auto &gs = lm2s_guard_stats();
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t src = at + r;
        const int64_t n = std::min<int64_t>(c.sl_cnt[(size_t)src], cap);
        std::copy_n(c.sl_v.begin() + src * cap, n, out.cand_v.begin() + r * cap);
        std::copy_n(c.sl_id.begin() + src * cap, n, out.cand_id.begin() + r * cap);
        float preview_cutoff = -1e30f;
        if ((size_t)src < c.sl_thr24.size()) preview_cutoff = decode_thr24(c.sl_thr24[(size_t)src]);
        const float preview_margin =
            (c.sl_has_guard && (size_t)src < c.sl_x_perp.size())
                ? (c.sl_guard_m0 + c.sl_guard_kappa * c.sl_x_perp[(size_t)src])
                : 2.0f;
        gs.rows_checked.fetch_add(1, std::memory_order_relaxed);
        const bool ok = (c.nan[(size_t)src] == 0) &&
                        (sampler ? sampler->shortlist_covers(out.cand_v.data() + r * cap, out.cand_id.data() + r * cap,
                                                             cap, preview_cutoff, preview_margin)
                                 : shortlist_covers(p, out.cand_v.data() + r * cap, out.cand_id.data() + r * cap, cap,
                                                    n_valid, preview_cutoff, preview_margin));
        if (!ok) {
            gs.rows_uncovered.fetch_add(1, std::memory_order_relaxed);
            out.row_uncovered[(size_t)r] = 1;
            all_ok = false;
        }
    }
    return all_ok;
}

template <typename Traits>
LogitRows QwenSessionBackend<Traits>::shortlist_or_full(const LogitMasks &masks, int64_t at, int64_t rows,
                                                        int64_t n_valid, std::vector<float> &full) {
    const SamplingParams &p = *masks.shortlist;
    LogitRows l;
    const bool all_ok = shortlist_rows(p, at, rows, n_valid, l, masks.shortlist_sampler);
    if (l.cands > 0) {
        if (all_ok) {
            if (qwen_shortlist_audit_on()) {
                if (full.empty()) full = session_->last_full_logits();
                qwen_shortlist_audit(Traits::kClassName, l, full, at, logits_row(), p, n_valid,
                                     masks.shortlist_sampler, session_->candidates().sl_thr24);
            }
            return l;
        }
        if (rows > 1 && full.empty()) {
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
    lm2s_guard_stats().rows_fallback.fetch_add((uint64_t)rows, std::memory_order_relaxed);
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

template <typename Traits>
LogitRows QwenSessionBackend<Traits>::rows_of(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                                   const LogitMasks *masks, bool verify) {
    if (masks != nullptr) masks->check(n_logits, logits_row(), (std::string(Traits::kClassName) + "::forward_rows").c_str());
    if (!cands || n_logits == 0) {
        LogitRows l = LogitRows::from_full(verify ? session_->forward_verify(ids, n_logits) : session_->forward(ids, n_logits),
                                           logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    const bool sl = masks != nullptr && masks->shortlist != nullptr;
    want_candidates(n_valid, masks, n_logits, sl);
    if (verify) session_->forward_verify(ids, n_logits);
    else session_->forward(ids, n_logits);
    if (sl) {
        std::vector<float> full;
        return shortlist_or_full(*masks, 0, n_logits, n_valid, full);
    }
    return candidate_rows(n_logits, 0, n_valid, masks);
}

template <typename Traits>
LogitRows QwenSessionBackend<Traits>::forward_image_prefill(const std::vector<int32_t> &ids, const PrefillImage &image,
                                                 const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                                 int64_t n_valid, const LogitMasks *masks) {
    return forward_image_prefill(0, ids, image, pos3, n_logits, cands, n_valid, masks);
}

template <typename Traits>
LogitRows QwenSessionBackend<Traits>::forward_image_prefill(int seq, const std::vector<int32_t> &ids, const PrefillImage &image,
                                                 const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                                 int64_t n_valid, const LogitMasks *masks) {
    check_seq(seq, "forward_image_prefill");
    FAF_CHECK(model_.has_vision(), Traits::kClassName, "::forward_image_prefill: the model was loaded without "
                "a vision.faf - image prompts are refused (config vision)");
    if (masks != nullptr)
        masks->check(n_logits, logits_row(), (std::string(Traits::kClassName) + "::forward_image_prefill").c_str());
    FAF_CHECK(!image.prefill.pixel_values.empty(), Traits::kClassName, "::forward_image_prefill: the image block at row ",
                image.row_start, " has no pixel_values - the engine decodes a known image before its forward");
    session_->set_positions(seq, pos3);  // the walk's triples for exactly this forward's rows
    ImageInput in;
    in.pixel_values = image.prefill.pixel_values;  // one copy per image forward (the block runs once)
    in.grid_t = image.prefill.grid_t, in.grid_h = image.prefill.grid_h, in.grid_w = image.prefill.grid_w;
    std::vector<typename Traits::Session::BatchRun> run{{seq, ids, n_logits}};
    if (!cands || n_logits == 0) {
        LogitRows l = LogitRows::from_full(session_->forward_batch(run, &in), logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    want_candidates(n_valid, masks, n_logits);
    session_->forward_batch(run, &in);
    return candidate_rows(n_logits);
}

template <typename Traits>
LmBackend::MtpDraftCands QwenSessionBackend<Traits>::to_draft_cands(const typename Traits::Session::MtpCands &c) {
    MtpDraftCands o;
    o.best = c.best, o.best_v = c.best_v, o.second_v = c.second_v, o.nan = c.nan, o.p_top1 = c.p_top1;
    for (int64_t i = 0; i < MtpDraftCands::kCands; ++i) o.id[i] = c.id[i], o.v[i] = c.v[i];
    return o;
}

template <typename Traits>
LogitRows QwenSessionBackend<Traits>::candidate_rows(int64_t rows, int64_t at, int64_t n_valid,
                                                     const LogitMasks *masks) {
    const typename Traits::Session::Candidates &c = session_->candidates();
    constexpr int64_t K = kernels::kLogitCands;
    static_assert(K == Sampler::kCandidates, "the GPU's candidates per row are what the sampler takes");
    FAF_CHECK(at >= 0 && at + rows <= c.rows && c.cand.size() == (size_t)(c.rows * K) && c.nan.size() == (size_t)c.rows,
                Traits::kClassName, ": the forward returned ", c.rows, " candidate rows (", c.cand.size(), " candidates, ",
                c.nan.size(), " NaN flags), expected ", rows, " rows of ", K);
    LogitRows l;
    l.rows = rows, l.row = logits_row(), l.cands = K;
    l.cand_v.resize((size_t)(rows * K)), l.cand_id.resize((size_t)(rows * K)), l.nan.resize((size_t)rows);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t src = at + r;
        for (int64_t k = 0; k < K; ++k) {
            l.cand_v[(size_t)(r * K + k)] = c.cand[(size_t)(src * K + k)].v;
            l.cand_id[(size_t)(r * K + k)] = c.cand[(size_t)(src * K + k)].id;
        }
        l.nan[(size_t)r] = c.nan[(size_t)src] != 0;
    }
    if (masks && masks->cand_guard && c.sl_has_guard) {
        auto &gs = lm2s_guard_stats();
        l.row_uncovered.assign((size_t)rows, 0);
        bool any_bad = false;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t src = at + r;
            const float thr = ((size_t)src < c.sl_thr24.size()) ? decode_thr24(c.sl_thr24[(size_t)src]) : -1e30f;
            const float xp = ((size_t)src < c.sl_x_perp.size()) ? c.sl_x_perp[(size_t)src] : 0.0f;
            const float margin = c.sl_guard_m0 + c.sl_guard_kappa * xp;
            gs.rows_checked.fetch_add(1, std::memory_order_relaxed);
            const bool ok = (l.nan[(size_t)r] == 0) &&
                            cand_guard_covered(*masks->cand_guard, l.cand_v.data() + r * K, l.cand_id.data() + r * K,
                                               K, n_valid > 0 ? n_valid : l.row, thr, margin);
            if (!ok) {
                gs.rows_uncovered.fetch_add(1, std::memory_order_relaxed);
                l.row_uncovered[(size_t)r] = 1;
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

template <typename Traits>
LogitRows QwenSessionBackend<Traits>::forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool cands,
                                        int64_t n_valid, const LogitMasks *masks) {
    if (seq == 0) return forward_rows(ids, n_logits, cands, n_valid, masks);  // the one-seq path, unchanged
    check_seq(seq, "forward_rows");
    if (masks != nullptr) masks->check(n_logits, logits_row(), (std::string(Traits::kClassName) + "::forward_rows").c_str());
    std::vector<typename Traits::Session::BatchRun> run{{seq, ids, n_logits}};
    if (!cands || n_logits == 0) {
        LogitRows l = LogitRows::from_full(session_->forward_batch(run), logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    const bool sl = masks != nullptr && masks->shortlist != nullptr;
    want_candidates(n_valid, masks, n_logits, sl);
    session_->forward_batch(run);
    if (sl) {
        std::vector<float> full;
        return shortlist_or_full(*masks, 0, n_logits, n_valid, full);
    }
    return candidate_rows(n_logits, 0, n_valid, masks);
}

template <typename Traits>
LogitMasks QwenSessionBackend<Traits>::batch_masks(const std::vector<VerifyRun> &runs,
                                        std::vector<kernels::LogitBiasEntry> &bias_out) const {
    LogitMasks m;
    bias_out.clear();
    int64_t row0 = 0;
    for (const VerifyRun &r : runs) {
        if (r.masks != nullptr) {
            r.masks->check((int64_t)r.ids.size(), logits_row(), (std::string(Traits::kClassName) + "::verify_batch").c_str());
            if (r.masks->has_bits()) m.words = std::max(m.words, r.masks->words);
            append_bias(bias_out, r.masks, row0, (int64_t)r.ids.size());
        }
        row0 += (int64_t)r.ids.size();
    }
    if (m.words == 0) return m;
    for (const VerifyRun &r : runs) m.rows += (int64_t)r.ids.size();
    m.bits.assign((size_t)(m.rows * m.words), ~0u);  // runs without masks: every id allowed
    int64_t at = 0;
    for (const VerifyRun &r : runs) {
        if (r.masks != nullptr && r.masks->has_bits())
            for (int64_t i = 0; i < (int64_t)r.ids.size(); ++i)
                std::copy(r.masks->row(i), r.masks->row(i) + r.masks->words, m.bits.begin() + (size_t)((at + i) * m.words));
        at += (int64_t)r.ids.size();
    }
    return m;
}

template <typename Traits>
std::vector<LogitRows> QwenSessionBackend<Traits>::verify_batch(const std::vector<VerifyRun> &runs, bool cands, int64_t n_valid) {
    FAF_CHECK(!runs.empty() && (int64_t)runs.size() <= n_seqs(), Traits::kClassName, "::verify_batch: ", runs.size(),
                " runs, expected 1..", n_seqs());
    std::vector<typename Traits::Session::BatchRun> batch;
    int64_t rows = 0;
    for (const VerifyRun &r : runs) {
        check_seq(r.seq, "verify_batch");
        batch.push_back({r.seq, r.ids, (int64_t)r.ids.size()});
        rows += (int64_t)r.ids.size();
    }
    std::vector<kernels::LogitBiasEntry> bias;
    const LogitMasks masks = batch_masks(runs, bias);
    std::vector<LogitRows> out;
    auto drop_all_pending = [&]() noexcept {
        for (const VerifyRun &r : runs) {
            try {
                session_->drop_verify(r.seq);
            } catch (...) {
            }
        }
    };
    if (!cands) {
        const std::vector<float> raw = session_->forward_batch_verify(batch);
        try {
            const LogitRows all = LogitRows::from_full(raw, logits_row());
            FAF_CHECK(all.rows == rows, Traits::kClassName, "::verify_batch: ", all.rows, " logits rows, expected ",
                      rows);
            int64_t at = 0;
            for (const VerifyRun &r : runs) {
                const int64_t n = (int64_t)r.ids.size();
                LogitRows l;
                l.rows = n, l.row = all.row;
                l.full.assign(all.full.begin() + at * all.row, all.full.begin() + (at + n) * all.row);
                if (r.masks != nullptr) apply_masks(l, *r.masks);
                out.push_back(std::move(l));
                at += n;
            }
            return out;
        } catch (...) {
            drop_all_pending();
            throw;
        }
    }
    bool any_shortlist = false;
    for (const VerifyRun &r : runs) any_shortlist |= r.masks != nullptr && r.masks->shortlist != nullptr;
    want_candidates(n_valid, &masks, bias, any_shortlist);
    session_->forward_batch_verify(batch);
    try {
        std::vector<float> full;
        std::vector<int64_t> run_at;
        run_at.reserve(runs.size());
        int64_t at = 0;
        for (const VerifyRun &r : runs) {
            run_at.push_back(at);
            const int64_t n = (int64_t)r.ids.size();
            if (r.masks && r.masks->shortlist) {
                out.push_back(shortlist_or_full(*r.masks, at, n, n_valid, full));
            } else {
                out.push_back(candidate_rows(n, at, n_valid, r.masks));
            }
            at += n;
        }
        // Coalesce guaranteed-reached row 0 fallbacks across slots into a single full Q8 lm_head pass (weight-bandwidth
        // bound: M=4 costs ~0.4% more than M=1, vs k * full head scan). Tail rows j > 0 stay lazy.
        if (runs.size() >= 2 && full.empty()) {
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
        drop_all_pending();
        throw;
    }
}

namespace {

std::string read_text_file(const std::string &path, const char *who) {
    std::ifstream f(path, std::ios::binary);
    FAF_CHECK(f.is_open(), who, ": cannot open '", path, "'");
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            uint32_t m = mant, e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            u = sign | (e << 23) | ((m & 0x03ffu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

std::string exe_dir() {
    char buf[PATH_MAX];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    return std::filesystem::path(buf).parent_path().string();
}

}  // namespace

std::string resolve_ablit_spec_path(const std::string &weights_path, const std::string &preset_name) {
    std::vector<std::filesystem::path> candidates;
    if (!weights_path.empty()) {
        candidates.push_back(std::filesystem::path(weights_path).parent_path() / "uncensor_spec.json");
    }
    const std::filesystem::path rel = std::filesystem::path("presets") / preset_name / "uncensor_spec.json";
    const std::string ed = exe_dir();
    if (!ed.empty()) {
        const std::filesystem::path p(ed);
        candidates.push_back(p / rel);
        candidates.push_back(p.parent_path() / rel);
        candidates.push_back(p.parent_path() / "share" / "faf" / rel);
        candidates.push_back(p.parent_path().parent_path() / rel);
    }
    candidates.push_back(rel);

    for (const auto &c : candidates) {
        if (c.empty()) continue;
        std::error_code ec;
        const auto st = std::filesystem::status(c, ec);
        if (ec) {
            if (ec == std::errc::no_such_file_or_directory || ec == std::errc::not_a_directory) continue;
            FAF_FAIL("uncensor = on: cannot stat '", c.string(), "': ", ec.message());
        }
        FAF_CHECK(std::filesystem::is_regular_file(st), "uncensor = on: '", c.string(),
                  "' exists but is not a regular file");
        return c.string();
    }
    std::string tried;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (i > 0) tried += ", ";
        tried += candidates[i].string();
    }
    FAF_FAIL("uncensor = on, but uncensor_spec.json was not found (checked: ", tried, ")");
}

namespace {

AblitSpec parse_ablit_spec(const json::Value &root, const std::string &spec_label, int64_t &out_n_layers) {
    const auto need = [&](const char *k) -> const json::Value & {
        const json::Value *v = root.find(k);
        FAF_CHECK(v != nullptr, "load_ablit_spec: '", spec_label, "' missing field '", k, "'");
        return *v;
    };

    AblitSpec spec;
    spec.hidden = need("hidden").as_int(spec_label + ".hidden");
    const int64_t n_layers = need("n_layers").as_int(spec_label + ".n_layers");
    FAF_CHECK(spec.hidden > 0 && n_layers > 0, "load_ablit_spec: invalid hidden/n_layers in '", spec_label, "'");
    if (const json::Value *po = root.find("positive_only"); po != nullptr && !po->is_null()) {
        spec.positive_only = po->as_bool(spec_label + ".positive_only");
    }

    const auto &aw = need("attn_w").as_array(spec_label + ".attn_w");
    const auto &mw = need("mlp_w").as_array(spec_label + ".mlp_w");
    FAF_CHECK((int64_t)aw.size() == n_layers && (int64_t)mw.size() == n_layers,
              "load_ablit_spec: attn_w (", aw.size(), ") and mlp_w (", mw.size(),
              ") must both have exact length n_layers=", n_layers, " in '", spec_label, "'");
    spec.attn_w.reserve((size_t)n_layers);
    spec.mlp_w.reserve((size_t)n_layers);
    for (int64_t i = 0; i < n_layers; ++i) {
        const double a = aw[(size_t)i].as_double(spec_label + ".attn_w");
        const double m = mw[(size_t)i].as_double(spec_label + ".mlp_w");
        FAF_CHECK(std::isfinite(a) && std::isfinite(m),
                  "load_ablit_spec: non-finite attn_w/mlp_w at layer ", i, " in '", spec_label, "'");
        spec.attn_w.push_back((float)a);
        spec.mlp_w.push_back((float)m);
    }
    out_n_layers = n_layers;
    return spec;
}

void fill_ablit_direction(AblitSpec &spec, int64_t n_layers, const SafetensorsFile &sf, const std::string &r_label) {
    const TensorInfo &t = sf.get("r");
    const bool is_1d = (t.shape.size() == 1 && t.shape[0] == spec.hidden);
    const bool is_2d = (t.shape.size() == 2 && t.shape[0] == n_layers && t.shape[1] == spec.hidden);
    const bool is_3d =
        (t.shape.size() == 3 && t.shape[0] == n_layers && t.shape[1] >= 1 && t.shape[2] == spec.hidden);
    FAF_CHECK(is_1d || is_2d || is_3d, "load_ablit_spec: direction 'r' in '", r_label,
                "' has wrong shape (expected [", spec.hidden, "], [", n_layers, ", ", spec.hidden, "], or [",
                n_layers, ", rank, ", spec.hidden, "])");
    spec.per_layer = is_2d || is_3d;
    spec.rank = is_3d ? t.shape[1] : 1;
    const int64_t rows = spec.per_layer ? (n_layers * spec.rank) : 1;

    const void *raw = sf.data(t);
    spec.r.assign((size_t)(rows * spec.hidden), 0.0f);
    for (int64_t row = 0; row < rows; ++row) {
        std::vector<double> r_d((size_t)spec.hidden);
        double norm2 = 0.0;
        const int64_t base = row * spec.hidden;
        for (int64_t d = 0; d < spec.hidden; ++d) {
            double v = 0.0;
            const int64_t idx = base + d;
            if (t.dtype == Dtype::F32) v = (double)static_cast<const float *>(raw)[idx];
            else if (t.dtype == Dtype::F64) v = static_cast<const double *>(raw)[idx];
            else if (t.dtype == Dtype::F16) v = (double)fp16_bits_to_f32(static_cast<const uint16_t *>(raw)[idx]);
            else if (t.dtype == Dtype::BF16) v = (double)bf16_bits_to_f32(static_cast<const uint16_t *>(raw)[idx]);
            else FAF_FAIL("load_ablit_spec: unsupported direction dtype ", dtype_name(t.dtype));
            r_d[(size_t)d] = v;
            norm2 += v * v;
        }
        const int64_t layer = row / spec.rank;
        const bool active = !spec.per_layer || spec.attn_w[(size_t)layer] != 0.0f || spec.mlp_w[(size_t)layer] != 0.0f;
        if (norm2 == 0.0 && !active) continue;
        FAF_CHECK(std::isfinite(norm2) && norm2 > 0.0, "load_ablit_spec: zero or non-finite direction norm at row ",
                    row);
        const double inv = 1.0 / std::sqrt(norm2);
        for (int64_t d = 0; d < spec.hidden; ++d) spec.r[(size_t)(base + d)] = (float)(r_d[(size_t)d] * inv);
    }
}

}  // namespace

AblitSpec load_ablit_spec(const std::string &spec_path) {
    const std::string text = read_text_file(spec_path, "load_ablit_spec");
    const json::Value root = json::Value::parse(text);
    int64_t n_layers = 0;
    AblitSpec spec = parse_ablit_spec(root, spec_path, n_layers);

    const std::filesystem::path dir = std::filesystem::absolute(spec_path).parent_path();
    std::filesystem::path r_path;
    if (const json::Value *rf = root.find("r_file"); rf != nullptr && !rf->is_null()) {
        const std::filesystem::path rp(rf->as_string(spec_path + ".r_file"));
        FAF_CHECK(!rp.empty(), "load_ablit_spec: '", spec_path, "' has empty 'r_file'");
        r_path = rp.is_absolute() ? rp : (dir / rp);
    } else {
        r_path = dir / "uncensor_direction.st";
    }
    std::error_code r_ec;
    const auto r_st = std::filesystem::status(r_path, r_ec);
    FAF_CHECK(!r_ec, "load_ablit_spec: cannot stat direction file '", r_path.string(), "': ", r_ec.message());
    FAF_CHECK(std::filesystem::is_regular_file(r_st), "load_ablit_spec: direction file is not a regular file: '",
              r_path.string(), "'");

    SafetensorsFile sf(r_path.string());
    fill_ablit_direction(spec, n_layers, sf, r_path.string());
    return spec;
}

AblitSpec load_builtin_ablit_spec(const std::string &preset_name) {
    const BuiltinAblitPreset *p = find_builtin_ablit_preset(preset_name);
    FAF_CHECK(p != nullptr, "load_builtin_ablit_spec: unknown built-in preset '", preset_name, "'");
    const std::string spec_label = "builtin:" + preset_name + "/uncensor_spec.json";
    const std::string r_label = "builtin:" + preset_name + "/uncensor_direction.st";
    const json::Value root = json::Value::parse(std::string(p->spec_json, p->spec_size));
    int64_t n_layers = 0;
    AblitSpec spec = parse_ablit_spec(root, spec_label, n_layers);
    SafetensorsFile sf(p->dir_data, p->dir_size, r_label);
    fill_ablit_direction(spec, n_layers, sf, r_label);
    return spec;
}

uint64_t ablit_fingerprint(const AblitSpec &spec) {
    const auto hash = [](const std::vector<float> &v) { return faf_hash64(v.data(), v.size() * sizeof(float)); };
    // Hashed as a list, not XORed: equal attn_w and mlp_w (both Qwen presets) would cancel out.
    const uint64_t parts[] = {hash(spec.r), hash(spec.attn_w), hash(spec.mlp_w), (uint64_t)spec.rank, spec.per_layer,
                              spec.positive_only};
    return faf_hash64(parts, sizeof parts);
}

template class QwenSessionBackend<Qwen4ExpTraits>;
template class QwenSessionBackend<Qwen4MoeTraits>;

}  // namespace faf
