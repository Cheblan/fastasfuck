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
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace strix {

Qwen4MoeBackend::Qwen4MoeBackend(const Qwen4MoeModel &model, int64_t capacity, int64_t chunk, bool use_mtp,
                                 int64_t mtp_vocab, const PrecisionOptions &precision, KvFormat kv, int64_t n_seqs,
                                 int64_t kv_generations)
    : model_(model),
      capacity_(capacity),
      chunk_(chunk),
      mtp_(use_mtp && model.has_mtp()),
      mtp_vocab_(mtp_vocab),
      precision_(precision),
      kv_(kv),
      n_seqs_(n_seqs),
      kv_generations_(kv_generations) {
    STRIX_CHECK(mtp_vocab >= 0, "Qwen4MoeBackend: mtp_vocab ", mtp_vocab, ", expected >= 0 (0 = the whole vocabulary)");
    build_session();
}

void Qwen4MoeBackend::build_session() {
    STRIX_CHECK(session_ == nullptr && snapshots_.empty(), "Qwen4MoeBackend::build_session: a session (",
                session_ != nullptr, ") or its snapshots (", snapshots_.size(), ") are still there");
    session_ = std::make_unique<Qwen4MoeSession>(model_, capacity_, chunk_, PrefillMath::WmmaBf16, mtp_, kv_, n_seqs_,
                                                 kv_generations_);
    for (int k = 0; k < (int)n_seqs_; ++k) {  // each conversation's own snapshot slots (a snapshot belongs to one state)
        snapshots_.emplace_back();
        for (int i = 0; i < 4; ++i) snapshots_.back().push_back(session_->make_snapshot(k));
    }
    session_->set_precision(precision_);
    if (mtp_vocab_ > 0) session_->set_mtp_vocab(mtp_vocab_);
    if (kv_budget_) session_->set_kv_budget(kv_budget_);
    if (ablit_) session_->set_ablit(*ablit_);
}

void Qwen4MoeBackend::set_ablit(const AblitSpec &spec) {
    ablit_ = spec;
    session_->set_ablit(*ablit_);
}

void Qwen4MoeBackend::clear_ablit() {
    ablit_.reset();
    session_->clear_ablit();
}

void Qwen4MoeBackend::set_kv_budget(std::function<void(uint64_t)> f) {
    kv_budget_ = std::move(f);
    session_->set_kv_budget(kv_budget_);
}

Qwen4MoeSnapshot &Qwen4MoeBackend::snap(int seq, int slot) {
    check_seq(seq, "snapshot");
    STRIX_CHECK(slot == kTurnSlot || slot == kSystemSlot || slot == kDraftSlot || slot == kUserSlot,
                "Qwen4MoeBackend: snapshot slot ", slot, " of seq ", seq);
    return snapshots_[(size_t)seq][(size_t)slot];
}
const Qwen4MoeSnapshot &Qwen4MoeBackend::snap(int seq, int slot) const {
    check_seq(seq, "snapshot");
    STRIX_CHECK(slot == kTurnSlot || slot == kSystemSlot || slot == kDraftSlot || slot == kUserSlot,
                "Qwen4MoeBackend: snapshot slot ", slot, " of seq ", seq);
    return snapshots_[(size_t)seq][(size_t)slot];
}

// The n-gram table's counters exist only for rows read from a table file: a model with no rows at all (no PLE layer,
// so ngram_rows() would throw) and a checkpoint-shard source have none (upstream PR #35).
const NgramTableRows *Qwen4MoeBackend::ngram_table() const {
    if (!model_.has_ngram_rows()) return nullptr;
    return dynamic_cast<const NgramTableRows *>(&model_.ngram_rows());
}

static void fill_ple_stats(BackendStats &s, const Qwen4MoeSession::PleStats &p) {
    s.ple_gathers = p.gathers, s.ple_waits = p.waits;
    s.ple_gather_seconds = p.gather_seconds, s.ple_wait_seconds = p.wait_seconds;
    s.ple_wait_max_seconds = p.wait_max_seconds;
    s.ple_prefetches = p.prefetches, s.ple_prefetch_skipped = p.prefetch_skipped, s.ple_prefetch_seconds = p.prefetch_seconds;
    s.ngram_rows_requested = p.rows_requested, s.ngram_rows_unique = p.rows_unique;
    s.ngram_rows_cached = p.rows_cached, s.ngram_rows_read = p.rows_read;
    s.ngram_rows_prefetched = p.rows_prefetched, s.ngram_rows_deduped = p.rows_deduped;
}

BackendStats Qwen4MoeBackend::backend_stats() const {
    BackendStats s;
    fill_ple_stats(s, session_->ple_stats());
    const Qwen4MoeSession::VisionStats v = session_->vision_stats();
    s.vision_images = v.images, s.vision_patches = v.patches, s.vision_merged_tokens = v.merged_tokens;
    s.vision_tower_seconds = v.tower_seconds, s.vision_tower_max_seconds = v.tower_max_seconds;
    const int64_t gens = session_->kv_layout().generations;
    for (int64_t k = 0; k < session_->n_slots(); ++k) {
        s.kv_generation_used.push_back(session_->kv_generation((int)k));
        s.kv_generation_capacity.push_back(gens);
    }
    // The shared parked budget: one counter across every slot (a park takes it in order, nothing refunds it).
    s.parked_generation_used = session_->parked_generations_used();
    s.parked_generation_capacity = session_->parked_generation_capacity();
    return s;
}

BackendStats Qwen4MoeBackend::backend_stats(int seq) const {
    BackendStats s = backend_stats();
    fill_ple_stats(s, session_->ple_stats(seq));
    return s;
}

void Qwen4MoeBackend::export_snapshot(int seq, int slot, HostBuffer &out, int64_t from) {
    const Qwen4MoeSnapshot &s = snap(seq, slot);
    STRIX_CHECK(s.pos() >= 1, "Qwen4MoeBackend::export_snapshot: slot ", slot, " of seq ", seq, " was never saved");
    out.resize(session_->state_bytes(s.pos(), from));
    session_->export_state(seq, s, out.data(), out.size(), from);
}

uint64_t Qwen4MoeBackend::snapshot_bytes(int seq, int slot, int64_t from) const {
    const Qwen4MoeSnapshot &s = snap(seq, slot);
    STRIX_CHECK(s.pos() >= 1, "Qwen4MoeBackend::snapshot_bytes: slot ", slot, " of seq ", seq, " was never saved");
    return (uint64_t)session_->state_bytes(s.pos(), from);
}

void Qwen4MoeBackend::import_state(int seq, const HostBuffer &state, int64_t n, int64_t from) {
    session_->import_state(seq, state.data(), state.size(), n, from);
}

PagedSnapshot Qwen4MoeBackend::park_snapshot(int seq, int slot) {
    STRIX_CHECK(paged_states(), "Qwen4MoeBackend::park_snapshot: this session has no parked budget ("
                "kv-generations ", session_->kv_layout().generations, ") - there is nowhere to park a "
                "conversation's pages");
    const Qwen4MoeSnapshot &s = snap(seq, slot);
    STRIX_CHECK(s.pos() >= 1, "Qwen4MoeBackend::park_snapshot: slot ", slot, " of seq ", seq, " was never saved");
    const int64_t n = s.pos();
    // The whole paged K/V of this conversation goes, not the rows up to n: the paged arrays are what the record
    // can name, and a snapshot saved below the slot's position (a checkpoint) has rows past n that come along
    // for the ride. They cost RAM while the entry lives; a resume that lands at n overwrites them, so the
    // state the file describes stays exactly the state the file describes.
    PagedSnapshot out;
    out.n = n;
    // The small half first: the park takes the K/V out of the slot, and a snapshot whose K/V is gone is no
    // longer restorable (export_small_state refuses it rather than rebuild parts of a state that cannot be
    // resumed), so there is exactly one order these two halves can be read in.
    out.small.resize(session_->small_state_bytes(n));
    session_->export_small_state(seq, s, out.small.data(), out.small.size());
    // Park AND cold: from here the conversation lives on only in the record, so the slot must stop claiming it
    // (Engine::resume_point tests be->pos() == lcp and would otherwise resume onto empty pages). A caller that means to keep using the slot wants the raw park_kv instead.
    const int64_t id = session_->park_and_cold(seq, "parked K/V slot " + std::to_string(slot) + " of seq " +
                                               std::to_string(seq));
    try {
        out.paged = session_->paged_state(id, n);  // checked where it is made: the ranges tile the pack's paged half
    } catch (...) {
        // The pages are out of the slot and nobody but this frame knows the id: give them back before the
        // throw, else they stay held (and the parked generation spent) until the process ends. The slot stays
        // cold - the caller's copy route then finds no restorable snapshot and fails the request clean.
        try {
            session_->release_parked(id);
        } catch (const std::exception &ex) {
            slog(LogLevel::Error, "Qwen4MoeBackend::park_snapshot: releasing parked id %lld after a failed byte map "
                 "failed too: %s", (long long)id, ex.what());
        }
        throw;
    }
    return out;
}

void Qwen4MoeBackend::resume_paged(int seq, const HostBuffer &small, const PagedState &paged, int64_t n) {
    STRIX_CHECK(!paged.empty(), "Qwen4MoeBackend::resume_paged: no parked record - a whole state resumes with "
                "import_state");
    STRIX_CHECK(paged.state_bytes == session_->state_bytes(n, 0), "Qwen4MoeBackend::resume_paged: the record "
                "describes ", paged.state_bytes, " state bytes, position ", n, " wants ",
                session_->state_bytes(n, 0));
    const size_t want = session_->small_state_bytes(n);
    STRIX_CHECK(small.size() == want, "Qwen4MoeBackend::resume_paged: ", small.size(), " small bytes, position ",
                n, " wants ", want);
    session_->resume_parked(seq, paged.parked_id);  // the pages into this slot's next generation (spends the id)
    session_->import_small_state(seq, small.data(), small.size(), n);  // and the rest of the state over them
}

uint64_t Qwen4MoeBackend::small_snapshot_bytes(int seq, int slot) const {
    const Qwen4MoeSnapshot &s = snap(seq, slot);
    STRIX_CHECK(s.pos() >= 1, "Qwen4MoeBackend::small_snapshot_bytes: slot ", slot, " of seq ", seq, " was never saved");
    return (uint64_t)session_->small_state_bytes(s.pos());
}

void Qwen4MoeBackend::export_small_snapshot(int seq, int slot, HostBuffer &out) {
    const Qwen4MoeSnapshot &s = snap(seq, slot);
    STRIX_CHECK(s.pos() >= 1, "Qwen4MoeBackend::export_small_snapshot: slot ", slot, " of seq ", seq, " was never saved");
    out.resize(session_->small_state_bytes(s.pos()));
    session_->export_small_state(seq, s, out.data(), out.size());  // refuses a snapshot whose K/V is gone
}

// The small half over the K/V the seq holds: the same import a parked resume does after mapping its pages
// (import_small_state), with the rows already in place. Rows at and past n are another state's and are
// overwritten as the prompt goes on, exactly as a parked record's rows past a checkpoint are.
void Qwen4MoeBackend::resume_small(int seq, const HostBuffer &small, int64_t n) {
    STRIX_CHECK(n >= 1 && n <= session_->pos(seq), "Qwen4MoeBackend::resume_small: point at ", n, ", seq ", seq,
                " holds ", session_->pos(seq), " positions - a point resumes over K/V that covers it");
    const size_t want = session_->small_state_bytes(n);
    STRIX_CHECK(small.size() == want, "Qwen4MoeBackend::resume_small: ", small.size(), " small bytes, position ", n,
                " wants ", want);
    session_->import_small_state(seq, small.data(), small.size(), n);
}

std::string Qwen4MoeBackend::state_fingerprint() const {
    const FafFile &f = model_.weights().file();
    // The layout string is long; its hash keeps the fingerprint short (the header holds < 192 chars).
    const std::string &layout = f.meta("layout");
    char buf[192];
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
    // 8-bit K/V (" kv8"): another state layout - a BF16 entry is dropped at load, never misread (nothing for the
    // activation dtype's K/V, so those entries stay valid).
    const int n = std::snprintf(buf, sizeof buf, "qwen4exp-state-v2 %s layout-%016llx %s L%lld%s%s%s%s%s",
                                f.meta("source_fingerprint").c_str(), (unsigned long long)strix_hash64(layout.data(), layout.size()),
                                kernels::act_name(model_.act()), (long long)model_.dims().layers,
                                session_->has_mtp() ? " mtp" : "", yarn, prec.c_str(),
                                session_->kv_format() == KvFormat::Q8 ? " kv8" : "", cal.c_str());
    STRIX_CHECK(n > 0 && n < (int)sizeof buf, "Qwen4MoeBackend::state_fingerprint: ", n, " characters, expected < ", sizeof buf);
    return buf;
}

std::string Qwen4MoeBackend::describe() const {
    const FafFile &f = model_.weights().file();
    return "qwen4moe, " + std::to_string(model_.dims().layers) + " layers, layout " + f.meta("layout") + ", " +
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
               return t ? ", n-gram row cache " + std::to_string(t->cache_rows()) + " rows" : std::string();
           }();
}

namespace {

// A request's logit bias as kernel entries over rows [row0, row0 + rows) of a forward's logits (none if masks has none).
void append_bias(std::vector<kernels::LogitBiasEntry> &out, const LogitMasks *masks, int64_t row0, int64_t rows) {
    if (masks == nullptr || !masks->has_bias()) return;
    STRIX_CHECK(row0 >= 0 && rows >= 1 && row0 + rows <= INT32_MAX, "Qwen4MoeBackend: logit bias rows ", row0, "+",
                rows, ", expected inside 0..", INT32_MAX);
    const LogitBias &b = *masks->bias;
    out.reserve(out.size() + b.id.size());
    for (size_t i = 0; i < b.id.size(); ++i) out.push_back({(int32_t)row0, (int32_t)rows, b.id[i], b.v[i]});
}

}  // namespace

void Qwen4MoeBackend::want_candidates(int64_t n_valid, const LogitMasks *masks,
                                      const std::vector<kernels::LogitBiasEntry> &bias) {
    const bool bits = masks != nullptr && masks->has_bits();
    session_->want_candidates(n_valid, bits ? masks->bits.data() : nullptr, bits ? masks->rows : 0,
                              bits ? masks->words : 0, bias.empty() ? nullptr : bias.data(), (int64_t)bias.size());
}

void Qwen4MoeBackend::want_candidates(int64_t n_valid, const LogitMasks *masks, int64_t n_logits) {
    std::vector<kernels::LogitBiasEntry> bias;
    append_bias(bias, masks, 0, n_logits);
    want_candidates(n_valid, masks, bias);
}

LogitRows Qwen4MoeBackend::rows_of(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                                   const LogitMasks *masks, bool verify) {
    if (masks != nullptr) masks->check(n_logits, logits_row(), "Qwen4MoeBackend::forward_rows");
    if (!cands || n_logits == 0) {
        LogitRows l = LogitRows::from_full(verify ? session_->forward_verify(ids, n_logits) : session_->forward(ids, n_logits),
                                           logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    want_candidates(n_valid, masks, n_logits);
    if (verify) session_->forward_verify(ids, n_logits);
    else session_->forward(ids, n_logits);
    return candidate_rows(n_logits);
}

LogitRows Qwen4MoeBackend::forward_image_prefill(const std::vector<int32_t> &ids, const PrefillImage &image,
                                                 const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                                 int64_t n_valid, const LogitMasks *masks) {
    return forward_image_prefill(0, ids, image, pos3, n_logits, cands, n_valid, masks);
}

LogitRows Qwen4MoeBackend::forward_image_prefill(int seq, const std::vector<int32_t> &ids, const PrefillImage &image,
                                                 const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                                 int64_t n_valid, const LogitMasks *masks) {
    check_seq(seq, "forward_image_prefill");
    STRIX_CHECK(model_.has_vision(), "Qwen4MoeBackend::forward_image_prefill: the model was loaded without "
                "a vision.faf - image prompts are refused (config vision)");
    if (masks != nullptr)
        masks->check(n_logits, logits_row(), "Qwen4MoeBackend::forward_image_prefill");
    STRIX_CHECK(!image.prefill.pixel_values.empty(), "Qwen4MoeBackend::forward_image_prefill: the image block at row ",
                image.row_start, " has no pixel_values - the engine decodes a known image before its forward");
    session_->set_positions(seq, pos3);  // the walk's triples for exactly this forward's rows (Phase A checks)
    ImageInput in;
    in.pixel_values = image.prefill.pixel_values;  // one copy per image forward (the block runs once)
    in.grid_t = image.prefill.grid_t, in.grid_h = image.prefill.grid_h, in.grid_w = image.prefill.grid_w;
    std::vector<Qwen4MoeSession::BatchRun> run{{seq, ids, n_logits}};
    if (!cands || n_logits == 0) {
        LogitRows l = LogitRows::from_full(session_->forward_batch(run, &in), logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    want_candidates(n_valid, masks, n_logits);
    session_->forward_batch(run, &in);
    return candidate_rows(n_logits);
}

LmBackend::MtpDraftCands Qwen4MoeBackend::to_draft_cands(const Qwen4MoeSession::MtpCands &c) {
    MtpDraftCands o;
    o.best = c.best, o.best_v = c.best_v, o.second_v = c.second_v, o.nan = c.nan, o.p_top1 = c.p_top1;
    for (int64_t i = 0; i < MtpDraftCands::kCands; ++i) o.id[i] = c.id[i], o.v[i] = c.v[i];
    return o;
}

LogitRows Qwen4MoeBackend::candidate_rows(int64_t rows) const {
    const Qwen4MoeSession::Candidates &c = session_->candidates();
    constexpr int64_t K = kernels::kLogitCands;
    static_assert(K == Sampler::kCandidates, "the GPU's candidates per row are what the sampler takes");
    STRIX_CHECK(c.rows == rows && c.cand.size() == (size_t)(rows * K) && c.nan.size() == (size_t)rows,
                "Qwen4MoeBackend: the forward returned ", c.rows, " candidate rows (", c.cand.size(), " candidates, ",
                c.nan.size(), " NaN flags), expected ", rows, " rows of ", K);
    LogitRows l;
    l.rows = rows, l.row = logits_row(), l.cands = K;
    l.cand_v.resize(c.cand.size()), l.cand_id.resize(c.cand.size()), l.nan.resize((size_t)rows);
    for (size_t i = 0; i < c.cand.size(); ++i) l.cand_v[i] = c.cand[i].v, l.cand_id[i] = c.cand[i].id;
    for (size_t r = 0; r < (size_t)rows; ++r) l.nan[r] = c.nan[r] != 0;
    return l;
}

LogitRows Qwen4MoeBackend::forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool cands,
                                        int64_t n_valid, const LogitMasks *masks) {
    if (seq == 0) return forward_rows(ids, n_logits, cands, n_valid, masks);  // the one-seq path, unchanged
    check_seq(seq, "forward_rows");
    if (masks != nullptr) masks->check(n_logits, logits_row(), "Qwen4MoeBackend::forward_rows");
    std::vector<Qwen4MoeSession::BatchRun> run{{seq, ids, n_logits}};
    if (!cands || n_logits == 0) {
        LogitRows l = LogitRows::from_full(session_->forward_batch(run), logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    want_candidates(n_valid, masks, n_logits);
    session_->forward_batch(run);
    return candidate_rows(n_logits);
}

LogitMasks Qwen4MoeBackend::batch_masks(const std::vector<VerifyRun> &runs,
                                        std::vector<kernels::LogitBiasEntry> &bias_out) const {
    LogitMasks m;
    bias_out.clear();
    int64_t row0 = 0;
    for (const VerifyRun &r : runs) {
        if (r.masks != nullptr) {
            r.masks->check((int64_t)r.ids.size(), logits_row(), "Qwen4MoeBackend::verify_batch");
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

std::vector<LogitRows> Qwen4MoeBackend::verify_batch(const std::vector<VerifyRun> &runs, bool cands, int64_t n_valid) {
    STRIX_CHECK(!runs.empty() && (int64_t)runs.size() <= n_seqs(), "Qwen4MoeBackend::verify_batch: ", runs.size(),
                " runs, expected 1..", n_seqs());
    std::vector<Qwen4MoeSession::BatchRun> batch;
    int64_t rows = 0;
    for (const VerifyRun &r : runs) {
        check_seq(r.seq, "verify_batch");
        batch.push_back({r.seq, r.ids, (int64_t)r.ids.size()});
        rows += (int64_t)r.ids.size();
    }
    std::vector<kernels::LogitBiasEntry> bias;
    const LogitMasks masks = batch_masks(runs, bias);
    std::vector<LogitRows> out;
    if (!cands) {
        const LogitRows all = LogitRows::from_full(session_->forward_batch_verify(batch), logits_row());
        STRIX_CHECK(all.rows == rows, "Qwen4MoeBackend::verify_batch: ", all.rows, " logits rows, expected ", rows);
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
    }
    want_candidates(n_valid, &masks, bias);
    session_->forward_batch_verify(batch);
    const LogitRows all = candidate_rows(rows);
    int64_t at = 0;
    for (const VerifyRun &r : runs) {
        const int64_t n = (int64_t)r.ids.size(), K = all.cands;
        LogitRows l;
        l.rows = n, l.row = all.row, l.cands = K;
        l.cand_v.assign(all.cand_v.begin() + at * K, all.cand_v.begin() + (at + n) * K);
        l.cand_id.assign(all.cand_id.begin() + at * K, all.cand_id.begin() + (at + n) * K);
        l.nan.assign(all.nan.begin() + at, all.nan.begin() + at + n);
        out.push_back(std::move(l));
        at += n;
    }
    return out;
}

}  // namespace strix
