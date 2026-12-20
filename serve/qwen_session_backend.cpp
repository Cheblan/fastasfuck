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
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace strix {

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
    STRIX_CHECK(mtp_vocab >= 0, Traits::kClassName, ": mtp_vocab ", mtp_vocab, ", expected >= 0 (0 = the whole vocabulary)");
    build_session();
}

template <typename Traits>
void QwenSessionBackend<Traits>::build_session() {
    STRIX_CHECK(session_ == nullptr && snapshots_.empty(), Traits::kClassName, "::build_session: a session (",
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
    STRIX_CHECK(slot == kTurnSlot || slot == kSystemSlot || slot == kDraftSlot || slot == kUserSlot,
                Traits::kClassName, ": snapshot slot ", slot, " of seq ", seq);
    return snapshots_[(size_t)seq][(size_t)slot];
}
template <typename Traits>
const typename Traits::Snapshot &QwenSessionBackend<Traits>::snap(int seq, int slot) const {
    check_seq(seq, "snapshot");
    STRIX_CHECK(slot == kTurnSlot || slot == kSystemSlot || slot == kDraftSlot || slot == kUserSlot,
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
    STRIX_CHECK(s.pos() >= 1, Traits::kClassName, "::export_snapshot: slot ", slot, " of seq ", seq, " was never saved");
    out.resize(session_->state_bytes(s.pos(), from));
    session_->export_state(seq, s, out.data(), out.size(), from);
}

template <typename Traits>
uint64_t QwenSessionBackend<Traits>::snapshot_bytes(int seq, int slot, int64_t from) const {
    const typename Traits::Snapshot &s = snap(seq, slot);
    STRIX_CHECK(s.pos() >= 1, Traits::kClassName, "::snapshot_bytes: slot ", slot, " of seq ", seq, " was never saved");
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
    const int n = std::snprintf(buf, sizeof buf, "%s-state-v2 %s layout-%016llx %s L%lld%s%s%s%s%s",
                                Traits::kArchName, f.meta("source_fingerprint").c_str(), (unsigned long long)strix_hash64(layout.data(), layout.size()),
                                kernels::act_name(model_.act()), (long long)model_.dims().layers,
                                session_->has_mtp() ? " mtp" : "", yarn, prec.c_str(),
                                session_->kv_format() == KvFormat::Q8 ? " kv8" : "", cal.c_str());
    STRIX_CHECK(n > 0 && n < (int)sizeof buf, Traits::kClassName, "::state_fingerprint: ", n, " characters, expected < ", sizeof buf);
    return buf;
}

template <typename Traits>
std::string QwenSessionBackend<Traits>::describe() const {
    const FafFile &f = model_.weights().file();
    return std::string(Traits::kArchName) + ", " + std::to_string(model_.dims().layers) + " layers, layout " + f.meta("layout") + ", " +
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
    STRIX_CHECK(row0 >= 0 && rows >= 1 && row0 + rows <= INT32_MAX, "QwenSessionBackend: logit bias rows ", row0, "+",
                rows, ", expected inside 0..", INT32_MAX);
    const LogitBias &b = *masks->bias;
    out.reserve(out.size() + b.id.size());
    for (size_t i = 0; i < b.id.size(); ++i) out.push_back({(int32_t)row0, (int32_t)rows, b.id[i], b.v[i]});
}

}  // namespace

template <typename Traits>
void QwenSessionBackend<Traits>::want_candidates(int64_t n_valid, const LogitMasks *masks,
                                      const std::vector<kernels::LogitBiasEntry> &bias) {
    const bool bits = masks != nullptr && masks->has_bits();
    session_->want_candidates(n_valid, bits ? masks->bits.data() : nullptr, bits ? masks->rows : 0,
                              bits ? masks->words : 0, bias.empty() ? nullptr : bias.data(), (int64_t)bias.size());
}

template <typename Traits>
void QwenSessionBackend<Traits>::want_candidates(int64_t n_valid, const LogitMasks *masks, int64_t n_logits) {
    std::vector<kernels::LogitBiasEntry> bias;
    append_bias(bias, masks, 0, n_logits);
    want_candidates(n_valid, masks, bias);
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
    want_candidates(n_valid, masks, n_logits);
    if (verify) session_->forward_verify(ids, n_logits);
    else session_->forward(ids, n_logits);
    return candidate_rows(n_logits);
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
    STRIX_CHECK(model_.has_vision(), Traits::kClassName, "::forward_image_prefill: the model was loaded without "
                "a vision.faf - image prompts are refused (config vision)");
    if (masks != nullptr)
        masks->check(n_logits, logits_row(), (std::string(Traits::kClassName) + "::forward_image_prefill").c_str());
    STRIX_CHECK(!image.prefill.pixel_values.empty(), Traits::kClassName, "::forward_image_prefill: the image block at row ",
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
LogitRows QwenSessionBackend<Traits>::candidate_rows(int64_t rows) const {
    const typename Traits::Session::Candidates &c = session_->candidates();
    constexpr int64_t K = kernels::kLogitCands;
    static_assert(K == Sampler::kCandidates, "the GPU's candidates per row are what the sampler takes");
    STRIX_CHECK(c.rows == rows && c.cand.size() == (size_t)(rows * K) && c.nan.size() == (size_t)rows,
                Traits::kClassName, ": the forward returned ", c.rows, " candidate rows (", c.cand.size(), " candidates, ",
                c.nan.size(), " NaN flags), expected ", rows, " rows of ", K);
    LogitRows l;
    l.rows = rows, l.row = logits_row(), l.cands = K;
    l.cand_v.resize(c.cand.size()), l.cand_id.resize(c.cand.size()), l.nan.resize((size_t)rows);
    for (size_t i = 0; i < c.cand.size(); ++i) l.cand_v[i] = c.cand[i].v, l.cand_id[i] = c.cand[i].id;
    for (size_t r = 0; r < (size_t)rows; ++r) l.nan[r] = c.nan[r] != 0;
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
    want_candidates(n_valid, masks, n_logits);
    session_->forward_batch(run);
    return candidate_rows(n_logits);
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
    STRIX_CHECK(!runs.empty() && (int64_t)runs.size() <= n_seqs(), Traits::kClassName, "::verify_batch: ", runs.size(),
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
    if (!cands) {
        const LogitRows all = LogitRows::from_full(session_->forward_batch_verify(batch), logits_row());
        STRIX_CHECK(all.rows == rows, Traits::kClassName, "::verify_batch: ", all.rows, " logits rows, expected ", rows);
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

namespace {

std::string read_text_file(const std::string &path, const char *who) {
    std::ifstream f(path, std::ios::binary);
    STRIX_CHECK(f.is_open(), who, ": cannot open '", path, "'");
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
        candidates.push_back(p.parent_path().parent_path() / rel);
    }
    candidates.push_back(rel);

    for (const auto &c : candidates) {
        std::error_code ec;
        if (!c.empty() && std::filesystem::is_regular_file(c, ec)) return c.string();
    }
    std::string tried;
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (i > 0) tried += ", ";
        tried += candidates[i].string();
    }
    STRIX_FAIL("uncensor = on, but uncensor_spec.json was not found (checked: ", tried, ")");
}

AblitSpec load_ablit_spec(const std::string &spec_path) {
    const std::string text = read_text_file(spec_path, "load_ablit_spec");
    const json::Value root = json::Value::parse(text);
    const auto need = [&](const char *k) -> const json::Value & {
        const json::Value *v = root.find(k);
        STRIX_CHECK(v != nullptr, "load_ablit_spec: '", spec_path, "' missing field '", k, "'");
        return *v;
    };

    AblitSpec spec;
    spec.hidden = need("hidden").as_int(spec_path + ".hidden");
    const int64_t n_layers = need("n_layers").as_int(spec_path + ".n_layers");
    STRIX_CHECK(spec.hidden > 0 && n_layers > 0, "load_ablit_spec: invalid hidden/n_layers in '", spec_path, "'");
    if (const json::Value *po = root.find("positive_only"); po != nullptr && !po->is_null()) {
        spec.positive_only = po->as_bool(spec_path + ".positive_only");
    }

    const auto &aw = need("attn_w").as_array(spec_path + ".attn_w");
    const auto &mw = need("mlp_w").as_array(spec_path + ".mlp_w");
    STRIX_CHECK((int64_t)aw.size() >= n_layers && (int64_t)mw.size() >= n_layers,
                "load_ablit_spec: attn_w/mlp_w shorter than n_layers=", n_layers);
    spec.attn_w.reserve((size_t)n_layers);
    spec.mlp_w.reserve((size_t)n_layers);
    for (int64_t i = 0; i < n_layers; ++i) {
        spec.attn_w.push_back((float)aw[(size_t)i].as_double(spec_path + ".attn_w"));
        spec.mlp_w.push_back((float)mw[(size_t)i].as_double(spec_path + ".mlp_w"));
    }

    const std::filesystem::path dir = std::filesystem::absolute(spec_path).parent_path();
    std::filesystem::path r_path;
    if (const json::Value *rf = root.find("r_file"); rf != nullptr && !rf->is_null()) {
        const std::filesystem::path rp(rf->as_string(spec_path + ".r_file"));
        r_path = rp.is_absolute() ? rp : (dir / rp);
    } else {
        const std::filesystem::path st_sib = std::filesystem::path(spec_path).replace_extension(".safetensors");
        const std::filesystem::path bundled = dir / "uncensor_direction.st";
        r_path = std::filesystem::is_regular_file(bundled) ? bundled : st_sib;
    }
    STRIX_CHECK(std::filesystem::is_regular_file(r_path), "load_ablit_spec: direction file not found: '",
                r_path.string(), "'");

    SafetensorsFile sf(r_path.string());
    const TensorInfo &t = sf.get("r");
    const bool is_1d = (t.shape.size() == 1 && t.shape[0] == spec.hidden);
    const bool is_2d = (t.shape.size() == 2 && t.shape[0] == n_layers && t.shape[1] == spec.hidden);
    const bool is_3d =
        (t.shape.size() == 3 && t.shape[0] == n_layers && t.shape[1] >= 1 && t.shape[2] == spec.hidden);
    STRIX_CHECK(is_1d || is_2d || is_3d, "load_ablit_spec: direction 'r' in '", r_path.string(),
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
            else STRIX_FAIL("load_ablit_spec: unsupported direction dtype ", dtype_name(t.dtype));
            r_d[(size_t)d] = v;
            norm2 += v * v;
        }
        const int64_t layer = row / spec.rank;
        const bool active = !spec.per_layer || spec.attn_w[(size_t)layer] != 0.0f || spec.mlp_w[(size_t)layer] != 0.0f;
        if (norm2 == 0.0 && !active) continue;
        STRIX_CHECK(std::isfinite(norm2) && norm2 > 0.0, "load_ablit_spec: zero or non-finite direction norm at row ",
                    row);
        const double inv = 1.0 / std::sqrt(norm2);
        for (int64_t d = 0; d < spec.hidden; ++d) spec.r[(size_t)(base + d)] = (float)(r_d[(size_t)d] * inv);
    }
    return spec;
}

template class QwenSessionBackend<Qwen4ExpTraits>;
template class QwenSessionBackend<Qwen4MoeTraits>;

}  // namespace strix
