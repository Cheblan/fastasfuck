#pragma once

// LmBackend on the real model: wraps a Session (BF16 activations, WMMA prefill) and Snapshot slots.

#include "runtime/qwen4exp.hpp"
#include "serve/engine.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

namespace faf {

template <typename Traits>
class QwenSessionBackend : public LmBackend {
public:
    using Model = typename Traits::Model;
    using Session = typename Traits::Session;
    using Snapshot = typename Traits::Snapshot;
    // mtp_vocab: the draft's vocabulary (Session::set_mtp_vocab), 0 = the whole one.
    // precision: the kernel-step choices (runtime/qwen4exp.hpp PrecisionOptions; all exact by default).
    // kv: the attention layers' K/V cache format (runtime/qwen4exp.hpp KvFormat).
    // n_seqs: conversations held at once (Session's slots).
    // pool_capacity: shared KvPagePool capacity in tokens (0 = capacity * n_seqs).
    QwenSessionBackend(const Model &model, int64_t capacity, int64_t chunk, bool use_mtp = true,
                    int64_t mtp_vocab = 0, const PrecisionOptions &precision = {}, KvFormat kv = KvFormat::Act,
                    int64_t n_seqs = 1, int64_t pool_capacity = 0);
    int64_t capacity() const override { return session_->capacity(); }
    int64_t max_chunk() const override { return session_->max_tokens(); }
    int64_t logits_row() const override { return model_.dims().vocab; }
    int64_t pos() const override { return session_->pos(); }
    uint64_t state_bytes_at(int64_t n) const { return session_->state_bytes(n); }  // a whole saved state at n tokens
    void set_draft_vocab_filter(std::string filter) { draft_vocab_filter_ = std::move(filter); }
    void reset() override { session_->reset(); }
    std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
        return session_->forward(ids, want_logits ? 1 : 0);
    }
    void set_lookahead(const std::vector<int32_t> &next_ids) override { session_->set_lookahead(0, next_ids); }
    void set_lookahead(int seq, const std::vector<int32_t> &next_ids) override { session_->set_lookahead(seq, next_ids); }
    std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits) override {
        return session_->forward(ids, n_logits);
    }
    bool has_mtp() const override { return session_->has_mtp(); }
    void set_dflash2(std::shared_ptr<const DFlash2Model> model, bool use_compact_head = true) {
        session_->set_dflash2(std::move(model), use_compact_head);
    }
    bool has_dflash2() const override { return session_->has_dflash2(); }
    DFlash2Draft forward_dflash2(int seq, int32_t anchor_token, int64_t block_size) override {
        DFlash2Result r = session_->forward_dflash2_seq(seq, anchor_token, block_size);
        return {std::move(r.tokens), std::move(r.probs), std::move(r.margins)};
    }
    DFlash2Draft forward_dflash2(int32_t anchor_token, int64_t block_size) override {
        DFlash2Result r = session_->forward_dflash2(anchor_token, block_size);
        return {std::move(r.tokens), std::move(r.probs), std::move(r.margins)};
    }
    float mtp_draft_step_ms() const override {
        if (!session_->has_mtp()) return 1.64f;
        if (model_.has_draft_head_2s()) {
            return 0.250f + 0.160f * (float(model_.draft_head_2s().V) / 248320.0f);
        }
        const auto &draft = model_.draft_head();
        if (draft.bits == 4 && draft.N() > 0) {
            return 0.550f + 1.090f * (float(draft.N()) / 248320.0f);
        }
        if (draft.bits == 6 && draft.N() > 0) {
            return 0.550f + 2.330f * (float(draft.N()) / 248320.0f);
        }
        if (draft.bits == 8 && draft.N() > 0) {
            return 0.550f + 1.850f * (float(draft.N()) / 248320.0f);
        }
        return 3.405f;  // LM head fallback
    }
    std::vector<float> forward_mtp(int32_t token_id, int64_t step) override {
        return session_->forward_mtp(token_id, step);
    }
    Top2 forward_mtp_top2(int32_t token_id, int64_t step, float inv_T = 1.0f) override {  // reduced on the GPU, one small copy back
        const typename Session::MtpTop2 p = session_->forward_mtp_top2(token_id, step, inv_T);
        Top2 t;
        t.best = p.best, t.best_v = p.best_v, t.second_v = p.second_v, t.nan = p.nan, t.p_top1 = p.p_top1;
        return t;
    }
    std::vector<float> forward_verify(const std::vector<int32_t> &ids, int64_t n_logits) override {
        return session_->forward_verify(ids, n_logits);
    }
    // Full rows are masked on the host (apply_masks); candidates on the GPU, in logits_topk's first level.
    LogitRows forward_rows(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                           const LogitMasks *masks = nullptr) override {
        return rows_of(ids, n_logits, cands, n_valid, masks, false);
    }
    LogitRows forward_verify_rows(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                                  const LogitMasks *masks = nullptr) override {
        return rows_of(ids, n_logits, cands, n_valid, masks, true);
    }
    // Vision: the model carries the tower when it was built with a vision.faf; the image
    // forward mirrors rows_of, with the block's triples set first (the session checks the continuation).
    bool has_vision() const override { return model_.has_vision(); }
    bool supports_shortlist() const override { return model_.has_lm_head_2s(); }
    int64_t max_positions() const override { return model_.dims().max_positions(); }
    LogitRows forward_image_prefill(const std::vector<int32_t> &ids, const PrefillImage &image,
                                    const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                    int64_t n_valid, const LogitMasks *masks = nullptr) override;
    void keep_verify() override { session_->keep_verify(); }
    void drop_verify() override { session_->drop_verify(); }
    BackendStats backend_stats() const override;
    BackendStats backend_stats(int seq) const override;
    void reset_ple_wait_max(int seq) override { session_->reset_ple_wait_max(seq); }
    void prefetch_ple(const std::vector<int32_t> &ids, int64_t first) override { session_->prefetch_ple(ids, first); }
    void keep_verify_prefix(const std::vector<int32_t> &ids, int64_t rows) override {
        (void)ids;  // the session saved its own
        session_->keep_verify_prefix(rows);
    }
    // Several conversations (LmBackend's seq calls): the session's slots, the batched verify in one forward.
    int n_seqs() const override { return (int)session_->n_slots(); }
    int64_t pos(int seq) const override { return session_->pos(seq); }
    LogitRows forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                           const LogitMasks *masks = nullptr) override;
    LogitRows forward_image_prefill(int seq, const std::vector<int32_t> &ids, const PrefillImage &image,
                                    const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                    int64_t n_valid, const LogitMasks *masks = nullptr) override;
    Top2 forward_mtp_top2(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f) override {
        const typename Session::MtpTop2 p = session_->forward_mtp_top2_seq(seq, token_id, step, inv_T);
        Top2 t;
        t.best = p.best, t.best_v = p.best_v, t.second_v = p.second_v, t.nan = p.nan, t.p_top1 = p.p_top1;
        return t;
    }
    std::vector<Top2> forward_mtp_top2_batch(const std::vector<MtpDraftRun> &runs) override {
        std::vector<typename Session::MtpDraftRun> sruns;
        sruns.reserve(runs.size());
        for (const auto &r : runs) {
            sruns.push_back({r.seq, r.token_id, r.step, r.inv_T});
        }
        const std::vector<typename Session::MtpTop2> pres = session_->forward_mtp_top2_batch(sruns);
        std::vector<Top2> out;
        out.reserve(pres.size());
        for (const auto &p : pres) {
            Top2 t;
            t.best = p.best, t.best_v = p.best_v, t.second_v = p.second_v, t.nan = p.nan, t.p_top1 = p.p_top1;
            out.push_back(t);
        }
        return out;
    }
    bool supports_draft_cands() const override {
        static_assert(kernels::kLogitCands == MtpDraftCands::kCands,
                      "LmBackend::MtpDraftCands::kCands must match kernels::kLogitCands");
        return session_->has_mtp();
    }
    MtpDraftCands forward_mtp_cands(int32_t token_id, int64_t step, float inv_T = 1.0f,
                                      int64_t n_valid = 0) override {
        const typename Session::MtpCands c = session_->forward_mtp_cands(token_id, step, inv_T, n_valid);
        return to_draft_cands(c);
    }
    MtpDraftCands forward_mtp_cands(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f,
                                      int64_t n_valid = 0) override {
        const typename Session::MtpCands c = session_->forward_mtp_cands_seq(seq, token_id, step, inv_T, n_valid);
        return to_draft_cands(c);
    }
    std::vector<MtpDraftCands> forward_mtp_cands_batch(const std::vector<MtpDraftRun> &runs) override {
        std::vector<typename Session::MtpDraftRun> sruns;
        sruns.reserve(runs.size());
        for (const auto &r : runs) {
            sruns.push_back({r.seq, r.token_id, r.step, r.inv_T, r.n_valid});
        }
        const std::vector<typename Session::MtpCands> pres = session_->forward_mtp_cands_batch(sruns);
        std::vector<MtpDraftCands> out;
        out.reserve(pres.size());
        for (const auto &c : pres) {
            out.push_back(to_draft_cands(c));
        }
        return out;
    }
    void prefetch_ple(int seq, const std::vector<int32_t> &ids, int64_t first) override {
        session_->prefetch_ple(seq, ids, first);
    }
    std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool cands, int64_t n_valid) override;
    int64_t max_verify_rows() const override { return Session::kMaxLogits; }
    bool batchable(int seq) const override { return session_->batchable(seq); }
    int64_t rope_delta(int seq) const { return session_->rope_delta(seq); }
    Session &session() { return *session_; }
    // carry -1 (none) is the session's 0; a carried token id 0 is then unchecked (Session::keep_verify).
    void keep_verify(int seq, int64_t rows, int32_t carry) override { session_->keep_verify(seq, rows, carry < 0 ? 0 : carry); }
    void drop_verify(int seq) override { session_->drop_verify(seq); }
    void keep_verify_batch(const std::vector<VerifyResolve> &runs) override {
        std::vector<typename Session::KeepRun> sruns;
        sruns.reserve(runs.size());
        for (const auto &r : runs) sruns.push_back({r.seq, r.rows, r.carry < 0 ? 0 : r.carry, r.drop});
        session_->keep_verify_batch(sruns);
    }
    void save_snapshot(int slot) override { save_snapshot(0, slot); }
    int64_t snapshot_pos(int slot) const override { return snapshot_pos(0, slot); }
    bool can_restore_snapshot(int slot) const override { return can_restore_snapshot(0, slot); }
    void restore_snapshot(int slot) override { restore_snapshot(0, slot); }
    int64_t kv_pool_free_pages() const override { return session_ ? session_->kv_pool_free_pages() : 0; }
    int64_t kv_pool_total_pages() const override { return session_ ? session_->kv_pool_total_pages() : 0; }
    bool kv_tail_page_shared() const override { return kv_tail_page_shared(0); }
    int64_t kv_private_pages() const override { return kv_private_pages(0); }
    bool kv_tail_page_shared(int seq) const override {
        return session_ ? session_->kv_tail_page_shared(seq) : false;
    }
    int64_t kv_private_pages(int seq) const override {
        return session_ ? session_->kv_private_pages(seq) : 0;
    }
    int64_t probe_shared_prefix(const std::vector<int32_t> &tokens, int64_t max_tokens) const override {
        return session_ ? session_->probe_shared_prefix(tokens, max_tokens) : 0;
    }
    bool publish_shared_prefix(const std::vector<int32_t> &tokens, int64_t pos) override {
        return publish_shared_prefix(0, tokens, pos);
    }
    bool restore_shared_prefix(const std::vector<int32_t> &tokens, int64_t n_pages) override {
        return restore_shared_prefix(0, tokens, n_pages);
    }
    bool publish_shared_prefix(int seq, const std::vector<int32_t> &tokens, int64_t pos) override {
        return session_ ? session_->publish_shared_prefix(seq, tokens, pos) : false;
    }
    bool restore_shared_prefix(int seq, const std::vector<int32_t> &tokens, int64_t n_pages) override {
        return session_ ? session_->restore_shared_prefix(seq, tokens, n_pages) : false;
    }
    void export_snapshot(int slot, HostBuffer &out, int64_t from = 0) override { export_snapshot(0, slot, out, from); }
    uint64_t snapshot_bytes(int slot, int64_t from = 0) const override { return snapshot_bytes(0, slot, from); }
    void import_state(const HostBuffer &state, int64_t n, int64_t from = 0) override { import_state(0, state, n, from); }
    // Per conversation: its own state and snapshot slots.
    void reset(int seq) override { session_->reset(seq); }
    bool failed() const override { return session_ == nullptr || session_->broken(); }
    void save_snapshot(int seq, int slot) override { session_->save(seq, snap(seq, slot)); }
    int64_t snapshot_pos(int seq, int slot) const override { return snap(seq, slot).pos(); }
    bool can_restore_snapshot(int seq, int slot) const override { return session_->can_restore(seq, snap(seq, slot)); }
    void restore_snapshot(int seq, int slot) override { session_->restore(seq, snap(seq, slot)); }
    void export_snapshot(int seq, int slot, HostBuffer &out, int64_t from = 0) override;
    uint64_t snapshot_bytes(int seq, int slot, int64_t from = 0) const override;
    void import_state(int seq, const HostBuffer &state, int64_t n, int64_t from = 0) override;
    std::string state_fingerprint() const override;
    std::string describe() const override;

    void set_ablit(const AblitSpec &spec);
    void clear_ablit();

private:
    LogitRows candidate_rows(int64_t rows) const;  // session_->candidates() of the last forward, checked
    static MtpDraftCands to_draft_cands(const typename Session::MtpCands &c);  // session's cands -> LmBackend's
    // A batch's per-run masks as one [rows, words] set for want_candidates (runs without masks: every id allowed),
    // no bits when no run has any; and every run's logit bias as kernel entries over its rows (bias_out).
    LogitMasks batch_masks(const std::vector<VerifyRun> &runs, std::vector<kernels::LogitBiasEntry> &bias_out) const;
    // session_->want_candidates with masks' bits (if any) and bias entries (empty: none).
    void want_candidates(int64_t n_valid, const LogitMasks *masks, const std::vector<kernels::LogitBiasEntry> &bias,
                         bool shortlist = false);
    // The same for a one-run forward of n_logits rows: masks' bias (if any) over all of them.
    void want_candidates(int64_t n_valid, const LogitMasks *masks, int64_t n_logits, bool shortlist = false);
    bool shortlist_rows(const SamplingParams &p, int64_t at, int64_t rows, int64_t n_valid, LogitRows &out,
                        const Sampler *sampler = nullptr) const;
    LogitRows shortlist_or_full(const LogitMasks &masks, int64_t at, int64_t rows, int64_t n_valid,
                                std::vector<float> &full);
    LogitRows rows_of(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                      const LogitMasks *masks, bool verify);
    void build_session();  // session_ + snapshots_ from the settings below (the constructor and renew)
    const NgramTableRows *ngram_table() const;  // nullptr: no n-gram rows, or not from a table file
    const Model &model_;
    // The session's settings, kept so renew() builds the same one again.
    const int64_t capacity_, chunk_;
    const bool mtp_;
    const int64_t mtp_vocab_;
    const PrecisionOptions precision_;
    const KvFormat kv_;
    const int64_t n_seqs_, pool_capacity_;
    std::string draft_vocab_filter_;
    std::optional<AblitSpec> ablit_;
    std::unique_ptr<Session> session_;
    std::vector<std::vector<Snapshot>> snapshots_;  // [seq][snapshot slot]
    Snapshot &snap(int seq, int slot);
    const Snapshot &snap(int seq, int slot) const;
};

// Loads an uncensor_spec.json + direction safetensors/.st file (normalizes r to unit norm).
AblitSpec load_ablit_spec(const std::string &spec_path);
#ifndef FAF_RESOLVE_ABLIT_SPEC_PATH_DECLARED
#define FAF_RESOLVE_ABLIT_SPEC_PATH_DECLARED
// Resolves uncensor_spec.json next to the model weights or in presets/<preset_name>/.
std::string resolve_ablit_spec_path(const std::string &weights_path,
                                    const std::string &preset_name = "qwen-uncensor-think");
#endif

}  // namespace faf
