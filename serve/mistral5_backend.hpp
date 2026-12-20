#pragma once

// LmBackend wrapping Mistral5Model / Mistral5Session / Mistral5Snapshot.

#include "runtime/mistral5.hpp"
#include "serve/engine.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace faf {

class Mistral5Backend : public LmBackend {
public:
    Mistral5Backend(const Mistral5Model &model, int64_t capacity, int64_t chunk, bool use_mtp = true,
                    int64_t n_seqs = 1, int64_t pool_capacity = 0, bool kv_q8 = false);

    Mistral5Session &session() { return *session_; }
    void set_draft_vocab_filter(std::string f) { draft_vocab_filter_ = std::move(f); }
    void set_ablit(const AblitSpec &spec);
    void clear_ablit();
    void set_precision(kernels::AttnPrecision attn, kernels::GdpPrecision gdp) { session_->set_precision(attn, gdp); }
    uint64_t state_bytes_at(int64_t n) const { return static_cast<uint64_t>(session_->state_bytes(n, 0)); }

    int64_t capacity() const override { return session_->capacity(); }
    int64_t max_chunk() const override { return session_->max_tokens(); }
    int64_t logits_row() const override { return model_.dims().vocab; }
    int64_t max_positions() const override { return model_.dims().max_positions; }
    int n_seqs() const override { return static_cast<int>(n_seqs_); }

    int64_t pos() const override { return session_->pos(0); }
    int64_t pos(int seq) const override {
        check_seq(seq, "pos");
        return session_->pos(seq);
    }

    void reset() override;
    void reset(int seq) override;

    std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
        return session_->forward(ids, want_logits ? 1 : 0, 0);
    }
    std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits) override {
        return session_->forward(ids, n_logits, 0);
    }

    LogitRows forward_rows(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                           const LogitMasks *masks = nullptr) override {
        return forward_rows(0, ids, n_logits, cands, n_valid, masks);
    }
    LogitRows forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                           const LogitMasks *masks = nullptr) override;

    bool has_vision() const override { return model_.has_vision(); }
    LogitRows forward_image_prefill(const std::vector<int32_t> &ids, const PrefillImage &image,
                                    const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                    int64_t n_valid, const LogitMasks *masks = nullptr) override {
        return forward_image_prefill(0, ids, image, pos3, n_logits, cands, n_valid, masks);
    }
    LogitRows forward_image_prefill(int seq, const std::vector<int32_t> &ids, const PrefillImage &image,
                                    const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                    int64_t n_valid, const LogitMasks *masks = nullptr) override;
    BackendStats backend_stats() const override;

    bool has_mtp() const override { return mtp_; }
    int64_t max_verify_rows() const override {
        return std::min(max_chunk(), Mistral5Session::kMaxVerifyRows);
    }
    float mtp_draft_step_ms() const override { return 1.0f; }
    float mtp_draft_extra_ms(int64_t pos) const override;
    float mtp_verify_extra_ms(int64_t pos, int64_t rows) const override;
    std::vector<float> forward_mtp(int32_t token_id, int64_t step) override {
        return session_->forward_mtp(token_id, step, 0);
    }
    Top2 forward_mtp_top2(int32_t token_id, int64_t step, float inv_T = 1.0f) override {
        return forward_mtp_top2(0, token_id, step, inv_T);
    }
    Top2 forward_mtp_top2(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f) override;
    std::vector<Top2> forward_mtp_top2_batch(const std::vector<MtpDraftRun> &runs) override;
    std::vector<MtpDraftCands> forward_mtp_cands_batch(const std::vector<MtpDraftRun> &runs) override;
    bool supports_draft_cands() const override { return mtp_; }
    bool supports_shortlist() const override { return model_.has_lm_head_2s(); }
    MtpDraftCands forward_mtp_cands(int32_t token_id, int64_t step, float inv_T = 1.0f,
                                    int64_t n_valid = 0) override {
        return forward_mtp_cands(0, token_id, step, inv_T, n_valid);
    }
    MtpDraftCands forward_mtp_cands(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f,
                                    int64_t n_valid = 0) override;

    std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool cands, int64_t n_valid) override;
    void keep_verify(int seq, int64_t rows, int32_t carry) override;
    void keep_verify_batch(const std::vector<VerifyResolve> &runs) override;
    void drop_verify(int seq) override;

    void save_snapshot(int slot) override { save_snapshot(0, slot); }
    void save_snapshot(int seq, int slot) override;
    int64_t snapshot_pos(int slot) const override { return snapshot_pos(0, slot); }
    int64_t snapshot_pos(int seq, int slot) const override;
    bool can_restore_snapshot(int slot) const override { return can_restore_snapshot(0, slot); }
    bool can_restore_snapshot(int seq, int slot) const override;
    void restore_snapshot(int slot) override { restore_snapshot(0, slot); }
    void restore_snapshot(int seq, int slot) override;

    int64_t kv_pool_free_pages() const override { return session_ ? session_->kv_pool_free_pages() : 0; }
    int64_t kv_pool_total_pages() const override { return session_ ? session_->kv_pool_total_pages() : 0; }
    bool kv_tail_page_shared() const override { return kv_tail_page_shared(0); }
    int64_t kv_private_pages() const override { return kv_private_pages(0); }
    bool kv_tail_page_shared(int seq) const override {
        check_seq(seq, "kv_tail_page_shared");
        return session_ ? session_->kv_tail_page_shared(seq) : false;
    }
    int64_t kv_private_pages(int seq) const override {
        check_seq(seq, "kv_private_pages");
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
        check_seq(seq, "publish_shared_prefix");
        return session_ ? session_->publish_shared_prefix(seq, tokens, pos) : false;
    }
    bool restore_shared_prefix(int seq, const std::vector<int32_t> &tokens, int64_t n_pages) override {
        check_seq(seq, "restore_shared_prefix");
        return session_ ? session_->restore_shared_prefix(seq, tokens, n_pages) : false;
    }

    void export_snapshot(int slot, HostBuffer &out, int64_t from = 0) override { export_snapshot(0, slot, out, from); }
    void export_snapshot(int seq, int slot, HostBuffer &out, int64_t from = 0) override;
    uint64_t snapshot_bytes(int slot, int64_t from = 0) const override { return snapshot_bytes(0, slot, from); }
    uint64_t snapshot_bytes(int seq, int slot, int64_t from = 0) const override;
    void import_state(const HostBuffer &state, int64_t n, int64_t from = 0) override { import_state(0, state, n, from); }
    void import_state(int seq, const HostBuffer &state, int64_t n, int64_t from = 0) override;
    std::string state_fingerprint() const override;

    std::string describe() const override;

private:
    LogitRows candidate_rows(int64_t rows) const;
    void prepare_candidates(int64_t n_valid, const LogitMasks *masks, int64_t n_logits, bool shortlist = false);
    // Rows [at, at + rows) of the last forward as shortlist rows, when every one of them covers p (shortlist_covers).
    bool shortlist_rows(const SamplingParams &p, int64_t at, int64_t rows, int64_t n_valid, LogitRows &out,
                        const Sampler *sampler = nullptr) const;
    // A logits forward that asked for shortlist rows: them where they cover, else the exact full rows (masked).
    LogitRows shortlist_or_full(const LogitMasks &masks, int64_t at, int64_t rows, int64_t n_valid,
                                std::vector<float> &full);

    const Mistral5Model &model_;
    int64_t n_seqs_ = 1;
    bool mtp_ = false;
    std::string draft_vocab_filter_;
    std::unique_ptr<Mistral5Session> session_;
    std::optional<AblitSpec> ablit_;
    std::vector<std::vector<Mistral5Snapshot>> snapshots_;
    std::vector<std::vector<bool>> snap_valid_;
};

}  // namespace faf
