#pragma once

// Mistral 5 Nano (mistral5) text model on GPU:
//   - 3-stream Wide Residual backbone (num_residuals=3, max_forget=0.1)
//   - 40 blocks: 32 Householder-3 Gated DeltaProduct (GDP) + 8 NoPE DSA Sparse MQA
//   - 4 Dense FFNs (clamped_relu2) + 28 Latent-Shortcut MXFP4 MoE (512 experts, top-10) + 1 shared expert
//   - Optional 1-layer MTP draft head

#include "kernels/ablit.hpp"
#include "kernels/attention_gqa.hpp"
#include "kernels/embedding.hpp"
#include "kernels/gdp.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/logits_bias.hpp"
#include "kernels/logits_topk.hpp"
#include "kernels/mtp_pick.hpp"
#include "kernels/types.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"
#include "runtime/gdn_branch_cache.hpp"
#include "runtime/head_build.hpp"
#include "runtime/kv_page_pool.hpp"
#include "runtime/mxfp4_device.hpp"
#include "runtime/prefill_profile.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q8_device.hpp"
#include "runtime/qweight.hpp"
#include "runtime/vision_tower.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace faf {

struct Mistral5BlockInfo {
    char mixer = 'M';  // 'M' = GDP, '*' = DSA
    char ffn = 0;      // '-' = Dense, 'E' = MoE, 0 = none
    int state_idx = 0; // index into GDP states (if 'M') or DSA KV caches (if '*')
};

kernels::GdpPrecision parse_gdp_precision(const std::string &v);
std::string describe_precision(kernels::AttnPrecision attn, kernels::GdpPrecision gdp);  // "gdp=half-u attention=fast"

struct Mistral5Dims {
    int64_t d = 3072, n_blocks = 40, head_dim = 256, n_heads = 16, n_kv_heads = 1;
    int64_t hidden_dim = 12288, vocab = 262144, max_positions = 1048576;
    float norm_eps = 1e-5f, clamp_scale = 16.0f;

    int64_t dsa_topk = 2048, idx_heads = 4, idx_dim = 128;
    float dsa_norm_eps = 1e-6f;

    int64_t experts = 512, top_k = 10, exp_hidden = 4096, exp_latent = 768;
    float routed_scale = 3.16f;

    int64_t gdp_hk = 24, gdp_hv = 24, gdp_dk = 128, gdp_dv = 64, gdp_conv = 4, gdp_nh = 3;
    int64_t num_res = 3;
    float max_forget = 0.1f;

    std::string hybrid_layer_pattern;
    std::vector<Mistral5BlockInfo> blocks;
    int n_gdp = 0, n_dsa = 0;

    int64_t gdp_conv_c() const { return gdp_hk * gdp_dk + gdp_hk * gdp_nh * gdp_dk + gdp_hv * gdp_nh * gdp_dv; }
    int64_t gdp_o_dim() const { return gdp_hv * gdp_dv; }
    int64_t q_dim() const { return n_heads * head_dim; }
    int64_t kv_dim() const { return n_kv_heads * head_dim; }
};

class Mistral5Model {
public:
    Mistral5Model(const std::string &weights_path, kernels::Act act, bool allow_truncated = false,
                  const std::string &vision_path = "");

    const Mistral5Dims &dims() const { return dims_; }
    kernels::Act act() const { return act_; }
    const FafDevice &weights() const { return *w_; }
    bool truncated() const { return truncated_; }
    bool has_mtp() const { return has_mtp_; }
    bool has_vision() const { return vision_ != nullptr; }
    const PixtralVisionTower &vision() const {
        FAF_CHECK(vision_ != nullptr, "Mistral5Model::vision: no vision.faf loaded");
        return *vision_;
    }
    int32_t image_token_id() const { return image_token_id_; }

    struct Block {
        const float *attn_read_logit = nullptr;
        const float *attn_write_logit = nullptr;
        const float *attn_ret_logit = nullptr;
        const float *attn_norm = nullptr;

        // GDP ('M')
        QWeightView gdp_in_proj;
        const uint16_t *gdp_decay_beta = nullptr;
        const float *gdp_conv1d = nullptr;
        const float *gdp_A_log = nullptr;
        const float *gdp_dt_bias = nullptr;
        const float *gdp_o_norm = nullptr;
        QWeightView gdp_wo;

        // DSA ('*')
        QWeightView attn_qkv, attn_wo;
        const float *idx_q_norm_w = nullptr, *idx_q_norm_b = nullptr;
        QWeightView idx_wq_b;
        const uint16_t *idx_wk = nullptr;
        const float *idx_k_norm_w = nullptr, *idx_k_norm_b = nullptr;
        const float *idx_weights_proj = nullptr;

        // FFN ('-' or 'E')
        const float *ffn_read_logit = nullptr;
        const float *ffn_write_logit = nullptr;
        const float *ffn_ret_logit = nullptr;
        const float *ffn_norm = nullptr;

        // Dense ('-')
        QWeightView ffn_w1, ffn_w2;

        // MoE ('E')
        const float *moe_shortcut_read_logit = nullptr;
        const float *moe_shortcut_pre_norm = nullptr;
        const uint16_t *moe_gate = nullptr;
        const float *moe_router_bias = nullptr;
        QWeightView moe_down_proj;
        const float *moe_expert_norm = nullptr;
        QWeightView moe_up_proj;
        QWeightView shared_w1, shared_w2;
        Mxfp4DeviceView experts_w1, experts_w2;
    };

    struct MtpHead {
        QWeightView mtp_linear;
        const float *mtp_norm = nullptr;
        const float *mtp_norm_e = nullptr;
        const float *mtp_norm_h = nullptr;
        Block block;  // single-stream DSA + MoE (no wide_residual logits)
    };

    struct Head2S {
        DeviceBuffer<uint16_t> E_bf16;
        Q4Device P_q4;
        DeviceBuffer<int32_t> row_map;
        int64_t R = 0, V = 0;
        int32_t M_cand = 0, cap = 0;
        runtime::Head2SGuard guard{};
        size_t bytes = 0;
    };

    const Block &block(int64_t i) const { return blocks_.at(static_cast<size_t>(i)); }
    const uint16_t *embed() const { return embed_; }
    bool embed_is_q8() const { return embed_is_q8_; }
    const Q8DeviceView &embed_q8() const { return embed_q8_; }
    const float *readout_logit() const { return readout_logit_; }
    const float *final_norm() const { return final_norm_; }
    const QWeightView &lm_head() const { return lm_head_; }
    const MtpHead &mtp() const { return mtp_; }

    void make_draft_head(const std::vector<int32_t> &selected_rows);
    void make_draft_head_2s(const std::vector<uint16_t> &e_bf16, int64_t R, const std::vector<int32_t> &selected_rows,
                            int32_t M_cand, int32_t cap, int threads);
    void make_lm_head_2s(const std::vector<uint16_t> &e_bf16, int64_t R, int32_t M_cand, int32_t cap, int threads);

    const QWeightView &draft_head() const { return draft_head_.bits ? draft_head_ : lm_head_; }
    size_t draft_head_bytes() const { return draft_q8_bytes_; }
    const std::vector<int32_t> &compact_to_vocab() const { return compact_to_vocab_; }
    bool has_draft_head_2s() const { return draft_head_2s_.V > 0; }
    bool has_lm_head_2s() const { return lm_head_2s_.V > 0; }
    const Head2S &draft_head_2s() const { return draft_head_2s_; }
    const Head2S &lm_head_2s() const { return lm_head_2s_; }
    size_t draft_head_2s_bytes() const { return draft_head_2s_.bytes; }
    size_t lm_head_2s_bytes() const { return lm_head_2s_.bytes; }

private:
    Mistral5Dims dims_;
    kernels::Act act_;
    bool truncated_ = false;
    bool has_mtp_ = false;
    std::unique_ptr<FafDevice> w_;
    std::vector<Block> blocks_;
    bool embed_is_q8_ = false;
    const uint16_t *embed_ = nullptr;
    Q8DeviceView embed_q8_{};
    const float *readout_logit_ = nullptr;
    const float *final_norm_ = nullptr;
    QWeightView lm_head_;
    MtpHead mtp_;
    std::unique_ptr<Q8Device> draft_q8_;
    size_t draft_q8_bytes_ = 0;
    QWeightView draft_head_;
    std::vector<int32_t> compact_to_vocab_;
    Head2S draft_head_2s_, lm_head_2s_;
    std::unique_ptr<PixtralVisionTower> vision_;
    int32_t image_token_id_ = 10;
};

struct Mistral5Snapshot {
    int64_t pos = 0;
    int64_t mtp_pos = 0;
    uint64_t reset_epoch = 0;
    std::vector<std::vector<uint8_t>> gdp_conv_states;
    std::vector<std::vector<float>> gdp_s_states;
    std::vector<std::vector<uint8_t>> kv8_tails;
    std::vector<uint8_t> last_h;
};

class Mistral5Session {
public:
    Mistral5Session(const Mistral5Model &model, int64_t capacity, int64_t max_chunk, int64_t n_seqs = 1,
                    bool use_mtp = true, int64_t pool_capacity = 0, bool kv_q8 = false);
    ~Mistral5Session();
    Mistral5Session(const Mistral5Session &) = delete;
    Mistral5Session &operator=(const Mistral5Session &) = delete;

    int64_t capacity() const { return cap_; }
    int64_t max_tokens() const { return max_chunk_; }
    bool kv_q8() const { return kv_q8_; }
    int64_t pos(int seq = 0) const;
    void reset(int seq = 0);
    void reset_all();

    Mistral5Snapshot make_snapshot(int seq = 0) const;
    void save_snapshot(Mistral5Snapshot &snap, int seq = 0) const;
    bool can_restore_snapshot(const Mistral5Snapshot &snap, int seq = 0) const;
    void restore_snapshot(const Mistral5Snapshot &snap, int seq = 0);

    size_t state_bytes(int64_t n, int64_t from = 0) const;
    void export_state(int seq, const Mistral5Snapshot &snap, uint8_t *out, size_t bytes, int64_t from = 0) const;
    void import_state(int seq, const uint8_t *in, size_t bytes, int64_t n, int64_t from = 0);

    int64_t kv_pool_free_pages() const { return kv_pool_ ? kv_pool_->free_pages() : 0; }
    int64_t kv_pool_total_pages() const { return kv_pool_ ? kv_pool_->total_pages() : 0; }
    bool kv_tail_page_shared(int seq = 0) const;
    int64_t kv_private_pages(int seq = 0) const;
    int64_t probe_shared_prefix(const std::vector<int32_t> &tokens, int64_t max_tokens) const;
    bool publish_shared_prefix(int seq, const std::vector<int32_t> &tokens, int64_t pos);
    bool restore_shared_prefix(int seq, const std::vector<int32_t> &tokens, int64_t n_pages);

    static constexpr int64_t kMaxVerifyRows = 32;

    struct Candidates {
        int64_t rows = 0;
        std::vector<kernels::LogitCand> cand;
        std::vector<uint32_t> nan;
        // The 2-stage head's exact shortlist (want_candidates(..., shortlist = true) and the head ran): per row
        // sl_cap slots, sl_cnt[r] of them real - unsorted exact logits of the gathered ids. sl_cap == 0: none (the
        // forward took the full-row head: masks, logit bias, FP32, or lm-head-2stage off).
        int64_t sl_cap = 0;
        std::vector<float> sl_v;
        std::vector<int32_t> sl_id;
        std::vector<int32_t> sl_cnt;
        std::vector<int32_t> sl_thr24;
        std::vector<float> sl_x_perp;
        float sl_guard_m0 = 0.5f;
        float sl_guard_kappa = 0.12f;
        bool sl_has_guard = false;
    };

    struct MtpTop2 {
        int32_t best = 0;
        float best_v = 0.0f, second_v = 0.0f;
        bool nan = false;
        float p_top1 = 0.0f;
    };

    struct MtpCands {
        int32_t best = 0;
        float best_v = 0.0f, second_v = 0.0f;
        bool nan = false;
        float p_top1 = 0.0f;
        int32_t id[kernels::kLogitCands]{};
        float v[kernels::kLogitCands]{};
    };

    void want_candidates(int64_t n_valid, const uint32_t *mask_bits = nullptr, int64_t mask_rows = 0,
                         int64_t mask_words = 0, const kernels::LogitBiasEntry *bias = nullptr, int64_t bias_n = 0,
                         bool shortlist = false);
    const Candidates &candidates() const { return cands_; }
    // The full logits rows [n_logits, vocab] of the last forward's logits rows, from the final hidden states it left
    // (nothing else may run on the session in between): the exact fallback for a candidate forward whose rows turn
    // out not to hold everything a request can draw. Unmasked, unbiased (the caller applies those, as for full rows).
    std::vector<float> last_full_logits();
    std::vector<float> last_full_logits_slice(int64_t at, int64_t rows);

    // Forward tokens for sequence `seq` at its current pos(), returning last `n_logits` rows [n_logits, vocab] F32
    // (or empty when `want_candidates` was called, populating `candidates()`).
    std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits = 1, int seq = 0);
    void set_ablit(const AblitSpec &spec);
    void clear_ablit();
    void set_precision(kernels::AttnPrecision attn, kernels::GdpPrecision gdp);
    kernels::AttnPrecision attention_precision() const { return attn_precision_; }
    kernels::GdpPrecision gdp_precision() const { return gdp_precision_; }

    std::vector<float> forward_image(const std::vector<int32_t> &ids, const ImageInput &image,
                                     int64_t n_logits = 1, int seq = 0);
    // Extract last-token mean-3-stream residual after each block (40 vectors of [d] F32) for refusal extraction.
    std::vector<std::vector<float>> forward_last_residuals(const std::vector<int32_t> &ids, int seq = 0);

    struct VisionStats {
        int64_t images = 0, patches = 0, merged = 0, total_ns = 0, max_ns = 0;
    };
    VisionStats vision_stats() const {
        return {vision_images_.load(), vision_patches_.load(), vision_merged_.load(), vision_ns_.load(),
                vision_max_ns_.load()};
    }

    struct BatchRun {
        int seq;
        std::span<const int32_t> ids;
    };
    struct KeepRun {
        int seq;
        int64_t rows;
        bool drop;
    };
    struct MtpDraftRun {
        int seq;
        int32_t token_id;
        int64_t step;
        float inv_T;
        int64_t n_valid;
    };

    // Runs occupy contiguous rows in request order. Resolve each sequence before reusing it
    // for an ordinary forward, and every member before starting the next verify.
    std::vector<float> forward_batch_verify(std::span<const BatchRun> runs);
    void keep_verify_batch(std::span<const KeepRun> runs);
    std::vector<MtpTop2> forward_mtp_top2_batch(std::span<const MtpDraftRun> runs);
    std::vector<MtpCands> forward_mtp_cands_batch(std::span<const MtpDraftRun> runs);

    // Fast GPU-side verify rollback: forward_verify saves GDP states to spare buffers + GDP projections for partial keep.
    std::vector<float> forward_verify(const std::vector<int32_t> &ids, int64_t n_logits, int seq = 0);
    void keep_verify(int seq, int64_t rows);
    void drop_verify(int seq);

    // Single-step MTP draft forward using saved last_h and `token_id`, returning [vocab] F32 logits.
    std::vector<float> forward_mtp(int32_t token_id, int64_t step, int seq = 0);
    MtpTop2 forward_mtp_top2(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f);
    MtpCands forward_mtp_cands(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f, int64_t n_valid = 0);

    // Captures post-final_norm (and optional MTP post-mtp_norm) hidden states in BF16 for Act-PCA calibration.
    std::vector<uint16_t> capture_calibration_hidden_states(const std::vector<int32_t> &prompt_ids,
                                                          int mtp_probe_steps = 0);

private:
    struct GdpState {
        DeviceBuffer<uint8_t> conv;
        DeviceBuffer<float> s;
    };
    struct SeqState {
        int64_t pos = 0;
        int64_t mtp_pos = 0;
        std::vector<GdpState> gdp;
        std::vector<GdpState> gdp_spare;
        std::vector<DeviceBuffer<uint8_t>> kv8_tail;
        std::vector<DeviceBuffer<uint8_t>> kv8_tail_spare;
        std::vector<int32_t> block_table;
        DeviceBuffer<int32_t> dev_block_table;
        size_t synced_pages = 0;
        int64_t ensured_rows = 0;
        uint64_t reset_epoch = 1;
        int64_t imported_at = -1;
        hipStream_t copy_stream = nullptr;
        DeviceBuffer<uint8_t> last_h;
        DeviceBuffer<uint8_t> mtp_chain_h;
        DeviceBuffer<uint8_t> verify_next_h;
        bool verify_pending = false;
        int64_t verify_pos0 = 0;
        int64_t verify_row = 0;  // Base in the packed GDP, KV8 and hidden-state rollback buffers.
        int64_t verify_T = 0;
        std::vector<int32_t> verify_ids;
        int64_t mtp_step0_pos = -1;
        int32_t mtp_step0_tok = -1;
    };

    struct Segment {
        int seq;
        int64_t first, rows, pos;
    };
    using Segments = std::span<const Segment>;

    void ensure_rows_for_write(SeqState &st, int64_t write_start, int64_t write_end);
    void truncate_rows(SeqState &st, int64_t keep);
    std::vector<float> forward_impl(const std::vector<int32_t> &ids, int64_t n_logits, int seq, bool save_verify,
                                    const ImageInput *image = nullptr,
                                    std::vector<std::vector<float>> *out_block_residuals = nullptr, Segments runs = {});
    void run_block(Segments runs, int64_t b_idx, int64_t T, bool save_verify);
    bool run_dsa_block(const Mistral5Model::Block &b, int dsa_layer_idx, Segments runs, const void *x_in, void *out,
                       int64_t T, bool x_rot_ready = false, bool save_verify = false);
    void run_dsa_attention(const Mistral5Model::Block &b, int dsa_layer_idx, const Segment &run, int64_t query0,
                           bool save_verify);
    void resolve_verify(SeqState &st, int64_t rows);
    void catch_up_mtp(std::span<const KeepRun> runs);
    void run_mtp_batch(std::span<const MtpDraftRun> runs);
    void pick_mtp_batch(std::span<const MtpDraftRun> runs, std::span<MtpTop2> picks, std::span<MtpCands> cands);
    void run_moe_ffn(const Mistral5Model::Block &b, const void *s_in, const void *f_in, void *out, int64_t T,
                     bool shared_from_rot = false);
    void run_linear(const void *x, const QWeightView &w, void *y, int64_t M, kernels::Act out_act);
    void run_embedding_lookup(const int32_t *ids, int64_t n, void *out, int64_t copies = 1, int64_t out_ts = 0);
    void run_mtp_body(int seq, int32_t token_id, int64_t step);
    void ensure_draft2s_ws(int64_t max_T, int64_t max_V, int64_t max_R, int32_t max_cap);
    void ensure_cand_ws(int64_t rows, int64_t n_valid);

    const Mistral5Model &model_;
    int64_t cap_ = 0, max_chunk_ = 0, n_seqs_ = 1, elem_bytes_ = 2;
    bool use_mtp_ = false;
    bool kv_q8_ = false;
    kernels::AttnPrecision attn_precision_ = kernels::AttnPrecision::Fast;
    kernels::GdpPrecision gdp_precision_ = kernels::GdpPrecision::HalfU;
    int64_t scores_batch_ = 64, max_logits_rows_ = 16;
    std::vector<int64_t> gdp_state_to_block_;
    hipStream_t stream_ = nullptr;
    std::unique_ptr<runtime::KvPagePool> kv_pool_;
    runtime::GdnBranchCache branch_cache_;
    std::vector<SeqState> seqs_;

    // Shared scratch buffers
    kernels::Ht4Scratch ht4_sc_;
    DeviceBuffer<uint8_t> streams_, x_buf_, mixer_out_, routed_out_, ffn_out_, s_in_buf_;
    DeviceBuffer<uint8_t> gdp_proj_, gdp_qkv_, gdp_db_, gdp_out_, gdp_normed_;
    DeviceBuffer<float> gdp_beta_, gdp_g_;
    std::vector<DeviceBuffer<uint8_t>> verify_gdp_proj_, verify_gdp_db_, verify_dsa_kv_;
    DeviceBuffer<uint8_t> verify_h_post_;
    DeviceBuffer<uint8_t> kv8_stage_;
    DeviceBuffer<uint32_t> kv8_err_;
    DeviceBuffer<uint8_t> dsa_qkv_, dsa_q_, dsa_ao_;
    DeviceBuffer<uint8_t> idx_q_in_, idx_q_, idx_k_;
    DeviceBuffer<float> idx_w_;
    DeviceBuffer<uint16_t> idx_scores_;
    DeviceBuffer<int32_t> idx_topk_;
    DeviceBuffer<uint8_t> idx_topk_ws_;
    DeviceBuffer<float> dsa_split_ws_;
    DeviceBuffer<uint8_t> ffn_mid_;
    DeviceBuffer<float> moe_logits_, moe_weights_, moe_partial_;
    DeviceBuffer<int32_t> moe_ids_;
    DeviceBuffer<uint8_t> moe_lat_, moe_x_grouped_, moe_h_, moe_e_acc_, moe_ws_;
    DeviceBuffer<uint32_t> moe_err_;
    DeviceBuffer<uint8_t> mtp_emb_batch_, mtp_h_batch_, mtp_cat_batch_;
    DeviceBuffer<uint16_t> x_packed_;
    DeviceBuffer<float> logits_buf_;
    DeviceBuffer<int32_t> ids_dev_;
    DeviceBuffer<kernels::EmbeddingError> emb_err_;

    // GPU candidate & MTP pick reduction buffers
    bool want_cands_ = false;
    bool want_shortlist_ = false;
    const uint8_t *last_lm_in_ = nullptr;  // First projected row in x_buf_ or verify_h_post_ for exact fallback.
    int64_t last_n_logits_ = 0;
    int64_t cand_n_valid_ = 0;
    const uint32_t *mask_bits_host_ = nullptr;
    int64_t mask_rows_ = 0, mask_words_ = 0;
    std::vector<kernels::LogitBiasEntry> bias_host_;
    Candidates cands_;
    DeviceBuffer<uint8_t> cand_dev_, cand_ws_, draft2s_ws_;
    size_t cand_ws_bytes_ = 0, draft2s_ws_bytes_ = 0;
    DeviceBuffer<uint32_t> mask_dev_;
    DeviceBuffer<kernels::LogitBiasEntry> bias_dev_;
    DeviceBuffer<kernels::MtpPick> mtp_pick_dev_;
    DeviceBuffer<float> inv_T_dev_;
    DeviceBuffer<uint32_t> zero_err_;
    PixtralVisionScratch pixtral_scratch_;
    std::atomic<int64_t> vision_images_{0}, vision_patches_{0}, vision_merged_{0}, vision_ns_{0}, vision_max_ns_{0};
    struct AblitState {
        int64_t rank = 1;
        bool per_layer = false;
        bool positive_only = false;
        std::vector<float> attn_w;
        std::vector<float> mlp_w;
        DeviceBuffer<float> r;
    };
    std::optional<AblitState> ablit_;
    PrefillProfiler prof_;
};

}  // namespace faf
