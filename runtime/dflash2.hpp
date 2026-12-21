#pragma once

#include "kernels/dflash2.hpp"
#include "kernels/draft2s.hpp"
#include "kernels/embedding.hpp"
#include "kernels/types.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"
#include "runtime/qweight.hpp"

#include <memory>
#include <string>
#include <vector>

namespace faf {

struct DFlash2Config {
    int64_t block_size = 8;
    int64_t conv_group_size = 16;
    int64_t conv_kernel_size = 2;
    int32_t mask_token_id = 248077;
    int64_t selector_rank = 256;
    int64_t selector_top_k = 16;
    std::vector<int64_t> target_layer_ids = {19, 23, 27, 31, 35};
    int64_t hidden_size = 2048;
    int64_t intermediate_size = 6144;
    int64_t head_dim = 128;
    int64_t num_attention_heads = 16;
    int64_t num_key_value_heads = 2;
    int64_t num_hidden_layers = 5;
    int64_t sliding_window = 2048;
    float eps = 1e-6f;
    float rope_theta = 10000000.0f;
    int64_t vocab_size = 248320;
    bool is_causal = false;
    bool use_hc_mixed = true;
};

struct DFlash2Result {
    std::vector<int32_t> tokens;
    std::vector<float> probs;
    std::vector<float> margins;
};

struct DFlash2LayerWeights {
    const float *input_layernorm = nullptr;
    const float *post_attention_layernorm = nullptr;

    const float *attention_conv_base = nullptr;
    QWeightView attention_conv_proj;

    QWeightView qkv_proj;   // optional fused [q_w + 2*kv_w, H]
    QWeightView kv_proj;    // optional fused [2*kv_w, H]
    QWeightView q_proj;
    QWeightView k_proj;
    QWeightView v_proj;
    QWeightView o_proj;
    const float *q_norm = nullptr;
    const float *k_norm = nullptr;

    const float *mlp_conv_base = nullptr;
    QWeightView mlp_conv_proj;

    QWeightView gate_up_proj;  // optional fused [2*I, H]
    QWeightView gate_proj;
    QWeightView up_proj;
    QWeightView down_proj;
};

class DFlash2Model {
public:
    explicit DFlash2Model(const std::string &path, hipStream_t stream = nullptr);

    const DFlash2Config &config() const { return cfg_; }
    const std::string &layout() const { return layout_; }
    uint64_t device_bytes() const { return faf_ ? faf_->device_bytes() : 0; }

    const QWeightView &fc_weight() const { return fc_weight_; }
    const float *hidden_norm() const { return hidden_norm_; }

    const std::vector<DFlash2LayerWeights> &layers() const { return layers_; }
    const float *final_norm() const { return final_norm_; }

    const QWeightView &selector_hidden_proj() const { return selector_hidden_proj_; }
    const uint16_t *selector_pred_cb() const { return selector_pred_cb_; }
    const uint16_t *selector_succ_cb() const { return selector_succ_cb_; }

private:
    std::unique_ptr<FafDevice> faf_;
    DFlash2Config cfg_;
    std::string layout_;
    QWeightView fc_weight_;
    const float *hidden_norm_ = nullptr;
    std::vector<DFlash2LayerWeights> layers_;
    const float *final_norm_ = nullptr;
    QWeightView selector_hidden_proj_;
    const uint16_t *selector_pred_cb_ = nullptr;
    const uint16_t *selector_succ_cb_ = nullptr;
};

class DFlash2Session {
public:
    DFlash2Session(std::shared_ptr<const DFlash2Model> model, int64_t max_history = 2048);

    void inject_target_features(const uint16_t *target_features, int64_t position,
                                int64_t num_tokens, hipStream_t stream);

    DFlash2Result forward_block(
        int32_t anchor_token,
        int64_t current_pos,
        int64_t draft_count,
        const void *target_embed,
        bool embed_q8,
        int64_t vocab_size,
        const QWeightView &lm_head,
        const kernels::Draft2SParams *head_2s,
        int64_t head_2s_n_valid,
        hipStream_t stream);

    void reset();
    void rewind(int64_t pos);

    int64_t valid_history() const { return valid_history_; }

private:
    std::shared_ptr<const DFlash2Model> model_;
    int64_t history_capacity_ = 2048;
    int64_t valid_history_ = 0;

    std::vector<DeviceBuffer<uint16_t>> injected_k_;
    std::vector<DeviceBuffer<uint16_t>> injected_v_;

    DeviceBuffer<uint16_t> fused_features_;
    DeviceBuffer<uint16_t> block_x_;
    DeviceBuffer<uint16_t> block_normed_;
    DeviceBuffer<uint16_t> dyn_coefs_;
    DeviceBuffer<uint16_t> conv_x_;
    DeviceBuffer<uint16_t> q_;
    DeviceBuffer<uint16_t> block_k_;
    DeviceBuffer<uint16_t> block_v_;
    DeviceBuffer<uint16_t> fused_qkv_;
    DeviceBuffer<uint16_t> fused_gate_up_;
    DeviceBuffer<uint16_t> attn_out_;
    DeviceBuffer<uint16_t> ffn_gate_;
    DeviceBuffer<uint16_t> ffn_up_;
    DeviceBuffer<uint16_t> ffn_down_;
    DeviceBuffer<float> logits_;
    DeviceBuffer<uint16_t> selector_hidden_;
    DeviceBuffer<float> topk_values_;
    DeviceBuffer<int32_t> topk_indices_;
    DeviceBuffer<int32_t> out_tokens_;
    DeviceBuffer<float> out_probs_;
    DeviceBuffer<float> out_margins_;
    PinnedHostBuffer host_tokens_;
    PinnedHostBuffer host_probs_;
    PinnedHostBuffer host_margins_;
    DeviceBuffer<kernels::EmbeddingError> emb_err_;

    DeviceBuffer<kernels::LogitCand> draft2s_cands_;
    DeviceBuffer<uint32_t> draft2s_nan_;
    DeviceBuffer<uint8_t> draft2s_ws_;
    size_t draft2s_ws_bytes_ = 0;
};

}  // namespace faf
