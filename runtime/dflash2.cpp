#include "runtime/dflash2.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/embedding.hpp"
#include "kernels/residual.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <sstream>

namespace faf {

using kernels::Act;

namespace {

std::vector<int64_t> parse_csv_i64(const std::string &s) {
    std::vector<int64_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoll(item));
    }
    return out;
}

}  // namespace

DFlash2Model::DFlash2Model(const std::string &path, hipStream_t stream) {
    std::string file_path = path;
    if (std::filesystem::is_directory(path)) {
        file_path = path + "/dflash2.faf";
    }
    FAF_CHECK(std::filesystem::exists(file_path), "DFlash2Model: file not found: ", file_path);

    faf_ = std::make_unique<FafDevice>(file_path);
    const FafFile &f = faf_->file();
    FAF_CHECK(f.meta("arch") == "dflash2", "DFlash2Model: expected arch=dflash2 in ", file_path);

    cfg_.hidden_size = std::stoll(f.meta("hidden_size"));
    cfg_.intermediate_size = std::stoll(f.meta("intermediate_size"));
    cfg_.num_attention_heads = std::stoll(f.meta("num_attention_heads"));
    cfg_.num_key_value_heads = std::stoll(f.meta("num_key_value_heads"));
    cfg_.head_dim = std::stoll(f.meta("head_dim"));
    cfg_.num_hidden_layers = std::stoll(f.meta("num_hidden_layers"));
    cfg_.sliding_window = std::stoll(f.meta("sliding_window"));
    cfg_.rope_theta = std::stof(f.meta("rope_theta"));
    cfg_.eps = std::stof(f.meta("eps"));
    cfg_.vocab_size = std::stoll(f.meta("vocab_size"));
    cfg_.block_size = std::stoll(f.meta("block_size"));
    cfg_.conv_group_size = std::stoll(f.meta("conv_group_size"));
    cfg_.conv_kernel_size = std::stoll(f.meta("conv_kernel_size"));
    cfg_.mask_token_id = (int32_t)std::stoll(f.meta("mask_token_id"));
    cfg_.selector_rank = std::stoll(f.meta("selector_rank"));
    cfg_.selector_top_k = std::stoll(f.meta("selector_top_k"));
    cfg_.target_layer_ids = parse_csv_i64(f.meta("target_layer_ids"));
    auto meta_or = [&](const char *k) -> std::string {
        auto it = f.meta().find(k);
        return it != f.meta().end() ? it->second : std::string();
    };
    const std::string m_causal = meta_or("is_causal");
    cfg_.is_causal = m_causal.empty() ? false : (m_causal == "1" || m_causal == "true");
    const std::string m_feat = meta_or("target_feature");
    cfg_.use_hc_mixed = m_feat.empty() ? (cfg_.hidden_size == 2048) : (m_feat == "hc_mixed");
    // In Qwen4-35B-A3B, HF hidden_states[l+1] (output of layer l) is fed into layer l+1's hc_attn mixer.
    // Both v4 and v5 packs store 0-based layer outputs {19,23,27,31,35}, so tap hc_mixed at lid+1.
    if (cfg_.use_hc_mixed && cfg_.hidden_size == 2048 &&
        cfg_.target_layer_ids == std::vector<int64_t>{19, 23, 27, 31, 35}) {
        for (int64_t &lid : cfg_.target_layer_ids) lid += 1;
    }
    layout_ = f.meta("layout");

    const int64_t H = cfg_.hidden_size;
    const int64_t I = cfg_.intermediate_size;
    const int64_t q_w = cfg_.num_attention_heads * cfg_.head_dim;
    const int64_t kv_w = cfg_.num_key_value_heads * cfg_.head_dim;
    const int64_t conv_proj_out = 2 * cfg_.conv_kernel_size * (H / cfg_.conv_group_size);
    const int64_t n_taps = (int64_t)cfg_.target_layer_ids.size();

    fc_weight_ = faf_->qw("fc.weight", {H, n_taps * H});
    hidden_norm_ = faf_->f32("hidden_norm.weight", {H});

    layers_.resize((size_t)cfg_.num_hidden_layers);
    for (int64_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto &lw = layers_[(size_t)l];

        lw.input_layernorm = faf_->f32(p + "input_layernorm.weight", {H});
        lw.attention_conv_base = faf_->f32(p + "attention_conv.base_kernel", {2, cfg_.conv_kernel_size, H});
        lw.attention_conv_proj = faf_->qw(p + "attention_conv.kernel_projection.weight", {conv_proj_out, H});

        if (f.find(p + "self_attn.qkv_proj.weight") != nullptr) {
            lw.qkv_proj = faf_->qw(p + "self_attn.qkv_proj.weight", {q_w + 2 * kv_w, H});
        } else if (f.find(p + "self_attn.kv_proj.weight") != nullptr) {
            lw.q_proj = faf_->qw(p + "self_attn.q_proj.weight", {q_w, H});
            lw.kv_proj = faf_->qw(p + "self_attn.kv_proj.weight", {2 * kv_w, H});
        } else {
            lw.q_proj = faf_->qw(p + "self_attn.q_proj.weight", {q_w, H});
            lw.k_proj = faf_->qw(p + "self_attn.k_proj.weight", {kv_w, H});
            lw.v_proj = faf_->qw(p + "self_attn.v_proj.weight", {kv_w, H});
        }
        lw.o_proj = faf_->qw(p + "self_attn.o_proj.weight", {H, q_w});
        lw.q_norm = faf_->f32(p + "self_attn.q_norm.weight", {cfg_.head_dim});
        lw.k_norm = faf_->f32(p + "self_attn.k_norm.weight", {cfg_.head_dim});

        lw.post_attention_layernorm = faf_->f32(p + "post_attention_layernorm.weight", {H});
        lw.mlp_conv_base = faf_->f32(p + "mlp_conv.base_kernel", {2, cfg_.conv_kernel_size, H});
        lw.mlp_conv_proj = faf_->qw(p + "mlp_conv.kernel_projection.weight", {conv_proj_out, H});

        if (f.find(p + "mlp.gate_up_proj.weight") != nullptr) {
            lw.gate_up_proj = faf_->qw(p + "mlp.gate_up_proj.weight", {2 * I, H});
        } else {
            lw.gate_proj = faf_->qw(p + "mlp.gate_proj.weight", {I, H});
            lw.up_proj = faf_->qw(p + "mlp.up_proj.weight", {I, H});
        }
        lw.down_proj = faf_->qw(p + "mlp.down_proj.weight", {H, I});
    }

    final_norm_ = faf_->f32("norm.weight", {H});

    selector_hidden_proj_ = faf_->qw("candidate_selector.hidden_projection.weight", {cfg_.selector_rank, H});
    selector_pred_cb_ = faf_->bf16("candidate_selector.predecessor_codebook", {cfg_.vocab_size, cfg_.selector_rank});
    selector_succ_cb_ = faf_->bf16("candidate_selector.successor_codebook", {cfg_.vocab_size, cfg_.selector_rank});

    (void)stream;
}

DFlash2Session::DFlash2Session(std::shared_ptr<const DFlash2Model> model, int64_t max_history)
    : model_(std::move(model)), history_capacity_(max_history) {
    const auto &cfg = model_->config();
    const int64_t kv_width = cfg.num_key_value_heads * cfg.head_dim;
    const int64_t q_width = cfg.num_attention_heads * cfg.head_dim;
    const int64_t conv_proj_out = 2 * cfg.conv_kernel_size * (cfg.hidden_size / cfg.conv_group_size);

    injected_k_.resize((size_t)cfg.num_hidden_layers);
    injected_v_.resize((size_t)cfg.num_hidden_layers);
    for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
        injected_k_[(size_t)l] = DeviceBuffer<uint16_t>(history_capacity_ * kv_width, "dflash2_injected_k");
        injected_v_[(size_t)l] = DeviceBuffer<uint16_t>(history_capacity_ * kv_width, "dflash2_injected_v");
    }

    constexpr int64_t max_b = 16;
    constexpr int64_t kMaxInjChunk = 64;
    fused_features_ = DeviceBuffer<uint16_t>(kMaxInjChunk * cfg.hidden_size, "dflash2_fused");
    block_x_ = DeviceBuffer<uint16_t>(max_b * cfg.hidden_size, "dflash2_block_x");
    block_normed_ = DeviceBuffer<uint16_t>(kMaxInjChunk * cfg.hidden_size, "dflash2_block_normed");
    dyn_coefs_ = DeviceBuffer<uint16_t>(max_b * conv_proj_out, "dflash2_dyn_coefs");
    conv_x_ = DeviceBuffer<uint16_t>(max_b * cfg.hidden_size, "dflash2_conv_x");
    q_ = DeviceBuffer<uint16_t>(max_b * q_width, "dflash2_q");
    block_k_ = DeviceBuffer<uint16_t>(kMaxInjChunk * kv_width, "dflash2_block_k");
    block_v_ = DeviceBuffer<uint16_t>(kMaxInjChunk * kv_width, "dflash2_block_v");
    fused_qkv_ = DeviceBuffer<uint16_t>(kMaxInjChunk * (q_width + 2 * kv_width), "dflash2_fused_qkv");
    fused_gate_up_ = DeviceBuffer<uint16_t>(max_b * 2 * cfg.intermediate_size, "dflash2_fused_gate_up");
    attn_out_ = DeviceBuffer<uint16_t>(max_b * q_width, "dflash2_attn_out");
    ffn_gate_ = DeviceBuffer<uint16_t>(max_b * cfg.intermediate_size, "dflash2_ffn_gate");
    ffn_up_ = DeviceBuffer<uint16_t>(max_b * cfg.intermediate_size, "dflash2_ffn_up");
    ffn_down_ = DeviceBuffer<uint16_t>(max_b * cfg.hidden_size, "dflash2_ffn_down");
    logits_ = DeviceBuffer<float>(max_b * cfg.vocab_size, "dflash2_logits");
    selector_hidden_ = DeviceBuffer<uint16_t>(max_b * cfg.selector_rank, "dflash2_selector_hidden");
    topk_values_ = DeviceBuffer<float>(max_b * cfg.selector_top_k, "dflash2_topk_v");
    topk_indices_ = DeviceBuffer<int32_t>(max_b * cfg.selector_top_k, "dflash2_topk_ix");
    out_tokens_ = DeviceBuffer<int32_t>(max_b, "dflash2_out_tokens");
    out_probs_ = DeviceBuffer<float>(max_b, "dflash2_out_probs");
    out_margins_ = DeviceBuffer<float>(max_b, "dflash2_out_margins");
    host_tokens_ = PinnedHostBuffer(max_b * sizeof(int32_t), "dflash2_host_tokens");
    host_probs_ = PinnedHostBuffer(max_b * sizeof(float), "dflash2_host_probs");
    host_margins_ = PinnedHostBuffer(max_b * sizeof(float), "dflash2_host_margins");
    emb_err_ = DeviceBuffer<kernels::EmbeddingError>(1, "dflash2_emb_err");

    draft2s_cands_ = DeviceBuffer<kernels::LogitCand>(max_b * kernels::kLogitCands, "dflash2_draft2s_cands");
    draft2s_nan_ = DeviceBuffer<uint32_t>(max_b, "dflash2_draft2s_nan");
}

void DFlash2Session::reset() {
    valid_history_ = 0;
}

void DFlash2Session::rewind(int64_t pos) {
    valid_history_ = std::min(valid_history_, pos);
}

void DFlash2Session::inject_target_features(const uint16_t *target_features, int64_t position,
                                            int64_t num_tokens, hipStream_t stream) {
    if (num_tokens <= 0) return;
    const auto &cfg = model_->config();
    const int64_t kv_width = cfg.num_key_value_heads * cfg.head_dim;
    const int64_t n_taps = (int64_t)cfg.target_layer_ids.size();

    if (num_tokens > history_capacity_) {
        const int64_t skip = num_tokens - history_capacity_;
        target_features += skip * (n_taps * cfg.hidden_size);
        position += skip;
        num_tokens = history_capacity_;
    }

    for (int64_t offset = 0; offset < num_tokens;) {
        const int64_t chunk = std::min<int64_t>(64, num_tokens - offset);
        const uint16_t *chunk_in = target_features + offset * (n_taps * cfg.hidden_size);
        const int64_t chunk_pos = position + offset;

        kernels::linear_qw(chunk_in, model_->fc_weight(), fused_features_.get(), chunk, Act::BF16, Act::BF16, stream);
        kernels::dflash2_rmsnorm(fused_features_.get(), model_->hidden_norm(),
                                 block_normed_.get(), chunk, cfg.hidden_size, cfg.eps, Act::BF16, stream);

        for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto &lw = model_->layers()[(size_t)l];
            if (lw.qkv_proj.bits != 0) {
                const int64_t q_width = cfg.num_attention_heads * cfg.head_dim;
                kernels::linear_qw(block_normed_.get(), lw.qkv_proj, fused_qkv_.get(), chunk, Act::BF16, Act::BF16, stream);
                kernels::dflash2_split_rows3_bf16(fused_qkv_.get(), q_.get(), block_k_.get(), block_v_.get(),
                                                  chunk, q_width, kv_width, kv_width, stream);
            } else if (lw.kv_proj.bits != 0) {
                kernels::linear_qw(block_normed_.get(), lw.kv_proj, fused_qkv_.get(), chunk, Act::BF16, Act::BF16, stream);
                kernels::dflash2_split_rows2_bf16(fused_qkv_.get(), block_k_.get(), block_v_.get(),
                                                  chunk, kv_width, kv_width, stream);
            } else {
                kernels::linear_qw(block_normed_.get(), lw.k_proj, block_k_.get(), chunk, Act::BF16, Act::BF16, stream);
                kernels::linear_qw(block_normed_.get(), lw.v_proj, block_v_.get(), chunk, Act::BF16, Act::BF16, stream);
            }
            kernels::dflash2_qk_norm_rope_bf16(nullptr, block_k_.get(), nullptr, lw.k_norm,
                                               chunk, 0, cfg.num_key_value_heads,
                                               cfg.head_dim, chunk_pos, cfg.rope_theta, cfg.eps, stream);
            kernels::dflash2_kv_ring_store_bf16(block_k_.get(), block_v_.get(),
                                                injected_k_[(size_t)l].get(), injected_v_[(size_t)l].get(),
                                                chunk, chunk_pos, history_capacity_, kv_width, stream);
        }
        offset += chunk;
    }
    valid_history_ = position + num_tokens;
}

DFlash2Result DFlash2Session::forward_block(
    int32_t anchor_token,
    int64_t current_pos,
    int64_t draft_count,
    const void *target_embed,
    bool embed_q8,
    int64_t vocab_size,
    const QWeightView &lm_head,
    const kernels::Draft2SParams *head_2s,
    int64_t head_2s_n_valid,
    hipStream_t stream) {

    const auto &cfg = model_->config();
    draft_count = std::min<int64_t>(draft_count, cfg.block_size - 1);
    if (draft_count <= 0) return {};

    const int64_t block_count = draft_count + 1;

    int32_t *h_tokens = reinterpret_cast<int32_t *>(host_tokens_.get());
    float *h_probs = reinterpret_cast<float *>(host_probs_.get());
    float *h_margins = reinterpret_cast<float *>(host_margins_.get());
    h_tokens[0] = anchor_token;
    for (int64_t i = 1; i < block_count; ++i) {
        h_tokens[i] = cfg.mask_token_id;
    }
    FAF_HIP_CHECK(hipMemcpyAsync(out_tokens_.get(), h_tokens, (size_t)block_count * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream),
                  "DFlash2Session: uploading token block");

    kernels::reset_embedding_error(emb_err_.get(), stream);
    if (embed_q8) {
        const auto *q8_table = reinterpret_cast<const Q8DeviceView *>(target_embed);
        kernels::embedding_lookup(out_tokens_.get(), block_count, *q8_table, block_x_.get(),
                                  Act::BF16, emb_err_.get(), stream, 1, cfg.hidden_size);
    } else {
        const auto *bf16_table = reinterpret_cast<const uint16_t *>(target_embed);
        kernels::embedding_lookup(out_tokens_.get(), block_count, bf16_table, vocab_size,
                                  cfg.hidden_size, block_x_.get(), Act::BF16, emb_err_.get(), stream);
    }

    for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto &lw = model_->layers()[(size_t)l];

        kernels::dflash2_rmsnorm(block_x_.get(), lw.input_layernorm, block_normed_.get(),
                                 block_count, cfg.hidden_size, cfg.eps, Act::BF16, stream);
        kernels::linear_qw(block_normed_.get(), lw.attention_conv_proj, dyn_coefs_.get(),
                           block_count, Act::BF16, Act::BF16, stream);
        kernels::dflash2_dynconv_bf16(block_normed_.get(), dyn_coefs_.get(), lw.attention_conv_base,
                                      conv_x_.get(), block_count, cfg.hidden_size,
                                      cfg.conv_kernel_size, cfg.conv_group_size, 0, stream);

        if (lw.qkv_proj.bits != 0) {
            const int64_t q_w = cfg.num_attention_heads * cfg.head_dim;
            const int64_t kv_w = cfg.num_key_value_heads * cfg.head_dim;
            kernels::linear_qw(conv_x_.get(), lw.qkv_proj, fused_qkv_.get(), block_count, Act::BF16, Act::BF16, stream);
            kernels::dflash2_split_rows3_bf16(fused_qkv_.get(), q_.get(), block_k_.get(), block_v_.get(),
                                              block_count, q_w, kv_w, kv_w, stream);
        } else if (lw.kv_proj.bits != 0) {
            const int64_t kv_w = cfg.num_key_value_heads * cfg.head_dim;
            kernels::linear_qw(conv_x_.get(), lw.q_proj, q_.get(), block_count, Act::BF16, Act::BF16, stream);
            kernels::linear_qw(conv_x_.get(), lw.kv_proj, fused_qkv_.get(), block_count, Act::BF16, Act::BF16, stream);
            kernels::dflash2_split_rows2_bf16(fused_qkv_.get(), block_k_.get(), block_v_.get(),
                                              block_count, kv_w, kv_w, stream);
        } else {
            kernels::linear_qw(conv_x_.get(), lw.q_proj, q_.get(), block_count, Act::BF16, Act::BF16, stream);
            kernels::linear_qw(conv_x_.get(), lw.k_proj, block_k_.get(), block_count, Act::BF16, Act::BF16, stream);
            kernels::linear_qw(conv_x_.get(), lw.v_proj, block_v_.get(), block_count, Act::BF16, Act::BF16, stream);
        }

        kernels::dflash2_qk_norm_rope_bf16(q_.get(), block_k_.get(), lw.q_norm, lw.k_norm,
                                           block_count, cfg.num_attention_heads, cfg.num_key_value_heads,
                                           cfg.head_dim, current_pos, cfg.rope_theta, cfg.eps, stream);

        kernels::dflash2_noncausal_attention_bf16(
            q_.get(), injected_k_[(size_t)l].get(), injected_v_[(size_t)l].get(), block_k_.get(), block_v_.get(),
            attn_out_.get(), current_pos, std::min(current_pos, valid_history_), block_count,
            cfg.sliding_window, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
            1.0f / std::sqrt((float)cfg.head_dim), history_capacity_, cfg.is_causal, stream);

        kernels::linear_qw(attn_out_.get(), lw.o_proj, conv_x_.get(), block_count, Act::BF16, Act::BF16, stream);
        kernels::dflash2_dynconv_bf16(conv_x_.get(), dyn_coefs_.get(), lw.attention_conv_base,
                                      block_normed_.get(), block_count, cfg.hidden_size,
                                      cfg.conv_kernel_size, cfg.conv_group_size, 1, stream);
        kernels::residual_add(block_x_.get(), block_normed_.get(), block_count * cfg.hidden_size,
                              Act::BF16, stream);

        kernels::dflash2_rmsnorm(block_x_.get(), lw.post_attention_layernorm, block_normed_.get(),
                                 block_count, cfg.hidden_size, cfg.eps, Act::BF16, stream);
        kernels::linear_qw(block_normed_.get(), lw.mlp_conv_proj, dyn_coefs_.get(),
                           block_count, Act::BF16, Act::BF16, stream);
        kernels::dflash2_dynconv_bf16(block_normed_.get(), dyn_coefs_.get(), lw.mlp_conv_base,
                                      conv_x_.get(), block_count, cfg.hidden_size,
                                      cfg.conv_kernel_size, cfg.conv_group_size, 0, stream);

        if (lw.gate_up_proj.bits != 0) {
            kernels::linear_qw(conv_x_.get(), lw.gate_up_proj, fused_gate_up_.get(), block_count, Act::BF16, Act::BF16, stream);
            kernels::dflash2_silu_mul_fused_bf16(fused_gate_up_.get(), ffn_gate_.get(), block_count, cfg.intermediate_size, stream);
        } else {
            kernels::linear_qw(conv_x_.get(), lw.gate_proj, ffn_gate_.get(), block_count, Act::BF16, Act::BF16, stream);
            kernels::linear_qw(conv_x_.get(), lw.up_proj, ffn_up_.get(), block_count, Act::BF16, Act::BF16, stream);
            kernels::dflash2_silu_mul_bf16(ffn_gate_.get(), ffn_up_.get(), block_count * cfg.intermediate_size, stream);
        }
        kernels::linear_qw(ffn_gate_.get(), lw.down_proj, ffn_down_.get(), block_count, Act::BF16, Act::BF16, stream);

        kernels::dflash2_dynconv_bf16(ffn_down_.get(), dyn_coefs_.get(), lw.mlp_conv_base,
                                      block_normed_.get(), block_count, cfg.hidden_size,
                                      cfg.conv_kernel_size, cfg.conv_group_size, 1, stream);
        kernels::residual_add(block_x_.get(), block_normed_.get(), block_count * cfg.hidden_size,
                              Act::BF16, stream);
    }

    kernels::dflash2_rmsnorm(block_x_.get(), model_->final_norm(), block_normed_.get(),
                             block_count, cfg.hidden_size, cfg.eps, Act::BF16, stream);

    const uint16_t *draft_states = block_normed_.get() + cfg.hidden_size;

    kernels::linear_qw(draft_states, model_->selector_hidden_proj(), selector_hidden_.get(),
                       draft_count, Act::BF16, Act::BF16, stream);

    if (head_2s != nullptr && head_2s->E_bf16 != nullptr) {
        const size_t need = kernels::draft2s_workspace_bytes(16, head_2s->V, head_2s->R, head_2s->cap);
        if (need > draft2s_ws_bytes_) {
            draft2s_ws_ = DeviceBuffer<uint8_t>(need, "dflash2_draft2s_ws");
            draft2s_ws_bytes_ = need;
        }
        const int64_t n_valid = (head_2s_n_valid > 0) ? head_2s_n_valid : head_2s->V;
        kernels::draft2s_forward(draft_states, *head_2s, draft_count, n_valid, nullptr,
                                 nullptr, nullptr, nullptr, nullptr,
                                 draft2s_cands_.get(), draft2s_nan_.get(), nullptr,
                                 draft2s_ws_.get(), draft2s_ws_bytes_, stream);
        kernels::dflash2_unpack_cands(draft2s_cands_.get(), draft_count, cfg.selector_top_k,
                                      topk_values_.get(), topk_indices_.get(), stream);
    } else {
        kernels::linear_qw(draft_states, lm_head, logits_.get(), draft_count, Act::BF16, Act::F32, stream);
        kernels::dflash2_topk(logits_.get(), draft_count, cfg.vocab_size, cfg.selector_top_k,
                              topk_values_.get(), topk_indices_.get(), stream);
    }

    kernels::dflash2_selector_walk_bf16(topk_values_.get(), topk_indices_.get(), selector_hidden_.get(),
                                        model_->selector_pred_cb(), model_->selector_succ_cb(),
                                        anchor_token, out_tokens_.get(), out_probs_.get(), out_margins_.get(),
                                        draft_count, cfg.selector_top_k, cfg.selector_rank, stream);

    FAF_HIP_CHECK(hipMemcpyAsync(h_tokens, out_tokens_.get(), (size_t)draft_count * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream),
                  "DFlash2Session: downloading drafted tokens");
    FAF_HIP_CHECK(hipMemcpyAsync(h_probs, out_probs_.get(), (size_t)draft_count * sizeof(float),
                                 hipMemcpyDeviceToHost, stream),
                  "DFlash2Session: downloading drafted probs");
    FAF_HIP_CHECK(hipMemcpyAsync(h_margins, out_margins_.get(), (size_t)draft_count * sizeof(float),
                                 hipMemcpyDeviceToHost, stream),
                  "DFlash2Session: downloading drafted margins");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "DFlash2Session: wait for draft");

    DFlash2Result out;
    out.tokens.assign(h_tokens, h_tokens + draft_count);
    out.probs.assign(h_probs, h_probs + draft_count);
    out.margins.assign(h_margins, h_margins + draft_count);
    return out;
}

}  // namespace faf
