#include "runtime/mistral5.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/ablit.hpp"
#include "kernels/attention_mqa.hpp"
#include "kernels/clamped_relu2.hpp"
#include "kernels/draft2s.hpp"
#include "kernels/dsa_indexer.hpp"
#include "kernels/fwht.hpp"
#include "kernels/gdp.hpp"
#include "kernels/kv8.hpp"
#include "kernels/linear.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/logits_bias.hpp"
#include "kernels/logits_topk.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/moe_router.hpp"
#include "kernels/mtp_pick.hpp"
#include "kernels/norm.hpp"
#include "kernels/residual.hpp"
#include "kernels/vision.hpp"
#include "kernels/wide_residual.hpp"
#include "runtime/head_build.hpp"
#include "runtime/uniq_experts_debug.hpp"
#include "runtime/verify_profile.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace faf {

using namespace kernels;

namespace {

struct Mistral5StateHeader {
    uint32_t magic = 0x4D355354u;  // "M5ST"
    uint32_t version = 1;
    int64_t pos = 0;
    int64_t mtp_pos = 0;
    uint32_t has_mtp = 0;
    uint32_t kv_q8 = 0;
};

constexpr int64_t kKv8StageMaxRows = 262144;

void host_copy_m5(uint8_t *&cur, const void *dev, size_t bytes, bool to_host, hipStream_t stream, const char *what) {
    if (!bytes) return;
    if (to_host) {
        FAF_HIP_CHECK(hipMemcpyAsync(cur, dev, bytes, hipMemcpyDeviceToHost, stream), "Mistral5 export: ", what);
    } else {
        FAF_HIP_CHECK(hipMemcpyAsync(const_cast<void *>(dev), cur, bytes, hipMemcpyHostToDevice, stream),
                        "Mistral5 import: ", what);
    }
    cur += bytes;
}

}  // namespace

namespace {

int64_t meta_i64(const FafFile &f, const char *key, int64_t def = -1) {
    auto it = f.meta().find(key);
    if (it == f.meta().end()) {
        FAF_CHECK(def >= 0, "mistral5: missing metadata '", key, "'");
        return def;
    }
    return std::stoll(it->second);
}

float meta_f32(const FafFile &f, const char *key) {
    auto it = f.meta().find(key);
    FAF_CHECK(it != f.meta().end(), "mistral5: missing metadata '", key, "'");
    return std::stof(it->second);
}

}  // namespace

Mistral5Model::Mistral5Model(const std::string &weights_path, Act act, bool allow_truncated,
                             const std::string &vision_path)
    : act_(act) {
    w_ = std::make_unique<FafDevice>(weights_path, 8);
    const FafFile &f = w_->file();
    FAF_CHECK(f.meta().count("arch") && f.meta("arch") == "mistral5", "Mistral5Model: expected arch='mistral5'");
    truncated_ = f.meta().count("truncated") && f.meta("truncated") == "1";
    FAF_CHECK(!truncated_ || allow_truncated, "Mistral5Model: truncated weights require allow_truncated=true");

    dims_.d = meta_i64(f, "dim");
    dims_.n_blocks = meta_i64(f, "n_blocks");
    dims_.hybrid_layer_pattern = f.meta("hybrid_layer_pattern");
    dims_.head_dim = meta_i64(f, "head_dim");
    dims_.n_heads = meta_i64(f, "n_heads");
    dims_.n_kv_heads = meta_i64(f, "n_kv_heads");
    dims_.hidden_dim = meta_i64(f, "hidden_dim");
    dims_.vocab = meta_i64(f, "vocab_size");
    dims_.norm_eps = meta_f32(f, "norm_eps");
    dims_.max_positions = meta_i64(f, "max_position_embeddings");
    dims_.clamp_scale = meta_f32(f, "squared_relu_tanh_clamp_scale");

    dims_.dsa_topk = meta_i64(f, "dsa_topk");
    dims_.idx_heads = meta_i64(f, "dsa_n_heads");
    dims_.idx_dim = meta_i64(f, "dsa_head_dim");
    dims_.dsa_norm_eps = meta_f32(f, "dsa_norm_eps");

    dims_.experts = meta_i64(f, "moe_num_experts");
    dims_.top_k = meta_i64(f, "moe_top_k");
    dims_.routed_scale = meta_f32(f, "moe_routed_scale");
    dims_.exp_hidden = meta_i64(f, "moe_expert_hidden_dim");
    dims_.exp_latent = meta_i64(f, "moe_expert_latent_dim");

    dims_.gdp_hk = meta_i64(f, "gdp_n_qk_heads");
    dims_.gdp_hv = meta_i64(f, "gdp_n_v_heads");
    dims_.gdp_dk = meta_i64(f, "gdp_qk_head_dim");
    dims_.gdp_dv = meta_i64(f, "gdp_v_head_dim");
    dims_.gdp_conv = meta_i64(f, "gdp_conv_kernel_size");
    dims_.gdp_nh = meta_i64(f, "gdp_num_householder");

    dims_.num_res = meta_i64(f, "wide_residual_num_residuals");
    dims_.max_forget = meta_f32(f, "wide_residual_max_forget");
    if (!vision_path.empty()) {
        vision_ = std::make_unique<PixtralVisionTower>(vision_path, act_, dims_.d);
        FafFile vf(vision_path);
        auto it = vf.meta().find("image_token_id");
        if (it != vf.meta().end()) image_token_id_ = std::stoi(it->second);
    }

    const std::string &pat = dims_.hybrid_layer_pattern;
    for (size_t i = 0; i < pat.size() && static_cast<int64_t>(dims_.blocks.size()) < dims_.n_blocks;) {
        Mistral5BlockInfo bi;
        bi.mixer = pat[i];
        FAF_CHECK(bi.mixer == 'M' || bi.mixer == '*', "mistral5: invalid pattern char");
        bi.state_idx = (bi.mixer == 'M') ? dims_.n_gdp++ : dims_.n_dsa++;
        if (i + 1 < pat.size() && (pat[i + 1] == '-' || pat[i + 1] == 'E')) {
            bi.ffn = pat[i + 1];
            i += 2;
        } else {
            i += 1;
        }
        dims_.blocks.push_back(bi);
    }
    FAF_CHECK(static_cast<int64_t>(dims_.blocks.size()) == dims_.n_blocks, "mistral5: block count mismatch");

    const auto *emb_t = w_->file().find("tok_embeddings.weight");
    FAF_CHECK(emb_t != nullptr, "mistral5: missing tok_embeddings.weight");
    if (emb_t->encoding == FafEncoding::Q8RowMajor) {
        embed_q8_ = w_->q8("tok_embeddings.weight", {dims_.vocab, dims_.d});
        embed_is_q8_ = true;
    } else {
        embed_ = w_->bf16("tok_embeddings.weight", {dims_.vocab, dims_.d});
        embed_is_q8_ = false;
    }
    readout_logit_ = w_->f32("wide_residual_readout.read_logit", {dims_.num_res});
    final_norm_ = w_->f32("norm.weight", {dims_.d});
    lm_head_ = w_->qw("lm_head.weight", {dims_.vocab, dims_.d});

    const int64_t q_dim = dims_.q_dim(), kv_dim = dims_.kv_dim();
    const int64_t gdp_conv_c = dims_.gdp_conv_c(), gdp_o_dim = dims_.gdp_o_dim();

    auto load_dsa = [&](Block &b, const std::string &bp) {
        b.attn_qkv = w_->qw(bp + "attn_qkv", {q_dim + 2 * kv_dim, dims_.d});
        b.attn_wo = w_->qw(bp + "attn_wo", {dims_.d, q_dim});
        b.idx_q_norm_w = w_->f32(bp + "idx_q_norm_w", {dims_.d});
        b.idx_q_norm_b = w_->f32(bp + "idx_q_norm_b", {dims_.d});
        b.idx_wq_b = w_->qw(bp + "idx_wq_b", {dims_.idx_heads * dims_.idx_dim, dims_.d});
        b.idx_wk = w_->bf16(bp + "idx_wk", {dims_.idx_dim, dims_.d});
        b.idx_k_norm_w = w_->f32(bp + "idx_k_norm_w", {dims_.idx_dim});
        b.idx_k_norm_b = w_->f32(bp + "idx_k_norm_b", {dims_.idx_dim});
        b.idx_weights_proj = w_->f32(bp + "idx_weights_proj", {dims_.idx_heads, dims_.d});
    };

    auto load_moe = [&](Block &b, const std::string &bp, bool has_shortcut_logit) {
        if (has_shortcut_logit) {
            b.moe_shortcut_read_logit = w_->f32(bp + "moe_shortcut_read_logit", {dims_.num_res});
        }
        b.moe_shortcut_pre_norm = w_->f32(bp + "moe_shortcut_pre_norm", {dims_.d});
        b.moe_gate = w_->bf16(bp + "moe_gate", {dims_.experts, dims_.d});
        b.moe_router_bias = w_->f32(bp + "moe_router_bias", {dims_.experts});
        b.moe_down_proj = w_->qw(bp + "moe_down_proj", {dims_.exp_latent, dims_.d});
        b.moe_expert_norm = w_->f32(bp + "moe_expert_norm", {dims_.exp_latent});
        b.moe_up_proj = w_->qw(bp + "moe_up_proj", {dims_.d, dims_.exp_latent});
        b.shared_w1 = w_->qw(bp + "shared_w1", {dims_.exp_hidden, dims_.d});
        b.shared_w2 = w_->qw(bp + "shared_w2", {dims_.d, dims_.exp_hidden});
        b.experts_w1 = w_->mxfp4(bp + "experts.w1", {dims_.experts * dims_.exp_hidden, dims_.exp_latent});
        b.experts_w2 = w_->mxfp4(bp + "experts.w2", {dims_.experts * dims_.exp_latent, dims_.exp_hidden});
    };

    blocks_.resize(static_cast<size_t>(dims_.n_blocks));
    for (int64_t i = 0; i < dims_.n_blocks; ++i) {
        Block &b = blocks_[static_cast<size_t>(i)];
        const Mistral5BlockInfo &bi = dims_.blocks[static_cast<size_t>(i)];
        const std::string bp = "blk." + std::to_string(i) + ".";

        b.attn_read_logit = w_->f32(bp + "attn_read_logit", {dims_.num_res});
        b.attn_write_logit = w_->f32(bp + "attn_write_logit", {dims_.num_res});
        b.attn_ret_logit = w_->f32(bp + "attn_ret_logit", {dims_.num_res});
        b.attn_norm = w_->f32(bp + "attn_norm", {dims_.d});

        if (bi.mixer == 'M') {
            b.gdp_in_proj = w_->qw(bp + "gdp_in_proj", {gdp_conv_c + gdp_o_dim, dims_.d});
            b.gdp_decay_beta = w_->bf16(bp + "gdp_decay_beta", {dims_.gdp_hv + dims_.gdp_hv * dims_.gdp_nh, dims_.d});
            b.gdp_conv1d = w_->f32(bp + "gdp_conv1d", {gdp_conv_c, dims_.gdp_conv});
            b.gdp_A_log = w_->f32(bp + "gdp_A_log", {dims_.gdp_hv});
            b.gdp_dt_bias = w_->f32(bp + "gdp_dt_bias", {dims_.gdp_hv});
            b.gdp_o_norm = w_->f32(bp + "gdp_o_norm", {gdp_o_dim});
            b.gdp_wo = w_->qw(bp + "gdp_wo", {dims_.d, gdp_o_dim});
        } else {
            load_dsa(b, bp);
        }

        if (bi.ffn == '-') {
            b.ffn_read_logit = w_->f32(bp + "ffn_read_logit", {dims_.num_res});
            b.ffn_write_logit = w_->f32(bp + "ffn_write_logit", {dims_.num_res});
            b.ffn_ret_logit = w_->f32(bp + "ffn_ret_logit", {dims_.num_res});
            b.ffn_norm = w_->f32(bp + "ffn_norm", {dims_.d});
            b.ffn_w1 = w_->qw(bp + "ffn_w1", {dims_.hidden_dim, dims_.d});
            b.ffn_w2 = w_->qw(bp + "ffn_w2", {dims_.d, dims_.hidden_dim});
        } else if (bi.ffn == 'E') {
            b.ffn_read_logit = w_->f32(bp + "ffn_read_logit", {dims_.num_res});
            b.ffn_write_logit = w_->f32(bp + "ffn_write_logit", {dims_.num_res});
            b.ffn_ret_logit = w_->f32(bp + "ffn_ret_logit", {dims_.num_res});
            b.ffn_norm = w_->f32(bp + "ffn_norm", {dims_.d});
            load_moe(b, bp, true);
        }
    }

    if (f.find("mtp.linear") != nullptr) {
        has_mtp_ = true;
        mtp_.mtp_linear = w_->qw("mtp.linear", {dims_.d, dims_.d * 2});
        mtp_.mtp_norm = w_->f32("mtp.norm", {dims_.d});
        mtp_.mtp_norm_e = w_->f32("mtp.norm_e", {dims_.d});
        mtp_.mtp_norm_h = w_->f32("mtp.norm_h", {dims_.d});
        mtp_.block.attn_norm = w_->f32("mtp.0.attn_norm", {dims_.d});
        load_dsa(mtp_.block, "mtp.0.");
        mtp_.block.ffn_norm = w_->f32("mtp.0.ffn_norm", {dims_.d});
        load_moe(mtp_.block, "mtp.0.", false);
    }

    // Repack Q8 body projections to Panel16 for faster decode.
    // Keep lm_head_ RowMajor (for draft2s & Act-PCA build).
    std::vector<QWeightView *> p16_list;
    for (auto &b : blocks_) {
        p16_list.push_back(&b.gdp_in_proj);
        p16_list.push_back(&b.gdp_wo);
        p16_list.push_back(&b.attn_qkv);
        p16_list.push_back(&b.attn_wo);
        p16_list.push_back(&b.idx_wq_b);
        p16_list.push_back(&b.ffn_w1);
        p16_list.push_back(&b.ffn_w2);
        p16_list.push_back(&b.moe_down_proj);
        p16_list.push_back(&b.moe_up_proj);
        p16_list.push_back(&b.shared_w1);
        p16_list.push_back(&b.shared_w2);
    }
    if (has_mtp_) {
        p16_list.push_back(&mtp_.mtp_linear);
        p16_list.push_back(&mtp_.block.attn_qkv);
        p16_list.push_back(&mtp_.block.attn_wo);
        p16_list.push_back(&mtp_.block.idx_wq_b);
        p16_list.push_back(&mtp_.block.moe_down_proj);
        p16_list.push_back(&mtp_.block.moe_up_proj);
        p16_list.push_back(&mtp_.block.shared_w1);
        p16_list.push_back(&mtp_.block.shared_w2);
    }
    repack_to_panel16(p16_list, "mistral5");

    // FAF_MXFP4_PAIRS=1: expert w2 to pair tiles, for combines that skip the input pairs the squared ReLU left at zero.
    const char *pairs_env = std::getenv("FAF_MXFP4_PAIRS");
    if (pairs_env && std::strcmp(pairs_env, "1") == 0 && act_ == Act::BF16) {
        std::vector<Mxfp4DeviceView *> w2_list;
        for (auto &b : blocks_) {
            if (b.experts_w2.q != nullptr) w2_list.push_back(&b.experts_w2);
        }
        if (has_mtp_) w2_list.push_back(&mtp_.block.experts_w2);
        repack_to_pair_tiles(w2_list, dims_.exp_latent, "mistral5");
    }
}

void Mistral5Model::make_draft_head(const std::vector<int32_t> &selected_rows) {
    if (selected_rows.empty()) {
        compact_to_vocab_.clear();
        return;
    }
    const char *fn = "Mistral5Model::make_draft_head";
    FAF_CHECK(has_mtp_, fn, ": model has no MTP head");
    FAF_CHECK(draft_head_.bits == 0, fn, ": draft head already built");
    FAF_CHECK(lm_head_.bits == 8, fn, ": Q8 LM head required, got bits=", lm_head_.bits);
    Q8Weight q8 = runtime::slice_q8_rows(fn, lm_head_.q8, selected_rows);
    draft_q8_ = std::make_unique<Q8Device>(Q8Device::upload(q8, "lm_head.mtp_draft_q8"));
    draft_q8_bytes_ = q8.bytes();
    draft_head_ = qweight(draft_q8_->view());
    compact_to_vocab_ = selected_rows;
}

void Mistral5Model::make_draft_head_2s(const std::vector<uint16_t> &e_bf16, int64_t R,
                                      const std::vector<int32_t> &selected_rows, int32_t M_cand, int32_t cap,
                                      int threads) {
    const char *fn = "Mistral5Model::make_draft_head_2s";
    FAF_CHECK(has_mtp_, fn, ": model has no MTP head");
    FAF_CHECK(!has_draft_head_2s(), fn, ": draft_head_2s already built");
    FAF_CHECK(lm_head_.bits == 8, fn, ": Q8 LM head required, got bits=", lm_head_.bits);
    draft_head_2s_.R = R;
    draft_head_2s_.V = selected_rows.empty() ? lm_head_.q8.N : static_cast<int64_t>(selected_rows.size());
    draft_head_2s_.M_cand = M_cand;
    draft_head_2s_.cap = cap;
    runtime::build_head_2s_impl(fn, lm_head_.q8, dims_.vocab, e_bf16, R, selected_rows, M_cand, cap, threads,
                                "lm_head.draft_2s", draft_head_2s_.E_bf16, draft_head_2s_.P_q4,
                                draft_head_2s_.row_map, draft_head_2s_.bytes, &draft_head_2s_.guard);
    compact_to_vocab_ = selected_rows;
}

void Mistral5Model::make_lm_head_2s(const std::vector<uint16_t> &e_bf16, int64_t R, int32_t M_cand, int32_t cap,
                                   int threads) {
    const char *fn = "Mistral5Model::make_lm_head_2s";
    FAF_CHECK(!has_lm_head_2s(), fn, ": lm_head_2s already built");
    FAF_CHECK(lm_head_.bits == 8, fn, ": Q8 LM head required, got bits=", lm_head_.bits);
    lm_head_2s_.R = R;
    lm_head_2s_.V = lm_head_.q8.N;
    lm_head_2s_.M_cand = M_cand;
    lm_head_2s_.cap = cap;
    runtime::build_head_2s_impl(fn, lm_head_.q8, dims_.vocab, e_bf16, R, {}, M_cand, cap, threads, "lm_head.full_2s",
                                lm_head_2s_.E_bf16, lm_head_2s_.P_q4, lm_head_2s_.row_map, lm_head_2s_.bytes,
                                &lm_head_2s_.guard);
}

Mistral5Session::Mistral5Session(const Mistral5Model &model, int64_t capacity, int64_t max_chunk, int64_t n_seqs,
                                 bool use_mtp, int64_t pool_capacity, bool kv_q8)
    : model_(model), cap_(capacity), max_chunk_(max_chunk), n_seqs_(n_seqs),
      elem_bytes_(model.act() == Act::BF16 ? 2 : 4), use_mtp_(use_mtp && model.has_mtp()), kv_q8_(kv_q8) {
    FAF_CHECK(cap_ > 0 && max_chunk_ > 0 && n_seqs_ >= 1, "Mistral5Session: invalid dims");
    FAF_HIP_CHECK(hipStreamCreate(&stream_), "Mistral5Session stream");

    const auto &dm = model_.dims();
    scores_batch_ = std::min<int64_t>(max_chunk_, 64);

    const int64_t eff_pool = pool_capacity > 0 ? pool_capacity : cap_ * n_seqs_;
    runtime::KvPoolSpec pool_spec;
    pool_spec.n_attn_layers = static_cast<int>(dm.n_dsa);
    pool_spec.act = model_.act();
    pool_spec.kv_q8 = kv_q8_;
    pool_spec.W = dm.kv_dim();
    pool_spec.has_qsa = true;
    pool_spec.qsa_d = dm.idx_dim;
    pool_spec.qsa_keys_per_page = runtime::kKvPageSize;
    pool_spec.has_mtp = use_mtp_;
    pool_spec.mtp_W = dm.kv_dim();
    pool_spec.mtp_has_qsa = use_mtp_;
    pool_spec.mtp_qsa_d = dm.idx_dim;
    kv_pool_ = std::make_unique<runtime::KvPagePool>(pool_spec, eff_pool);

    const int64_t max_pages = (cap_ + runtime::kKvPageSize - 1) / runtime::kKvPageSize;

    auto alloc_act = [&](int64_t elems, const char *name) {
        return DeviceBuffer<uint8_t>(static_cast<size_t>(elems) * elem_bytes_, name);
    };

    seqs_.resize(static_cast<size_t>(n_seqs_));
    for (int64_t s = 0; s < n_seqs_; ++s) {
        SeqState &st = seqs_[static_cast<size_t>(s)];
        st.gdp.reserve(dm.n_gdp);
        st.gdp_spare.reserve(dm.n_gdp);
        for (int g = 0; g < dm.n_gdp; ++g) {
            GdpState gs;
            gs.conv = alloc_act((dm.gdp_conv - 1) * dm.gdp_conv_c(), "gdp_conv");
            gs.s = DeviceBuffer<float>(static_cast<size_t>(dm.gdp_hv * dm.gdp_dk * dm.gdp_dv), "gdp_s");
            st.gdp.push_back(std::move(gs));
            GdpState gsp;
            gsp.conv = alloc_act((dm.gdp_conv - 1) * dm.gdp_conv_c(), "gdp_conv_spare");
            gsp.s = DeviceBuffer<float>(static_cast<size_t>(dm.gdp_hv * dm.gdp_dk * dm.gdp_dv), "gdp_s_spare");
            st.gdp_spare.push_back(std::move(gsp));
        }
        st.dev_block_table = DeviceBuffer<int32_t>(static_cast<size_t>(max_pages), "m5_block_table");
        FAF_HIP_CHECK(hipStreamCreate(&st.copy_stream), "Mistral5Session copy_stream");
        if (use_mtp_) {
            st.last_h = alloc_act(dm.d, "mtp_last_h");
            st.mtp_chain_h = alloc_act(dm.d, "mtp_chain_h");
            st.verify_next_h = alloc_act(dm.d, "mtp_verify_next_h");
        }
        if (kv_q8_) {
            const size_t t_bytes = kv8_tail_bytes(dm.kv_dim(), model_.act());
            st.kv8_tail.reserve(dm.n_dsa);
            st.kv8_tail_spare.reserve(dm.n_dsa);
            for (int d = 0; d < dm.n_dsa; ++d) {
                st.kv8_tail.push_back(DeviceBuffer<uint8_t>(t_bytes, "kv8_tail"));
                st.kv8_tail_spare.push_back(DeviceBuffer<uint8_t>(t_bytes, "kv8_tail_spare"));
            }
        }
    }

    streams_ = alloc_act(max_chunk_ * dm.num_res * dm.d, "streams");
    x_buf_ = alloc_act(max_chunk_ * dm.d, "x_buf");
    {
        const int64_t r_pad = (max_chunk_ + 15) & ~int64_t(15);
        const int64_t max_k = std::max({dm.d, dm.hidden_dim, dm.exp_hidden, dm.gdp_o_dim(), dm.q_dim(), dm.exp_latent});
        x_packed_ = DeviceBuffer<uint16_t>(static_cast<size_t>(r_pad * max_k), "packed activations");
    }
    mixer_out_ = alloc_act(max_chunk_ * dm.d, "mixer_out");
    routed_out_ = alloc_act(max_chunk_ * dm.d, "routed_out");
    ffn_out_ = alloc_act(max_chunk_ * dm.d, "ffn_out");
    s_in_buf_ = alloc_act(max_chunk_ * dm.d, "s_in_buf");

    const int64_t gdp_c = dm.gdp_conv_c(), gdp_o = dm.gdp_o_dim();
    const int64_t gdp_strip_rows = std::min<int64_t>(max_chunk_, kernels::kGdpWyStripTokens);
    const int64_t gdp_dec_rows = std::min<int64_t>(max_chunk_, 32);
    gdp_proj_ = alloc_act(max_chunk_ * (gdp_c + gdp_o), "gdp_proj");
    gdp_qkv_ = alloc_act(gdp_strip_rows * gdp_c, "gdp_qkv");
    gdp_db_ = alloc_act(max_chunk_ * (dm.gdp_hv + dm.gdp_hv * dm.gdp_nh), "gdp_db");
    gdp_beta_ = DeviceBuffer<float>(static_cast<size_t>(gdp_strip_rows * dm.gdp_hv * dm.gdp_nh), "gdp_beta");
    gdp_g_ = DeviceBuffer<float>(static_cast<size_t>(gdp_strip_rows * dm.gdp_hv), "gdp_g");
    gdp_out_ = alloc_act(gdp_dec_rows * gdp_o, "gdp_out");
    gdp_normed_ = alloc_act(max_chunk_ * gdp_o, "gdp_normed");

    const int64_t v_rows = std::min(max_chunk_, kMaxVerifyRows);
    gdp_state_to_block_.assign(static_cast<size_t>(dm.n_gdp), -1);
    for (int64_t b = 0; b < dm.n_blocks; ++b) {
        const auto &bi = dm.blocks[static_cast<size_t>(b)];
        if (bi.mixer == 'M' && bi.state_idx >= 0 && bi.state_idx < dm.n_gdp) {
            gdp_state_to_block_[static_cast<size_t>(bi.state_idx)] = b;
        }
    }
    verify_gdp_proj_.reserve(dm.n_gdp);
    verify_gdp_db_.reserve(dm.n_gdp);
    for (int g = 0; g < dm.n_gdp; ++g) {
        verify_gdp_proj_.push_back(alloc_act(v_rows * (gdp_c + gdp_o), "v_gdp_proj"));
        verify_gdp_db_.push_back(alloc_act(v_rows * (dm.gdp_hv + dm.gdp_hv * dm.gdp_nh), "v_gdp_db"));
    }
    verify_h_post_ = alloc_act(v_rows * dm.d, "v_h_post");
    if (kv_q8_) {
        verify_dsa_kv_.reserve(dm.n_dsa);
        for (int d = 0; d < dm.n_dsa; ++d) {
            verify_dsa_kv_.push_back(alloc_act(v_rows * 2 * dm.kv_dim(), "v_dsa_kv"));
        }
        if (model_.act() == Act::BF16) {
            kv8_stage_ = alloc_act(2 * kKv8StageMaxRows * dm.kv_dim(), "kv8_stage");
        }
        kv8_err_ = DeviceBuffer<uint32_t>(static_cast<size_t>(dm.n_dsa * 3), "kv8_err");
        FAF_HIP_CHECK(hipMemsetAsync(kv8_err_.get(), 0, kv8_err_.size() * sizeof(uint32_t), stream_), "kv8_err zero");
    }

    dsa_qkv_ = alloc_act(max_chunk_ * (dm.q_dim() + 2 * dm.kv_dim()), "dsa_qkv");
    dsa_q_ = alloc_act(max_chunk_ * dm.q_dim(), "dsa_q");
    dsa_ao_ = alloc_act(max_chunk_ * dm.q_dim(), "dsa_ao");

    idx_q_in_ = alloc_act(max_chunk_ * dm.d, "idx_q_in");
    idx_q_ = alloc_act(max_chunk_ * dm.idx_heads * dm.idx_dim, "idx_q");
    idx_k_ = alloc_act(max_chunk_ * dm.idx_dim, "idx_k");
    idx_w_ = DeviceBuffer<float>(static_cast<size_t>(max_chunk_ * dm.idx_heads), "idx_w");
    // Static allocation: never bloat beyond 64 * cap_ on 1M-ctx prod configs, while guaranteeing
    // at least 16 MiB so dynamic qb up to 256 fits in MALL (32 MiB) alongside 8 MiB k_cache at P <= 32K.
    const size_t idx_scores_elems = std::max<size_t>(8ULL << 20, static_cast<size_t>(scores_batch_ * cap_));
    idx_scores_ = DeviceBuffer<uint16_t>(idx_scores_elems, "idx_scores");
    idx_topk_ = DeviceBuffer<int32_t>(static_cast<size_t>(max_chunk_ * dm.dsa_topk), "idx_topk");
    const int64_t topk_ws_batch = std::min<int64_t>(max_chunk_, 128);
    idx_topk_ws_ = DeviceBuffer<uint8_t>(std::max<size_t>(64, dsa_topk_workspace_bytes(topk_ws_batch)), "idx_topk_ws");
    dsa_split_ws_ = DeviceBuffer<float>(
        std::max<size_t>(64, dsa_mqa_split_workspace_bytes(16, dm.n_heads, dm.head_dim) / sizeof(float)), "dsa_split");

    const int64_t r_pad_max = (max_chunk_ + 15) & ~int64_t(15);
    ffn_mid_ = alloc_act(r_pad_max * dm.hidden_dim, "ffn_mid");
    moe_logits_ = DeviceBuffer<float>(static_cast<size_t>(max_chunk_ * dm.experts), "moe_logits");
    moe_weights_ = DeviceBuffer<float>(static_cast<size_t>(max_chunk_ * dm.top_k), "moe_weights");
    moe_ids_ = DeviceBuffer<int32_t>(static_cast<size_t>(max_chunk_ * dm.top_k), "moe_ids");
    moe_lat_ = alloc_act(max_chunk_ * dm.exp_latent, "moe_lat");
    moe_x_grouped_ = alloc_act(max_chunk_ * dm.top_k * dm.exp_latent, "moe_x_grouped");
    const int64_t exp_h_ld = (dm.exp_hidden % 2048 == 0) ? (dm.exp_hidden + 64) : dm.exp_hidden;
    moe_h_ = alloc_act(max_chunk_ * dm.top_k * exp_h_ld, "moe_h");
    moe_partial_ = DeviceBuffer<float>(static_cast<size_t>(max_chunk_ * dm.top_k * dm.exp_latent), "moe_partial");
    moe_e_acc_ = alloc_act(max_chunk_ * dm.exp_latent, "moe_e_acc");
    const size_t moe_ws_bytes = std::max<size_t>(
        64, std::max(moe_route_workspace_bytes(max_chunk_, dm.top_k, dm.experts),
                     moe_dedup_small_bytes(std::min<int64_t>(max_chunk_, 32), dm.top_k)));
    moe_ws_ = DeviceBuffer<uint8_t>(moe_ws_bytes, "moe_ws");
    moe_err_ = DeviceBuffer<uint32_t>(4, "moe_err");
    FAF_HIP_CHECK(hipMemsetAsync(moe_err_.get(), 0, 16, stream_), "moe_err zero");

    if (use_mtp_) {
        const int64_t mc = std::min<int64_t>(max_chunk_, 512);
        mtp_emb_batch_ = alloc_act(mc * dm.d, "mtp_emb_b");
        mtp_h_batch_ = alloc_act(mc * dm.d, "mtp_h_b");
        mtp_cat_batch_ = alloc_act(mc * dm.d * 2, "mtp_cat_b");
    }

    logits_buf_ = DeviceBuffer<float>(static_cast<size_t>(max_logits_rows_ * dm.vocab), "logits_buf");
    ids_dev_ = DeviceBuffer<int32_t>(static_cast<size_t>(max_chunk_), "ids_dev");
    emb_err_ = DeviceBuffer<EmbeddingError>(1, "emb_err");
    mtp_pick_dev_ = DeviceBuffer<MtpPick>(kMaxVerifyRows, "mtp_pick");
    inv_T_dev_ = DeviceBuffer<float>(kMaxVerifyRows, "inv_T");
    zero_err_ = DeviceBuffer<uint32_t>(3, "zero_err");
    FAF_HIP_CHECK(hipMemsetAsync(zero_err_.get(), 0, 3 * sizeof(uint32_t), stream_), "zero_err zero");
    reset_all();
}

Mistral5Session::~Mistral5Session() {
    for (auto &st : seqs_) {
        if (st.copy_stream) (void)hipStreamDestroy(st.copy_stream);
    }
    if (stream_) (void)hipStreamDestroy(stream_);
}

int64_t Mistral5Session::pos(int seq) const { return seqs_.at(static_cast<size_t>(seq)).pos; }

void Mistral5Session::ensure_rows_for_write(SeqState &st, int64_t write_start, int64_t write_end) {
    if (write_end <= 0) return;
    const size_t prev_pages = st.block_table.size();
    if (!kv_pool_->ensure_pages(st.block_table, write_end)) {
        throw runtime::KvPoolExhaustedError("Mistral5Session: KV page pool exhausted (needs pages for " +
                                            std::to_string(write_end) + " tokens, free " +
                                            std::to_string(kv_pool_->free_pages()) + " / " +
                                            std::to_string(kv_pool_->total_pages()) + ")");
    }
    if (write_end > write_start && prev_pages > 0) {
        const size_t p0 = static_cast<size_t>(std::max<int64_t>(0, write_start) >> runtime::kKvPageShift);
        const size_t p1 = std::min(prev_pages, static_cast<size_t>(((write_end - 1) >> runtime::kKvPageShift) + 1));
        for (size_t p = p0; p < p1; ++p) {
            bool replaced = false;
            if (!kv_pool_->ensure_private_page(st.block_table, p, stream_, &replaced)) {
                throw runtime::KvPoolExhaustedError("Mistral5Session: KV page pool exhausted on CoW page");
            }
            if (replaced) st.synced_pages = std::min(st.synced_pages, p);
        }
    }
    st.ensured_rows = std::max(st.ensured_rows, write_end);
    runtime::KvPagePool::sync_block_table(st.block_table, st.dev_block_table, st.synced_pages, stream_);
}

void Mistral5Session::truncate_rows(SeqState &st, int64_t keep) {
    kv_pool_->truncate_pages(st.block_table, keep);
    st.synced_pages = std::min(st.synced_pages, st.block_table.size());
    st.ensured_rows = std::min(st.ensured_rows, keep);
}

void Mistral5Session::reset(int seq) {
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    st.pos = 0;
    st.mtp_pos = 0;
    st.verify_pending = false;
    st.verify_pos0 = 0;
    st.verify_T = 0;
    st.verify_ids.clear();
    st.mtp_step0_pos = -1;
    st.mtp_step0_tok = -1;
    st.imported_at = -1;
    ++st.reset_epoch;
    kv_pool_->release_all(st.block_table);
    st.synced_pages = 0;
    st.ensured_rows = 0;
    for (auto &gs : st.gdp) {
        FAF_HIP_CHECK(hipMemsetAsync(gs.conv.get(), 0, gs.conv.size(), stream_), "gdp conv zero");
        FAF_HIP_CHECK(hipMemsetAsync(gs.s.get(), 0, gs.s.size() * sizeof(float), stream_), "gdp s zero");
    }
    if (kv_q8_) {
        FAF_HIP_CHECK(hipMemsetAsync(kv8_err_.get(), 0, kv8_err_.size() * sizeof(uint32_t), stream_), "kv8_err zero");
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "reset sync");
}

void Mistral5Session::reset_all() {
    for (int64_t s = 0; s < n_seqs_; ++s) reset(static_cast<int>(s));
}

Mistral5Snapshot Mistral5Session::make_snapshot(int seq) const {
    const SeqState &st = seqs_.at(static_cast<size_t>(seq));
    Mistral5Snapshot snap;
    snap.gdp_conv_states.resize(st.gdp.size());
    snap.gdp_s_states.resize(st.gdp.size());
    for (size_t i = 0; i < st.gdp.size(); ++i) {
        snap.gdp_conv_states[i].resize(st.gdp[i].conv.size());
        snap.gdp_s_states[i].resize(st.gdp[i].s.size());
    }
    if (use_mtp_) snap.last_h.resize(st.last_h.size());
    if (kv_q8_) {
        snap.kv8_tails.resize(st.kv8_tail.size());
        for (size_t i = 0; i < st.kv8_tail.size(); ++i) snap.kv8_tails[i].resize(st.kv8_tail[i].size());
    }
    save_snapshot(snap, seq);
    return snap;
}

void Mistral5Session::save_snapshot(Mistral5Snapshot &snap, int seq) const {
    const SeqState &st = seqs_.at(static_cast<size_t>(seq));
    snap.pos = st.pos;
    snap.mtp_pos = st.mtp_pos;
    snap.reset_epoch = st.reset_epoch;
    for (size_t i = 0; i < st.gdp.size(); ++i) {
        FAF_HIP_CHECK(hipMemcpyAsync(snap.gdp_conv_states[i].data(), st.gdp[i].conv.get(), st.gdp[i].conv.size(),
                                       hipMemcpyDeviceToHost, stream_),
                        "snap conv d2h");
        FAF_HIP_CHECK(hipMemcpyAsync(snap.gdp_s_states[i].data(), st.gdp[i].s.get(),
                                       st.gdp[i].s.size() * sizeof(float), hipMemcpyDeviceToHost, stream_),
                        "snap s d2h");
    }
    if (use_mtp_) {
        FAF_HIP_CHECK(
            hipMemcpyAsync(snap.last_h.data(), st.last_h.get(), st.last_h.size(), hipMemcpyDeviceToHost, stream_),
            "snap last_h d2h");
    }
    if (kv_q8_) {
        for (size_t i = 0; i < st.kv8_tail.size(); ++i) {
            FAF_HIP_CHECK(hipMemcpyAsync(snap.kv8_tails[i].data(), st.kv8_tail[i].get(), st.kv8_tail[i].size(),
                                           hipMemcpyDeviceToHost, stream_),
                            "snap kv8_tail d2h");
        }
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "save_snapshot sync");
}

bool Mistral5Session::can_restore_snapshot(const Mistral5Snapshot &snap, int seq) const {
    const SeqState &st = seqs_.at(static_cast<size_t>(seq));
    return snap.reset_epoch != 0 && snap.reset_epoch == st.reset_epoch && snap.pos >= 0 && snap.pos <= st.pos &&
           !st.verify_pending;
}

void Mistral5Session::restore_snapshot(const Mistral5Snapshot &snap, int seq) {
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    FAF_CHECK(can_restore_snapshot(snap, seq), "Mistral5Session::restore_snapshot: snapshot at pos=", snap.pos,
                " is no longer valid for seq ", seq);
    st.pos = snap.pos;
    st.mtp_pos = snap.mtp_pos;
    st.mtp_step0_pos = -1;
    st.mtp_step0_tok = -1;
    truncate_rows(st, st.pos);
    for (size_t i = 0; i < st.gdp.size(); ++i) {
        FAF_HIP_CHECK(hipMemcpyAsync(st.gdp[i].conv.get(), snap.gdp_conv_states[i].data(), st.gdp[i].conv.size(),
                                       hipMemcpyHostToDevice, stream_),
                        "snap conv h2d");
        FAF_HIP_CHECK(hipMemcpyAsync(st.gdp[i].s.get(), snap.gdp_s_states[i].data(),
                                       st.gdp[i].s.size() * sizeof(float), hipMemcpyHostToDevice, stream_),
                        "snap s h2d");
    }
    if (use_mtp_) {
        FAF_HIP_CHECK(
            hipMemcpyAsync(st.last_h.get(), snap.last_h.data(), st.last_h.size(), hipMemcpyHostToDevice, stream_),
            "snap last_h h2d");
    }
    if (kv_q8_) {
        for (size_t i = 0; i < st.kv8_tail.size(); ++i) {
            FAF_HIP_CHECK(hipMemcpyAsync(st.kv8_tail[i].get(), snap.kv8_tails[i].data(), st.kv8_tail[i].size(),
                                           hipMemcpyHostToDevice, stream_),
                            "snap kv8_tail h2d");
        }
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "restore_snapshot sync");
}

size_t Mistral5Session::state_bytes(int64_t n, int64_t from) const {
    FAF_CHECK(n >= 0 && n <= cap_, "Mistral5Session::state_bytes: n=", n, " outside 0..", cap_);
    FAF_CHECK(from >= 0 && from <= n, "Mistral5Session::state_bytes: from=", from, " outside 0..", n);
    const auto &dm = model_.dims();
    const size_t e = static_cast<size_t>(elem_bytes_);
    const size_t kv_row = static_cast<size_t>(dm.kv_dim()) * e;
    const size_t idx_row = static_cast<size_t>(dm.idx_dim) * e;
    const size_t trunk_rows = static_cast<size_t>(n - from);

    size_t b = sizeof(Mistral5StateHeader);
    b += static_cast<size_t>(dm.n_gdp) *
         (static_cast<size_t>((dm.gdp_conv - 1) * dm.gdp_conv_c()) * e +
          static_cast<size_t>(dm.gdp_hv * dm.gdp_dk * dm.gdp_dv) * sizeof(float));
    if (use_mtp_) b += static_cast<size_t>(dm.d) * e;
    if (kv_q8_) {
        const int64_t ga = from / kKv8Group, gb = n / kKv8Group;
        const size_t kv8_grp_bytes = kv8_bytes(kKv8Group, dm.kv_dim());
        const size_t tail_b = kv8_tail_bytes(dm.kv_dim(), model_.act());
        b += static_cast<size_t>(dm.n_dsa) *
             (static_cast<size_t>(gb - ga) * kv8_grp_bytes + tail_b + trunk_rows * idx_row);
    } else {
        b += static_cast<size_t>(dm.n_dsa) * trunk_rows * (2 * kv_row + idx_row);
    }
    if (use_mtp_) {
        const int64_t m_from = (from > 0) ? (from - 1) : 0;
        const int64_t m_to = (n > 0) ? (n - 1) : 0;
        b += static_cast<size_t>(m_to - m_from) * (2 * kv_row + idx_row);
    }
    return b;
}

void Mistral5Session::export_state(int seq, const Mistral5Snapshot &snap, uint8_t *out, size_t bytes,
                                   int64_t from) const {
    const SeqState &st = seqs_.at(static_cast<size_t>(seq));
    FAF_CHECK(out != nullptr, "Mistral5Session::export_state: null output");
    FAF_CHECK(can_restore_snapshot(snap, seq), "Mistral5Session::export_state: snapshot at pos=", snap.pos,
                " is not valid for seq ", seq);
    const int64_t n = snap.pos;
    FAF_CHECK(from >= 0 && from < n, "Mistral5Session::export_state: from=", from, ", expected 0..", n - 1);
    FAF_CHECK(bytes == state_bytes(n, from), "Mistral5Session::export_state: buffer ", bytes, " B != expected ",
                state_bytes(n, from), " B");

    const auto &dm = model_.dims();
    const size_t e = static_cast<size_t>(elem_bytes_);
    const size_t kv_row = static_cast<size_t>(dm.kv_dim()) * e;
    const size_t idx_row = static_cast<size_t>(dm.idx_dim) * e;
    uint8_t *cur = out;

    Mistral5StateHeader hdr;
    hdr.pos = n;
    hdr.mtp_pos = snap.mtp_pos;
    hdr.has_mtp = use_mtp_ ? 1u : 0u;
    hdr.kv_q8 = kv_q8_ ? 1u : 0u;
    std::memcpy(cur, &hdr, sizeof(hdr));
    cur += sizeof(hdr);

    for (size_t i = 0; i < snap.gdp_conv_states.size(); ++i) {
        std::memcpy(cur, snap.gdp_conv_states[i].data(), snap.gdp_conv_states[i].size());
        cur += snap.gdp_conv_states[i].size();
        const size_t s_bytes = snap.gdp_s_states[i].size() * sizeof(float);
        std::memcpy(cur, snap.gdp_s_states[i].data(), s_bytes);
        cur += s_bytes;
    }
    if (use_mtp_) {
        std::memcpy(cur, snap.last_h.data(), snap.last_h.size());
        cur += snap.last_h.size();
    }

    try {
        for (int i = 0; i < dm.n_dsa; ++i) {
            if (kv_q8_) {
                kv_pool_->copy_kv8(st.block_table, i, cur, n, from, dm.kv_dim(), true, st.copy_stream);
                const auto &tail = snap.kv8_tails[static_cast<size_t>(i)];
                std::memcpy(cur, tail.data(), tail.size());
                cur += tail.size();
            } else {
                kv_pool_->copy_plain_kv(st.block_table, kv_pool_->attn_k_base(i), cur, n, from, kv_row, true,
                                        st.copy_stream, "DSA K");
                kv_pool_->copy_plain_kv(st.block_table, kv_pool_->attn_v_base(i), cur, n, from, kv_row, true,
                                        st.copy_stream, "DSA V");
            }
            kv_pool_->copy_plain_kv(st.block_table, kv_pool_->attn_bk_base(i), cur, n, from, idx_row, true,
                                    st.copy_stream, "DSA k_idx");
        }
        if (use_mtp_) {
            const int64_t m_from = (from > 0) ? (from - 1) : 0;
            const int64_t m_to = (n > 0) ? (n - 1) : 0;
            kv_pool_->copy_plain_kv(st.block_table, kv_pool_->mtp_k_base(), cur, m_to, m_from, kv_row, true,
                                    st.copy_stream, "MTP K");
            kv_pool_->copy_plain_kv(st.block_table, kv_pool_->mtp_v_base(), cur, m_to, m_from, kv_row, true,
                                    st.copy_stream, "MTP V");
            kv_pool_->copy_plain_kv(st.block_table, kv_pool_->mtp_bk_base(), cur, m_to, m_from, idx_row, true,
                                    st.copy_stream, "MTP k_idx");
        }
        FAF_HIP_CHECK(hipStreamSynchronize(st.copy_stream), "Mistral5Session::export_state");
    } catch (...) {
        (void)hipStreamSynchronize(st.copy_stream);
        throw;
    }
    FAF_CHECK(static_cast<size_t>(cur - out) == bytes, "Mistral5Session::export_state: wrote ", cur - out,
                " of ", bytes, " bytes");
}

void Mistral5Session::import_state(int seq, const uint8_t *in, size_t bytes, int64_t n, int64_t from) {
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    FAF_CHECK(in != nullptr, "Mistral5Session::import_state: null input");
    FAF_CHECK(n >= 1 && n < cap_, "Mistral5Session::import_state: n=", n, ", expected 1..", cap_ - 1);
    FAF_CHECK(from >= 0 && from < n, "Mistral5Session::import_state: from=", from, ", expected 0..", n - 1);
    FAF_CHECK(bytes >= sizeof(Mistral5StateHeader), "Mistral5Session::import_state: buffer shorter than header");
    FAF_CHECK(from == 0 || (st.pos == from && st.imported_at == from),
                "Mistral5Session::import_state: delta from ", from, " requires base imported at ", from, " (pos=",
                st.pos, ", imported_at=", st.imported_at, ")");

    Mistral5StateHeader hdr;
    std::memcpy(&hdr, in, sizeof(hdr));
    FAF_CHECK(hdr.magic == 0x4D355354u && hdr.version == 1, "Mistral5Session::import_state: invalid state header");
    FAF_CHECK(hdr.pos == n, "Mistral5Session::import_state: header pos=", hdr.pos, " != n=", n);
    FAF_CHECK(hdr.has_mtp == (use_mtp_ ? 1u : 0u), "Mistral5Session::import_state: has_mtp mismatch (",
                hdr.has_mtp, " vs ", use_mtp_ ? 1u : 0u, ")");
    FAF_CHECK(hdr.kv_q8 == (kv_q8_ ? 1u : 0u), "Mistral5Session::import_state: kv_q8 mismatch (", hdr.kv_q8,
                " vs ", kv_q8_ ? 1u : 0u, ")");
    FAF_CHECK(bytes == state_bytes(n, from), "Mistral5Session::import_state: ", bytes, " B != expected ",
                state_bytes(n, from), " B");

    if (from == 0) {
        reset(seq);
        ensure_rows_for_write(st, 0, n);
    } else {
        int64_t write_start = from;
        if (kv_q8_) write_start = std::min(write_start, (from / kKv8Group) * kKv8Group);
        if (use_mtp_) write_start = std::min(write_start, from - 1);
        ensure_rows_for_write(st, write_start, n);
    }

    const auto &dm = model_.dims();
    const size_t e = static_cast<size_t>(elem_bytes_);
    const size_t kv_row = static_cast<size_t>(dm.kv_dim()) * e;
    const size_t idx_row = static_cast<size_t>(dm.idx_dim) * e;
    uint8_t *cur = const_cast<uint8_t *>(in) + sizeof(Mistral5StateHeader);

    for (size_t i = 0; i < st.gdp.size(); ++i) {
        host_copy_m5(cur, st.gdp[i].conv.get(), st.gdp[i].conv.size(), false, stream_, "GDP conv");
        host_copy_m5(cur, st.gdp[i].s.get(), st.gdp[i].s.size() * sizeof(float), false, stream_, "GDP s");
    }
    if (use_mtp_) {
        host_copy_m5(cur, st.last_h.get(), st.last_h.size(), false, stream_, "MTP last_h");
    }
    for (int i = 0; i < dm.n_dsa; ++i) {
        if (kv_q8_) {
            kv_pool_->copy_kv8(st.block_table, i, cur, n, from, dm.kv_dim(), false, stream_);
            auto &tail = st.kv8_tail[static_cast<size_t>(i)];
            host_copy_m5(cur, tail.get(), tail.size(), false, stream_, "DSA kv8_tail");
        } else {
            kv_pool_->copy_plain_kv(st.block_table, kv_pool_->attn_k_base(i), cur, n, from, kv_row, false, stream_,
                                    "DSA K");
            kv_pool_->copy_plain_kv(st.block_table, kv_pool_->attn_v_base(i), cur, n, from, kv_row, false, stream_,
                                    "DSA V");
        }
        kv_pool_->copy_plain_kv(st.block_table, kv_pool_->attn_bk_base(i), cur, n, from, idx_row, false, stream_,
                                "DSA k_idx");
    }
    if (use_mtp_) {
        const int64_t m_from = (from > 0) ? (from - 1) : 0;
        const int64_t m_to = (n > 0) ? (n - 1) : 0;
        kv_pool_->copy_plain_kv(st.block_table, kv_pool_->mtp_k_base(), cur, m_to, m_from, kv_row, false, stream_,
                                "MTP K");
        kv_pool_->copy_plain_kv(st.block_table, kv_pool_->mtp_v_base(), cur, m_to, m_from, kv_row, false, stream_,
                                "MTP V");
        kv_pool_->copy_plain_kv(st.block_table, kv_pool_->mtp_bk_base(), cur, m_to, m_from, idx_row, false, stream_,
                                "MTP k_idx");
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "Mistral5Session::import_state");
    FAF_CHECK(static_cast<size_t>(cur - in) == bytes, "Mistral5Session::import_state: read ", cur - in, " of ",
                bytes, " bytes");
    st.pos = n;
    st.mtp_pos = use_mtp_ ? std::max<int64_t>(0, n - 1) : 0;
    st.verify_pending = false;
    st.verify_ids.clear();
    st.mtp_step0_pos = -1;
    st.mtp_step0_tok = -1;
    st.imported_at = n;
}

bool Mistral5Session::kv_tail_page_shared(int seq) const {
    if (!kv_pool_) return false;
    const SeqState &st = seqs_.at(static_cast<size_t>(seq));
    if (st.pos <= 0) return false;
    if ((st.pos & runtime::kKvPageMask) != 0) {
        const size_t p = static_cast<size_t>(st.pos >> runtime::kKvPageShift);
        if (p < st.block_table.size() && kv_pool_->is_page_shared(st.block_table[p])) return true;
    } else if (use_mtp_) {
        // At exact 256-token boundary, mtp_pos = pos - 1 = 255 still writes slot 255 of the previous page.
        const size_t p = static_cast<size_t>((st.pos - 1) >> runtime::kKvPageShift);
        if (p < st.block_table.size() && kv_pool_->is_page_shared(st.block_table[p])) return true;
    }
    return false;
}

int64_t Mistral5Session::kv_private_pages(int seq) const {
    if (!kv_pool_) return 0;
    return kv_pool_->count_private_pages(seqs_.at(static_cast<size_t>(seq)).block_table);
}

int64_t Mistral5Session::probe_shared_prefix(const std::vector<int32_t> &tokens, int64_t max_tokens) const {
    if (!kv_pool_) return 0;
    const int64_t lim = std::min<int64_t>(static_cast<int64_t>(tokens.size()), max_tokens);
    if (lim < runtime::kKvPageSize) return 0;
    std::vector<uint64_t> hashes;
    kv_pool_->probe_prefix(tokens.data(), lim, hashes);
    for (int64_t k = static_cast<int64_t>(hashes.size()); k >= 1; --k) {
        if (branch_cache_.has(hashes[static_cast<size_t>(k - 1)], k * runtime::kKvPageSize)) {
            return k * runtime::kKvPageSize;
        }
    }
    return 0;
}

bool Mistral5Session::publish_shared_prefix(int seq, const std::vector<int32_t> &tokens, int64_t pos) {
    if (!kv_pool_) return false;
    const SeqState &st = seqs_.at(static_cast<size_t>(seq));
    if (pos < runtime::kKvPageSize || (pos & runtime::kKvPageMask) != 0 ||
        static_cast<int64_t>(tokens.size()) < pos) {
        return false;
    }
    if (st.verify_pending || st.pos != pos) return false;
    const int64_t n_pages = pos / runtime::kKvPageSize;
    if (static_cast<int64_t>(st.block_table.size()) < n_pages) return false;
    const uint64_t h = kv_pool_->publish_pages(st.block_table, tokens.data(), n_pages);
    if (h == 0) return false;
    if (!branch_cache_.has(h, pos)) {
        runtime::GdnBranchState bs;
        bs.chain_hash = h;
        bs.pos = pos;
        size_t total = 0;
        for (const auto &gs : st.gdp) {
            total += gs.conv.size() + gs.s.size() * sizeof(float);
        }
        if (use_mtp_) total += st.last_h.size();
        bs.blob.resize(total);
        uint8_t *cur = bs.blob.data();
        for (const auto &gs : st.gdp) {
            host_copy_m5(cur, gs.conv.get(), gs.conv.size(), true, stream_, "branch conv");
            host_copy_m5(cur, gs.s.get(), gs.s.size() * sizeof(float), true, stream_, "branch s");
        }
        if (use_mtp_) host_copy_m5(cur, st.last_h.get(), st.last_h.size(), true, stream_, "branch last_h");
        FAF_HIP_CHECK(hipStreamSynchronize(stream_), "publish_shared_prefix sync");
        branch_cache_.put(std::move(bs));
    }
    return true;
}

bool Mistral5Session::restore_shared_prefix(int seq, const std::vector<int32_t> &tokens, int64_t n_pages) {
    if (!kv_pool_ || n_pages <= 0) return false;
    const int64_t pos = n_pages * runtime::kKvPageSize;
    if (static_cast<int64_t>(tokens.size()) < pos) return false;
    uint64_t h = 0;
    for (int64_t k = 0; k < n_pages; ++k) {
        h = runtime::KvPagePool::hash_page(h, tokens.data() + k * runtime::kKvPageSize);
    }
    runtime::GdnBranchState bs;
    if (!branch_cache_.get(h, pos, bs)) return false;
    std::vector<int32_t> pids;
    if (!kv_pool_->acquire_shared_prefix(tokens.data(), n_pages, pids)) return false;
    reset(seq);
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    st.block_table = std::move(pids);
    st.synced_pages = 0;
    st.ensured_rows = pos;
    runtime::KvPagePool::sync_block_table(st.block_table, st.dev_block_table, st.synced_pages, stream_);
    uint8_t *cur = bs.blob.data();
    for (auto &gs : st.gdp) {
        host_copy_m5(cur, gs.conv.get(), gs.conv.size(), false, stream_, "branch conv");
        host_copy_m5(cur, gs.s.get(), gs.s.size() * sizeof(float), false, stream_, "branch s");
    }
    if (use_mtp_) host_copy_m5(cur, st.last_h.get(), st.last_h.size(), false, stream_, "branch last_h");
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "restore_shared_prefix sync");
    st.pos = pos;
    st.mtp_pos = use_mtp_ ? (pos - 1) : 0;
    return true;
}

void Mistral5Session::run_linear(const void *x, const QWeightView &w, void *y, int64_t M, Act out_act) {
    PrefillSpanGuard pg(prof_, PrefillProfiler::kDenseLin);
    VerifySpanGuard vg(VerifyProfiler::instance(), VerifyProfiler::kDenseLin);
    const Act act = model_.act();
    if (w.bits == 10) {
        linear_qw(x, w, y, ht4_sc_, M, act, out_act, stream_);
        return;
    }
    FAF_CHECK(w.bits == 8, "Mistral5Session: unsupported QWeightView bits=", w.bits);
    // Keep the entire solo/decode range (M <= 16) on the same reduction as a solo decode.
    // For M >= 17, narrow-N Q8 (e.g. moe_down_proj 768x3072) stays faster on linear_q8 until M >= 29;
    // square/tall Q8 (e.g. moe_up_proj 3072x768) is 2.4-2.8x faster on WMMA packed.
    if (M > 16 && (w.q8.K % 64) == 0 && (w.q8.N >= w.q8.K || M >= 29)) {
        linear_pack_x_f16(x, x_packed_.get(), M, w.q8.K, act, stream_);
        linear_q8_wmma_packed(x_packed_.get(), w.q8, y, M, out_act, stream_);
    } else {
        linear_q8(x, w.q8, y, M, act, out_act, stream_);
    }
}

void Mistral5Session::ensure_draft2s_ws(int64_t max_T, int64_t max_V, int64_t max_R, int32_t max_cap) {
    const size_t need = draft2s_workspace_bytes(max_T, max_V, max_R, max_cap);
    if (need > draft2s_ws_bytes_) {
        if (stream_) FAF_HIP_CHECK(hipStreamSynchronize(stream_), "ensure_draft2s_ws sync");
        draft2s_ws_ = DeviceBuffer<uint8_t>(need, "draft2s_ws");
        draft2s_ws_bytes_ = need;
    }
}

void Mistral5Session::ensure_cand_ws(int64_t rows, int64_t n_valid) {
    const size_t need_dev = static_cast<size_t>(rows) * (kLogitCands * sizeof(LogitCand) + sizeof(uint32_t));
    if (cand_dev_.size() < need_dev) cand_dev_ = DeviceBuffer<uint8_t>(need_dev, "cand_dev");
    const size_t need_ws = logits_topk_workspace_bytes(rows, n_valid);
    if (need_ws > cand_ws_bytes_) {
        cand_ws_ = DeviceBuffer<uint8_t>(need_ws, "cand_ws");
        cand_ws_bytes_ = need_ws;
    }
}

void Mistral5Session::want_candidates(int64_t n_valid, const uint32_t *mask_bits, int64_t mask_rows,
                                      int64_t mask_words, const LogitBiasEntry *bias, int64_t bias_n, bool shortlist) {
    want_cands_ = true;
    want_shortlist_ = shortlist;
    cand_n_valid_ = n_valid;
    mask_bits_host_ = mask_bits;
    mask_rows_ = mask_rows;
    mask_words_ = mask_words;
    if (bias && bias_n > 0) {
        bias_host_.assign(bias, bias + bias_n);
    } else {
        bias_host_.clear();
    }
}

std::vector<float> Mistral5Session::last_full_logits() {
    return last_full_logits_slice(0, last_n_logits_);
}

std::vector<float> Mistral5Session::last_full_logits_slice(int64_t at, int64_t rows) {
    const auto &dm = model_.dims();
    FAF_CHECK(last_lm_in_ && at >= 0 && rows >= 1 && at + rows <= last_n_logits_,
              "Mistral5Session::last_full_logits_slice: invalid slice ", at, "..", at + rows, " of ", last_n_logits_);
    if (rows > max_logits_rows_) {
        max_logits_rows_ = rows;
        logits_buf_ = DeviceBuffer<float>(static_cast<size_t>(max_logits_rows_ * dm.vocab), "logits_buf");
    }
    const void *lm_in = last_lm_in_ + static_cast<size_t>(at) * dm.d * elem_bytes_;
    run_linear(lm_in, model_.lm_head(), logits_buf_.get(), rows, Act::F32);
    std::vector<float> out(static_cast<size_t>(rows * dm.vocab));
    FAF_HIP_CHECK(hipMemcpyAsync(out.data(), logits_buf_.get(), out.size() * sizeof(float), hipMemcpyDeviceToHost,
                                   stream_),
                    "last_full_logits_slice d2h");
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "last_full_logits_slice sync");
    return out;
}

bool Mistral5Session::run_dsa_block(const Mistral5Model::Block &b, int dsa_layer_idx, Segments runs, const void *x_in,
                                    void *out, int64_t T, bool x_rot_ready, bool save_verify) {
    const auto &dm = model_.dims();
    const Act act = model_.act();

    if (x_rot_ready && b.attn_qkv.bits == 10) {
        PrefillSpanGuard pg(prof_, PrefillProfiler::kDenseLin);
        if (T <= 32) ht4_sc_.ensure_y(T * b.attn_qkv.ht4.N);
        linear_ht4_from_rot(ht4_sc_.x_f16, b.attn_qkv.ht4, dsa_qkv_.get(), ht4_sc_.y_f32, T, act, stream_);
    } else {
        run_linear(x_in, b.attn_qkv, dsa_qkv_.get(), T, act);
    }

    // Project once for the packed rows. Every key is needed by future sparse queries, even at short positions.
    if (T >= 32 && (dm.d % 64) == 0) {
        linear_bf16w_wmma(x_in, b.idx_wk, idx_k_.get(), T, dm.idx_dim, dm.d, act, act, stream_);
    } else {
        linear_bf16w(x_in, b.idx_wk, idx_k_.get(), T, dm.idx_dim, dm.d, act, act, stream_);
    }
    int64_t query0 = T;
    for (const auto &r : runs) {
        if (r.pos + r.rows > dm.dsa_topk) {
            query0 = r.first + std::max<int64_t>(0, dm.dsa_topk - r.pos);
            break;
        }
    }
    if (query0 < T) {
        const int64_t t_cnt = T - query0;
        const uint8_t *x_slice = static_cast<const uint8_t *>(x_in) + static_cast<size_t>(query0 * dm.d) * elem_bytes_;
        layernorm_f32(x_slice, b.idx_q_norm_w, b.idx_q_norm_b, idx_q_in_.get(), t_cnt, dm.d, dm.dsa_norm_eps, act, act,
                      stream_);
        run_linear(idx_q_in_.get(), b.idx_wq_b, idx_q_.get(), t_cnt, act);
        const float w_scale = 1.0f / (std::sqrt(static_cast<float>(dm.idx_dim)) *
                                      std::sqrt(static_cast<float>(dm.idx_heads)));
        dsa_indexer_weights_proj(x_slice, b.idx_weights_proj, idx_w_.get(), t_cnt, dm.idx_heads, dm.d, w_scale, act,
                                 stream_);
    }
    for (const auto &r : runs) {
        VerifySpanGuard vg(VerifyProfiler::instance(), VerifyProfiler::kGdnAttn);
        run_dsa_attention(b, dsa_layer_idx, r, query0, save_verify);
    }

    if (b.attn_wo.bits == 10 && T <= 32) {
        ht4_sc_.ensure_x(T * b.attn_wo.ht4.K);
        ht4_sc_.ensure_y(T * b.attn_wo.ht4.N);
        fwht128_in_f16(dsa_ao_.get(), b.attn_wo.ht4.su, ht4_sc_.x_f16, T, b.attn_wo.ht4.K, act, stream_);
        if (T <= 16)
            linear_ht4_raw(ht4_sc_.x_f16, b.attn_wo.ht4, ht4_sc_.y_f32, T, stream_);
        else
            linear_ht4_raw_wmma(ht4_sc_.x_f16, b.attn_wo.ht4, ht4_sc_.y_f32, T, stream_);
        return true;
    }
    run_linear(dsa_ao_.get(), b.attn_wo, out, T, act);
    return false;
}

void Mistral5Session::run_dsa_attention(const Mistral5Model::Block &b, int dsa_layer_idx, const Segment &run,
                                        int64_t query0, bool save_verify) {
    const auto &dm = model_.dims();
    const Act act = model_.act();
    SeqState &st = seqs_[run.seq];
    const int64_t pos0 = run.pos, T = run.rows;
    const int64_t q_dim = dm.q_dim(), kv_dim = dm.kv_dim();
    const size_t off = static_cast<size_t>(run.first) * elem_bytes_;
    auto *qkv = dsa_qkv_.get() + off * (q_dim + 2 * kv_dim);
    // A single-row segment already has contiguous Q, even inside a packed batch.
    // The attention read precedes reuse of dsa_qkv_ on the same stream.
    const bool direct_q = T == 1;
    auto *q = direct_q ? qkv : dsa_q_.get() + off * q_dim;
    auto *ao = dsa_ao_.get() + off * q_dim;
    const bool use_kv8 = (kv_q8_ && dsa_layer_idx >= 0);
    uint8_t *k_idx_cache = (dsa_layer_idx >= 0) ? kv_pool_->attn_bk_base(dsa_layer_idx) : kv_pool_->mtp_bk_base();
    const int32_t *bt = st.dev_block_table.get();
    const int64_t page_stride = static_cast<int64_t>(kv_pool_->page_bytes());

    if (use_kv8) {
        PrefillSpanGuard pg(prof_, PrefillProfiler::kKvWrite);
        if (!direct_q) {
            void *v_kv_out = save_verify ? verify_dsa_kv_[dsa_layer_idx].get() + off * 2 * kv_dim : nullptr;
            split_dsa_q_kv8(qkv, q, v_kv_out, T, q_dim, kv_dim, act, stream_);
        }
        const void *k_new = qkv + static_cast<size_t>(q_dim) * elem_bytes_;
        const void *v_new = qkv + static_cast<size_t>(q_dim + kv_dim) * elem_bytes_;
        kv8_commit(k_new, v_new, q_dim + 2 * kv_dim, T, pos0,
                   st.kv8_tail[static_cast<size_t>(dsa_layer_idx)].get(),
                   st.kv8_tail_spare[static_cast<size_t>(dsa_layer_idx)].get(),
                   kv_pool_->attn_kv_base(dsa_layer_idx), runtime::kKvPageSize, kv_dim, act,
                   kv8_err_.get() + static_cast<size_t>(dsa_layer_idx) * 3, stream_, bt, page_stride);
    } else {
        PrefillSpanGuard pg(prof_, PrefillProfiler::kKvWrite);
        uint8_t *k_cache = (dsa_layer_idx >= 0) ? kv_pool_->attn_k_base(dsa_layer_idx) : kv_pool_->mtp_k_base();
        uint8_t *v_cache = (dsa_layer_idx >= 0) ? kv_pool_->attn_v_base(dsa_layer_idx) : kv_pool_->mtp_v_base();
        if (direct_q)
            split_dsa_qkv_and_cache(qkv + q_dim * elem_bytes_, nullptr, k_cache, v_cache, T, pos0,
                                    0, kv_dim, act, stream_, bt, page_stride);
        else
            split_dsa_qkv_and_cache(qkv, q, k_cache, v_cache, T, pos0, q_dim, kv_dim, act, stream_,
                                    bt, page_stride);
    }

    {
        PrefillSpanGuard pg(prof_, PrefillProfiler::kKvWrite);
        layernorm_f32_copy_k_idx(idx_k_.get() + off * dm.idx_dim, b.idx_k_norm_w, b.idx_k_norm_b, k_idx_cache, T, pos0, dm.idx_dim,
                                 dm.dsa_norm_eps, act, stream_, bt, page_stride);
    }

    const int32_t *topk_ptr = nullptr;
    if (pos0 + T > dm.dsa_topk) {
        PrefillSpanGuard pg(prof_, PrefillProfiler::kIdxTopk);
        const int64_t t_start = std::max<int64_t>(0, dm.dsa_topk - pos0);
        const int64_t t_cnt = T - t_start;
        const int64_t idx_scores_bytes = static_cast<int64_t>(idx_scores_.size()) * 2;
        const int64_t mall_budget_bytes = std::min<int64_t>(16LL << 20, idx_scores_bytes);
        const int64_t max_ws_qb = std::min<int64_t>(max_chunk_, 128);
        for (int64_t q0 = 0; q0 < t_cnt;) {
            const int64_t p_base = pos0 + t_start + q0;
            const int64_t rem = t_cnt - q0;
            int64_t dyn_qb = 64;
            for (int64_t cand : {256LL, 192LL, 128LL}) {
                const int64_t ld_c = p_base + std::min<int64_t>(cand, rem);
                if (cand * ld_c * 2 <= mall_budget_bytes && (ld_c <= 32768 || cand <= max_ws_qb)) {
                    dyn_qb = cand;
                    break;
                }
            }
            const int64_t qb = std::min<int64_t>(dyn_qb, rem);
            const int64_t scores_ld = p_base + qb;
            const int64_t query = run.first + t_start + q0 - query0;
            const size_t q_off = static_cast<size_t>(query * dm.idx_heads * dm.idx_dim) * elem_bytes_;
            void *tws = idx_topk_ws_.get();
            dsa_indexer_scores_topk(idx_q_.get() + q_off, k_idx_cache, idx_w_.get() + query * dm.idx_heads,
                                    idx_topk_.get() + (t_start + q0) * dm.dsa_topk, idx_scores_.get(), scores_ld, qb,
                                    p_base, dm.idx_heads, dm.idx_dim, dm.dsa_topk, 1.0f, act, stream_,
                                    tws, bt, page_stride);
            q0 += qb;
        }
        topk_ptr = idx_topk_.get();
    }

    // The top-k table and split workspace are reused in stream order.
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dm.head_dim));
    float *sws = (T <= 16 && (pos0 + 1) >= 32) ? dsa_split_ws_.get() : nullptr;
    if (use_kv8) {
        Kv8View kv{};
        kv.store = kv_pool_->attn_kv_base(dsa_layer_idx);
        kv.capacity = runtime::kKvPageSize;
        kv.W = kv_dim;
        kv.tail_in = st.kv8_tail[static_cast<size_t>(dsa_layer_idx)].get();
        kv.k_new = qkv + static_cast<size_t>(q_dim) * elem_bytes_;
        kv.v_new = qkv + static_cast<size_t>(q_dim + kv_dim) * elem_bytes_;
        kv.new_ts = q_dim + 2 * kv_dim;
        kv.pos0 = pos0;
        kv.block_table = bt;
        kv.page_stride = page_stride;
        const int64_t exact_rows = kv8_exact_from(pos0 + T - 1);
        if (act == Act::BF16 && T >= 32 && exact_rows > 0 && exact_rows <= kKv8StageMaxRows &&
            (exact_rows <= 32768 || exact_rows <= T * 512)) {
            PrefillSpanGuard pg(prof_, PrefillProfiler::kKvDequant);
            auto *k_stage = reinterpret_cast<uint16_t *>(kv8_stage_.get());
            auto *v_stage = k_stage + static_cast<size_t>(kKv8StageMaxRows * kv_dim);
            kv8_dequant(kv.store, runtime::kKvPageSize, kv_dim, /*r0=*/0, /*r1=*/exact_rows, k_stage, v_stage, act,
                        /*k_f16=*/false, stream_, bt, page_stride);
            kv.staged_k = k_stage;
            kv.staged_v = v_stage;
            kv.staged_rows = exact_rows;
        }
        {
            PrefillSpanGuard pg(prof_, PrefillProfiler::kFlashAttn);
            dsa_mqa_attention_kv8(q, kv, topk_ptr, ao, T, pos0, dm.n_heads, dm.head_dim, dm.dsa_topk,
                                  attn_scale, act, stream_, sws, attn_precision_);
        }
        if (!save_verify) {
            std::swap(st.kv8_tail[static_cast<size_t>(dsa_layer_idx)],
                      st.kv8_tail_spare[static_cast<size_t>(dsa_layer_idx)]);
        }
    } else {
        uint8_t *k_cache = (dsa_layer_idx >= 0) ? kv_pool_->attn_k_base(dsa_layer_idx) : kv_pool_->mtp_k_base();
        uint8_t *v_cache = (dsa_layer_idx >= 0) ? kv_pool_->attn_v_base(dsa_layer_idx) : kv_pool_->mtp_v_base();
        dsa_mqa_attention(q, k_cache, v_cache, topk_ptr, ao, T, pos0, dm.n_heads, dm.head_dim,
                          dm.dsa_topk, attn_scale, act, stream_, sws, bt, page_stride);
    }
}

void Mistral5Session::run_moe_ffn(const Mistral5Model::Block &b, const void *s_in, const void *f_in, void *out,
                                  int64_t T, bool shared_from_rot) {
    const auto &dm = model_.dims();
    const Act act = model_.act();

    // 1. Router
    if (T >= 32) {
        linear_bf16w_wmma(s_in, b.moe_gate, moe_logits_.get(), T, dm.experts, dm.d, act, Act::F32, stream_);
    } else {
        linear_bf16w(s_in, b.moe_gate, moe_logits_.get(), T, dm.experts, dm.d, act, Act::F32, stream_);
    }
    // 1. Router (BF16 GEMM + sigmoid bias top-k)
    {
        PrefillSpanGuard pg(prof_, PrefillProfiler::kRouter);
        sigmoid_bias_router_topk(moe_logits_.get(), b.moe_router_bias, moe_ids_.get(), moe_weights_.get(), T, dm.experts,
                                 dm.top_k, dm.routed_scale, stream_);
        runtime::debug_count_uniq_experts("mistral5", moe_ids_.get(), T, dm.top_k, dm.experts, stream_);
    }

    // 2. Latent down proj -> MXFP4 routed experts -> expert_norm -> latent up proj
    run_linear(s_in, b.moe_down_proj, moe_lat_.get(), T, act);
    constexpr int64_t kMxfp4GroupedMinM = 33;
    if (T >= kMxfp4GroupedMinM) {
        PrefillSpanGuard pg(prof_, PrefillProfiler::kMoeGrouped);
        const int64_t h_ld = (act == Act::BF16 && (dm.exp_hidden % 2048) == 0 && (dm.exp_latent % 64) == 0)
                                 ? (dm.exp_hidden + 64)
                                 : dm.exp_hidden;
        moe_group_routes(moe_ids_.get(), T, dm.top_k, dm.experts, moe_ws_.get(), moe_ws_.size(), moe_err_.get(),
                         stream_);
        linear_mxfp4_experts_gather_clamped_relu2_grouped(moe_lat_.get(), b.experts_w1, dm.experts, moe_ws_.get(),
                                                          moe_ws_.size(), T, dm.top_k, moe_h_.get(), dm.clamp_scale,
                                                          act, stream_, moe_x_grouped_.get(), h_ld);
        linear_mxfp4_experts_combine_grouped(moe_h_.get(), b.experts_w2, dm.experts, moe_ids_.get(), moe_weights_.get(),
                                             moe_ws_.get(), moe_ws_.size(), moe_partial_.get(), T, dm.top_k,
                                             moe_e_acc_.get(), act, stream_, b.moe_expert_norm, dm.norm_eps, h_ld);
    } else if (T >= 2) {
        {
            VerifySpanGuard vg(VerifyProfiler::instance(), VerifyProfiler::kMoeGu);
            moe_dedup_small(moe_ids_.get(), T, dm.top_k, dm.experts, moe_ws_.get(), moe_ws_.size(), moe_err_.get(),
                            stream_);
            linear_mxfp4_experts_gather_clamped_relu2_dedup(moe_lat_.get(), b.experts_w1, dm.experts, moe_ws_.get(),
                                                            moe_ws_.size(), T, dm.top_k, moe_h_.get(), dm.clamp_scale, act,
                                                            stream_);
        }
        {
            VerifySpanGuard vg(VerifyProfiler::instance(), VerifyProfiler::kMoeDn);
            linear_mxfp4_experts_combine_dedup(moe_h_.get(), b.experts_w2, dm.experts, moe_ids_.get(), moe_weights_.get(),
                                               moe_ws_.get(), moe_ws_.size(), moe_partial_.get(), T, dm.top_k,
                                               moe_e_acc_.get(), act, stream_, b.moe_expert_norm, dm.norm_eps);
        }
    } else {
        {
            VerifySpanGuard vg(VerifyProfiler::instance(), VerifyProfiler::kMoeGu);
            linear_mxfp4_experts_gather_clamped_relu2(moe_lat_.get(), b.experts_w1, dm.experts, moe_ids_.get(), T,
                                                      dm.top_k, moe_h_.get(), dm.clamp_scale, act, stream_);
        }
        {
            VerifySpanGuard vg(VerifyProfiler::instance(), VerifyProfiler::kMoeDn);
            linear_mxfp4_experts_combine(moe_h_.get(), b.experts_w2, dm.experts, moe_ids_.get(), moe_weights_.get(), T,
                                         dm.top_k, moe_e_acc_.get(), act, stream_, moe_partial_.get(), b.moe_expert_norm,
                                         dm.norm_eps);
        }
    }
    run_linear(moe_e_acc_.get(), b.moe_up_proj, routed_out_.get(), T, act);

    // 3. Shared expert (out = shared(f_in) or ht4_sc_.y_f32 when shared_from_rot && T <= 16)
    if (shared_from_rot) {
        if (T <= 32) {
            auto run_ht4 = [&](const Ht4DeviceView &w) {
                if (T <= 16)
                    linear_ht4_raw(ht4_sc_.x_f16, w, ht4_sc_.y_f32, T, stream_);
                else
                    linear_ht4_raw_wmma(ht4_sc_.x_f16, w, ht4_sc_.y_f32, T, stream_);
            };
            run_ht4(b.shared_w1.ht4);
            fwht128_out_clamped_relu2_fwht128_in_f16(ht4_sc_.y_f32, b.shared_w1.ht4.sv, b.shared_w2.ht4.su,
                                                     ht4_sc_.x_f16, T, dm.exp_hidden, dm.clamp_scale, act, stream_);
            run_ht4(b.shared_w2.ht4);
        } else {
            PrefillSpanGuard pg(prof_, PrefillProfiler::kDenseLin);
            linear_ht4_clamped_relu2_rot_from_rot(ht4_sc_.x_f16, b.shared_w1.ht4, b.shared_w2.ht4.su, moe_h_.get(), T,
                                                  dm.clamp_scale, act, stream_);
            linear_ht4_from_rot(reinterpret_cast<const uint16_t *>(moe_h_.get()), b.shared_w2.ht4, out, nullptr, T, act,
                                stream_);
        }
    } else if (T > 16 && act == Act::BF16 && b.shared_w1.bits == 8 && b.shared_w2.bits == 8 &&
               b.shared_w1.q8.G == 64 && b.shared_w1.q8.layout == WeightLayout::Panel16 &&
               (b.shared_w1.q8.N % 64) == 0 && (b.shared_w1.q8.K % 64) == 0 && (b.shared_w2.q8.K % 64) == 0) {
        PrefillSpanGuard pg(prof_, PrefillProfiler::kDenseLin);
        linear_pack_x_f16(f_in, x_packed_.get(), T, b.shared_w1.q8.K, act, stream_);
        linear_q8_wmma_packed_relu2_pack_f16(x_packed_.get(), b.shared_w1.q8,
                                             reinterpret_cast<uint16_t *>(moe_h_.get()), T, dm.clamp_scale, stream_);
        linear_q8_wmma_packed(reinterpret_cast<const uint16_t *>(moe_h_.get()), b.shared_w2.q8, out, T, act, stream_);
    } else {
        run_linear(f_in, b.shared_w1, moe_h_.get(), T, act);
        clamped_relu2(moe_h_.get(), moe_h_.get(), T * dm.exp_hidden, dm.clamp_scale, act, stream_);
        run_linear(moe_h_.get(), b.shared_w2, out, T, act);
    }
}

void Mistral5Session::run_block(Segments runs, int64_t b_idx, int64_t T, bool save_verify) {
    const auto &dm = model_.dims();
    const Act act = model_.act();
    const Mistral5BlockInfo &bi = dm.blocks[static_cast<size_t>(b_idx)];
    const Mistral5Model::Block &b = model_.block(b_idx);

    // 1. Mixer
    bool mixer_y_rot_ready = false;
    const float *mixer_sv = nullptr;
    if (bi.mixer == 'M') {
        const size_t g = static_cast<size_t>(bi.state_idx);
        const int64_t gdp_c = dm.gdp_conv_c(), gdp_o = dm.gdp_o_dim();
        void *proj_dst = (save_verify && T > 1) ? verify_gdp_proj_[g].get() : gdp_proj_.get();
        void *db_dst = (save_verify && T > 1) ? verify_gdp_db_[g].get() : gdp_db_.get();

        const float *sc_read = (bi.ffn == 'E') ? b.moe_shortcut_read_logit : nullptr;
        const float *sc_norm = (bi.ffn == 'E') ? b.moe_shortcut_pre_norm : nullptr;
        void *sc_out = (bi.ffn == 'E') ? s_in_buf_.get() : nullptr;

        if (b.gdp_in_proj.bits == 10) {
            ht4_sc_.ensure_x(T * b.gdp_in_proj.ht4.K);
            if (T <= 32) ht4_sc_.ensure_y(T * b.gdp_in_proj.ht4.N);
            wide_residual_read_rmsnorm_fwht128_in_f16(streams_.get(), b.attn_read_logit, b.attn_norm,
                                                      b.gdp_in_proj.ht4.su, x_buf_.get(), ht4_sc_.x_f16, T, dm.num_res,
                                                      dm.d, dm.norm_eps, act, stream_, sc_read, sc_norm, sc_out);
            if (T <= 16) {
                linear_ht4_raw(ht4_sc_.x_f16, b.gdp_in_proj.ht4, ht4_sc_.y_f32, T, stream_);
            } else if (T <= 32) {
                linear_ht4_raw_wmma(ht4_sc_.x_f16, b.gdp_in_proj.ht4, ht4_sc_.y_f32, T, stream_);
            } else {
                PrefillSpanGuard pg(prof_, PrefillProfiler::kDenseLin);
                linear_ht4_from_rot(ht4_sc_.x_f16, b.gdp_in_proj.ht4, proj_dst, ht4_sc_.y_f32, T, act, stream_);
            }
        } else {
            wide_residual_read_rmsnorm(streams_.get(), b.attn_read_logit, b.attn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                                       dm.norm_eps, act, stream_, sc_read, sc_norm, sc_out);
            run_linear(x_buf_.get(), b.gdp_in_proj, proj_dst, T, act);
        }
        if (T >= 32 && (dm.d % 64) == 0) {
            linear_bf16w_wmma(x_buf_.get(), b.gdp_decay_beta, db_dst, T, dm.gdp_hv + dm.gdp_hv * dm.gdp_nh, dm.d, act,
                              act, stream_);
        } else {
            linear_bf16w(x_buf_.get(), b.gdp_decay_beta, db_dst, T, dm.gdp_hv + dm.gdp_hv * dm.gdp_nh, dm.d, act, act,
                         stream_);
        }

        GdpFrontShape fs;
        fs.T = T;
        fs.Hk = dm.gdp_hk;
        fs.Dk = dm.gdp_dk;
        fs.Hv = dm.gdp_hv;
        fs.Dv = dm.gdp_dv;
        fs.nh = dm.gdp_nh;
        fs.in_ts = gdp_c + gdp_o;
        fs.db_ts = dm.gdp_hv + dm.gdp_hv * dm.gdp_nh;
        if (T >= 32 && !(save_verify && T <= kMaxVerifyRows) && runs.size() == 1) {
            // Large chunks are single-sequence prefill.
            SeqState &st = seqs_[runs.front().seq];
            const int64_t pos0 = runs.front().pos;
            const GdpState &gs_in = st.gdp[g];
            GdpState &gs_out = st.gdp[g];
            auto run_gdp_prefill = [&](const float *o_norm_w) {
                if (act == Act::BF16 && gdp_precision_ != GdpPrecision::Exact && dm.gdp_hk == dm.gdp_hv &&
                    dm.gdp_dk == 128 && dm.gdp_dv == 64 && dm.gdp_nh == 3) {
                    const bool half_u = (gdp_precision_ == GdpPrecision::HalfU);
                    for (int64_t t0 = 0; t0 < T; t0 += kGdpWyStripTokens) {
                        const int64_t nt = std::min<int64_t>(kGdpWyStripTokens, T - t0);
                        GdpFrontShape sf = fs;
                        sf.T = nt;
                        const bool first = (t0 == 0);
                        const void *cs_in = first ? gs_in.conv.get() : gs_out.conv.get();
                        const auto *proj_p = static_cast<const uint8_t *>(proj_dst) + static_cast<size_t>(t0) * fs.in_ts * elem_bytes_;
                        const auto *db_p = static_cast<const uint8_t *>(db_dst) + static_cast<size_t>(t0) * fs.db_ts * elem_bytes_;
                        auto *out_p = static_cast<uint8_t *>(gdp_normed_.get()) + static_cast<size_t>(t0) * gdp_o * elem_bytes_;
                        gdp_front(proj_p, db_p, sf, b.gdp_conv1d, cs_in, gs_out.conv.get(), pos0 == 0 && first,
                                  b.gdp_A_log, b.gdp_dt_bias, gdp_qkv_.get(), gdp_beta_.get(), gdp_g_.get(), act,
                                  stream_);
                        gdp_wy_wmma_prefill(gdp_qkv_.get(), gdp_c, gdp_beta_.get(), gdp_g_.get(),
                                            first ? gs_in.s.get() : gs_out.s.get(), gs_out.s.get(), out_p, nt,
                                            dm.gdp_hk, dm.gdp_hv, pos0 == 0 && first, half_u, stream_);
                    }
                    if (o_norm_w != nullptr) {
                        gdp_gated_rmsnorm(gdp_normed_.get(), proj_dst, fs.in_ts, gdp_c, o_norm_w, gdp_normed_.get(),
                                          T, dm.gdp_hv, dm.gdp_dv, dm.norm_eps, act, stream_);
                    }
                } else {
                    gdp_fused_scan(proj_dst, db_dst, fs, b.gdp_conv1d, gs_in.conv.get(), gs_out.conv.get(), pos0 == 0,
                                   b.gdp_A_log, b.gdp_dt_bias, gs_in.s.get(), gs_out.s.get(), o_norm_w,
                                   gdp_normed_.get(), dm.norm_eps, act, stream_);
                }
            };
            if (b.gdp_wo.bits == 10 && dm.gdp_dv == 64 && (dm.gdp_hv % 2) == 0) {
                {
                    PrefillSpanGuard pg(prof_, PrefillProfiler::kGdn);
                    run_gdp_prefill(nullptr);
                    ht4_sc_.ensure_x(T * b.gdp_wo.ht4.K);
                    if (T <= 16) ht4_sc_.ensure_y(T * b.gdp_wo.ht4.N);
                    gdp_gated_rmsnorm_fwht128_in_f16(gdp_normed_.get(), proj_dst, fs.in_ts, gdp_c, b.gdp_o_norm,
                                                     b.gdp_wo.ht4.su, ht4_sc_.x_f16, T, dm.gdp_hv, dm.gdp_dv, dm.norm_eps,
                                                     act, stream_);
                }
                {
                    PrefillSpanGuard pg(prof_, PrefillProfiler::kDenseLin);
                    linear_ht4_from_rot(ht4_sc_.x_f16, b.gdp_wo.ht4, mixer_out_.get(), ht4_sc_.y_f32, T, act, stream_);
                }
            } else {
                {
                    PrefillSpanGuard pg(prof_, PrefillProfiler::kGdn);
                    run_gdp_prefill(b.gdp_o_norm);
                }
                run_linear(gdp_normed_.get(), b.gdp_wo, mixer_out_.get(), T, act);
            }
        } else {
            // Only recurrence is sequence-local. The packed input, gate and output projections stay shared.
            if (runs.size() > 1 && runs.size() <= static_cast<size_t>(kMaxGdpBatch)) {
                VerifySpanGuard vg(VerifyProfiler::instance(), VerifyProfiler::kGdnAttn);
                GdpFrontHt4Run fr[kMaxGdpBatch];
                GdpDeltaRun dr[kMaxGdpBatch];
                const bool use_ht4_front = (b.gdp_in_proj.bits == 10 && T <= 32 && (fs.in_ts % 128) == 0);
                for (size_t ri = 0; ri < runs.size(); ++ri) {
                    const auto &r = runs[ri];
                    SeqState &st = seqs_[r.seq];
                    const GdpState &gs_in = st.gdp[g];
                    GdpState &gs_out = save_verify ? st.gdp_spare[g] : st.gdp[g];
                    const size_t off = static_cast<size_t>(r.first) * elem_bytes_;
                    auto *proj = static_cast<uint8_t *>(proj_dst) + off * fs.in_ts;
                    const auto *db = static_cast<const uint8_t *>(db_dst) + off * fs.db_ts;
                    auto *qkv = gdp_qkv_.get() + off * gdp_c;
                    auto *beta = gdp_beta_.get() + r.first * dm.gdp_hv * dm.gdp_nh;
                    auto *gate = gdp_g_.get() + r.first * dm.gdp_hv;
                    if (use_ht4_front) {
                        fr[ri] = {ht4_sc_.y_f32 + r.first * fs.in_ts, proj, db, gs_in.conv.get(), gs_out.conv.get(), qkv,
                                  beta, gate, r.rows, r.pos == 0, save_verify && r.rows > 1};
                    } else {
                        fs.T = r.rows;
                        gdp_front(proj, db, fs, b.gdp_conv1d, gs_in.conv.get(), gs_out.conv.get(), r.pos == 0,
                                  b.gdp_A_log, b.gdp_dt_bias, qkv, beta, gate, act, stream_);
                    }
                    dr[ri] = {qkv, beta, gate, gs_in.s.get(), gs_out.s.get(), gdp_out_.get() + off * gdp_o, r.rows,
                              r.pos == 0};
                }
                if (use_ht4_front) {
                    gdp_front_from_ht4_batch(fr, static_cast<int>(runs.size()), b.gdp_in_proj.ht4.sv, fs, b.gdp_conv1d,
                                             b.gdp_A_log, b.gdp_dt_bias, act, stream_);
                }
                gdp_delta_rule_batch(dr, static_cast<int>(runs.size()), dm.gdp_hk, dm.gdp_dk, dm.gdp_hv, dm.gdp_dv,
                                     dm.gdp_nh, act, stream_);
            } else {
            for (const auto &r : runs) {
                VerifySpanGuard vg(VerifyProfiler::instance(), VerifyProfiler::kGdnAttn);
                SeqState &st = seqs_[r.seq];
                const GdpState &gs_in = st.gdp[g];
                GdpState &gs_out = save_verify ? st.gdp_spare[g] : st.gdp[g];
                fs.T = r.rows;
                const size_t off = static_cast<size_t>(r.first) * elem_bytes_;
                auto *proj = static_cast<uint8_t *>(proj_dst) + off * fs.in_ts;
                const auto *db = static_cast<const uint8_t *>(db_dst) + off * fs.db_ts;
                auto *qkv = gdp_qkv_.get() + off * gdp_c;
                auto *beta = gdp_beta_.get() + r.first * dm.gdp_hv * dm.gdp_nh;
                auto *gate = gdp_g_.get() + r.first * dm.gdp_hv;
                if (b.gdp_in_proj.bits == 10 && T <= 32 && (fs.in_ts % 128) == 0) {
                    gdp_front_from_ht4(ht4_sc_.y_f32 + r.first * fs.in_ts, b.gdp_in_proj.ht4.sv, proj, db, fs,
                                       b.gdp_conv1d, gs_in.conv.get(), gs_out.conv.get(), r.pos == 0, b.gdp_A_log,
                                       b.gdp_dt_bias, qkv, beta, gate, act, stream_, save_verify && r.rows > 1);
                } else {
                    gdp_front(proj, db, fs, b.gdp_conv1d, gs_in.conv.get(), gs_out.conv.get(), r.pos == 0,
                              b.gdp_A_log, b.gdp_dt_bias, qkv, beta, gate, act, stream_);
                }
                gdp_delta_rule(qkv, beta, gate, r.rows, dm.gdp_hk, dm.gdp_dk, dm.gdp_hv, dm.gdp_dv, dm.gdp_nh,
                               gs_in.s.get(), gs_out.s.get(), r.pos == 0, gdp_out_.get() + off * gdp_o, act, stream_,
                               GdpPath::PerToken);
            }
            }
            if (b.gdp_wo.bits == 10 && T <= 32 && dm.gdp_dv == 64 && (dm.gdp_hv % 2) == 0) {
                ht4_sc_.ensure_x(T * b.gdp_wo.ht4.K);
                ht4_sc_.ensure_y(T * b.gdp_wo.ht4.N);
                gdp_gated_rmsnorm_fwht128_in_f16(gdp_out_.get(), proj_dst, fs.in_ts, gdp_c, b.gdp_o_norm,
                                                 b.gdp_wo.ht4.su, ht4_sc_.x_f16, T, dm.gdp_hv, dm.gdp_dv, dm.norm_eps,
                                                 act, stream_);
                if (T <= 16)
                    linear_ht4_raw(ht4_sc_.x_f16, b.gdp_wo.ht4, ht4_sc_.y_f32, T, stream_);
                else
                    linear_ht4_raw_wmma(ht4_sc_.x_f16, b.gdp_wo.ht4, ht4_sc_.y_f32, T, stream_);
                mixer_y_rot_ready = true;
                mixer_sv = b.gdp_wo.ht4.sv;
            } else {
                gdp_gated_rmsnorm(gdp_out_.get(), proj_dst, fs.in_ts, gdp_c, b.gdp_o_norm, gdp_normed_.get(), T,
                                  dm.gdp_hv, dm.gdp_dv, dm.norm_eps, act, stream_);
                run_linear(gdp_normed_.get(), b.gdp_wo, mixer_out_.get(), T, act);
            }
        }
    } else {
        const float *sc_read = (bi.ffn == 'E') ? b.moe_shortcut_read_logit : nullptr;
        const float *sc_norm = (bi.ffn == 'E') ? b.moe_shortcut_pre_norm : nullptr;
        void *sc_out = (bi.ffn == 'E') ? s_in_buf_.get() : nullptr;
        bool x_rot_ready = false;
        if (b.attn_qkv.bits == 10) {
            ht4_sc_.ensure_x(T * b.attn_qkv.ht4.K);
            wide_residual_read_rmsnorm_fwht128_in_f16(streams_.get(), b.attn_read_logit, b.attn_norm,
                                                      b.attn_qkv.ht4.su, x_buf_.get(), ht4_sc_.x_f16, T, dm.num_res,
                                                      dm.d, dm.norm_eps, act, stream_, sc_read, sc_norm, sc_out);
            x_rot_ready = true;
        } else {
            wide_residual_read_rmsnorm(streams_.get(), b.attn_read_logit, b.attn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                                       dm.norm_eps, act, stream_, sc_read, sc_norm, sc_out);
        }
        mixer_y_rot_ready =
            run_dsa_block(b, bi.state_idx, runs, x_buf_.get(), mixer_out_.get(), T, x_rot_ready, save_verify);
        if (mixer_y_rot_ready) mixer_sv = b.attn_wo.ht4.sv;
    }

    const int ablit_rank = ablit_ ? static_cast<int>(ablit_->rank) : 1;
    const float *ablit_r = ablit_ ? (ablit_->r.get() + (ablit_->per_layer ? b_idx * ablit_->rank * dm.d : 0)) : nullptr;
    const float ablit_attn_w = ablit_ ? ablit_->attn_w[static_cast<size_t>(b_idx)] : 0.0f;
    const bool ablit_pos_only = ablit_ ? ablit_->positive_only : true;

    if (mixer_y_rot_ready) {
        fwht128_out_wide_residual_write(streams_.get(), ht4_sc_.y_f32, mixer_sv, nullptr, b.attn_write_logit,
                                        b.attn_ret_logit, dm.max_forget, T, dm.num_res, dm.d, act, stream_, ablit_r,
                                        ablit_attn_w, ablit_pos_only, ablit_rank);
    } else {
        wide_residual_write(streams_.get(), mixer_out_.get(), nullptr, b.attn_write_logit, b.attn_ret_logit,
                            dm.max_forget, T, dm.num_res, dm.d, act, stream_, ablit_r, ablit_attn_w, ablit_pos_only,
                            ablit_rank);
    }

    const float ablit_mlp_w = ablit_ ? ablit_->mlp_w[static_cast<size_t>(b_idx)] : 0.0f;

    // 2. FFN
    if (bi.ffn == '-') {
        if (b.ffn_w1.bits == 10 && b.ffn_w2.bits == 10) {
            ht4_sc_.ensure_x(T * std::max(b.ffn_w1.ht4.K, b.ffn_w2.ht4.K));
            wide_residual_read_rmsnorm_fwht128_in_f16(streams_.get(), b.ffn_read_logit, b.ffn_norm, b.ffn_w1.ht4.su,
                                                      nullptr, ht4_sc_.x_f16, T, dm.num_res, dm.d, dm.norm_eps, act,
                                                      stream_);
            if (T <= 32) {
                ht4_sc_.ensure_y(T * std::max(b.ffn_w1.ht4.N, b.ffn_w2.ht4.N));
                if (T <= 16)
                    linear_ht4_raw(ht4_sc_.x_f16, b.ffn_w1.ht4, ht4_sc_.y_f32, T, stream_);
                else
                    linear_ht4_raw_wmma(ht4_sc_.x_f16, b.ffn_w1.ht4, ht4_sc_.y_f32, T, stream_);
                fwht128_out_clamped_relu2_fwht128_in_f16(ht4_sc_.y_f32, b.ffn_w1.ht4.sv, b.ffn_w2.ht4.su,
                                                         ht4_sc_.x_f16, T, dm.hidden_dim, dm.clamp_scale, act,
                                                         stream_);
                if (T <= 16)
                    linear_ht4_raw(ht4_sc_.x_f16, b.ffn_w2.ht4, ht4_sc_.y_f32, T, stream_);
                else
                    linear_ht4_raw_wmma(ht4_sc_.x_f16, b.ffn_w2.ht4, ht4_sc_.y_f32, T, stream_);
                fwht128_out_wide_residual_write(streams_.get(), ht4_sc_.y_f32, b.ffn_w2.ht4.sv, nullptr,
                                                b.ffn_write_logit, b.ffn_ret_logit, dm.max_forget, T, dm.num_res,
                                                dm.d, act, stream_, ablit_r, ablit_mlp_w, ablit_pos_only, ablit_rank);
            } else {
                {
                    PrefillSpanGuard pg(prof_, PrefillProfiler::kDenseLin);
                    linear_ht4_clamped_relu2_rot_from_rot(ht4_sc_.x_f16, b.ffn_w1.ht4, b.ffn_w2.ht4.su, ffn_mid_.get(), T,
                                                          dm.clamp_scale, act, stream_);
                    linear_ht4_from_rot(reinterpret_cast<const uint16_t *>(ffn_mid_.get()), b.ffn_w2.ht4, ffn_out_.get(),
                                        nullptr, T, act, stream_);
                }
                wide_residual_write(streams_.get(), ffn_out_.get(), nullptr, b.ffn_write_logit, b.ffn_ret_logit,
                                    dm.max_forget, T, dm.num_res, dm.d, act, stream_, ablit_r, ablit_mlp_w,
                                    ablit_pos_only, ablit_rank);
            }
        } else if (T > 16 && act == Act::BF16 && b.ffn_w1.bits == 8 && b.ffn_w2.bits == 8 &&
                   b.ffn_w1.q8.G == 64 && b.ffn_w1.q8.layout == WeightLayout::Panel16 &&
                   (b.ffn_w1.q8.N % 64) == 0 && (b.ffn_w1.q8.K % 64) == 0 && (b.ffn_w2.q8.K % 64) == 0) {
            wide_residual_read_rmsnorm(streams_.get(), b.ffn_read_logit, b.ffn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                                       dm.norm_eps, act, stream_);
            {
                PrefillSpanGuard pg(prof_, PrefillProfiler::kDenseLin);
                linear_pack_x_f16(x_buf_.get(), x_packed_.get(), T, b.ffn_w1.q8.K, act, stream_);
                linear_q8_wmma_packed_relu2_pack_f16(x_packed_.get(), b.ffn_w1.q8,
                                                     reinterpret_cast<uint16_t *>(ffn_mid_.get()), T, dm.clamp_scale,
                                                     stream_);
                linear_q8_wmma_packed(reinterpret_cast<const uint16_t *>(ffn_mid_.get()), b.ffn_w2.q8, ffn_out_.get(),
                                      T, act, stream_);
            }
            wide_residual_write(streams_.get(), ffn_out_.get(), nullptr, b.ffn_write_logit, b.ffn_ret_logit,
                                dm.max_forget, T, dm.num_res, dm.d, act, stream_, ablit_r, ablit_mlp_w,
                                ablit_pos_only, ablit_rank);
        } else {
            wide_residual_read_rmsnorm(streams_.get(), b.ffn_read_logit, b.ffn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                                       dm.norm_eps, act, stream_);
            run_linear(x_buf_.get(), b.ffn_w1, ffn_mid_.get(), T, act);
            clamped_relu2(ffn_mid_.get(), ffn_mid_.get(), T * dm.hidden_dim, dm.clamp_scale, act, stream_);
            run_linear(ffn_mid_.get(), b.ffn_w2, ffn_out_.get(), T, act);
            wide_residual_write(streams_.get(), ffn_out_.get(), nullptr, b.ffn_write_logit, b.ffn_ret_logit,
                                dm.max_forget, T, dm.num_res, dm.d, act, stream_, ablit_r, ablit_mlp_w,
                                ablit_pos_only, ablit_rank);
        }
    } else if (bi.ffn == 'E') {
        const bool shared_rot = (b.moe_down_proj.bits != 10 && b.moe_up_proj.bits != 10 &&
                                 b.shared_w1.bits == 10 && b.shared_w2.bits == 10);
        if (shared_rot) {
            ht4_sc_.ensure_x(T * std::max(b.shared_w1.ht4.K, b.shared_w2.ht4.K));
            if (T <= 32) ht4_sc_.ensure_y(T * std::max(b.shared_w1.ht4.N, b.shared_w2.ht4.N));
            wide_residual_read_rmsnorm_fwht128_in_f16(streams_.get(), b.ffn_read_logit, b.ffn_norm, b.shared_w1.ht4.su,
                                                      nullptr, ht4_sc_.x_f16, T, dm.num_res, dm.d, dm.norm_eps, act,
                                                      stream_);
            run_moe_ffn(b, s_in_buf_.get(), nullptr, ffn_out_.get(), T, /*shared_from_rot=*/true);
            if (T <= 32) {
                fwht128_out_wide_residual_write(streams_.get(), ht4_sc_.y_f32, b.shared_w2.ht4.sv, routed_out_.get(),
                                                b.ffn_write_logit, b.ffn_ret_logit, dm.max_forget, T, dm.num_res,
                                                dm.d, act, stream_, ablit_r, ablit_mlp_w, ablit_pos_only, ablit_rank);
            } else {
                wide_residual_write(streams_.get(), ffn_out_.get(), routed_out_.get(), b.ffn_write_logit,
                                    b.ffn_ret_logit, dm.max_forget, T, dm.num_res, dm.d, act, stream_, ablit_r,
                                    ablit_mlp_w, ablit_pos_only, ablit_rank);
            }
        } else {
            wide_residual_read_rmsnorm(streams_.get(), b.ffn_read_logit, b.ffn_norm, x_buf_.get(), T, dm.num_res, dm.d,
                                       dm.norm_eps, act, stream_);
            run_moe_ffn(b, s_in_buf_.get(), x_buf_.get(), ffn_out_.get(), T, /*shared_from_rot=*/false);
            wide_residual_write(streams_.get(), ffn_out_.get(), routed_out_.get(), b.ffn_write_logit,
                                b.ffn_ret_logit, dm.max_forget, T, dm.num_res, dm.d, act, stream_, ablit_r,
                                ablit_mlp_w, ablit_pos_only, ablit_rank);
        }
    }
}

kernels::GdpPrecision parse_gdp_precision(const std::string &v) {
    if (v == "exact") return kernels::GdpPrecision::Exact;
    if (v == "half-u") return kernels::GdpPrecision::HalfU;
    if (v == "half") return kernels::GdpPrecision::Half;
    FAF_FAIL("gdp-precision: '", v, "', expected exact (sequential FP32 scan), half-u (WY/UT WMMA, F16 hi+lo on U/PU/K~^T U) or half (single F16 WMMA)");
}

void Mistral5Session::set_precision(kernels::AttnPrecision attn, kernels::GdpPrecision gdp) {
    attn_precision_ = attn;
    gdp_precision_ = gdp;
}

void Mistral5Session::set_ablit(const AblitSpec &spec) {
    const auto &dm = model_.dims();
    FAF_CHECK(spec.hidden == dm.d, "Mistral5Session::set_ablit: spec hidden ", spec.hidden, " != ", dm.d);
    FAF_CHECK(spec.rank == 1 || spec.rank == 2 || spec.rank == 3,
              "Mistral5Session::set_ablit: unsupported rank ", spec.rank, " (expected 1, 2, or 3)");
    const int64_t expected_r = (spec.per_layer ? dm.n_blocks : 1) * spec.rank * dm.d;
    FAF_CHECK(static_cast<int64_t>(spec.r.size()) == expected_r, "Mistral5Session::set_ablit: direction length ",
                spec.r.size(), " != ", expected_r);
    FAF_CHECK(static_cast<int64_t>(spec.attn_w.size()) == dm.n_blocks &&
                    static_cast<int64_t>(spec.mlp_w.size()) == dm.n_blocks,
                "Mistral5Session::set_ablit: spec layer weights (", spec.attn_w.size(), "/", spec.mlp_w.size(),
                ") must equal ", dm.n_blocks);
    // The fused wide-residual kernel implements rank-1 and rank-3; represent rank-2 exactly by zero-padding slot 2.
    const int64_t dev_rank = (spec.rank == 2) ? 3 : spec.rank;
    const int64_t dev_elems = (spec.per_layer ? dm.n_blocks : 1) * dev_rank * dm.d;
    AblitState st_ablit;
    st_ablit.rank = dev_rank;
    st_ablit.per_layer = spec.per_layer;
    st_ablit.positive_only = spec.positive_only;
    st_ablit.attn_w = spec.attn_w;
    st_ablit.mlp_w = spec.mlp_w;
    st_ablit.r = DeviceBuffer<float>(static_cast<size_t>(dev_elems), "mistral5 ablit direction");
    if (spec.rank == 2) {
        std::vector<float> padded(static_cast<size_t>(dev_elems), 0.0f);
        const int64_t n_groups = spec.per_layer ? dm.n_blocks : 1;
        for (int64_t g = 0; g < n_groups; ++g) {
            const float *src = spec.r.data() + static_cast<size_t>(g * 2 * dm.d);
            float *dst = padded.data() + static_cast<size_t>(g * 3 * dm.d);
            std::copy(src, src + static_cast<size_t>(2 * dm.d), dst);
        }
        FAF_HIP_CHECK(hipMemcpy(st_ablit.r.get(), padded.data(), static_cast<size_t>(dev_elems) * sizeof(float),
                                  hipMemcpyHostToDevice),
                      "Mistral5Session::set_ablit: upload padded rank-2 direction");
    } else {
        FAF_HIP_CHECK(hipMemcpy(st_ablit.r.get(), spec.r.data(), static_cast<size_t>(expected_r) * sizeof(float),
                                  hipMemcpyHostToDevice),
                      "Mistral5Session::set_ablit: upload direction");
    }
    ablit_ = std::move(st_ablit);
}

void Mistral5Session::clear_ablit() { ablit_.reset(); }

std::vector<float> Mistral5Session::forward(const std::vector<int32_t> &ids, int64_t n_logits, int seq) {
    return forward_impl(ids, n_logits, seq, /*save_verify=*/false);
}

std::vector<float> Mistral5Session::forward_image(const std::vector<int32_t> &ids, const ImageInput &image,
                                                  int64_t n_logits, int seq) {
    return forward_impl(ids, n_logits, seq, /*save_verify=*/false, &image);
}

std::vector<std::vector<float>> Mistral5Session::forward_last_residuals(const std::vector<int32_t> &ids, int seq) {
    std::vector<std::vector<float>> res;
    forward_impl(ids, 0, seq, /*save_verify=*/false, nullptr, &res);
    return res;
}

std::vector<float> Mistral5Session::forward_verify(const std::vector<int32_t> &ids, int64_t n_logits, int seq) {
    FAF_CHECK(static_cast<int64_t>(ids.size()) <= kMaxVerifyRows, "Mistral5Session::forward_verify: too many rows");
    return forward_impl(ids, n_logits, seq, /*save_verify=*/true);
}

std::vector<float> Mistral5Session::forward_batch_verify(std::span<const BatchRun> runs) {
    FAF_CHECK(!runs.empty() && runs.size() <= seqs_.size(), "Mistral5Session: invalid verify batch");
    std::array<Segment, kMaxVerifyRows> segments;
    std::vector<int32_t> ids;
    ids.reserve(kMaxVerifyRows);
    size_t count = 0;
    for (const auto &r : runs) {
        FAF_CHECK(!r.ids.empty() && ids.size() + r.ids.size() <= kMaxVerifyRows, "invalid packed verify size");
        const auto &st = seqs_.at(static_cast<size_t>(r.seq));
        FAF_CHECK(std::none_of(segments.begin(), segments.begin() + count,
                                 [&](const Segment &s) { return s.seq == r.seq; }), "duplicate verify sequence");
        segments[count++] = {r.seq, static_cast<int64_t>(ids.size()), static_cast<int64_t>(r.ids.size()), st.pos};
        ids.insert(ids.end(), r.ids.begin(), r.ids.end());
    }
    return forward_impl(ids, static_cast<int64_t>(ids.size()), runs.front().seq, true, nullptr, nullptr,
                        {segments.data(), count});
}

void Mistral5Session::keep_verify(int seq, int64_t rows) {
    const KeepRun run{seq, rows, false};
    keep_verify_batch({&run, 1});
}

void Mistral5Session::resolve_verify(SeqState &st, int64_t rows) {
    if (rows == st.verify_T) {
        std::swap(st.gdp, st.gdp_spare);
        if (kv_q8_) std::swap(st.kv8_tail, st.kv8_tail_spare);
    } else {
        const auto &dm = model_.dims();
        const Act act = model_.act();
        const int64_t gdp_c = dm.gdp_conv_c(), gdp_o = dm.gdp_o_dim();
        const int64_t in_ts = gdp_c + gdp_o, db_ts = dm.gdp_hv + dm.gdp_hv * dm.gdp_nh;
        for (size_t g = 0; g < st.gdp.size(); ++g) {
            GdpFrontShape fs;
            fs.T = rows;
            fs.Hk = dm.gdp_hk;
            fs.Dk = dm.gdp_dk;
            fs.Hv = dm.gdp_hv;
            fs.Dv = dm.gdp_dv;
            fs.nh = dm.gdp_nh;
            fs.in_ts = in_ts;
            fs.db_ts = db_ts;
            const int64_t blk_i = gdp_state_to_block_[g];
            const Mistral5Model::Block &b = model_.block(blk_i);
            const auto off = static_cast<size_t>(st.verify_row) * elem_bytes_;
            gdp_front(verify_gdp_proj_[g].get() + off * in_ts, verify_gdp_db_[g].get() + off * db_ts,
                      fs, b.gdp_conv1d, st.gdp[g].conv.get(),
                      st.gdp[g].conv.get(), st.verify_pos0 == 0, b.gdp_A_log, b.gdp_dt_bias, gdp_qkv_.get(),
                      gdp_beta_.get(), gdp_g_.get(), act, stream_);
            gdp_delta_rule(gdp_qkv_.get(), gdp_beta_.get(), gdp_g_.get(), rows, dm.gdp_hk, dm.gdp_dk, dm.gdp_hv,
                           dm.gdp_dv, dm.gdp_nh, st.gdp[g].s.get(), st.gdp[g].s.get(), st.verify_pos0 == 0,
                           gdp_out_.get(), act, stream_);
        }
        if (kv_q8_) {
            const int64_t page_stride = static_cast<int64_t>(kv_pool_->page_bytes());
            for (int d = 0; d < dm.n_dsa; ++d) {
                const void *k_new = verify_dsa_kv_[d].get() + st.verify_row * 2 * dm.kv_dim() * elem_bytes_;
                const void *v_new = k_new ? static_cast<const uint8_t *>(k_new) +
                                                static_cast<size_t>(dm.kv_dim()) * elem_bytes_
                                          : nullptr;
                kv8_commit(k_new, v_new, 2 * dm.kv_dim(), rows, st.verify_pos0,
                           st.kv8_tail[static_cast<size_t>(d)].get(), st.kv8_tail_spare[static_cast<size_t>(d)].get(),
                           kv_pool_->attn_kv_base(d), runtime::kKvPageSize, dm.kv_dim(), act,
                           kv8_err_.get() + static_cast<size_t>(d) * 3, stream_, st.dev_block_table.get(), page_stride);
            }
            std::swap(st.kv8_tail, st.kv8_tail_spare);
        }
        st.pos = st.verify_pos0 + rows;
    }
    truncate_rows(st, st.pos);
    if (use_mtp_) {
        const size_t stride = st.last_h.size();
        FAF_HIP_CHECK(hipMemcpyAsync(st.verify_next_h.get(), verify_h_post_.get() + (st.verify_row + rows - 1) * stride,
                                       stride, hipMemcpyDeviceToDevice, stream_), "keep_verify last_h");
        st.mtp_pos = st.pos - 1;
    }
}

void Mistral5Session::keep_verify_batch(std::span<const KeepRun> runs) {
    for (size_t i = 0; i < runs.size(); ++i) {
        const auto &r = runs[i];
        const auto &st = seqs_.at(static_cast<size_t>(r.seq));
        FAF_CHECK(st.verify_pending && (r.drop || (r.rows > 0 && r.rows <= st.verify_T)),
                    "Mistral5Session: invalid verify resolution for seq ", r.seq);
        for (size_t j = 0; j < i; ++j) FAF_CHECK(runs[j].seq != r.seq, "duplicate verify resolution");
    }
    for (const auto &r : runs) {
        if (r.drop) drop_verify(r.seq);
        else resolve_verify(seqs_[r.seq], r.rows);
    }
    if (use_mtp_) catch_up_mtp(runs);
    for (const auto &r : runs) {
        auto &st = seqs_[r.seq];
        // Keep the predecessor in place through catch-up. Dropped runs never touched last_h.
        if (use_mtp_ && !r.drop) std::swap(st.last_h, st.verify_next_h);
        st.mtp_step0_pos = -1;
        st.mtp_step0_tok = -1;
        st.verify_ids.clear();
        st.verify_pending = false;
    }
}

void Mistral5Session::catch_up_mtp(std::span<const KeepRun> runs) {
    const auto &dm = model_.dims();
    const auto &mtp = model_.mtp();
    const Act act = model_.act();
    const size_t stride = dm.d * elem_bytes_;
    std::array<Segment, kMaxVerifyRows> pairs;
    const auto *h_src = mtp_h_batch_.get();
    int64_t n = 0, count = 0;
    std::array<int32_t, kMaxVerifyRows> ids{};
    for (const auto &r : runs) {
        if (r.drop) continue;
        const auto &st = seqs_[r.seq];
        // Pair each newly accepted token with its predecessor's hidden state. Draft step zero may have
        // already installed the first pair. A sequence starting at position zero has no predecessor.
        const bool skip = st.verify_pos0 == 0 || (st.mtp_step0_pos == st.verify_pos0 - 1 &&
                                                   st.mtp_step0_tok == st.verify_ids.front());
        const int64_t first = skip ? 1 : 0;
        const int64_t rows = r.rows - first;
        if (!rows) continue;
        pairs[count++] = {r.seq, n, rows, st.verify_pos0 + first - 1};
        const auto *accepted = verify_h_post_.get() + st.verify_row * stride;
        if (runs.size() == 1 && (skip || r.rows == 1)) {
            // A single contiguous source can feed the pair norm directly.
            h_src = skip ? accepted : st.last_h.get();
        } else {
            if (!skip) {
                FAF_HIP_CHECK(hipMemcpyAsync(mtp_h_batch_.get() + n * stride, st.last_h.get(), stride,
                                               hipMemcpyDeviceToDevice, stream_), "keep_verify previous hidden state");
            }
            if (r.rows > 1) {
                FAF_HIP_CHECK(hipMemcpyAsync(mtp_h_batch_.get() + (n + 1 - first) * stride, accepted,
                                               (r.rows - 1) * stride, hipMemcpyDeviceToDevice, stream_),
                                "keep_verify accepted hidden states");
            }
        }
        for (int64_t j = first; j < r.rows; ++j) ids[n++] = st.verify_ids[j];
    }
    if (!n) return;
    for (int64_t off = 0; off < n; off += 16) {
        const int64_t cn = std::min<int64_t>(16, n - off);
        EmbIds16 chunk{};
        for (int64_t t = 0; t < cn; ++t) chunk.v[t] = ids[off + t];
        auto *dst = mtp_emb_batch_.get() + static_cast<size_t>(off) * stride;
        if (model_.embed_is_q8())
            embedding_lookup_ids16(chunk, cn, model_.embed_q8(), dst, act, emb_err_.get(), stream_);
        else
            embedding_lookup_ids16(chunk, cn, model_.embed(), dm.vocab, dm.d, dst, act, emb_err_.get(), stream_);
    }
    rmsnorm_pair_concat(mtp_emb_batch_.get(), mtp.mtp_norm_e, h_src, mtp.mtp_norm_h,
                        mtp_cat_batch_.get(), n, dm.d, dm.norm_eps, act, stream_);
    run_linear(mtp_cat_batch_.get(), mtp.mtp_linear, mtp_h_batch_.get(), n, act);
    rmsnorm_standard(mtp_h_batch_.get(), mtp.block.attn_norm, mtp_h_batch_.get(), n, dm.d, dm.norm_eps, act, stream_);
    const QWeightView kv_proj = slice_rows(mtp.block.attn_qkv, dm.q_dim(), 2 * dm.kv_dim());
    run_linear(mtp_h_batch_.get(), kv_proj, dsa_qkv_.get(), n, act);
    linear_bf16w(mtp_h_batch_.get(), mtp.block.idx_wk, idx_k_.get(), n, dm.idx_dim, dm.d, act, act, stream_);
    layernorm_f32(idx_k_.get(), mtp.block.idx_k_norm_w, mtp.block.idx_k_norm_b, idx_k_.get(), n,
                  dm.idx_dim, dm.dsa_norm_eps, act, act, stream_);
    const int64_t page_stride = static_cast<int64_t>(kv_pool_->page_bytes());
    for (int64_t i = 0; i < count; ++i) {
        const auto &p = pairs[i];
        const auto *bt = seqs_[p.seq].dev_block_table.get();
        const size_t off = p.first * elem_bytes_;
        split_dsa_qkv_and_cache(dsa_qkv_.get() + off * 2 * dm.kv_dim(), nullptr, kv_pool_->mtp_k_base(),
                                kv_pool_->mtp_v_base(), p.rows, p.pos, 0, dm.kv_dim(), act, stream_, bt, page_stride);
        copy_k_idx(idx_k_.get() + off * dm.idx_dim, kv_pool_->mtp_bk_base(), p.rows, p.pos, dm.idx_dim, act,
                   stream_, bt, page_stride);
    }
}

void Mistral5Session::drop_verify(int seq) {
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    FAF_CHECK(st.verify_pending, "Mistral5Session::drop_verify: no verify pending on seq ", seq);
    if (use_mtp_) {
        st.mtp_pos = std::max<int64_t>(0, st.verify_pos0 - 1);
        FAF_HIP_CHECK(hipStreamSynchronize(stream_), "drop_verify sync");
    }
    st.pos = st.verify_pos0;
    truncate_rows(st, st.pos);
    st.verify_ids.clear();
    st.mtp_step0_pos = -1;
    st.mtp_step0_tok = -1;
    st.verify_pending = false;
}

std::vector<float> Mistral5Session::forward_impl(const std::vector<int32_t> &ids, int64_t n_logits, int seq,
                                                 bool save_verify, const ImageInput *image,
                                                 std::vector<std::vector<float>> *out_block_residuals, Segments runs) {
    const int64_t T = static_cast<int64_t>(ids.size());
    SeqState &st = seqs_.at(static_cast<size_t>(seq));
    FAF_CHECK(T > 0 && T <= max_chunk_, "Mistral5Session::forward: invalid T=", T);
    FAF_CHECK(n_logits >= 0 && n_logits <= T, "Mistral5Session::forward: invalid n_logits");

    const auto &dm = model_.dims();
    const Act act = model_.act();
    const int64_t pos0 = st.pos;
    const Segment single{seq, 0, T, pos0};
    if (runs.empty()) runs = {&single, 1};
    // The arbiter resolves the entire previous batch before reusing its rollback storage.
    if (save_verify) {
        FAF_CHECK(std::none_of(seqs_.begin(), seqs_.end(), [](const SeqState &s) { return s.verify_pending; }),
                    "Mistral5Session: previous verify unresolved");
    }
    for (const auto &r : runs) {
        FAF_CHECK(r.pos + r.rows <= cap_, "Mistral5Session::forward: capacity exceeded");
        int64_t start = (use_mtp_ && r.pos > 0) ? r.pos - 1 : r.pos;
        if (kv_q8_) start = std::min(start, (r.pos / kKv8Group) * kKv8Group);
        ensure_rows_for_write(seqs_[r.seq], start, r.pos + r.rows);
    }
    if (save_verify) {
        for (const auto &r : runs) {
            auto &state = seqs_[r.seq];
            state.verify_pos0 = r.pos;
            state.verify_T = r.rows;
            state.verify_row = r.first;
            state.verify_ids.assign(ids.begin() + r.first, ids.begin() + r.first + r.rows);
            state.verify_pending = true;
        }
    }

    prof_.begin("mistral5", T, stream_);
    VerifyProfiler &vprof = VerifyProfiler::instance();
    vprof.begin("mistral5", T, stream_);
    const bool need_ids_dev = (T > 16);
    if (need_ids_dev) {
        FAF_HIP_CHECK(hipMemcpyAsync(ids_dev_.get(), ids.data(), static_cast<size_t>(T) * 4, hipMemcpyHostToDevice,
                                       stream_),
                        "ids h2d");
        reset_embedding_error(emb_err_.get(), stream_);
        run_embedding_lookup(ids_dev_.get(), T, streams_.get(), dm.num_res, dm.num_res * dm.d);
    } else if (T == 1) {
        if (model_.embed_is_q8()) {
            embedding_lookup_scalar(ids[0], model_.embed_q8(), streams_.get(), act, emb_err_.get(), stream_,
                                    dm.num_res);
        } else {
            embedding_lookup_scalar(ids[0], model_.embed(), dm.vocab, dm.d, streams_.get(), act, emb_err_.get(),
                                    stream_, dm.num_res);
        }
    } else {
        EmbIds16 eids{};
        for (int64_t t = 0; t < T; ++t) eids.v[t] = ids[static_cast<size_t>(t)];
        reset_embedding_error(emb_err_.get(), stream_);
        if (model_.embed_is_q8()) {
            embedding_lookup_ids16(eids, T, model_.embed_q8(), streams_.get(), act, emb_err_.get(), stream_,
                                   dm.num_res, dm.num_res * dm.d);
        } else {
            embedding_lookup_ids16(eids, T, model_.embed(), dm.vocab, dm.d, streams_.get(), act, emb_err_.get(),
                                   stream_, dm.num_res, dm.num_res * dm.d);
        }
    }

    std::vector<int32_t> img_rows;
    if (image != nullptr) {
        FAF_CHECK(model_.has_vision(), "Mistral5Session::forward_image: model loaded without vision.faf");
        const PixtralVisionTower &V = model_.vision();
        const int64_t m = V.dims().merge;
        const int64_t n_patches = image->grid_h * image->grid_w;
        const int64_t expected_merged = (image->grid_h / m) * (image->grid_w / m);
        const int32_t img_id = model_.image_token_id();
        for (int64_t t = 0; t < T; ++t) {
            if (ids[static_cast<size_t>(t)] == img_id) img_rows.push_back(static_cast<int32_t>(t));
        }
        FAF_CHECK(static_cast<int64_t>(img_rows.size()) == expected_merged,
                    "Mistral5Session::forward_image: expected ", expected_merged, " [IMG] tokens, found ",
                    img_rows.size());
        FAF_CHECK(static_cast<int64_t>(image->pixel_values.size()) == n_patches * V.dims().patch_in,
                    "Mistral5Session::forward_image: pixel_values size mismatch");

        const auto t_start = std::chrono::steady_clock::now();
        pixtral_scratch_.ensure(V, image->grid_h, image->grid_w, act);
        std::vector<uint16_t> pv_bits(image->pixel_values.size());
        for (size_t k = 0; k < image->pixel_values.size(); ++k) {
            pv_bits[k] = f32_to_bf16_bits(image->pixel_values[k]);
        }
        FAF_HIP_CHECK(hipMemcpyAsync(pixtral_scratch_.pv.get(), pv_bits.data(), pv_bits.size() * 2,
                                       hipMemcpyHostToDevice, stream_),
                        "pixtral pv h2d");
        FAF_HIP_CHECK(hipMemcpyAsync(pixtral_scratch_.rows.get(), img_rows.data(), img_rows.size() * 4,
                                       hipMemcpyHostToDevice, stream_),
                        "pixtral rows h2d");
        V.forward(image->grid_h, image->grid_w, pixtral_scratch_.scratch(), stream_);
        vision_embedding_scatter(streams_.get(), pixtral_scratch_.rows.get(),
                                 static_cast<int64_t>(img_rows.size()), pixtral_scratch_.merged.get(), dm.d, T,
                                 dm.num_res, dm.num_res * dm.d, act, stream_);
        FAF_HIP_CHECK(hipStreamSynchronize(stream_), "pixtral tower sync");
        const int64_t elapsed_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_start).count();
        ++vision_images_;
        vision_patches_ += n_patches;
        vision_merged_ += static_cast<int64_t>(img_rows.size());
        vision_ns_ += elapsed_ns;
        for (int64_t mx = vision_max_ns_.load();
             elapsed_ns > mx && !vision_max_ns_.compare_exchange_weak(mx, elapsed_ns);) {
        }
    }

    if (out_block_residuals) {
        out_block_residuals->clear();
        out_block_residuals->reserve(static_cast<size_t>(dm.n_blocks));
    }
    for (int64_t i = 0; i < dm.n_blocks; ++i) {
        run_block(runs, i, T, save_verify);
        if (out_block_residuals) {
            std::vector<uint16_t> host_s(static_cast<size_t>(dm.num_res * dm.d));
            const size_t last_off = static_cast<size_t>((T - 1) * dm.num_res * dm.d) * elem_bytes_;
            FAF_HIP_CHECK(hipMemcpyAsync(host_s.data(), streams_.get() + last_off,
                                           static_cast<size_t>(dm.num_res * dm.d) * 2, hipMemcpyDeviceToHost, stream_),
                            "copy last residual");
            FAF_HIP_CHECK(hipStreamSynchronize(stream_), "sync residual");
            std::vector<float> mean_r(static_cast<size_t>(dm.d), 0.0f);
            for (int64_t s_i = 0; s_i < dm.num_res; ++s_i) {
                for (int64_t k = 0; k < dm.d; ++k) {
                    mean_r[static_cast<size_t>(k)] += bf16_bits_to_f32(host_s[static_cast<size_t>(s_i * dm.d + k)]);
                }
            }
            const float inv = 1.0f / static_cast<float>(dm.num_res);
            for (float &v : mean_r) v *= inv;
            out_block_residuals->push_back(std::move(mean_r));
        }
    }

    for (const auto &r : runs) seqs_[r.seq].pos += r.rows;
    std::vector<float> out_logits;
    const bool do_cands = want_cands_ && n_logits > 0;
    const bool do_shortlist = do_cands && want_shortlist_;
    const int64_t cands_n_valid = cand_n_valid_;
    const uint32_t *cands_mask_bits = mask_bits_host_;
    const int64_t cands_mask_rows = mask_rows_;
    const int64_t cands_mask_words = mask_words_;
    want_cands_ = false;
    want_shortlist_ = false;
    last_n_logits_ = n_logits;
    last_lm_in_ = nullptr;
    cands_.sl_cap = 0;
    cands_.sl_has_guard = false;

    if (n_logits > 0 || use_mtp_) {
        // Keep verified rows live for both the LM head and subsequent MTP resolution.
        auto *h_post = save_verify && use_mtp_ ? verify_h_post_.get() : x_buf_.get();
        wide_residual_read_rmsnorm(streams_.get(), model_.readout_logit(), model_.final_norm(), h_post, T,
                                   dm.num_res, dm.d, dm.norm_eps, act, stream_);

        if (use_mtp_ && !save_verify) {
            // Populate st.mtp_dsa KV + indexer caches for all newly completed (h_post[t], emb[t+1]) pairs.
            const int64_t n_pairs = (pos0 == 0) ? (T - 1) : T;
            const int64_t mtp_pos0 = (pos0 == 0) ? 0 : (pos0 - 1);
            if (n_pairs > 0) {
                const auto &mtp = model_.mtp();
                const int64_t mc = std::min<int64_t>(max_chunk_, 512);
                const QWeightView kv_proj = slice_rows(mtp.block.attn_qkv, dm.q_dim(), 2 * dm.kv_dim());
                for (int64_t off = 0; off < n_pairs; off += mc) {
                    const int64_t cn = std::min(mc, n_pairs - off);
                    const int64_t id_start = (pos0 == 0 ? 1 : 0) + off;
                    if (!need_ids_dev && cn <= 16) {
                        if (cn == 1) {
                            if (model_.embed_is_q8()) {
                                embedding_lookup_scalar(ids[static_cast<size_t>(id_start)], model_.embed_q8(),
                                                        mtp_emb_batch_.get(), act, emb_err_.get(), stream_);
                            } else {
                                embedding_lookup_scalar(ids[static_cast<size_t>(id_start)], model_.embed(), dm.vocab,
                                                        dm.d, mtp_emb_batch_.get(), act, emb_err_.get(), stream_);
                            }
                        } else {
                            EmbIds16 eids{};
                            for (int64_t t = 0; t < cn; ++t) eids.v[t] = ids[static_cast<size_t>(id_start + t)];
                            if (model_.embed_is_q8()) {
                                embedding_lookup_ids16(eids, cn, model_.embed_q8(), mtp_emb_batch_.get(), act,
                                                       emb_err_.get(), stream_);
                            } else {
                                embedding_lookup_ids16(eids, cn, model_.embed(), dm.vocab, dm.d, mtp_emb_batch_.get(),
                                                       act, emb_err_.get(), stream_);
                            }
                        }
                    } else {
                        const int32_t *id_ptr = ids_dev_.get() + id_start;
                        run_embedding_lookup(id_ptr, cn, mtp_emb_batch_.get());
                    }
                    if (!img_rows.empty()) {
                        size_t i = 0;
                        while (i < img_rows.size()) {
                            const int64_t row_t = img_rows[i];
                            if (row_t < id_start || row_t >= id_start + cn) {
                                ++i;
                                continue;
                            }
                            size_t run = 1;
                            while (i + run < img_rows.size() &&
                                   img_rows[i + run] == row_t + static_cast<int64_t>(run) &&
                                   row_t + static_cast<int64_t>(run) < id_start + cn) {
                                ++run;
                            }
                            FAF_HIP_CHECK(
                                hipMemcpyAsync(
                                    mtp_emb_batch_.get() + static_cast<size_t>((row_t - id_start) * dm.d) * elem_bytes_,
                                    pixtral_scratch_.merged.get() + static_cast<size_t>(i * dm.d) * elem_bytes_,
                                    run * static_cast<size_t>(dm.d) * elem_bytes_, hipMemcpyDeviceToDevice, stream_),
                                "mtp catchup vision scatter");
                            i += run;
                        }
                    }
                    if (pos0 > 0 && off == 0) {
                        FAF_HIP_CHECK(hipMemcpyAsync(mtp_h_batch_.get(), st.last_h.get(),
                                                       static_cast<size_t>(dm.d) * elem_bytes_,
                                                       hipMemcpyDeviceToDevice, stream_),
                                        "mtp catchup prev last_h");
                        if (cn > 1) {
                            FAF_HIP_CHECK(hipMemcpyAsync(mtp_h_batch_.get() + static_cast<size_t>(dm.d) * elem_bytes_,
                                                           x_buf_.get(), static_cast<size_t>((cn - 1) * dm.d) * elem_bytes_,
                                                           hipMemcpyDeviceToDevice, stream_),
                                            "mtp catchup h_post");
                        }
                    } else {
                        const int64_t h_start = (pos0 == 0) ? off : (off - 1);
                        FAF_HIP_CHECK(hipMemcpyAsync(mtp_h_batch_.get(),
                                                       x_buf_.get() + static_cast<size_t>(h_start * dm.d) * elem_bytes_,
                                                       static_cast<size_t>(cn * dm.d) * elem_bytes_,
                                                       hipMemcpyDeviceToDevice, stream_),
                                        "mtp catchup h_post");
                    }
                    rmsnorm_pair_concat(mtp_emb_batch_.get(), mtp.mtp_norm_e, mtp_h_batch_.get(), mtp.mtp_norm_h,
                                        mtp_cat_batch_.get(), cn, dm.d, dm.norm_eps, act, stream_);
                    run_linear(mtp_cat_batch_.get(), mtp.mtp_linear, mtp_h_batch_.get(), cn, act);
                    rmsnorm_standard(mtp_h_batch_.get(), mtp.block.attn_norm, mtp_h_batch_.get(), cn, dm.d, dm.norm_eps,
                                     act, stream_);
                    run_linear(mtp_h_batch_.get(), kv_proj, dsa_qkv_.get(), cn, act);
                    uint8_t *mtp_k = kv_pool_->mtp_k_base();
                    uint8_t *mtp_v = kv_pool_->mtp_v_base();
                    uint8_t *mtp_ki = kv_pool_->mtp_bk_base();
                    const int32_t *bt = st.dev_block_table.get();
                    const int64_t page_stride = static_cast<int64_t>(kv_pool_->page_bytes());
                    split_dsa_qkv_and_cache(dsa_qkv_.get(), nullptr, mtp_k, mtp_v, cn, mtp_pos0 + off, /*q_dim=*/0,
                                            dm.kv_dim(), act, stream_, bt, page_stride);
                    if (cn >= 16 && (dm.d % 64) == 0) {
                        linear_bf16w_wmma(mtp_h_batch_.get(), mtp.block.idx_wk, idx_k_.get(), cn, dm.idx_dim, dm.d, act,
                                          act, stream_);
                    } else {
                        linear_bf16w(mtp_h_batch_.get(), mtp.block.idx_wk, idx_k_.get(), cn, dm.idx_dim, dm.d, act, act,
                                     stream_);
                    }
                    layernorm_f32(idx_k_.get(), mtp.block.idx_k_norm_w, mtp.block.idx_k_norm_b, idx_k_.get(), cn,
                                  dm.idx_dim, dm.dsa_norm_eps, act, act, stream_);
                    copy_k_idx(idx_k_.get(), mtp_ki, cn, mtp_pos0 + off, dm.idx_dim, act, stream_, bt, page_stride);
                }
            }
            FAF_HIP_CHECK(hipMemcpyAsync(st.last_h.get(),
                                           x_buf_.get() + static_cast<size_t>(T - 1) * dm.d * elem_bytes_,
                                           static_cast<size_t>(dm.d) * elem_bytes_, hipMemcpyDeviceToDevice, stream_),
                            "save last_h");
            st.mtp_pos = st.pos - 1;
            st.mtp_step0_pos = -1;
            st.mtp_step0_tok = -1;
        }

        if (n_logits > 0) {
            last_lm_in_ = h_post + static_cast<size_t>(T - n_logits) * dm.d * elem_bytes_;
            const void *lm_in = last_lm_in_;
            if (do_cands) {
                ensure_cand_ws(n_logits, cands_n_valid);
                auto *cd = reinterpret_cast<LogitCand *>(cand_dev_.get());
                auto *nan_ptr = reinterpret_cast<uint32_t *>(cd + n_logits * kLogitCands);
                const bool use_lm_2s = model_.has_lm_head_2s() && act == Act::BF16 && cands_mask_rows == 0 &&
                                       bias_host_.empty();
                if (use_lm_2s) {
                    const auto &h = model_.lm_head_2s();
                    {
                        VerifySpanGuard vg(vprof, VerifyProfiler::kHead);
                        ensure_draft2s_ws(std::max<int64_t>(kMaxVerifyRows, n_logits), h.V, h.R, h.cap);
                        Draft2SParams params{h.E_bf16.get(), h.P_q4.view(), model_.lm_head().q8,
                                             h.row_map.size() ? h.row_map.get() : nullptr, h.R, h.V, h.M_cand, h.cap};
                        draft2s_forward(lm_in, params, n_logits, std::min(cands_n_valid, h.V), nullptr, nullptr, nullptr,
                                        nullptr, nullptr, cd, nan_ptr, nullptr, draft2s_ws_.get(), draft2s_ws_bytes_,
                                        stream_);
                    }
                    const Draft2SShortlist sl = draft2s_shortlist(draft2s_ws_.get(), n_logits, h.V, h.R, h.cap);
                    // Always copy thr24 + ||x_perp||_2 (8 B/row) so top_cands (T=0, top_k=1..20) never bypass the guard.
                    cands_.sl_thr24.resize(static_cast<size_t>(n_logits));
                    cands_.sl_x_perp.resize(static_cast<size_t>(n_logits));
                    cands_.sl_guard_m0 = h.guard.m0;
                    cands_.sl_guard_kappa = h.guard.kappa;
                    cands_.sl_has_guard = true;
                    FAF_HIP_CHECK(hipMemcpyAsync(cands_.sl_thr24.data(), sl.thr24,
                                                   cands_.sl_thr24.size() * sizeof(int32_t),
                                                   hipMemcpyDeviceToHost, stream_),
                                    "shortlist thr24 d2h");
                    FAF_HIP_CHECK(hipMemcpyAsync(cands_.sl_x_perp.data(), sl.x_perp,
                                                   cands_.sl_x_perp.size() * sizeof(float),
                                                   hipMemcpyDeviceToHost, stream_),
                                    "shortlist x_perp d2h");
                    if (do_shortlist) {  // the exact gathered logits behind the top candidates, for wider truncations
                        const size_t cells = static_cast<size_t>(n_logits * h.cap);
                        cands_.sl_cap = h.cap;
                        cands_.sl_v.resize(cells);
                        cands_.sl_id.resize(cells);
                        cands_.sl_cnt.resize(static_cast<size_t>(n_logits));
                        FAF_HIP_CHECK(hipMemcpyAsync(cands_.sl_v.data(), sl.vals, cells * sizeof(float),
                                                       hipMemcpyDeviceToHost, stream_),
                                        "shortlist vals d2h");
                        FAF_HIP_CHECK(hipMemcpyAsync(cands_.sl_id.data(), sl.ids, cells * sizeof(int32_t),
                                                       hipMemcpyDeviceToHost, stream_),
                                        "shortlist ids d2h");
                        FAF_HIP_CHECK(hipMemcpyAsync(cands_.sl_cnt.data(), sl.cnt, cands_.sl_cnt.size() * sizeof(int32_t),
                                                       hipMemcpyDeviceToHost, stream_),
                                        "shortlist cnt d2h");
                    }
                } else {
                    VerifySpanGuard vg(vprof, VerifyProfiler::kHead);
                    if (n_logits > max_logits_rows_) {
                        max_logits_rows_ = n_logits;
                        logits_buf_ = DeviceBuffer<float>(static_cast<size_t>(max_logits_rows_ * dm.vocab), "logits_buf");
                    }
                    run_linear(lm_in, model_.lm_head(), logits_buf_.get(), n_logits, Act::F32);
                    if (cands_mask_rows > 0) {
                        const size_t mw = static_cast<size_t>(cands_mask_rows * cands_mask_words);
                        if (mask_dev_.size() < mw) mask_dev_ = DeviceBuffer<uint32_t>(mw, "mask_dev");
                        FAF_HIP_CHECK(hipMemcpyAsync(mask_dev_.get(), cands_mask_bits, mw * 4, hipMemcpyHostToDevice,
                                                       stream_),
                                        "mask h2d");
                    }
                    if (!bias_host_.empty()) {
                        if (bias_dev_.size() < bias_host_.size())
                            bias_dev_ = DeviceBuffer<LogitBiasEntry>(bias_host_.size(), "bias_dev");
                        FAF_HIP_CHECK(hipMemcpyAsync(bias_dev_.get(), bias_host_.data(),
                                                       bias_host_.size() * sizeof(LogitBiasEntry),
                                                       hipMemcpyHostToDevice, stream_),
                                        "bias h2d");
                        logits_bias(logits_buf_.get(), n_logits, dm.vocab, bias_dev_.get(),
                                    static_cast<int64_t>(bias_host_.size()), stream_);
                    }
                    logits_topk(logits_buf_.get(), n_logits, dm.vocab, cands_n_valid, cd, nan_ptr, cand_ws_.get(),
                                cand_ws_bytes_, stream_, cands_mask_rows > 0 ? mask_dev_.get() : nullptr,
                                cands_mask_rows > 0 ? cands_mask_words : 0);
                }
                cands_.rows = n_logits;
                cands_.cand.resize(static_cast<size_t>(n_logits * kLogitCands));
                cands_.nan.resize(static_cast<size_t>(n_logits));
                FAF_HIP_CHECK(hipMemcpyAsync(cands_.cand.data(), cd,
                                               cands_.cand.size() * sizeof(LogitCand), hipMemcpyDeviceToHost, stream_),
                                "cands d2h");
                FAF_HIP_CHECK(hipMemcpyAsync(cands_.nan.data(), nan_ptr, cands_.nan.size() * sizeof(uint32_t),
                                               hipMemcpyDeviceToHost, stream_),
                                "cands nan d2h");
            } else {
                VerifySpanGuard vg(vprof, VerifyProfiler::kHead);
                if (n_logits > max_logits_rows_) {
                    max_logits_rows_ = n_logits;
                    logits_buf_ = DeviceBuffer<float>(static_cast<size_t>(max_logits_rows_ * dm.vocab), "logits_buf");
                }
                run_linear(lm_in, model_.lm_head(), logits_buf_.get(), n_logits, Act::F32);
                out_logits.resize(static_cast<size_t>(n_logits * dm.vocab));
                FAF_HIP_CHECK(hipMemcpyAsync(out_logits.data(), logits_buf_.get(), out_logits.size() * sizeof(float),
                                               hipMemcpyDeviceToHost, stream_),
                                "logits d2h");
            }
        }
    }

    if (!save_verify) truncate_rows(st, st.pos);
    prof_.end_and_report();
    vprof.mark_stop_before_sync();
    EmbeddingError err_host{};
    FAF_HIP_CHECK(hipMemcpyAsync(&err_host, emb_err_.get(), sizeof(err_host), hipMemcpyDeviceToHost, stream_),
                    "emb_err d2h");
    std::vector<uint32_t> kv8_err_host;
    if (kv_q8_) {
        kv8_err_host.resize(static_cast<size_t>(dm.n_dsa * 3));
        FAF_HIP_CHECK(hipMemcpyAsync(kv8_err_host.data(), kv8_err_.get(), kv8_err_host.size() * sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream_),
                        "kv8_err d2h");
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "forward sync");
    vprof.finish_after_sync();
    report_embedding_error(err_host, dm.vocab);
    for (int d = 0; kv_q8_ && d < dm.n_dsa; ++d) {
        report_kv8_error(kv8_err_host.data() + static_cast<size_t>(d) * 3, "Mistral5Session::forward");
    }
    return out_logits;
}

void Mistral5Session::run_embedding_lookup(const int32_t *ids, int64_t n, void *out, int64_t copies,
                                           int64_t out_ts) {
    const auto &dm = model_.dims();
    const Act act = model_.act();
    if (model_.embed_is_q8()) {
        embedding_lookup(ids, n, model_.embed_q8(), out, act, emb_err_.get(), stream_, copies, out_ts);
    } else {
        embedding_lookup(ids, n, model_.embed(), dm.vocab, dm.d, out, act, emb_err_.get(), stream_, copies, out_ts);
    }
}

void Mistral5Session::run_mtp_body(int seq, int32_t token_id, int64_t step) {
    const MtpDraftRun run{seq, token_id, step, 1.0f, 0};
    run_mtp_batch({&run, 1});
}

void Mistral5Session::run_mtp_batch(std::span<const MtpDraftRun> runs) {
    const auto n = static_cast<int64_t>(runs.size());
    FAF_CHECK(use_mtp_ && n > 0 && n <= std::min(max_chunk_, kMaxVerifyRows), "invalid Mistral 5 MTP batch");
    const auto &dm = model_.dims();
    const Act act = model_.act();
    const auto &mtp = model_.mtp();
    const size_t stride = dm.d * elem_bytes_;
    std::array<Segment, kMaxVerifyRows> segments;
    EmbIds16 ids{};
    auto *emb = mtp_emb_batch_.get();
    auto *h = mtp_h_batch_.get();
    auto *cat = mtp_cat_batch_.get();
    const auto *h_src = h;
    auto *chain = emb;
    for (int64_t i = 0; i < n; ++i) {
        const auto &r = runs[i];
        for (int64_t j = 0; j < i; ++j) FAF_CHECK(runs[j].seq != r.seq, "duplicate MTP sequence");
        auto &st = seqs_.at(static_cast<size_t>(r.seq));
        FAF_CHECK(r.step >= 0 && r.step < cap_ - st.mtp_pos, "Mistral5Session: invalid MTP position");
        const int64_t pos = st.mtp_pos + r.step;
        ensure_rows_for_write(st, pos, pos + 1);
        segments[i] = {r.seq, i, 1, pos};
        ids.v[i] = r.token_id;
        const auto *src = r.step == 0 ? st.last_h.get() : st.mtp_chain_h.get();
        if (n == 1) {
            h_src = src;
            chain = st.mtp_chain_h.get();
        } else {
            FAF_HIP_CHECK(hipMemcpyAsync(h + i * stride, src, stride, hipMemcpyDeviceToDevice, stream_),
                            "gather MTP hidden states");
        }
    }

    if (n == 1) {
        if (model_.embed_is_q8())
            embedding_lookup_scalar(ids.v[0], model_.embed_q8(), emb, act, emb_err_.get(), stream_);
        else
            embedding_lookup_scalar(ids.v[0], model_.embed(), dm.vocab, dm.d, emb, act, emb_err_.get(), stream_);
    } else {
        // Drafting can be the first call after importing a snapshot. The vector lookup uses atomicMin.
        reset_embedding_error(emb_err_.get(), stream_);
        if (model_.embed_is_q8())
            embedding_lookup_ids16(ids, n, model_.embed_q8(), emb, act, emb_err_.get(), stream_);
        else
            embedding_lookup_ids16(ids, n, model_.embed(), dm.vocab, dm.d, emb, act, emb_err_.get(), stream_);
    }

    rmsnorm_pair_concat(emb, mtp.mtp_norm_e, h_src, mtp.mtp_norm_h, cat, n, dm.d, dm.norm_eps, act, stream_);
    run_linear(cat, mtp.mtp_linear, h, n, act);
    // The MoE shortcut reads the residual before the attention add.
    rmsnorm_dual(h, mtp.block.moe_shortcut_pre_norm, mtp.block.attn_norm, s_in_buf_.get(), x_buf_.get(), n,
                 dm.d, dm.norm_eps, act, stream_);
    if (run_dsa_block(mtp.block, -1, {segments.data(), runs.size()}, x_buf_.get(), mixer_out_.get(), n)) {
        fwht128_out(ht4_sc_.y_f32, mtp.block.attn_wo.ht4.sv, mixer_out_.get(), n, dm.d, act, stream_);
    }
    residual_add_rmsnorm_inplace(h, mixer_out_.get(), mtp.block.ffn_norm, x_buf_.get(), n, dm.d, dm.norm_eps, act, stream_);
    run_moe_ffn(mtp.block, s_in_buf_.get(), x_buf_.get(), ffn_out_.get(), n);
    residual_add3_rmsnorm_dup(ffn_out_.get(), routed_out_.get(), h, mtp.mtp_norm, x_buf_.get(), chain, n, dm.d,
                              dm.norm_eps, act, stream_);
    for (int64_t i = 0; i < n; ++i) {
        auto &st = seqs_[runs[i].seq];
        if (n > 1) {
            FAF_HIP_CHECK(hipMemcpyAsync(st.mtp_chain_h.get(), chain + i * stride, stride, hipMemcpyDeviceToDevice,
                                           stream_), "scatter MTP hidden states");
        }
        if (runs[i].step == 0) {
            st.mtp_step0_pos = segments[i].pos;
            st.mtp_step0_tok = runs[i].token_id;
        }
    }
}

std::vector<float> Mistral5Session::forward_mtp(int32_t token_id, int64_t step, int seq) {
    const auto &dm = model_.dims();
    run_mtp_body(seq, token_id, step);
    run_linear(x_buf_.get(), model_.lm_head(), logits_buf_.get(), 1, Act::F32);

    std::vector<float> out_logits(static_cast<size_t>(dm.vocab));
    FAF_HIP_CHECK(hipMemcpyAsync(out_logits.data(), logits_buf_.get(), out_logits.size() * sizeof(float),
                                   hipMemcpyDeviceToHost, stream_),
                    "mtp logits d2h");
    EmbeddingError err_host{};
    FAF_HIP_CHECK(hipMemcpyAsync(&err_host, emb_err_.get(), sizeof(err_host), hipMemcpyDeviceToHost, stream_),
                    "emb_err d2h");
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "forward_mtp sync");
    report_embedding_error(err_host, dm.vocab);
    return out_logits;
}

Mistral5Session::MtpTop2 Mistral5Session::forward_mtp_top2(int seq, int32_t token_id, int64_t step, float inv_T) {
    const MtpDraftRun run{seq, token_id, step, inv_T, 0};
    MtpTop2 result;
    pick_mtp_batch({&run, 1}, {&result, 1}, {});
    return result;
}

Mistral5Session::MtpCands Mistral5Session::forward_mtp_cands(int seq, int32_t token_id, int64_t step, float inv_T,
                                                             int64_t n_valid) {
    const MtpDraftRun run{seq, token_id, step, inv_T, n_valid};
    MtpCands result;
    pick_mtp_batch({&run, 1}, {}, {&result, 1});
    return result;
}

std::vector<Mistral5Session::MtpTop2> Mistral5Session::forward_mtp_top2_batch(std::span<const MtpDraftRun> runs) {
    std::vector<MtpTop2> out(runs.size());
    pick_mtp_batch(runs, out, {});
    return out;
}

std::vector<Mistral5Session::MtpCands> Mistral5Session::forward_mtp_cands_batch(std::span<const MtpDraftRun> runs) {
    std::vector<MtpCands> out(runs.size());
    pick_mtp_batch(runs, {}, out);
    return out;
}

void Mistral5Session::pick_mtp_batch(std::span<const MtpDraftRun> runs, std::span<MtpTop2> picks,
                                     std::span<MtpCands> cands) {
    run_mtp_batch(runs);
    const auto &dm = model_.dims();
    const int64_t n = static_cast<int64_t>(runs.size());
    const bool two_stage = model_.has_draft_head_2s() && model_.act() == Act::BF16;
    const auto &h = model_.draft_head_2s();
    const auto &dw = model_.draft_head();
    const int64_t vocab = two_stage ? h.V : dw.N();
    const bool compact = two_stage ? h.row_map.size() > 0 : !model_.compact_to_vocab().empty();
    auto valid = [&](int64_t i) {
        return compact || runs[i].n_valid <= 0 || cands.empty() ? vocab : std::min(vocab, runs[i].n_valid);
    };
    std::array<float, kMaxVerifyRows> temps;
    for (int64_t i = 0; i < n; ++i) {
        const float t = runs[i].inv_T;
        temps[i] = t > 0.0f && std::isfinite(t) ? t : 1.0f;
    }
    if (!cands.empty()) ensure_cand_ws(n, vocab);
    auto *cd = cands.empty() ? nullptr : reinterpret_cast<LogitCand *>(cand_dev_.get());
    auto *nan = cd ? reinterpret_cast<uint32_t *>(cd + n * kLogitCands) : nullptr;
    if (two_stage) {
        ensure_draft2s_ws(kMaxVerifyRows, h.V, h.R, h.cap);
        FAF_HIP_CHECK(hipMemcpyAsync(inv_T_dev_.get(), temps.data(), n * sizeof(float), hipMemcpyHostToDevice,
                                       stream_), "MTP temperatures");
        Draft2SParams params{h.E_bf16.get(), h.P_q4.view(), model_.lm_head().q8,
                             h.row_map.size() ? h.row_map.get() : nullptr, h.R, h.V, h.M_cand, h.cap};
        // The shortlist kernel takes one vocabulary bound per launch.
        for (int64_t i = 0; i < n;) {
            int64_t end = i + 1;
            while (end < n && valid(end) == valid(i)) ++end;
            draft2s_forward(x_buf_.get() + i * dm.d * elem_bytes_, params, end - i, valid(i), inv_T_dev_.get() + i,
                            zero_err_.get(), zero_err_.get(), zero_err_.get(), emb_err_.get(),
                            cd ? cd + i * kLogitCands : nullptr, nan ? nan + i : nullptr, mtp_pick_dev_.get() + i,
                            draft2s_ws_.get(), draft2s_ws_bytes_, stream_);
            i = end;
        }
    } else {
        run_linear(x_buf_.get(), dw, logits_buf_.get(), n, Act::F32);
        for (int64_t i = 0; i < n; ++i) {
            const auto *row = logits_buf_.get() + i * vocab;
            mtp_pick(row, vocab, temps[i], zero_err_.get(), zero_err_.get(), zero_err_.get(),
                     emb_err_.get(), mtp_pick_dev_.get() + i, stream_);
            if (cd) logits_topk(row, 1, vocab, valid(i), cd + i * kLogitCands, nan + i, cand_ws_.get(),
                                cand_ws_bytes_, stream_);
        }
    }
    std::array<MtpPick, kMaxVerifyRows> host;
    std::array<LogitCand, kMaxVerifyRows * kLogitCands> candidates;
    FAF_HIP_CHECK(hipMemcpyAsync(host.data(), mtp_pick_dev_.get(), n * sizeof(MtpPick), hipMemcpyDeviceToHost,
                                   stream_), "MTP picks");
    if (cd) {
        FAF_HIP_CHECK(hipMemcpyAsync(candidates.data(), cd, n * kLogitCands * sizeof(LogitCand),
                                       hipMemcpyDeviceToHost, stream_), "MTP candidates");
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream_), "MTP batch sync");
    const auto &map = model_.compact_to_vocab();
    auto token = [&](int32_t id) {
        return !two_stage && id >= 0 && static_cast<size_t>(id) < map.size() ? map[id] : id;
    };
    for (int64_t i = 0; i < n; ++i) {
        const auto &p = host[i];
        report_embedding_error(p.emb, dm.vocab);
        const int32_t best = p.nan ? p.best : token(p.best);
        if (!cd) {
            picks[i] = {best, p.best_v, p.second_v, p.nan != 0, p.p_top1};
        } else {
            auto &out = cands[i];
            out.best = best;
            out.best_v = p.best_v;
            out.second_v = p.second_v;
            out.nan = p.nan != 0;
            out.p_top1 = p.p_top1;
            for (int j = 0; j < kLogitCands; ++j) {
                const auto &z = candidates[i * kLogitCands + j];
                out.id[j] = token(z.id);
                out.v[j] = z.v;
            }
        }
    }
}

std::vector<uint16_t> Mistral5Session::capture_calibration_hidden_states(const std::vector<int32_t> &prompt_ids,
                                                                       int mtp_probe_steps) {
    FAF_CHECK(model_.act() == Act::BF16, "capture_calibration_hidden_states: BF16 required");
    FAF_CHECK(!prompt_ids.empty(), "capture_calibration_hidden_states: empty prompt");
    reset(0);
    const auto &dm = model_.dims();
    std::vector<uint16_t> captured;
    const int64_t chunk_sz = std::min<int64_t>(512, max_chunk_);
    const size_t max_feed = static_cast<size_t>(std::max<int64_t>(1, cap_ - mtp_probe_steps - 16));
    const size_t n_feed = std::min(prompt_ids.size(), max_feed);
    std::vector<float> last_logits;
    for (size_t off = 0; off < n_feed; off += static_cast<size_t>(chunk_sz)) {
        const size_t cnt = std::min<size_t>(static_cast<size_t>(chunk_sz), n_feed - off);
        std::vector<int32_t> ch(prompt_ids.begin() + static_cast<ptrdiff_t>(off),
                                prompt_ids.begin() + static_cast<ptrdiff_t>(off + cnt));
        last_logits = forward(ch, 1, 0);
        const size_t cur = captured.size();
        captured.resize(cur + cnt * static_cast<size_t>(dm.d));
        FAF_HIP_CHECK(hipMemcpy(captured.data() + cur, x_buf_.get(), cnt * static_cast<size_t>(dm.d) * 2,
                                  hipMemcpyDeviceToHost),
                        "calib readback x_buf");
    }
    auto argmax_tok = [&](const std::vector<float> &lg) -> int32_t {
        return static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
    };
    if (use_mtp_ && mtp_probe_steps > 0 && !last_logits.empty()) {
        int32_t next_tok = argmax_tok(last_logits);
        for (int s = 0; s < mtp_probe_steps; ++s) {
            run_mtp_body(0, next_tok, /*step=*/0);
            FAF_HIP_CHECK(hipStreamSynchronize(stream_), "calib mtp sync");
            const size_t cur = captured.size();
            captured.resize(cur + static_cast<size_t>(dm.d));
            FAF_HIP_CHECK(hipMemcpy(captured.data() + cur, x_buf_.get(), static_cast<size_t>(dm.d) * 2,
                                      hipMemcpyDeviceToHost),
                            "calib readback mtp x_buf");
            last_logits = forward({next_tok}, 1, 0);
            next_tok = argmax_tok(last_logits);
        }
    }
    reset(0);
    return captured;
}

}  // namespace faf
