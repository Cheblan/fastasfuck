#include "formats/convert_mistral5.hpp"

#include "common/check.hpp"
#include "formats/faf.hpp"
#include "formats/q8.hpp"
#include "formats/safetensors.hpp"
#include "serve/json.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace faf {

namespace {

std::string read_text_file(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary);
    FAF_CHECK(ifs.is_open(), "cannot open '", path, "'");
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

struct ShardEntry {
    const SafetensorsFile *file = nullptr;
    const TensorInfo *info = nullptr;
};

class CheckpointReader {
public:
    explicit CheckpointReader(const std::string &dir,
                              const std::string &index_name = "consolidated.safetensors.index.json")
        : dir_(dir) {
        std::string idx_path = dir + "/" + index_name;
        std::string idx_text = read_text_file(idx_path);
        auto root = json::Value::parse(idx_text);
        const auto *wm = root.find("weight_map");
        FAF_CHECK(wm != nullptr && wm->is_object(), "missing weight_map in ", idx_path);

        std::unordered_map<std::string, const SafetensorsFile *> loaded;
        for (const auto &[tname, sval] : wm->as_object("weight_map")) {
            const std::string &sname = sval.as_string("weight_map." + tname);
            auto it = loaded.find(sname);
            const SafetensorsFile *sf = nullptr;
            if (it == loaded.end()) {
                shards_.push_back(std::make_unique<SafetensorsFile>(dir + "/" + sname));
                sf = shards_.back().get();
                loaded[sname] = sf;
            } else {
                sf = it->second;
            }
            const TensorInfo &ti = sf->get(tname);
            index_.emplace(tname, ShardEntry{sf, &ti});
        }
    }

    const ShardEntry &get(const std::string &name) const {
        auto it = index_.find(name);
        FAF_CHECK(it != index_.end(), "missing checkpoint tensor '", name, "'");
        return it->second;
    }

    bool has(const std::string &name) const { return index_.find(name) != index_.end(); }

private:
    std::string dir_;
    std::vector<std::unique_ptr<SafetensorsFile>> shards_;
    std::unordered_map<std::string, ShardEntry> index_;
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void to_f32(const ShardEntry &se, float *dst, int64_t expected_numel) {
    const TensorInfo &ti = *se.info;
    FAF_CHECK(ti.numel() == expected_numel, "tensor '", ti.name, "' numel=", ti.numel(), " expected=", expected_numel);
    const void *raw = se.file->data(ti);
    if (ti.dtype == Dtype::F32) {
        std::memcpy(dst, raw, static_cast<size_t>(expected_numel) * 4);
    } else if (ti.dtype == Dtype::BF16) {
        const uint16_t *src = static_cast<const uint16_t *>(raw);
        for (int64_t i = 0; i < expected_numel; ++i) dst[i] = bf16_to_f32(src[i]);
    } else {
        FAF_CHECK(false, "unsupported dtype ", dtype_name(ti.dtype), " for F32 conversion of ", ti.name);
    }
    se.file->drop_pages(ti);
}

void to_bf16(const ShardEntry &se, uint16_t *dst, int64_t expected_numel) {
    const TensorInfo &ti = *se.info;
    FAF_CHECK(ti.numel() == expected_numel, "tensor '", ti.name, "' numel=", ti.numel(), " expected=", expected_numel);
    FAF_CHECK(ti.dtype == Dtype::BF16, "expected BF16 for ", ti.name, ", got ", dtype_name(ti.dtype));
    std::memcpy(dst, se.file->data(ti), static_cast<size_t>(expected_numel) * 2);
    se.file->drop_pages(ti);
}

Q8Weight quantize_q8_parallel(const float *w, int64_t N, int64_t K, int64_t G, int threads) {
    if (threads <= 1 || N < 64) {
        return quantize_q8(w, N, K, G);
    }
    int nt = static_cast<int>(std::min<int64_t>(threads, std::max<int64_t>(1, N / 32)));
    std::vector<Q8Weight> parts(nt);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        int64_t r0 = (N * t) / nt;
        int64_t r1 = (N * (t + 1)) / nt;
        pool.emplace_back([&, t, r0, r1]() {
            if (r1 > r0) parts[t] = quantize_q8(w + r0 * K, r1 - r0, K, G);
        });
    }
    for (auto &th : pool) th.join();

    Q8Weight out;
    out.N = N;
    out.K = K;
    out.G = G;
    out.q.resize(static_cast<size_t>(N * K));
    out.scale.resize(static_cast<size_t>(N * (K / G)));
    out.minv.resize(static_cast<size_t>(N * (K / G)));
    size_t q_off = 0, s_off = 0;
    for (int t = 0; t < nt; ++t) {
        if (parts[t].q.empty()) continue;
        std::memcpy(out.q.data() + q_off, parts[t].q.data(), parts[t].q.size());
        std::memcpy(out.scale.data() + s_off, parts[t].scale.data(), parts[t].scale.size() * 2);
        std::memcpy(out.minv.data() + s_off, parts[t].minv.data(), parts[t].minv.size() * 2);
        q_off += parts[t].q.size();
        s_off += parts[t].scale.size();
    }
    return out;
}

struct BlockSpec {
    int block_idx = 0;
    int mixer_sub = 0;
    char mixer_type = 'M';  // 'M' = GDP, '*' = DSA
    char ffn_type = 0;      // '-' = Dense, 'E' = MoE, 0 = none
    int ffn_sub = -1;
};

struct TensorTask {
    std::string faf_name;
    FafEncoding enc = FafEncoding::F32;
    std::vector<int64_t> shape;
    int64_t group_size = 0;
    int64_t experts = 0;
    std::vector<std::string> src_names;  // concatenated along dim 0, or single, or expert prefix (when experts > 0)
    std::string expert_suffix;           // "w1" or "w2" when experts > 0
};

std::string json_num_str(const json::Value &obj, const char *key) {
    const auto *v = obj.find(key);
    FAF_CHECK(v != nullptr, "missing key '", key, "' in params.json");
    if (v->is_int()) return v->int_literal();
    if (v->is_number()) {
        std::ostringstream oss;
        oss << v->as_double(key);
        return oss.str();
    }
    return v->as_string(key);
}

}  // namespace

Mistral5ConvertResult convert_mistral5_vision(const Mistral5ConvertOptions &opt, const json::Value &params) {
    const auto *ve = params.find("vision_encoder");
    FAF_CHECK(ve && ve->is_object(), "convert_mistral5 --vision: missing vision_encoder in params.json");
    const int64_t text_dim = params.find("dim")->as_int("dim");
    const int64_t v_dim = ve->find("hidden_size")->as_int("vision_encoder.hidden_size");
    const int64_t v_layers = ve->find("num_hidden_layers")->as_int("vision_encoder.num_hidden_layers");
    const int64_t v_heads = ve->find("num_attention_heads")->as_int("vision_encoder.num_attention_heads");
    const int64_t v_inter = ve->find("intermediate_size")->as_int("vision_encoder.intermediate_size");
    const int64_t patch_size = ve->find("patch_size")->as_int("vision_encoder.patch_size");
    const int64_t channels = ve->find("num_channels")->as_int("vision_encoder.num_channels");
    const int64_t max_img = ve->find("max_image_size")->as_int("vision_encoder.max_image_size");
    const int64_t merge = ve->find("spatial_merge_size")->as_int("vision_encoder.spatial_merge_size");
    const int64_t patch_in = channels * patch_size * patch_size;

    std::map<std::string, std::string> meta;
    meta["kind"] = "vision";
    meta["arch"] = "mistral5";
    meta["layout"] = "bf16";
    meta["dim"] = std::to_string(text_dim);
    meta["vision_hidden"] = std::to_string(v_dim);
    meta["vision_layers"] = std::to_string(v_layers);
    meta["vision_heads"] = std::to_string(v_heads);
    meta["vision_inter"] = std::to_string(v_inter);
    meta["vision_patch_size"] = std::to_string(patch_size);
    meta["vision_channels"] = std::to_string(channels);
    meta["vision_max_image_size"] = std::to_string(max_img);
    meta["vision_spatial_merge_size"] = std::to_string(merge);
    meta["vision_rope_theta"] = json_num_str(*ve, "rope_theta");
    meta["image_token_id"] = json_num_str(*ve, "image_token_id");
    meta["image_break_token_id"] = json_num_str(*ve, "image_break_token_id");
    meta["image_end_token_id"] = json_num_str(*ve, "image_end_token_id");

    std::vector<FafTensor> faf_tensors;
    std::vector<std::string> src_names;
    auto add_bf16 = [&](const std::string &src, std::vector<int64_t> shape) {
        FafTensor ft;
        ft.name = src;
        ft.encoding = FafEncoding::BF16;
        ft.shape = std::move(shape);
        ft.parts.push_back({src, 0, ft.shape[0]});
        faf_tensors.push_back(std::move(ft));
        src_names.push_back(src);
    };

    add_bf16("vision_encoder.patch_conv.weight", {v_dim, patch_in});
    add_bf16("vision_encoder.ln_pre.weight", {v_dim});
    for (int64_t l = 0; l < v_layers; ++l) {
        const std::string lp = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        add_bf16(lp + "attention_norm.weight", {v_dim});
        add_bf16(lp + "attention.wq.weight", {v_dim, v_dim});
        add_bf16(lp + "attention.wk.weight", {v_dim, v_dim});
        add_bf16(lp + "attention.wv.weight", {v_dim, v_dim});
        add_bf16(lp + "attention.wo.weight", {v_dim, v_dim});
        add_bf16(lp + "ffn_norm.weight", {v_dim});
        add_bf16(lp + "feed_forward.w1.weight", {v_inter, v_dim});
        add_bf16(lp + "feed_forward.w2.weight", {v_dim, v_inter});
        add_bf16(lp + "feed_forward.w3.weight", {v_inter, v_dim});
    }
    add_bf16("pre_mm_projector_norm.weight", {v_dim});
    add_bf16("patch_merger.merging_layer.weight", {v_dim, v_dim * merge * merge});
    add_bf16("vision_language_adapter.w_in.weight", {text_dim, v_dim});
    add_bf16("vision_language_adapter.w_out.weight", {text_dim, text_dim});

    CheckpointReader reader(opt.checkpoint_dir);
    FafWriter writer(opt.out_path, std::move(meta), std::move(faf_tensors));
    for (size_t i = 0; i < src_names.size(); ++i) {
        const auto &se = reader.get(src_names[i]);
        FAF_CHECK(se.info->dtype == Dtype::BF16, "vision tensor '", src_names[i], "' expected BF16");
        const int64_t expected = writer.tensors()[i].numel();
        FAF_CHECK(se.info->numel() == expected, "vision tensor '", src_names[i], "' numel mismatch");
        const size_t bytes = static_cast<size_t>(expected) * 2;
        writer.write(i, FafRole::Data, se.file->data(*se.info), bytes);
        se.file->drop_pages(*se.info);
    }
    const uint64_t total_bytes = writer.file_bytes();
    writer.finish();
    return Mistral5ConvertResult{total_bytes, src_names.size()};
}

Mistral5ConvertResult convert_mistral5(const Mistral5ConvertOptions &opt) {
    FAF_CHECK(!opt.checkpoint_dir.empty() && !opt.out_path.empty(), "convert_mistral5: empty paths");
    const std::string params_text = read_text_file(opt.checkpoint_dir + "/params.json");
    const auto params = json::Value::parse(params_text);
    if (opt.vision) return convert_mistral5_vision(opt, params);

    const std::string pattern = params.find("hybrid_layer_pattern")->as_string("hybrid_layer_pattern");
    const int64_t dim = params.find("dim")->as_int("dim");
    const int64_t hidden_dim = params.find("hidden_dim")->as_int("hidden_dim");
    const int64_t vocab_size = params.find("vocab_size")->as_int("vocab_size");
    const int64_t n_heads = params.find("n_heads")->as_int("n_heads");
    const int64_t head_dim = params.find("head_dim")->as_int("head_dim");
    const int64_t n_kv_heads = params.find("n_kv_heads")->as_int("n_kv_heads");

    const auto *dsa = params.find("dsa");
    const auto *moe = params.find("moe");
    const auto *gdp = params.find("gdp");
    const auto *res = params.find("residual")->find("wide_residual");
    const auto *mtp = params.find("mtp");
    FAF_CHECK(dsa && moe && gdp && res && mtp, "missing config sections in params.json");

    const int64_t idx_heads = dsa->find("n_heads")->as_int("dsa.n_heads");
    const int64_t idx_dim = dsa->find("head_dim")->as_int("dsa.head_dim");
    const int64_t num_experts = moe->find("num_experts")->as_int("moe.num_experts");
    const int64_t exp_hidden = moe->find("expert_hidden_dim")->as_int("moe.expert_hidden_dim");
    const int64_t exp_latent = moe->find("expert_latent_dim")->as_int("moe.expert_latent_dim");
    const int64_t gdp_hk = gdp->find("n_qk_heads")->as_int("gdp.n_qk_heads");
    const int64_t gdp_hv = gdp->find("n_v_heads")->as_int("gdp.n_v_heads");
    const int64_t gdp_dk = gdp->find("qk_head_dim")->as_int("gdp.qk_head_dim");
    const int64_t gdp_dv = gdp->find("v_head_dim")->as_int("gdp.v_head_dim");
    const int64_t gdp_conv = gdp->find("conv_kernel_size")->as_int("gdp.conv_kernel_size");
    const int64_t gdp_nh = gdp->find("num_householder")->as_int("gdp.num_householder");
    const int64_t num_res = res->find("num_residuals")->as_int("num_residuals");

    std::vector<BlockSpec> blocks;
    for (size_t i = 0; i < pattern.size();) {
        char m = pattern[i];
        FAF_CHECK(m == 'M' || m == '*', "unexpected hybrid_layer_pattern char at ", i);
        BlockSpec bs;
        bs.block_idx = static_cast<int>(blocks.size());
        bs.mixer_sub = static_cast<int>(i);
        bs.mixer_type = m;
        if (i + 1 < pattern.size() && (pattern[i + 1] == '-' || pattern[i + 1] == 'E')) {
            bs.ffn_type = pattern[i + 1];
            bs.ffn_sub = (bs.ffn_type == '-') ? static_cast<int>(i + 1) : static_cast<int>(i);
            i += 2;
        } else {
            i += 1;
        }
        blocks.push_back(bs);
        if (opt.max_blocks > 0 && static_cast<int>(blocks.size()) >= opt.max_blocks) break;
    }

    const bool has_ht4 = !opt.prebuilt_ht4_dir.empty();
    const bool truncated = (opt.max_blocks > 0 && opt.max_blocks < 40);
    std::map<std::string, std::string> meta;
    meta["arch"] = "mistral5";
    meta["pack"] = has_ht4 ? "speedy-ht4" : "near-native";
    if (truncated) meta["truncated"] = "1";
    meta["dim"] = std::to_string(dim);
    meta["n_blocks"] = std::to_string(blocks.size());
    meta["hybrid_layer_pattern"] = pattern;
    meta["head_dim"] = std::to_string(head_dim);
    meta["n_heads"] = std::to_string(n_heads);
    meta["n_kv_heads"] = std::to_string(n_kv_heads);
    meta["hidden_dim"] = std::to_string(hidden_dim);
    meta["vocab_size"] = std::to_string(vocab_size);
    meta["norm_eps"] = json_num_str(params, "norm_eps");
    meta["max_position_embeddings"] = json_num_str(params, "max_position_embeddings");
    meta["squared_relu_tanh_clamp_scale"] = json_num_str(params, "squared_relu_tanh_clamp_scale");
    meta["dsa_topk"] = json_num_str(*dsa, "topk");
    meta["dsa_n_heads"] = std::to_string(idx_heads);
    meta["dsa_head_dim"] = std::to_string(idx_dim);
    meta["dsa_norm_eps"] = json_num_str(*dsa, "norm_eps");
    meta["moe_num_experts"] = std::to_string(num_experts);
    meta["moe_top_k"] = json_num_str(*moe, "num_experts_per_tok");
    meta["moe_routed_scale"] = json_num_str(*moe, "routed_scale");
    meta["moe_expert_hidden_dim"] = std::to_string(exp_hidden);
    meta["moe_expert_latent_dim"] = std::to_string(exp_latent);
    meta["moe_num_shared_experts"] = json_num_str(*moe, "num_shared_experts");
    meta["gdp_n_qk_heads"] = std::to_string(gdp_hk);
    meta["gdp_n_v_heads"] = std::to_string(gdp_hv);
    meta["gdp_qk_head_dim"] = std::to_string(gdp_dk);
    meta["gdp_v_head_dim"] = std::to_string(gdp_dv);
    meta["gdp_conv_kernel_size"] = std::to_string(gdp_conv);
    meta["gdp_num_householder"] = std::to_string(gdp_nh);
    meta["wide_residual_num_residuals"] = std::to_string(num_res);
    meta["wide_residual_max_forget"] = json_num_str(*res->find("retention"), "max_forget");
    meta["mtp_n_layers"] = json_num_str(*mtp, "n_layers");
    meta["mtp_depth"] = json_num_str(*mtp, "depth");

    std::vector<TensorTask> tasks;
    auto add_task = [&](std::string faf_name, FafEncoding enc, std::vector<int64_t> shape, int64_t gs, int64_t ex,
                        std::vector<std::string> srcs, std::string esuf = "") {
        tasks.push_back(TensorTask{std::move(faf_name), enc, std::move(shape), gs, ex, std::move(srcs), std::move(esuf)});
    };

    constexpr int64_t kG8 = 64;
    // Globals
    add_task("tok_embeddings.weight", opt.q8_embeddings ? FafEncoding::Q8RowMajor : FafEncoding::BF16,
             {vocab_size, dim}, opt.q8_embeddings ? kG8 : 0, 0, {"tok_embeddings.weight"});
    add_task("wide_residual_readout.read_logit", FafEncoding::F32, {num_res}, 0, 0, {"wide_residual_readout.read_logit"});
    add_task("norm.weight", FafEncoding::F32, {dim}, 0, 0, {"norm.weight"});
    add_task("lm_head.weight", FafEncoding::Q8RowMajor, {vocab_size, dim}, kG8, 0, {"output.weight"});

    const int64_t gdp_q_dim = gdp_hk * gdp_dk;
    const int64_t gdp_k_dim = gdp_hk * gdp_nh * gdp_dk;
    const int64_t gdp_v_dim = gdp_hv * gdp_nh * gdp_dv;
    const int64_t gdp_o_dim = gdp_hv * gdp_dv;
    const int64_t gdp_conv_c = gdp_q_dim + gdp_k_dim + gdp_v_dim;

    for (const auto &bs : blocks) {
        const std::string bp = "blk." + std::to_string(bs.block_idx) + ".";
        const std::string mp = "layers." + std::to_string(bs.mixer_sub) + ".";

        add_task(bp + "attn_read_logit", FafEncoding::F32, {num_res}, 0, 0, {mp + "attention_connection.reader.read_logit"});
        add_task(bp + "attn_write_logit", FafEncoding::F32, {num_res}, 0, 0, {mp + "attention_connection.writer.write_logit"});
        add_task(bp + "attn_ret_logit", FafEncoding::F32, {num_res}, 0, 0,
                 {mp + "attention_connection.writer.discount.retention_logit"});
        add_task(bp + "attn_norm", FafEncoding::F32, {dim}, 0, 0, {mp + "attention_norm.weight"});

        if (bs.mixer_type == 'M') {
            add_task(bp + "gdp_in_proj", FafEncoding::Q8RowMajor, {gdp_conv_c + gdp_o_dim, dim}, kG8, 0,
                     {mp + "attention.wq.weight", mp + "attention.wk.weight", mp + "attention.wv.weight",
                      mp + "attention.wo_gate.weight"});
            add_task(bp + "gdp_decay_beta", FafEncoding::BF16, {gdp_hv + gdp_hv * gdp_nh, dim}, 0, 0,
                     {mp + "attention.w_decay.weight", mp + "attention.w_beta.weight"});
            add_task(bp + "gdp_conv1d", FafEncoding::F32, {gdp_conv_c, gdp_conv}, 0, 0,
                     {mp + "attention.q_conv1d.weight", mp + "attention.k_conv1d.weight",
                      mp + "attention.v_conv1d.weight"});
            add_task(bp + "gdp_A_log", FafEncoding::F32, {gdp_hv}, 0, 0, {mp + "attention.decay.A_log"});
            add_task(bp + "gdp_dt_bias", FafEncoding::F32, {gdp_hv}, 0, 0, {mp + "attention.decay.dt_bias"});
            add_task(bp + "gdp_o_norm", FafEncoding::F32, {gdp_o_dim}, 0, 0, {mp + "attention.o_norm.weight"});
            add_task(bp + "gdp_wo", FafEncoding::Q8RowMajor, {dim, gdp_o_dim}, kG8, 0, {mp + "attention.wo.weight"});
        } else {
            const int64_t q_dim = n_heads * head_dim;
            const int64_t kv_dim = n_kv_heads * head_dim;
            add_task(bp + "attn_qkv", FafEncoding::Q8RowMajor, {q_dim + 2 * kv_dim, dim}, kG8, 0,
                     {mp + "attention.wq.weight", mp + "attention.wk.weight", mp + "attention.wv.weight"});
            add_task(bp + "attn_wo", FafEncoding::Q8RowMajor, {dim, q_dim}, kG8, 0, {mp + "attention.wo.weight"});
            add_task(bp + "idx_q_norm_w", FafEncoding::F32, {dim}, 0, 0, {mp + "attention.indexer.q_input_norm.weight"});
            add_task(bp + "idx_q_norm_b", FafEncoding::F32, {dim}, 0, 0, {mp + "attention.indexer.q_input_norm.bias"});
            add_task(bp + "idx_wq_b", FafEncoding::Q8RowMajor, {idx_heads * idx_dim, dim}, kG8, 0,
                     {mp + "attention.indexer.wq_b.weight"});
            add_task(bp + "idx_wk", FafEncoding::BF16, {idx_dim, dim}, 0, 0, {mp + "attention.indexer.wk.weight"});
            add_task(bp + "idx_k_norm_w", FafEncoding::F32, {idx_dim}, 0, 0, {mp + "attention.indexer.k_norm.weight"});
            add_task(bp + "idx_k_norm_b", FafEncoding::F32, {idx_dim}, 0, 0, {mp + "attention.indexer.k_norm.bias"});
            add_task(bp + "idx_weights_proj", FafEncoding::F32, {idx_heads, dim}, 0, 0,
                     {mp + "attention.indexer.weights_proj.weight"});
        }

        if (bs.ffn_type == '-') {
            const std::string fp = "layers." + std::to_string(bs.ffn_sub) + ".";
            add_task(bp + "ffn_read_logit", FafEncoding::F32, {num_res}, 0, 0, {fp + "ffn_connection.reader.read_logit"});
            add_task(bp + "ffn_write_logit", FafEncoding::F32, {num_res}, 0, 0, {fp + "ffn_connection.writer.write_logit"});
            add_task(bp + "ffn_ret_logit", FafEncoding::F32, {num_res}, 0, 0,
                     {fp + "ffn_connection.writer.discount.retention_logit"});
            add_task(bp + "ffn_norm", FafEncoding::F32, {dim}, 0, 0, {fp + "ffn_norm.weight"});
            add_task(bp + "ffn_w1", FafEncoding::Q8RowMajor, {hidden_dim, dim}, kG8, 0, {fp + "ffn.ffn.w1.weight"});
            add_task(bp + "ffn_w2", FafEncoding::Q8RowMajor, {dim, hidden_dim}, kG8, 0, {fp + "ffn.ffn.w2.weight"});
        } else if (bs.ffn_type == 'E') {
            const std::string fp = "layers." + std::to_string(bs.ffn_sub) + ".";
            add_task(bp + "ffn_read_logit", FafEncoding::F32, {num_res}, 0, 0, {fp + "ffn_connection.reader.read_logit"});
            add_task(bp + "ffn_write_logit", FafEncoding::F32, {num_res}, 0, 0, {fp + "ffn_connection.writer.write_logit"});
            add_task(bp + "ffn_ret_logit", FafEncoding::F32, {num_res}, 0, 0,
                     {fp + "ffn_connection.writer.discount.retention_logit"});
            add_task(bp + "ffn_norm", FafEncoding::F32, {dim}, 0, 0, {fp + "ffn_norm.weight"});
            add_task(bp + "moe_shortcut_read_logit", FafEncoding::F32, {num_res}, 0, 0,
                     {fp + "shortcut_moe_reader.read_logit"});
            add_task(bp + "moe_shortcut_pre_norm", FafEncoding::F32, {dim}, 0, 0, {fp + "shortcut_moe_pre_norm.weight"});
            add_task(bp + "moe_gate", FafEncoding::BF16, {num_experts, dim}, 0, 0, {fp + "gate.weight"});
            add_task(bp + "moe_router_bias", FafEncoding::F32, {num_experts}, 0, 0, {fp + "router_biases"});
            add_task(bp + "moe_down_proj", FafEncoding::Q8RowMajor, {exp_latent, dim}, kG8, 0,
                     {fp + "routed_expert_down_proj.weight"});
            add_task(bp + "moe_expert_norm", FafEncoding::F32, {exp_latent}, 0, 0, {fp + "routed_expert_norm.weight"});
            add_task(bp + "moe_up_proj", FafEncoding::Q8RowMajor, {dim, exp_latent}, kG8, 0,
                     {fp + "routed_expert_up_proj.weight"});
            add_task(bp + "shared_w1", FafEncoding::Q8RowMajor, {exp_hidden, dim}, kG8, 0,
                     {fp + "shared_experts.w1.weight"});
            add_task(bp + "shared_w2", FafEncoding::Q8RowMajor, {dim, exp_hidden}, kG8, 0,
                     {fp + "shared_experts.w2.weight"});
            add_task(bp + "experts.w1", FafEncoding::MXFP4, {num_experts * exp_hidden, exp_latent}, 32, num_experts, {fp}, "w1");
            add_task(bp + "experts.w2", FafEncoding::MXFP4, {num_experts * exp_latent, exp_hidden}, 32, num_experts, {fp},
                     "w2");
        }
    }

    // MTP (skip when truncated)
    if (!truncated) {
        add_task("mtp.linear", FafEncoding::Q8RowMajor, {dim, dim * 2}, kG8, 0, {"mtp_linear.weight"});
        add_task("mtp.norm", FafEncoding::F32, {dim}, 0, 0, {"mtp_norm.weight"});
        add_task("mtp.norm_e", FafEncoding::F32, {dim}, 0, 0, {"mtp_norm_e.weight"});
        add_task("mtp.norm_h", FafEncoding::F32, {dim}, 0, 0, {"mtp_norm_h.weight"});

        const std::string mp = "mtp_layers.0.";
        const std::string bp = "mtp.0.";
        const int64_t q_dim = n_heads * head_dim;
        const int64_t kv_dim = n_kv_heads * head_dim;
        add_task(bp + "attn_norm", FafEncoding::F32, {dim}, 0, 0, {mp + "attention_norm.weight"});
        add_task(bp + "attn_qkv", FafEncoding::Q8RowMajor, {q_dim + 2 * kv_dim, dim}, kG8, 0,
                 {mp + "attention.wq.weight", mp + "attention.wk.weight", mp + "attention.wv.weight"});
        add_task(bp + "attn_wo", FafEncoding::Q8RowMajor, {dim, q_dim}, kG8, 0, {mp + "attention.wo.weight"});
        add_task(bp + "idx_q_norm_w", FafEncoding::F32, {dim}, 0, 0, {mp + "attention.indexer.q_input_norm.weight"});
        add_task(bp + "idx_q_norm_b", FafEncoding::F32, {dim}, 0, 0, {mp + "attention.indexer.q_input_norm.bias"});
        add_task(bp + "idx_wq_b", FafEncoding::Q8RowMajor, {idx_heads * idx_dim, dim}, kG8, 0,
                 {mp + "attention.indexer.wq_b.weight"});
        add_task(bp + "idx_wk", FafEncoding::BF16, {idx_dim, dim}, 0, 0, {mp + "attention.indexer.wk.weight"});
        add_task(bp + "idx_k_norm_w", FafEncoding::F32, {idx_dim}, 0, 0, {mp + "attention.indexer.k_norm.weight"});
        add_task(bp + "idx_k_norm_b", FafEncoding::F32, {idx_dim}, 0, 0, {mp + "attention.indexer.k_norm.bias"});
        add_task(bp + "idx_weights_proj", FafEncoding::F32, {idx_heads, dim}, 0, 0,
                 {mp + "attention.indexer.weights_proj.weight"});

        add_task(bp + "ffn_norm", FafEncoding::F32, {dim}, 0, 0, {mp + "ffn_norm.weight"});
        add_task(bp + "moe_shortcut_pre_norm", FafEncoding::F32, {dim}, 0, 0, {mp + "shortcut_moe_pre_norm.weight"});
        add_task(bp + "moe_gate", FafEncoding::BF16, {num_experts, dim}, 0, 0, {mp + "gate.weight"});
        add_task(bp + "moe_router_bias", FafEncoding::F32, {num_experts}, 0, 0, {mp + "router_biases"});
        add_task(bp + "moe_down_proj", FafEncoding::Q8RowMajor, {exp_latent, dim}, kG8, 0,
                 {mp + "routed_expert_down_proj.weight"});
        add_task(bp + "moe_expert_norm", FafEncoding::F32, {exp_latent}, 0, 0, {mp + "routed_expert_norm.weight"});
        add_task(bp + "moe_up_proj", FafEncoding::Q8RowMajor, {dim, exp_latent}, kG8, 0,
                 {mp + "routed_expert_up_proj.weight"});
        add_task(bp + "shared_w1", FafEncoding::Q8RowMajor, {exp_hidden, dim}, kG8, 0, {mp + "shared_experts.w1.weight"});
        add_task(bp + "shared_w2", FafEncoding::Q8RowMajor, {dim, exp_hidden}, kG8, 0, {mp + "shared_experts.w2.weight"});
        add_task(bp + "experts.w1", FafEncoding::MXFP4, {num_experts * exp_hidden, exp_latent}, 32, num_experts, {mp}, "w1");
        add_task(bp + "experts.w2", FafEncoding::MXFP4, {num_experts * exp_latent, exp_hidden}, 32, num_experts, {mp},
                 "w2");
    }

    CheckpointReader reader(opt.checkpoint_dir);
    std::unique_ptr<CheckpointReader> ht4_reader;
    if (has_ht4) {
        ht4_reader = std::make_unique<CheckpointReader>(opt.prebuilt_ht4_dir, "model.safetensors.index.json");
        for (auto &t : tasks) {
            if (t.enc == FafEncoding::Q8RowMajor && ht4_reader->has(t.faf_name + ".q")) {
                t.enc = FafEncoding::HT4;
                t.group_size = 0;
            }
        }
    }
    std::vector<FafTensor> faf_tensors;
    faf_tensors.reserve(tasks.size());
    for (const auto &t : tasks) {
        std::vector<FafPart> parts;
        if (t.experts == 0 && t.src_names.size() > 1) {
            int64_t r_off = 0;
            for (const auto &s : t.src_names) {
                const auto &ti = *reader.get(s).info;
                parts.push_back(FafPart{s, r_off, ti.shape[0]});
                r_off += ti.shape[0];
            }
        }
        faf_tensors.push_back(FafTensor{t.faf_name, t.enc, t.shape, t.group_size, t.experts, std::move(parts), {}});
    }

    std::filesystem::create_directories(std::filesystem::path(opt.out_path).parent_path());
    FafWriter writer(opt.out_path, std::move(meta), std::move(faf_tensors));
    std::printf("convert_mistral5: writing %zu tensors (%.2f GiB) to %s...\n", tasks.size(),
                static_cast<double>(writer.file_bytes()) / (1024.0 * 1024.0 * 1024.0), opt.out_path.c_str());

    for (size_t i = 0; i < tasks.size(); ++i) {
        const auto &t = tasks[i];
        if (t.enc == FafEncoding::F32) {
            int64_t numel = 1;
            for (int64_t d : t.shape) numel *= d;
            std::vector<float> buf(static_cast<size_t>(numel));
            int64_t off = 0;
            for (const auto &s : t.src_names) {
                const auto &se = reader.get(s);
                int64_t n = se.info->numel();
                to_f32(se, buf.data() + off, n);
                off += n;
            }
            FAF_CHECK(off == numel, "size mismatch for ", t.faf_name);
            writer.write(i, FafRole::Data, buf.data(), buf.size() * 4);
        } else if (t.enc == FafEncoding::BF16) {
            int64_t numel = 1;
            for (int64_t d : t.shape) numel *= d;
            std::vector<uint16_t> buf(static_cast<size_t>(numel));
            int64_t off = 0;
            for (const auto &s : t.src_names) {
                const auto &se = reader.get(s);
                int64_t n = se.info->numel();
                to_bf16(se, buf.data() + off, n);
                off += n;
            }
            FAF_CHECK(off == numel, "size mismatch for ", t.faf_name);
            writer.write(i, FafRole::Data, buf.data(), buf.size() * 2);
        } else if (t.enc == FafEncoding::Q8RowMajor) {
            int64_t N = t.shape[0], K = t.shape[1];
            std::vector<float> buf(static_cast<size_t>(N * K));
            int64_t off = 0;
            for (const auto &s : t.src_names) {
                const auto &se = reader.get(s);
                int64_t n = se.info->numel();
                to_f32(se, buf.data() + off, n);
                off += n;
            }
            FAF_CHECK(off == N * K, "size mismatch for ", t.faf_name);
            Q8Weight q8 = quantize_q8_parallel(buf.data(), N, K, t.group_size, opt.threads);
            buf.clear();
            buf.shrink_to_fit();
            writer.write(i, FafRole::Q, q8.q.data(), q8.q.size());
            writer.write(i, FafRole::Scale, q8.scale.data(), q8.scale.size() * 2);
            writer.write(i, FafRole::Min, q8.minv.data(), q8.minv.size() * 2);
        } else if (t.enc == FafEncoding::HT4) {
            const int64_t N = t.shape[0], K = t.shape[1];
            const auto &se_q = ht4_reader->get(t.faf_name + ".q");
            const auto &se_su = ht4_reader->get(t.faf_name + ".su");
            const auto &se_sv = ht4_reader->get(t.faf_name + ".sv");
            const size_t q_bytes = static_cast<size_t>(N * (K / 2));
            const size_t su_bytes = static_cast<size_t>(K) * 4;
            const size_t sv_bytes = static_cast<size_t>(N) * 4;
            FAF_CHECK(se_q.info->dtype == Dtype::U8 && se_q.info->byte_length == q_bytes, "bad HT4 q ", t.faf_name);
            FAF_CHECK(se_su.info->dtype == Dtype::F32 && se_su.info->byte_length == su_bytes, "bad HT4 su ", t.faf_name);
            FAF_CHECK(se_sv.info->dtype == Dtype::F32 && se_sv.info->byte_length == sv_bytes, "bad HT4 sv ", t.faf_name);
            writer.write(i, FafRole::Q, se_q.file->data(*se_q.info), q_bytes);
            writer.write(i, FafRole::Su, se_su.file->data(*se_su.info), su_bytes);
            writer.write(i, FafRole::Sv, se_sv.file->data(*se_sv.info), sv_bytes);
            se_q.file->drop_pages(*se_q.info);
            se_su.file->drop_pages(*se_su.info);
            se_sv.file->drop_pages(*se_sv.info);
        } else if (t.enc == FafEncoding::MXFP4) {
            const int64_t N = t.shape[0], K = t.shape[1];
            const int64_t E = t.experts;
            const int64_t rows_per_e = N / E;
            const std::string &pref = t.src_names[0];
            {
                const size_t q_bytes_e = static_cast<size_t>(rows_per_e * (K / 2));
                std::vector<uint8_t> q_buf(static_cast<size_t>(N * (K / 2)));
                for (int64_t e = 0; e < E; ++e) {
                    const std::string name = pref + "experts." + std::to_string(e) + "." + t.expert_suffix + ".weight";
                    const auto &se = reader.get(name);
                    FAF_CHECK(se.info->dtype == Dtype::U8 && se.info->byte_length == q_bytes_e, "bad MXFP4 weight ",
                                name);
                    std::memcpy(q_buf.data() + static_cast<size_t>(e) * q_bytes_e, se.file->data(*se.info), q_bytes_e);
                    se.file->drop_pages(*se.info);
                }
                writer.write(i, FafRole::Q, q_buf.data(), q_buf.size());
            }
            {
                const size_t s_bytes_e = static_cast<size_t>(rows_per_e * (K / 32));
                std::vector<uint8_t> s_buf(static_cast<size_t>(N * (K / 32)));
                for (int64_t e = 0; e < E; ++e) {
                    const std::string name =
                        pref + "experts." + std::to_string(e) + "." + t.expert_suffix + ".weight_scale";
                    const auto &se = reader.get(name);
                    FAF_CHECK(se.info->dtype == Dtype::U8 && se.info->byte_length == s_bytes_e, "bad MXFP4 scale ",
                                name);
                    std::memcpy(s_buf.data() + static_cast<size_t>(e) * s_bytes_e, se.file->data(*se.info), s_bytes_e);
                    se.file->drop_pages(*se.info);
                }
                writer.write(i, FafRole::Scale, s_buf.data(), s_buf.size());
            }
        }
        if ((i + 1) % 50 == 0 || i + 1 == tasks.size()) {
            std::printf("  [%zu / %zu] %s\n", i + 1, tasks.size(), t.faf_name.c_str());
            std::fflush(stdout);
        }
    }

    uint64_t total_bytes = writer.file_bytes();
    writer.finish();
    return Mistral5ConvertResult{total_bytes, tasks.size()};
}

}  // namespace faf
