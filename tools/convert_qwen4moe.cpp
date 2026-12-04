// Offline converter: Qwen4-MoE (qwen4_moe) HF safetensors -> <out>/weights.faf (formats/faf.hpp).
//
// Usage: convert_qwen4moe --src DIR --out DIR --git HASH [--threads N] [--layout default=q4g64,...]
//                         [--layers 0,3,7] [--no-globals] [--no-mtp] [--mtp-from FILE] [--prebuilt DIR]
//                         [--vision] [--tower-only] [--plan]

#include "common/args.hpp"
#include "formats/convert_qwen4moe.hpp"
#include "serve/json.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

using namespace strix;

namespace {

void read_configs(const std::string &src_dir, ConvertOptions &o, Qwen4MoeTextConfig &tc) {
    const std::string path = src_dir + "/config.json";
    if (!std::filesystem::exists(path)) {
        STRIX_CHECK(!o.vision, "convert --vision: can't open '", path, "' (vision_config comes from it)");
        return;
    }
    std::ifstream in(path);
    STRIX_CHECK(in.is_open(), "convert: can't open '", path, "'");
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const json::Value cfg = json::Value::parse(text, 64);

    if (const json::Value *t = cfg.find("text_config"); t && t->is_object()) {
        if (const json::Value *v = t->find("num_experts_per_tok"); v && v->is_int())
            tc.top_k = v->as_int("text_config.num_experts_per_tok");
        if (const json::Value *v = t->find("indexer_budget"); v && v->is_int())
            tc.qsa_budget = v->as_int("text_config.indexer_budget");
        if (const json::Value *v = t->find("max_position_embeddings"); v && v->is_int())
            tc.trained_positions = v->as_int("text_config.max_position_embeddings");
        if (const json::Value *v = t->find("ple_conv_kernel_size"); v && v->is_int())
            tc.ple_taps = v->as_int("text_config.ple_conv_kernel_size");
        if (const json::Value *v = t->find("rms_norm_eps"); v && v->is_number())
            tc.rms_norm_eps = (float)v->as_double("text_config.rms_norm_eps");
        if (const json::Value *rp = t->find("rope_parameters"); rp && rp->is_object()) {
            if (const json::Value *v = rp->find("rope_theta"); v && v->is_number())
                tc.rope_theta = (float)v->as_double("text_config.rope_parameters.rope_theta");
        }
    }

    if (!o.vision) return;
    const json::Value *vc = cfg.find("vision_config");
    STRIX_CHECK(vc != nullptr && vc->is_object(), "convert --vision: '", path, "' has no vision_config object");
    auto num = [&](const char *key) -> int64_t {
        const json::Value *v = vc->find(key);
        STRIX_CHECK(v != nullptr && v->is_int(), "convert --vision: vision_config.", key, " is missing or not an integer (in '",
                    path, "')");
        return v->as_int(std::string("vision_config.") + key);
    };
    o.vision_dims.depth = num("depth");
    o.vision_dims.hidden_size = num("hidden_size");
    o.vision_dims.num_heads = num("num_heads");
    o.vision_dims.intermediate_size = num("intermediate_size");
    o.vision_dims.in_channels = num("in_channels");
    o.vision_dims.patch_size = num("patch_size");
    o.vision_dims.temporal_patch_size = num("temporal_patch_size");
    o.vision_dims.spatial_merge_size = num("spatial_merge_size");
    o.vision_dims.out_hidden_size = num("out_hidden_size");
    o.vision_dims.num_position_embeddings = num("num_position_embeddings");
    const json::Value *act = vc->find("hidden_act");
    STRIX_CHECK(act != nullptr && act->is_string(), "convert --vision: vision_config.hidden_act is missing or not a string (in '",
                path, "')");
    o.vision_dims.hidden_act = act->as_string("vision_config.hidden_act");
    o.vision_config_json = vc->dump();
}

int run(int argc, char **argv) {
    ConvertOptions o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&](const char *flag) {
            STRIX_CHECK(i + 1 < argc, flag, " needs a value");
            return std::string(argv[++i]);
        };
        if (a == "--src") o.src_dir = value("--src");
        else if (a == "--out") o.out_dir = value("--out");
        else if (a == "--git") o.git = value("--git");
        else if (a == "--threads") o.threads = (int)parse_int(value("--threads"), "--threads", 1, 1024);
        else if (a == "--layout") o.layout = value("--layout");
        else if (a == "--layers") {
            std::stringstream ss(value("--layers"));
            for (std::string t; std::getline(ss, t, ',');) o.layers.push_back(parse_int(t, "--layers entry", 0, 1 << 20));
        } else if (a == "--no-globals") o.globals = false;
        else if (a == "--no-mtp") o.mtp = false;
        else if (a == "--mtp-from") o.mtp_from = value("--mtp-from");
        else if (a == "--prebuilt") o.prebuilt_dir = value("--prebuilt");
        else if (a == "--vision") o.vision = true;
        else if (a == "--tower-only") o.vision = true, o.tower_only = true;
        else if (a == "--plan") o.plan_only = true;
        else {
            std::fprintf(stderr,
                         "usage: %s --src DIR --out DIR --git HASH [--threads N] [--layout default=q4g64,...] "
                         "[--layers 0,3] [--no-globals] [--no-mtp] [--mtp-from FILE] [--prebuilt DIR] [--vision] "
                         "[--tower-only] [--plan]\n",
                         argv[0]);
            return 2;
        }
    }
    STRIX_CHECK(!o.src_dir.empty() && !o.git.empty() && (o.plan_only || !o.out_dir.empty()),
                "--src, --git and (unless --plan) --out are required");
    Qwen4MoeTextConfig tc;
    read_configs(o.src_dir, o, tc);
    convert_qwen4moe(o, tc);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "convert_qwen4moe: %s\n", e.what());
        return 1;
    }
}
