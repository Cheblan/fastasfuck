#pragma once

#include "common/args.hpp"
#include "formats/convert_qwen4exp.hpp"
#include "serve/json.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace faf::tools {

inline json::Value read_config_json(const std::string &path) {
    std::ifstream in(path);
    FAF_CHECK(in.is_open(), "convert: can't open '", path, "'");
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return json::Value::parse(text, 64);
}

inline void populate_vision_config(const json::Value &cfg, const std::string &path, ConvertOptions &o) {
    if (!o.vision) return;
    const json::Value *vc = cfg.find("vision_config");
    FAF_CHECK(vc != nullptr && vc->is_object(), "convert --vision: '", path, "' has no vision_config object");
    auto num = [&](const char *key) -> int64_t {
        const json::Value *v = vc->find(key);
        FAF_CHECK(v != nullptr && v->is_int(), "convert --vision: vision_config.", key,
                    " is missing or not an integer (in '", path, "')");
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
    FAF_CHECK(act != nullptr && act->is_string(),
                "convert --vision: vision_config.hidden_act is missing or not a string (in '", path, "')");
    o.vision_dims.hidden_act = act->as_string("vision_config.hidden_act");
    o.vision_config_json = vc->dump();
}

inline int parse_convert_options(int argc, char **argv, ConvertOptions &o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&](const char *flag) {
            FAF_CHECK(i + 1 < argc, flag, " needs a value");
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
    FAF_CHECK(!o.src_dir.empty() && !o.git.empty() && (o.plan_only || !o.out_dir.empty()),
                "--src, --git and (unless --plan) --out are required");
    return 0;
}

template <typename Fn>
int run_convert_main(const char *tool_name, int argc, char **argv, Fn &&fn) {
    try {
        ConvertOptions o;
        if (const int rc = parse_convert_options(argc, argv, o); rc != 0) return rc;
        fn(o);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s: %s\n", tool_name, e.what());
        return 1;
    }
}

}  // namespace faf::tools
