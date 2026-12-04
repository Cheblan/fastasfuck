#pragma once

// Offline converter: Qwen4-MoE (e.g. Qwen4-35B-A3B, qwen4_moe) HF safetensors -> weights.faf (formats/faf.hpp).

#include "formats/convert_qwen4exp.hpp"

namespace strix {

struct Qwen4MoeTextConfig {
    int64_t top_k = 8;
    int64_t qsa_budget = 2048;
    int64_t trained_positions = 1048576;
    int64_t ple_taps = 4;
    int64_t ple_dil = 3;
    float rope_theta = 1e7f;
    float rms_norm_eps = 1e-6f;
};

ConvertResult convert_qwen4moe(const ConvertOptions &opt, const Qwen4MoeTextConfig &text = {});

}  // namespace strix
