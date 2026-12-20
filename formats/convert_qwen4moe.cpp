#include "formats/convert_qwen4moe.hpp"

#include "formats/convert_common.hpp"

namespace faf {

ConvertResult convert_qwen4moe(const ConvertOptions &opt, const Qwen4MoeTextConfig &text) {
    detail::ConvertArchSpec spec;
    spec.arch = Arch::Qwen4Moe;
    spec.arch_name = "qwen4moe";
    spec.banner = "strix-infer converter \u00b7 Qwen4-MoE (qwen4moe) -> faf v";
    spec.ht4_allows_experts = false;
    spec.use_prebuilt_in_plan = true;
    spec.extra_meta = {
        {"top_k", std::to_string(text.top_k)},
        {"qsa_budget", std::to_string(text.qsa_budget)},
        {"trained_positions", std::to_string(text.trained_positions)},
        {"ple_taps", std::to_string(text.ple_taps)},
        {"ple_dil", std::to_string(text.ple_dil)},
        {"rope_theta", std::to_string(text.rope_theta)},
        {"rms_norm_eps", std::to_string(text.rms_norm_eps)},
    };
    return detail::convert_qwen4_impl(opt, spec);
}

}  // namespace faf
