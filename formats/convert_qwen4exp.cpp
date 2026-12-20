#include "formats/convert_qwen4exp.hpp"

#include "formats/convert_common.hpp"

namespace faf {

ConvertResult convert_qwen4exp(const ConvertOptions &opt) {
    detail::ConvertArchSpec spec;
    spec.arch = Arch::Qwen4Exp;
    spec.arch_name = "qwen4exp";
    spec.banner = "strix-infer converter \u00b7 Qwen3.8-Flash-Next (qwen4exp) -> faf v";
    spec.ht4_allows_experts = true;
    spec.use_prebuilt_in_plan = false;
    return detail::convert_qwen4_impl(opt, spec);
}

}  // namespace faf
