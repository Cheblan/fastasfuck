#pragma once

#include "formats/convert_qwen4exp.hpp"
#include "formats/merge_plan.hpp"

#include <string>
#include <utility>
#include <vector>

namespace faf::detail {

struct ConvertArchSpec {
    Arch arch = Arch::Qwen4Exp;
    const char *arch_name = "qwen4exp";
    const char *banner = "strix-infer converter · Qwen3.8-Flash-Next (qwen4exp) -> faf v";
    bool ht4_allows_experts = true;
    bool use_prebuilt_in_plan = false;
    std::vector<std::pair<std::string, std::string>> extra_meta;
};

ConvertResult convert_qwen4_impl(const ConvertOptions &opt, const ConvertArchSpec &spec);

}  // namespace faf::detail
