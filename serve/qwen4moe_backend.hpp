#pragma once

#include "runtime/qwen4moe.hpp"
#include "serve/qwen_session_backend.hpp"

namespace faf {

struct Qwen4MoeTraits {
    using Model = Qwen4MoeModel;
    using Session = Qwen4MoeSession;
    using Snapshot = Qwen4MoeSnapshot;
    static constexpr const char *kClassName = "Qwen4MoeBackend";
    static constexpr const char *kArchName = "qwen4moe";
};

using Qwen4MoeBackend = QwenSessionBackend<Qwen4MoeTraits>;

}  // namespace faf
