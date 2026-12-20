#pragma once

#include "runtime/qwen4exp.hpp"
#include "serve/qwen_session_backend.hpp"

namespace faf {

struct Qwen4ExpTraits {
    using Model = Qwen4ExpModel;
    using Session = Qwen4ExpSession;
    using Snapshot = Qwen4ExpSnapshot;
    static constexpr const char *kClassName = "Qwen4ExpBackend";
    static constexpr const char *kArchName = "qwen4exp";
};

using Qwen4ExpBackend = QwenSessionBackend<Qwen4ExpTraits>;

}  // namespace faf
