#pragma once

// Common kernel types and scalar declarations across all strix compute primitives.

#include "common/check.hpp"
#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace faf::kernels {

enum class Act { F32, BF16 };

inline const char *act_name(Act a) {
    switch (a) {
        case Act::F32: return "F32";
        case Act::BF16: return "BF16";
    }
    return "unknown";
}

inline size_t act_elem_size(const char *fn, Act act) {
    FAF_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported activation dtype ", (int)act);
    return act == Act::F32 ? 4 : 2;
}

inline bool buffers_overlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x < y + b_bytes && y < x + a_bytes;
}

}  // namespace faf::kernels
