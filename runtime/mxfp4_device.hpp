#pragma once

// OCP MXFP4 weight resident on the device: packed E2M1 nibbles (low nibble = even col, high nibble = odd col)
// and per-32-element UE8M0 exponent scales.

#include "runtime/weight_layout.hpp"

#include <cstdint>

namespace faf {

struct Mxfp4DeviceView {
    const uint8_t *q = nullptr;
    const uint8_t *scale = nullptr;
    int64_t N = 0;
    int64_t K = 0;
    int64_t G = 32;
    WeightLayout layout = WeightLayout::RowMajor;
};

}  // namespace faf
