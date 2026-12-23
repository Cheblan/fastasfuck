#pragma once

#include <cstdint>

namespace faf {

// PairTile256: expert w2 only, kernels/moe_mxfp4_pairs.hiph.
enum class WeightLayout : uint8_t { RowMajor = 0, Panel16 = 1, PairTile256 = 2 };

}  // namespace faf
