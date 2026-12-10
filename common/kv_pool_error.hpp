#pragma once

#include <cstdint>
#include <stdexcept>

namespace strix::runtime {

constexpr int64_t kKvPageSize = 256;
constexpr int64_t kKvPageShift = 8;
constexpr int64_t kKvPageMask = kKvPageSize - 1;
constexpr int64_t kKvPageQsaBlocks = kKvPageSize / 4;

struct KvPoolExhaustedError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace strix::runtime
