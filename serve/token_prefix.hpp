#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strix {

// Skip equal 64-byte blocks, then locate the first differing token in the failing block or tail.
inline int64_t common_token_prefix(const std::vector<int32_t> &a, const std::vector<int32_t> &b) {
    constexpr size_t block = 16;
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (n - i >= block && std::memcmp(a.data() + i, b.data() + i, block * sizeof(int32_t)) == 0) i += block;
    while (i < n && a[i] == b[i]) ++i;
    return (int64_t)i;
}

}  // namespace strix
