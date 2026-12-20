#pragma once

#include "common/check.hpp"

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace faf::io {

inline void pread_all(int fd, void *dst, size_t bytes, uint64_t offset, std::string_view where) {
    auto *p = static_cast<uint8_t *>(dst);
    while (bytes > 0) {
        const size_t chunk = std::min<size_t>(bytes, 1u << 30);
        const ssize_t r = ::pread(fd, p, chunk, (off_t)offset);
        if (r < 0 && errno == EINTR) continue;
        FAF_CHECK(r > 0, where, ": pread of ", chunk, " bytes at offset ", offset, " failed: ",
                    r < 0 ? std::strerror(errno) : "unexpected end of file");
        p += r, bytes -= (size_t)r, offset += (uint64_t)r;
    }
}

inline void pwrite_all(int fd, const void *src, size_t bytes, uint64_t offset, std::string_view where) {
    const auto *p = static_cast<const uint8_t *>(src);
    while (bytes > 0) {
        const size_t chunk = std::min<size_t>(bytes, 1u << 30);
        const ssize_t w = ::pwrite(fd, p, chunk, (off_t)offset);
        if (w < 0 && errno == EINTR) continue;
        FAF_CHECK(w > 0, where, ": pwrite of ", chunk, " bytes at offset ", offset, " failed: ",
                    w < 0 ? std::strerror(errno) : "wrote 0 bytes");
        p += w, bytes -= (size_t)w, offset += (uint64_t)w;
    }
}

}  // namespace faf::io
