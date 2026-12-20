#pragma once

// Q8 weight resident on the device (formats/q8.hpp layout), plus the non-owning view the kernels take.

#include "formats/q8.hpp"
#include "runtime/q_device_common.hpp"

namespace faf {

using Q8DeviceView = QDeviceViewT<8>;
using Q8Device = QDeviceT<Q8Weight, Q8DeviceView, check_q8>;

using Q8ChunkMajorView = QChunkMajorViewT<8>;

inline void check_q8_chunk_major(const Q8ChunkMajor &w, const char *name) {
    FAF_CHECK(w.N >= 1 && w.K >= 32 && w.K % 32 == 0 && (w.G == 32 || w.G == 64 || w.G == 128) &&
                    w.K % w.G == 0 && w.q.size() == (size_t)(w.N * w.K) &&
                    w.scale.size() == (size_t)(w.N * (w.K / w.G)) && w.minv.size() == w.scale.size(),
                name, ": inconsistent chunk-major Q8 (N=", w.N, ", K=", w.K, ", G=", w.G, ", ", w.q.size(),
                " code bytes, ", w.scale.size(), "/", w.minv.size(), " scales/mins)");
}

using Q8ChunkMajorDevice = QDeviceT<Q8ChunkMajor, Q8ChunkMajorView, check_q8_chunk_major>;

}  // namespace faf
