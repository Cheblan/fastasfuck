#pragma once

// Q4 weight resident on the device (formats/q4.hpp layout), plus the non-owning view the kernels take.

#include "formats/q4.hpp"
#include "runtime/q_device_common.hpp"

namespace faf {

using Q4DeviceView = QDeviceViewT<4>;
using Q4Device = QDeviceT<Q4Weight, Q4DeviceView, check_q4>;

using Q4ChunkMajorView = QChunkMajorViewT<4>;

inline void check_q4_chunk_major(const Q4ChunkMajor &w, const char *name) {
    FAF_CHECK(w.N >= 1 && w.K >= 32 && w.K % 32 == 0 && q4_group_size_supported(w.G) && w.K % w.G == 0 &&
                    w.q.size() == (size_t)(w.N * w.K / 2) && w.scale.size() == (size_t)(w.N * (w.K / w.G)) &&
                    w.minv.size() == w.scale.size(),
                name, ": inconsistent chunk-major Q4 (N=", w.N, ", K=", w.K, ", G=", w.G, ", ", w.q.size(),
                " code bytes, ", w.scale.size(), "/", w.minv.size(), " scales/mins)");
}

using Q4ChunkMajorDevice = QDeviceT<Q4ChunkMajor, Q4ChunkMajorView, check_q4_chunk_major>;

}  // namespace faf
