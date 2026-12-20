#pragma once

#include "runtime/device_buffer.hpp"

#include <cstring>

namespace faf {

// Draft2s consumes inv_T later on the same stream. Pack [T token IDs][T float bits] in
// the existing ID upload. Use the live row count, including when a draft batch shrinks.
// The dense head passes each temperature directly to mtp_pick and needs only the IDs.
template <class Run>
const float *upload_mtp_inputs(const std::vector<Run> &runs, bool draft2s, const PinnedHostBuffer &host,
                               const DeviceBuffer<int32_t> &ids, hipStream_t stream) {
    static_assert(sizeof(int32_t) == sizeof(float) && alignof(int32_t) >= alignof(float));
    const size_t rows = runs.size(), words = draft2s ? 2 : 1;
    FAF_CHECK(rows && rows <= ids.size() / words && rows <= host.size() / sizeof(int32_t) / words,
                "MTP input staging too small for ", rows, " rows");
    auto *p = static_cast<int32_t *>(host.get());
    for (size_t r = 0; r < rows; ++r) {
        p[r] = runs[r].token_id;
        if (draft2s) std::memcpy(p + rows + r, &runs[r].inv_T, sizeof(float));
    }
    FAF_HIP_CHECK(hipMemcpyAsync(ids.get(), p, rows * words * sizeof(int32_t), hipMemcpyHostToDevice, stream),
                    "uploading batched MTP inputs");
    return draft2s ? reinterpret_cast<const float *>(ids.get() + rows) : nullptr;
}

}  // namespace faf
