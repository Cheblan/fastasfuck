#pragma once

#include "formats/q6.hpp"
#include "formats/q8.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q6_device.hpp"
#include "runtime/q8_device.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace faf::runtime {

Q6Weight slice_q6_rows(const char *fn, const Q6DeviceView &v, const std::vector<int32_t> &selected_rows);
Q8Weight slice_q8_rows(const char *fn, const Q8DeviceView &v, const std::vector<int32_t> &selected_rows);

void build_head_2s_impl(const char *fn, const Q8DeviceView &w_q8, int64_t vocab,
                        const std::vector<uint16_t> &e_bf16, int64_t R,
                        const std::vector<int32_t> &selected_rows, int32_t M_cand, int32_t cap, int threads,
                        const char *tag, DeviceBuffer<uint16_t> &out_E, Q4Device &out_P,
                        DeviceBuffer<int32_t> &out_map, size_t &out_bytes);

}  // namespace faf::runtime
