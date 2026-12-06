#pragma once

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// Repack RowMajor weights [N, K] (N % 16 == 0, K % 64 == 0, K % G == 0) into Panel16 layout:
// - Q4: [N/16][K/32][256B = uint4[16]]
// - Q6: [N/16][K/32][256B lo (uint4[16]) | 128B hi (uint2[16]) = 384B]
// - Q8: [N/16][K/16][256B = uint4[16]]
// - Scales/mins (all): [N/16][K/G][16]
void repack_q4_to_panel16(const uint8_t *src_q, const uint16_t *src_s, const uint16_t *src_m, uint8_t *dst_q,
                          uint16_t *dst_s, uint16_t *dst_m, int64_t N, int64_t K, int64_t G, hipStream_t stream);
void repack_q6_to_panel16(const uint8_t *src_q, const uint16_t *src_s, const uint16_t *src_m, uint8_t *dst_q,
                          uint16_t *dst_s, uint16_t *dst_m, int64_t N, int64_t K, int64_t G, hipStream_t stream);
void repack_q8_to_panel16(const uint8_t *src_q, const uint16_t *src_s, const uint16_t *src_m, uint8_t *dst_q,
                          uint16_t *dst_s, uint16_t *dst_m, int64_t N, int64_t K, int64_t G, hipStream_t stream);

}  // namespace strix::kernels
