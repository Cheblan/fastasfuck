#pragma once

// Native OCP MXFP4 MoE kernels for Mistral 5 (clamped squared-ReLU, no gate matrix w3).

#include "kernels/types.hpp"
#include "runtime/mxfp4_device.hpp"

#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace faf::kernels {

// Decode / small-batch gathered first projection + clamped squared-ReLU:
//   x [M, K], w1 [E * I, K] MXFP4 (group_size=32), ids [M, A] -> h [M, A, I]
//   h[m, a, n] = relu(clamp_scale * tanh((x[m] . w1[ids[m,a], n]) / clamp_scale))^2
void linear_mxfp4_experts_gather_clamped_relu2(const void *x, const Mxfp4DeviceView &w1, int64_t E,
                                               const int32_t *ids, int64_t M, int64_t A, void *h,
                                               float clamp_scale, Act act, hipStream_t stream);

// Small-T (M <= 8) deduplicated gather + clamped squared-ReLU (uses moe_dedup_small workspace):
void linear_mxfp4_experts_gather_clamped_relu2_dedup(const void *x, const Mxfp4DeviceView &w1, int64_t E,
                                                     const void *ws, size_t ws_bytes, int64_t M, int64_t A, void *h,
                                                     float clamp_scale, Act act, hipStream_t stream);

// Decode / small-batch weighted second projection & combine:
//   h [M, A, I], w2 [E * K_out, I] MXFP4 (group_size=32), ids [M, A], coef [M, A] F32 -> y [M, K_out]
//   If partial != nullptr (at least M * A * K_out floats), runs a 2-stage parallel combine across M*A slots.
void linear_mxfp4_experts_combine(const void *h, const Mxfp4DeviceView &w2, int64_t E, const int32_t *ids,
                                  const float *coef, int64_t M, int64_t A, void *y, Act act, hipStream_t stream,
                                  float *partial = nullptr, const float *norm_w = nullptr, float norm_eps = 1e-6f);

// Small-T (M <= 8) deduplicated weighted second projection & combine (uses moe_dedup_small workspace + partial):
void linear_mxfp4_experts_combine_dedup(const void *h, const Mxfp4DeviceView &w2, int64_t E, const int32_t *ids,
                                        const float *coef, const void *ws, size_t ws_bytes, float *partial, int64_t M,
                                        int64_t A, void *y, Act act, hipStream_t stream,
                                        const float *norm_w = nullptr, float norm_eps = 1e-6f);

// Prefill / multi-token grouped WMMA first projection + clamped squared-ReLU (uses moe_group_routes workspace).
// Writes h in grouped slot order (s_idx = tile_s0 + r) for linear consumption by combine_grouped.
// If x_grouped != nullptr (at least M * A * K elements), pre-gathers x once linearly before w1.
void linear_mxfp4_experts_gather_clamped_relu2_grouped(const void *x, const Mxfp4DeviceView &w1, int64_t E,
                                                       const void *ws, size_t ws_bytes, int64_t M, int64_t A,
                                                       void *h, float clamp_scale, Act act, hipStream_t stream,
                                                       void *x_grouped = nullptr, int64_t h_ld = 0);

// Prefill / multi-token grouped WMMA second projection & combine (partial must hold at least M * A * K_out floats).
// Reads h in grouped slot order written by gather_clamped_relu2_grouped.
void linear_mxfp4_experts_combine_grouped(const void *h, const Mxfp4DeviceView &w2, int64_t E, const int32_t *ids,
                                          const float *coef, const void *ws, size_t ws_bytes, float *partial,
                                          int64_t M, int64_t A, void *y, Act act, hipStream_t stream,
                                          const float *norm_w = nullptr, float norm_eps = 1e-6f, int64_t h_ld = 0);

// The three combines also take a w2 in WeightLayout::PairTile256 (BF16, I = 4096, K_out % 256 == 0 and a partial), with
// the same bits as for the row-major pack. This converts rows x cols bytes of its codes (cols = I / 2) or scales
// (cols = I / 32), rows % 256 == 0, to a dst that doesn't overlap src. bad, if given, is set to 1 when a scale is
// outside {0, 2..253}: the grouped kernels don't cover those.
void mxfp4_to_pair_tiles(const uint8_t *src, uint8_t *dst, int64_t rows, int64_t cols, uint32_t *bad,
                         hipStream_t stream);

}  // namespace faf::kernels
