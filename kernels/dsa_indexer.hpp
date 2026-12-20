#pragma once

// DSA per-token indexer HIP kernels for mistral5 (scores, radix top-K selection, key cache copy).

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace faf::kernels {

// Indexer head weights projection: out_f32[t, h] = dot(x[t], w_f32[h]) * scale.
void dsa_indexer_weights_proj(const void *x, const float *w_f32, float *out_f32, int64_t T, int64_t H_idx, int64_t D,
                              float scale, Act act, hipStream_t stream);

// Workspace bytes for parallel multi-block DSA Top-K selection (0 for P_max <= 32768).
size_t dsa_topk_workspace_bytes(int64_t max_T);

// DSA Indexer scores + top-K selection (H_idx=4, D_idx=128).
// scores_ws: scratch [T, scores_ld] ordered_u16 (only needed when pos0 + T > topk; scores_ld >= pos0 + T).
// topk_ws: optional scratch (dsa_topk_workspace_bytes(T)) for multi-block parallel radix select on long contexts.
void dsa_indexer_scores_topk(const void *q_idx, const void *k_cache, const float *w_idx, int32_t *topk_out,
                             uint16_t *scores_ws, int64_t scores_ld, int64_t T, int64_t pos0, int64_t H_idx,
                             int64_t D_idx, int64_t topk, float weights_scale, Act act, hipStream_t stream,
                             void *topk_ws = nullptr, const int32_t *block_table = nullptr,
                             int64_t page_stride_bytes = 0);

// Copy indexer K [T, D] into [cap, D] (or paged [page, 256, D]) at rows [pos0, pos0 + T).
void copy_k_idx(const void *k_in, void *k_cache, int64_t T, int64_t pos0, int64_t D, Act act, hipStream_t stream,
                const int32_t *block_table = nullptr, int64_t page_stride_bytes = 0);

// Fused layernorm_f32 (D = 128) + copy_k_idx into [cap, D] (or paged [page, 256, D]).
void layernorm_f32_copy_k_idx(const void *k_in, const float *norm_w, const float *norm_b, void *k_cache, int64_t T,
                              int64_t pos0, int64_t D, float eps, Act act, hipStream_t stream,
                              const int32_t *block_table = nullptr, int64_t page_stride_bytes = 0);

}  // namespace faf::kernels
