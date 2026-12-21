#pragma once

#include "kernels/types.hpp"  // Act
#include "kernels/logits_topk.hpp"
#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace faf::kernels {

// 1a. Target feature tap: reduces 4 HC streams of dimension d to their mean [d] as BF16
// for each token in [0, T). Writes into out[t * n_taps * d + layer_slot * d + c].
void dflash2_stream_mean_bf16(const void *x, uint16_t *out, int64_t T, int64_t d,
                              int64_t n_taps, int64_t layer_slot, Act act,
                              hipStream_t stream);

// 1b. Copy hyper-connection mixed read u_ [T, d] into out[t * n_taps * d + layer_slot * d + c] as BF16.
void dflash2_copy_hc_mixed_bf16(const void *u, uint16_t *out, int64_t T, int64_t d,
                                int64_t n_taps, int64_t layer_slot, Act act,
                                hipStream_t stream);

// 1c. Scatter BF16 [chunk, kv_width] K/V into BF16 ring buffers at (chunk_pos + t) % history_capacity.
void dflash2_kv_ring_store_bf16(const uint16_t *k_src, const uint16_t *v_src,
                                uint16_t *k_ring, uint16_t *v_ring,
                                int64_t chunk, int64_t chunk_pos,
                                int64_t history_capacity, int64_t kv_width,
                                hipStream_t stream);

// 2. Standard RMSNorm for DFlash2 (Act::BF16 or Act::F32)
void dflash2_rmsnorm(const void *x, const float *w, void *out, int64_t rows,
                     int64_t d, float eps, Act act, hipStream_t stream);

// 3. Two-tap grouped dynamic causal convolution (BF16 I/O, F32 math)
void dflash2_dynconv_bf16(const uint16_t *x, const uint16_t *dyn, const float *base,
                          uint16_t *out, int64_t num_tokens, int64_t hidden_size,
                          int64_t kernel_size, int64_t group_size, int64_t side,
                          hipStream_t stream);

// 4a. SiLU * up elementwise (BF16 I/O, F32 math)
void dflash2_silu_mul_bf16(uint16_t *gate, const uint16_t *up, int64_t total_elements,
                           hipStream_t stream);

// 4b. SiLU * up from fused BF16 [T, 2 * I] -> BF16 [T, I]
void dflash2_silu_mul_fused_bf16(const uint16_t *gate_up, uint16_t *out, int64_t T, int64_t I,
                                 hipStream_t stream);

// 4c. Split fused BF16 [T, w0 + w1 (+ w2)] rows into contiguous buffers
void dflash2_split_rows2_bf16(const uint16_t *src, uint16_t *dst0, uint16_t *dst1,
                              int64_t T, int64_t w0, int64_t w1, hipStream_t stream);
void dflash2_split_rows3_bf16(const uint16_t *src, uint16_t *dst0, uint16_t *dst1, uint16_t *dst2,
                              int64_t T, int64_t w0, int64_t w1, int64_t w2, hipStream_t stream);

// 5. Sliding-window attention (BF16 I/O, F32 math)
void dflash2_noncausal_attention_bf16(
    const uint16_t *q, const uint16_t *injected_k, const uint16_t *injected_v,
    const uint16_t *block_k, const uint16_t *block_v, uint16_t *out,
    int64_t current_pos, int64_t history_length, int64_t block_count,
    int64_t sliding_window, int64_t num_q_heads, int64_t num_kv_heads,
    int64_t head_dim, float scale, int64_t history_capacity, bool is_causal,
    hipStream_t stream);

// 6. RoPE and RMSNorm for Q and K (BF16 I/O, F32 math)
void dflash2_qk_norm_rope_bf16(uint16_t *q, uint16_t *k, const float *q_norm,
                               const float *k_norm, int64_t num_tokens,
                               int64_t num_q_heads, int64_t num_kv_heads,
                               int64_t head_dim, int64_t position,
                               float rope_theta, float eps, hipStream_t stream);

// 7. Top-K logit extraction per draft token (for fallback without head_2s)
void dflash2_topk(const float *logits, int64_t rows, int64_t vocab_size,
                  int64_t k, float *out_values, int32_t *out_indices,
                  hipStream_t stream);

// 8. Candidate selector Viterbi greedy walk (BF16 gate & codebooks).
// Optionally writes out_probs [rows] = top-1 softmax over the k candidates and
// out_margins [rows] = best_score - second_score.
void dflash2_selector_walk_bf16(
    const float *unary_scores,    // [rows, k]
    const int32_t *cands,         // [rows, k] token ids
    const uint16_t *gate,         // [rows, rank] BF16
    const uint16_t *pred_cb_bf16, // [vocab, rank] BF16
    const uint16_t *succ_cb_bf16, // [vocab, rank] BF16
    int32_t anchor_token,
    int32_t *out_tokens,          // [rows]
    float *out_probs,             // [rows] (optional)
    float *out_margins,           // [rows] (optional)
    int64_t rows, int64_t k, int64_t rank,
    hipStream_t stream);

// 9. Unpack LogitCand[rows, kLogitCands] -> top-k (values, indices)
void dflash2_unpack_cands(const LogitCand *cands, int64_t rows, int64_t k,
                          float *out_values, int32_t *out_indices, hipStream_t stream);

}  // namespace faf::kernels
