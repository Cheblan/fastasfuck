#include "kernels/dflash2.hpp"
#include "common/hip_check.hpp"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace faf::kernels {

namespace {

__device__ inline float bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ inline uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u)
        return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// 1a. Target feature tap: mean over 4 HC streams -> BF16
__global__ void dflash2_stream_mean_bf16_kernel(const void *x, uint16_t *out, int64_t T,
                                                int64_t d, int64_t n_taps,
                                                int64_t layer_slot, Act act) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t t = blockIdx.y;
    if (c >= d || t >= T) return;

    float sum = 0.0f;
    if (act == Act::BF16) {
        const uint16_t *px = reinterpret_cast<const uint16_t *>(x) + (t * 4) * d + c;
        #pragma unroll
        for (int s = 0; s < 4; ++s) sum += bf16_to_f32(px[s * d]);
    } else {
        const float *px = reinterpret_cast<const float *>(x) + (t * 4) * d + c;
        #pragma unroll
        for (int s = 0; s < 4; ++s) sum += px[s * d];
    }
    out[t * n_taps * d + layer_slot * d + c] = f32_to_bf16(sum * 0.25f);
}

// 1b. Target feature tap: HC mixed read u_ -> BF16
__global__ void dflash2_copy_hc_mixed_bf16_kernel(const void *u, uint16_t *out, int64_t T,
                                                  int64_t d, int64_t n_taps,
                                                  int64_t layer_slot, Act act) {
    const int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    if (c >= d || t >= T) return;
    uint16_t val;
    if (act == Act::BF16) {
        val = reinterpret_cast<const uint16_t *>(u)[t * d + c];
    } else {
        val = f32_to_bf16(reinterpret_cast<const float *>(u)[t * d + c]);
    }
    out[t * n_taps * d + layer_slot * d + c] = val;
}

// 1c. Scatter BF16 K/V into BF16 ring buffer
__global__ void dflash2_kv_ring_store_bf16_kernel(const uint16_t *__restrict__ k_src,
                                                  const uint16_t *__restrict__ v_src,
                                                  uint16_t *__restrict__ k_ring,
                                                  uint16_t *__restrict__ v_ring,
                                                  int64_t chunk, int64_t chunk_pos,
                                                  int64_t history_capacity,
                                                  int64_t kv_width) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = chunk * kv_width;
    if (idx >= total) return;
    const int64_t t = idx / kv_width;
    const int64_t c = idx % kv_width;
    const int64_t slot = (chunk_pos + t) % history_capacity;
    k_ring[slot * kv_width + c] = k_src[idx];
    v_ring[slot * kv_width + c] = v_src[idx];
}

// 2. RMSNorm
template <typename T>
__global__ void dflash2_rmsnorm_kernel(const T *x, const float *w, T *out,
                                       int64_t d, float eps) {
    __shared__ float red[256];
    const T *xr = x + (int64_t)blockIdx.x * d;
    T *orow = out + (int64_t)blockIdx.x * d;

    float ss = 0.0f;
    for (int64_t j = threadIdx.x; j < d; j += blockDim.x) {
        float v = (sizeof(T) == 2) ? bf16_to_f32(*reinterpret_cast<const uint16_t *>(&xr[j]))
                                   : *reinterpret_cast<const float *>(&xr[j]);
        ss += v * v;
    }
    red[threadIdx.x] = ss;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }

    float inv = 1.0f / sqrtf(red[0] / (float)d + eps);
    for (int64_t j = threadIdx.x; j < d; j += blockDim.x) {
        float v = (sizeof(T) == 2) ? bf16_to_f32(*reinterpret_cast<const uint16_t *>(&xr[j]))
                                   : *reinterpret_cast<const float *>(&xr[j]);
        float val = v * inv * w[j];
        if constexpr (sizeof(T) == 2) {
            *reinterpret_cast<uint16_t *>(&orow[j]) = f32_to_bf16(val);
        } else {
            *reinterpret_cast<float *>(&orow[j]) = val;
        }
    }
}

// 3. Dynamic convolution (BF16 I/O, F32 math)
__global__ void dflash2_dynconv_bf16_kernel(
    const uint16_t *__restrict__ x,
    const uint16_t *__restrict__ dyn,
    const float *__restrict__ base,
    uint16_t *__restrict__ out,
    uint32_t num_tokens,
    uint32_t hidden_size,
    uint32_t kernel_size,
    uint32_t group_size,
    uint32_t side) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total = (uint64_t)num_tokens * hidden_size;
    if (idx >= total) return;

    uint32_t token = idx / hidden_size;
    uint32_t channel = idx % hidden_size;
    uint32_t groups = hidden_size / group_size;
    uint32_t group = channel / group_size;
    uint32_t coefs_per_token = 2U * kernel_size * groups;

    float sum = 0.0f;
    for (uint32_t tap = 0; tap < kernel_size; ++tap) {
        if (token < tap) continue;
        uint64_t dyn_idx = (uint64_t)token * coefs_per_token + (side * kernel_size + tap) * groups + group;
        uint64_t base_idx = (uint64_t)(side * kernel_size + tap) * hidden_size + channel;
        uint64_t input_idx = (uint64_t)(token - tap) * hidden_size + channel;
        sum += (base[base_idx] + bf16_to_f32(dyn[dyn_idx])) * bf16_to_f32(x[input_idx]);
    }
    out[idx] = f32_to_bf16(sum);
}

// 4a. SiLU * up elementwise (BF16)
__global__ void dflash2_silu_mul_bf16_kernel(uint16_t *gate, const uint16_t *up, uint32_t total) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float g = bf16_to_f32(gate[idx]);
    float u = bf16_to_f32(up[idx]);
    gate[idx] = f32_to_bf16((g / (1.0f + expf(-g))) * u);
}

// 4b. SiLU * up fused (BF16)
__global__ void dflash2_silu_mul_fused_bf16_kernel(const uint16_t *__restrict__ gate_up,
                                                   uint16_t *__restrict__ out,
                                                   int64_t T, int64_t I) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * I) return;
    const int64_t t = idx / I;
    const int64_t c = idx % I;
    const uint16_t *row = gate_up + t * (2 * I);
    const float g = bf16_to_f32(row[c]);
    const float u = bf16_to_f32(row[I + c]);
    out[idx] = f32_to_bf16((g / (1.0f + expf(-g))) * u);
}

// 4c. Split fused BF16 rows
__global__ void dflash2_split_rows2_bf16_kernel(const uint16_t *__restrict__ src,
                                                uint16_t *__restrict__ dst0,
                                                uint16_t *__restrict__ dst1,
                                                int64_t T, int64_t w0, int64_t w1) {
    const int64_t stride = w0 + w1;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * stride) return;
    const int64_t t = idx / stride;
    const int64_t c = idx % stride;
    const uint16_t v = src[idx];
    if (c < w0) dst0[t * w0 + c] = v;
    else dst1[t * w1 + (c - w0)] = v;
}

__global__ void dflash2_split_rows3_bf16_kernel(const uint16_t *__restrict__ src,
                                                uint16_t *__restrict__ dst0,
                                                uint16_t *__restrict__ dst1,
                                                uint16_t *__restrict__ dst2,
                                                int64_t T, int64_t w0, int64_t w1, int64_t w2) {
    const int64_t stride = w0 + w1 + w2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * stride) return;
    const int64_t t = idx / stride;
    const int64_t c = idx % stride;
    const uint16_t v = src[idx];
    if (c < w0) dst0[t * w0 + c] = v;
    else if (c < w0 + w1) dst1[t * w1 + (c - w0)] = v;
    else dst2[t * w2 + (c - w0 - w1)] = v;
}

// 5. Sliding-window attention (BF16 I/O, F32 math)
__global__ void dflash2_noncausal_attention_bf16_kernel(
    const uint16_t *__restrict__ q,
    const uint16_t *__restrict__ injected_k,
    const uint16_t *__restrict__ injected_v,
    const uint16_t *__restrict__ block_k,
    const uint16_t *__restrict__ block_v,
    uint16_t *__restrict__ out,
    uint32_t current_pos,
    uint32_t history_length,
    uint32_t block_count,
    uint32_t sliding_window,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    float scale,
    uint32_t history_capacity,
    bool is_causal) {

    const uint32_t tok = blockIdx.x;
    const uint32_t h = blockIdx.y;
    if (tok >= block_count || h >= num_q_heads) return;

    const uint32_t kv_h = h / (num_q_heads / num_kv_heads);
    const uint32_t q_dim = num_q_heads * head_dim;
    const uint32_t kv_dim = num_kv_heads * head_dim;
    const uint32_t query_pos = current_pos + tok;

    const uint32_t history_start = (current_pos + 1U > sliding_window) ? (current_pos + 1U - sliding_window) : 0U;
    const uint32_t history_count = (history_length > history_start) ? (history_length - history_start) : 0U;
    const uint32_t total_k = history_count + block_count;

    const uint2 *q_vec = reinterpret_cast<const uint2 *>(q + (uint64_t)tok * q_dim + (uint64_t)h * head_dim);
    const uint32_t num_vec = head_dim / 4U;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t wave = threadIdx.x >> 5U;
    const uint32_t waves = blockDim.x >> 5U;

    extern __shared__ float smem_scores[];  // [total_k]
    __shared__ float smem_reduce[256];

    for (uint32_t local = wave; local < history_count; local += waves) {
        const uint32_t position = history_start + local;
        const uint2 *key = reinterpret_cast<const uint2 *>(
            injected_k + (uint64_t)(position % history_capacity) * kv_dim + (uint64_t)kv_h * head_dim);
        float dot = 0.0f;
        for (uint32_t d = lane; d < num_vec; d += 32U) {
            const uint2 kv = key[d];
            const uint2 qv = q_vec[d];
            dot += bf16_to_f32((uint16_t)(qv.x & 0xffffu)) * bf16_to_f32((uint16_t)(kv.x & 0xffffu))
                 + bf16_to_f32((uint16_t)(qv.x >> 16))      * bf16_to_f32((uint16_t)(kv.x >> 16))
                 + bf16_to_f32((uint16_t)(qv.y & 0xffffu)) * bf16_to_f32((uint16_t)(kv.y & 0xffffu))
                 + bf16_to_f32((uint16_t)(qv.y >> 16))      * bf16_to_f32((uint16_t)(kv.y >> 16));
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor(dot, offset);
        }
        if (lane == 0) {
            smem_scores[local] = (query_pos >= position && query_pos - position < sliding_window) ? (dot * scale) : -1e20f;
        }
    }

    for (uint32_t p = wave; p < block_count; p += waves) {
        const uint2 *key = reinterpret_cast<const uint2 *>(
            block_k + (uint64_t)p * kv_dim + (uint64_t)kv_h * head_dim);
        float dot = 0.0f;
        for (uint32_t d = lane; d < num_vec; d += 32U) {
            const uint2 kv = key[d];
            const uint2 qv = q_vec[d];
            dot += bf16_to_f32((uint16_t)(qv.x & 0xffffu)) * bf16_to_f32((uint16_t)(kv.x & 0xffffu))
                 + bf16_to_f32((uint16_t)(qv.x >> 16))      * bf16_to_f32((uint16_t)(kv.x >> 16))
                 + bf16_to_f32((uint16_t)(qv.y & 0xffffu)) * bf16_to_f32((uint16_t)(kv.y & 0xffffu))
                 + bf16_to_f32((uint16_t)(qv.y >> 16))      * bf16_to_f32((uint16_t)(kv.y >> 16));
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor(dot, offset);
        }
        if (lane == 0) {
            const uint32_t key_pos = current_pos + p;
            const uint32_t dist = (query_pos > key_pos) ? (query_pos - key_pos) : (key_pos - query_pos);
            const bool allow = (!is_causal || p <= tok) && (dist < sliding_window);
            smem_scores[history_count + p] = allow ? (dot * scale) : -1e20f;
        }
    }
    __syncthreads();

    float m = -1e20f;
    for (uint32_t p = threadIdx.x; p < total_k; p += blockDim.x) {
        m = fmaxf(m, smem_scores[p]);
    }
    smem_reduce[threadIdx.x] = m;
    __syncthreads();

    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem_reduce[threadIdx.x] = fmaxf(smem_reduce[threadIdx.x], smem_reduce[threadIdx.x + s]);
        __syncthreads();
    }
    float max_score = smem_reduce[0];
    __syncthreads();

    float sum_exp = 0.0f;
    for (uint32_t p = threadIdx.x; p < total_k; p += blockDim.x) {
        float e = expf(smem_scores[p] - max_score);
        smem_scores[p] = e;
        sum_exp += e;
    }
    smem_reduce[threadIdx.x] = sum_exp;
    __syncthreads();

    for (uint32_t s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem_reduce[threadIdx.x] += smem_reduce[threadIdx.x + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / (smem_reduce[0] + 1e-9f);
    __syncthreads();

    for (uint32_t p = threadIdx.x; p < total_k; p += blockDim.x) {
        smem_scores[p] *= inv_sum;
    }
    __syncthreads();

    uint16_t *out_head = out + (uint64_t)tok * q_dim + (uint64_t)h * head_dim;
    const uint32_t grp = threadIdx.x >> 7U;
    const uint32_t d = threadIdx.x & 127U;
    float acc = 0.0f;
    if (d < head_dim) {
        for (uint32_t local = grp; local < history_count; local += 2U) {
            const uint32_t position = history_start + local;
            const uint16_t *val = injected_v + (uint64_t)(position % history_capacity) * kv_dim + (uint64_t)kv_h * head_dim;
            acc += smem_scores[local] * bf16_to_f32(val[d]);
        }
        if (grp == 0) {
            for (uint32_t p = 0; p < block_count; ++p) {
                const uint16_t *val = block_v + (uint64_t)p * kv_dim + (uint64_t)kv_h * head_dim;
                acc += smem_scores[history_count + p] * bf16_to_f32(val[d]);
            }
        } else {
            smem_reduce[d] = acc;
        }
    }
    __syncthreads();
    if (grp == 0 && d < head_dim) {
        out_head[d] = f32_to_bf16(acc + smem_reduce[d]);
    }
}

// 6. RoPE and RMSNorm for Q and K (BF16 I/O, F32 math)
__global__ void dflash2_qk_norm_rope_bf16_kernel(
    uint16_t *q, uint16_t *k, const float *q_norm, const float *k_norm,
    int64_t num_tokens, int64_t num_q_heads, int64_t num_kv_heads,
    int64_t head_dim, int64_t position, float rope_theta, float eps) {

    int64_t tok = blockIdx.x;
    if (tok >= num_tokens) return;
    int64_t pos = position + tok;

    int64_t q_stride = num_q_heads * head_dim;
    uint16_t *q_tok = q + tok * q_stride;
    for (int64_t h = threadIdx.y; h < num_q_heads; h += blockDim.y) {
        uint16_t *qh = q_tok + h * head_dim;
        float ss = 0.0f;
        for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float v = bf16_to_f32(qh[d]);
            ss += v * v;
        }
        for (int offset = 16; offset > 0; offset >>= 1) ss += __shfl_xor(ss, offset);
        const float inv = __shfl(threadIdx.x == 0 ? (1.0f / sqrtf(ss / (float)head_dim + eps)) : 0.0f, 0);
        for (int64_t d = threadIdx.x; d < head_dim / 2; d += blockDim.x) {
            float v0 = bf16_to_f32(qh[d]) * inv * (q_norm ? q_norm[d] : 1.0f);
            float v1 = bf16_to_f32(qh[d + head_dim / 2]) * inv * (q_norm ? q_norm[d + head_dim / 2] : 1.0f);
            float freq = 1.0f / powf(rope_theta, (float)(2 * d) / (float)head_dim);
            float angle = (float)pos * freq;
            float cos_a = cosf(angle), sin_a = sinf(angle);
            qh[d] = f32_to_bf16(v0 * cos_a - v1 * sin_a);
            qh[d + head_dim / 2] = f32_to_bf16(v1 * cos_a + v0 * sin_a);
        }
    }

    int64_t kv_stride = num_kv_heads * head_dim;
    uint16_t *k_tok = k + tok * kv_stride;
    for (int64_t h = threadIdx.y; h < num_kv_heads; h += blockDim.y) {
        uint16_t *kh = k_tok + h * head_dim;
        float ss = 0.0f;
        for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float v = bf16_to_f32(kh[d]);
            ss += v * v;
        }
        for (int offset = 16; offset > 0; offset >>= 1) ss += __shfl_xor(ss, offset);
        const float inv = __shfl(threadIdx.x == 0 ? (1.0f / sqrtf(ss / (float)head_dim + eps)) : 0.0f, 0);
        for (int64_t d = threadIdx.x; d < head_dim / 2; d += blockDim.x) {
            float v0 = bf16_to_f32(kh[d]) * inv * (k_norm ? k_norm[d] : 1.0f);
            float v1 = bf16_to_f32(kh[d + head_dim / 2]) * inv * (k_norm ? k_norm[d + head_dim / 2] : 1.0f);
            float freq = 1.0f / powf(rope_theta, (float)(2 * d) / (float)head_dim);
            float angle = (float)pos * freq;
            float cos_a = cosf(angle), sin_a = sinf(angle);
            kh[d] = f32_to_bf16(v0 * cos_a - v1 * sin_a);
            kh[d + head_dim / 2] = f32_to_bf16(v1 * cos_a + v0 * sin_a);
        }
    }
}

// 7. Top-K logit extraction (fallback)
__global__ void dflash2_topk_kernel(
    const float *__restrict__ logits,
    int64_t vocab_size,
    int64_t k,
    float *__restrict__ out_values,
    int32_t *__restrict__ out_indices) {

    int64_t row = blockIdx.x;
    const float *rlogits = logits + row * vocab_size;
    float *rvals = out_values + row * k;
    int32_t *rixs = out_indices + row * k;

    constexpr int kMaxK = 32;
    float local_v[kMaxK];
    int32_t local_ix[kMaxK];
    for (int i = 0; i < k; ++i) {
        local_v[i] = -FLT_MAX;
        local_ix[i] = -1;
    }

    for (int64_t i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float val = rlogits[i];
        if (val > local_v[k - 1]) {
            local_v[k - 1] = val;
            local_ix[k - 1] = (int32_t)i;
            for (int p = k - 1; p > 0; --p) {
                if (local_v[p] > local_v[p - 1]) {
                    float tv = local_v[p]; local_v[p] = local_v[p - 1]; local_v[p - 1] = tv;
                    int32_t ti = local_ix[p]; local_ix[p] = local_ix[p - 1]; local_ix[p - 1] = ti;
                } else break;
            }
        }
    }

    __shared__ float s_v[256 * kMaxK];
    __shared__ int32_t s_ix[256 * kMaxK];
    for (int i = 0; i < k; ++i) {
        s_v[threadIdx.x * k + i] = local_v[i];
        s_ix[threadIdx.x * k + i] = local_ix[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float final_v[kMaxK];
        int32_t final_ix[kMaxK];
        for (int i = 0; i < k; ++i) {
            final_v[i] = -FLT_MAX;
            final_ix[i] = -1;
        }
        for (uint32_t t = 0; t < blockDim.x; ++t) {
            for (int i = 0; i < k; ++i) {
                float val = s_v[t * k + i];
                int32_t idx = s_ix[t * k + i];
                if (val > final_v[k - 1]) {
                    final_v[k - 1] = val;
                    final_ix[k - 1] = idx;
                    for (int p = k - 1; p > 0; --p) {
                        if (final_v[p] > final_v[p - 1]) {
                            float tv = final_v[p]; final_v[p] = final_v[p - 1]; final_v[p - 1] = tv;
                            int32_t ti = final_ix[p]; final_ix[p] = final_ix[p - 1]; final_ix[p - 1] = ti;
                        } else break;
                    }
                }
            }
        }
        for (int i = 0; i < k; ++i) {
            rvals[i] = final_v[i];
            rixs[i] = final_ix[i];
        }
    }
}

// 8. Candidate selector Viterbi greedy walk (BF16 gate & codebooks) + top-1 prob & margin
__global__ void dflash2_selector_walk_bf16_kernel(
    const float *__restrict__ unary,
    const int32_t *__restrict__ cands,
    const uint16_t *__restrict__ gate,
    const uint16_t *__restrict__ pred_cb,
    const uint16_t *__restrict__ succ_cb,
    int32_t anchor,
    int32_t *__restrict__ out,
    float *__restrict__ out_probs,
    float *__restrict__ out_margins,
    int64_t rows,
    int64_t k,
    int64_t rank) {

    extern __shared__ float smem[];
    float *a_g = smem;            // [rank]
    float *scores = smem + rank;  // [k]
    __shared__ int32_t s_pred;

    const int t = threadIdx.x;
    const int warp = t / 32, lane = t % 32;

    if (t == 0) s_pred = anchor;
    __syncthreads();

    for (int i = 0; i < rows; ++i) {
        int32_t pred = s_pred;
        const uint16_t *a_row = pred_cb + (int64_t)pred * rank;
        const uint16_t *g_row = gate + (int64_t)i * rank;
        for (int r = t; r < rank; r += blockDim.x) {
            a_g[r] = bf16_to_f32(a_row[r]) * bf16_to_f32(g_row[r]);
        }
        __syncthreads();

        const int32_t *c_row = cands + (int64_t)i * k;
        const float *u_row = unary + (int64_t)i * k;

        for (int c = warp; c < k; c += blockDim.x / 32) {
            const uint16_t *b_row = succ_cb + (int64_t)c_row[c] * rank;
            float dot = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                dot += a_g[r] * bf16_to_f32(b_row[r]);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor(dot, offset);
            }
            if (lane == 0) scores[c] = u_row[c] + dot;
        }
        __syncthreads();

        if (t == 0) {
            int best = 0;
            float best_score = scores[0];
            float second_score = -FLT_MAX;
            for (int c = 1; c < k; ++c) {
                const float sc = scores[c];
                if (sc > best_score) {
                    second_score = best_score;
                    best_score = sc;
                    best = c;
                } else if (sc > second_score) {
                    second_score = sc;
                }
            }
            s_pred = c_row[best];
            out[i] = s_pred;
            if (out_probs) {
                float sum_exp = 0.0f;
                for (int c = 0; c < k; ++c) {
                    sum_exp += expf(scores[c] - best_score);
                }
                out_probs[i] = 1.0f / (sum_exp + 1e-9f);
            }
            if (out_margins) {
                out_margins[i] = (k > 1 && second_score > -1e30f) ? (best_score - second_score) : 100.0f;
            }
        }
        __syncthreads();
    }
}

__global__ void dflash2_unpack_cands_kernel(const LogitCand *cands, int64_t rows, int64_t k,
                                            float *out_values, int32_t *out_indices) {
    int64_t r = blockIdx.x;
    int64_t c = threadIdx.x;
    if (r < rows && c < k) {
        const LogitCand lc = cands[r * kLogitCands + c];
        out_values[r * k + c] = lc.v;
        out_indices[r * k + c] = lc.id;
    }
}

}  // namespace

void dflash2_stream_mean_bf16(const void *x, uint16_t *out, int64_t T, int64_t d,
                              int64_t n_taps, int64_t layer_slot, Act act,
                              hipStream_t stream) {
    dim3 block(256);
    dim3 grid((unsigned)((d + 255) / 256), (unsigned)T);
    dflash2_stream_mean_bf16_kernel<<<grid, block, 0, stream>>>(x, out, T, d, n_taps, layer_slot, act);
}

void dflash2_copy_hc_mixed_bf16(const void *u, uint16_t *out, int64_t T, int64_t d,
                                int64_t n_taps, int64_t layer_slot, Act act,
                                hipStream_t stream) {
    dim3 block(256);
    dim3 grid((unsigned)((d + 255) / 256), (unsigned)T);
    dflash2_copy_hc_mixed_bf16_kernel<<<grid, block, 0, stream>>>(u, out, T, d, n_taps, layer_slot, act);
}

void dflash2_kv_ring_store_bf16(const uint16_t *k_src, const uint16_t *v_src,
                                uint16_t *k_ring, uint16_t *v_ring,
                                int64_t chunk, int64_t chunk_pos,
                                int64_t history_capacity, int64_t kv_width,
                                hipStream_t stream) {
    const int64_t total = chunk * kv_width;
    const unsigned blocks = (unsigned)((total + 255) / 256);
    dflash2_kv_ring_store_bf16_kernel<<<blocks, 256, 0, stream>>>(
        k_src, v_src, k_ring, v_ring, chunk, chunk_pos, history_capacity, kv_width);
}

void dflash2_rmsnorm(const void *x, const float *w, void *out, int64_t rows,
                     int64_t d, float eps, Act act, hipStream_t stream) {
    dim3 grid((unsigned)rows);
    dim3 block(256);
    if (act == Act::F32) {
        dflash2_rmsnorm_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float *>(x), w, static_cast<float *>(out), d, eps);
    } else {
        dflash2_rmsnorm_kernel<uint16_t><<<grid, block, 0, stream>>>(
            static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(out), d, eps);
    }
}

void dflash2_dynconv_bf16(const uint16_t *x, const uint16_t *dyn, const float *base,
                          uint16_t *out, int64_t num_tokens, int64_t hidden_size,
                          int64_t kernel_size, int64_t group_size, int64_t side,
                          hipStream_t stream) {
    uint64_t total = (uint64_t)num_tokens * hidden_size;
    uint32_t blocks = (uint32_t)((total + 255U) / 256U);
    dflash2_dynconv_bf16_kernel<<<blocks, 256, 0, stream>>>(
        x, dyn, base, out, (uint32_t)num_tokens, (uint32_t)hidden_size,
        (uint32_t)kernel_size, (uint32_t)group_size, (uint32_t)side);
}

void dflash2_silu_mul_bf16(uint16_t *gate, const uint16_t *up, int64_t total_elements,
                           hipStream_t stream) {
    uint32_t blocks = (uint32_t)((total_elements + 255U) / 256U);
    dflash2_silu_mul_bf16_kernel<<<blocks, 256, 0, stream>>>(gate, up, (uint32_t)total_elements);
}

void dflash2_silu_mul_fused_bf16(const uint16_t *gate_up, uint16_t *out, int64_t T, int64_t I,
                                 hipStream_t stream) {
    const int64_t total = T * I;
    const unsigned blocks = (unsigned)((total + 255) / 256);
    dflash2_silu_mul_fused_bf16_kernel<<<blocks, 256, 0, stream>>>(gate_up, out, T, I);
}

void dflash2_split_rows2_bf16(const uint16_t *src, uint16_t *dst0, uint16_t *dst1,
                              int64_t T, int64_t w0, int64_t w1, hipStream_t stream) {
    const int64_t total = T * (w0 + w1);
    const unsigned blocks = (unsigned)((total + 255) / 256);
    dflash2_split_rows2_bf16_kernel<<<blocks, 256, 0, stream>>>(src, dst0, dst1, T, w0, w1);
}

void dflash2_split_rows3_bf16(const uint16_t *src, uint16_t *dst0, uint16_t *dst1, uint16_t *dst2,
                              int64_t T, int64_t w0, int64_t w1, int64_t w2, hipStream_t stream) {
    const int64_t total = T * (w0 + w1 + w2);
    const unsigned blocks = (unsigned)((total + 255) / 256);
    dflash2_split_rows3_bf16_kernel<<<blocks, 256, 0, stream>>>(src, dst0, dst1, dst2, T, w0, w1, w2);
}

void dflash2_noncausal_attention_bf16(
    const uint16_t *q, const uint16_t *injected_k, const uint16_t *injected_v,
    const uint16_t *block_k, const uint16_t *block_v, uint16_t *out,
    int64_t current_pos, int64_t history_length, int64_t block_count,
    int64_t sliding_window, int64_t num_q_heads, int64_t num_kv_heads,
    int64_t head_dim, float scale, int64_t history_capacity, bool is_causal,
    hipStream_t stream) {

    uint32_t history_start = (current_pos + 1U > sliding_window) ? (uint32_t)(current_pos + 1U - sliding_window) : 0U;
    uint32_t history_count = (history_length > history_start) ? (uint32_t)(history_length - history_start) : 0U;
    size_t smem_bytes = (history_count + block_count) * sizeof(float);

    dim3 grid((unsigned)block_count, (unsigned)num_q_heads);
    dflash2_noncausal_attention_bf16_kernel<<<grid, 256, smem_bytes, stream>>>(
        q, injected_k, injected_v, block_k, block_v, out,
        (uint32_t)current_pos, (uint32_t)history_length, (uint32_t)block_count,
        (uint32_t)sliding_window, (uint32_t)num_q_heads, (uint32_t)num_kv_heads,
        (uint32_t)head_dim, scale, (uint32_t)history_capacity, is_causal);
}

void dflash2_qk_norm_rope_bf16(uint16_t *q, uint16_t *k, const float *q_norm,
                               const float *k_norm, int64_t num_tokens,
                               int64_t num_q_heads, int64_t num_kv_heads,
                               int64_t head_dim, int64_t position,
                               float rope_theta, float eps, hipStream_t stream) {
    dim3 grid((unsigned)num_tokens);
    dim3 block(32, 8);
    dflash2_qk_norm_rope_bf16_kernel<<<grid, block, 0, stream>>>(
        q, k, q_norm, k_norm, num_tokens, num_q_heads, num_kv_heads,
        head_dim, position, rope_theta, eps);
}

void dflash2_topk(const float *logits, int64_t rows, int64_t vocab_size,
                  int64_t k, float *out_values, int32_t *out_indices,
                  hipStream_t stream) {
    dim3 grid((unsigned)rows), block(256);
    dflash2_topk_kernel<<<grid, block, 0, stream>>>(logits, vocab_size, k, out_values, out_indices);
}

void dflash2_selector_walk_bf16(
    const float *unary_scores, const int32_t *cands, const uint16_t *gate,
    const uint16_t *pred_cb_bf16, const uint16_t *succ_cb_bf16,
    int32_t anchor_token, int32_t *out_tokens, float *out_probs,
    float *out_margins, int64_t rows, int64_t k, int64_t rank, hipStream_t stream) {
    size_t smem = (rank + k) * sizeof(float);
    dflash2_selector_walk_bf16_kernel<<<1, 256, smem, stream>>>(
        unary_scores, cands, gate, pred_cb_bf16, succ_cb_bf16,
        anchor_token, out_tokens, out_probs, out_margins, rows, k, rank);
}

void dflash2_unpack_cands(const LogitCand *cands, int64_t rows, int64_t k,
                          float *out_values, int32_t *out_indices, hipStream_t stream) {
    dflash2_unpack_cands_kernel<<<(unsigned)rows, (unsigned)k, 0, stream>>>(cands, rows, k, out_values, out_indices);
}

}  // namespace faf::kernels
