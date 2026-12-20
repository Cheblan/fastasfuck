#include "kernels/attention_mqa.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/kv8_math.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"

#include <cfloat>

namespace strix::kernels {

namespace {

constexpr int kDsaSplits = 8;

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_attention_kernel(const T *__restrict__ q, const T *__restrict__ k_cache, const T *__restrict__ v_cache,
                              const int32_t *__restrict__ topk_idx, T *__restrict__ out, int64_t T_len, int64_t pos0,
                              int64_t Hq, int64_t D, int64_t topk, float scale,
                              const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
    // 1 Wave32 per (t, h), D = 256 -> lane owns 8 contiguous dims [lane*8 .. lane*8+7] for coalesced uint4 loads!
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (h >= Hq || t >= T_len) return;

    const T *q_ptr = q + (t * Hq + h) * D + lane * 8;
    float q_reg[8];
    float acc[8];
    if constexpr (sizeof(T) == 2) {
        const uint4 q4 = *reinterpret_cast<const uint4 *>(q_ptr);
        const uint32_t w4[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q_reg[j * 2 + 0] = __uint_as_float(w4[j] << 16);
            q_reg[j * 2 + 1] = __uint_as_float(w4[j] & 0xFFFF0000u);
        }
    } else {
        const float4 f0 = *reinterpret_cast<const float4 *>(q_ptr);
        const float4 f1 = *reinterpret_cast<const float4 *>(q_ptr + 4);
        q_reg[0] = f0.x; q_reg[1] = f0.y; q_reg[2] = f0.z; q_reg[3] = f0.w;
        q_reg[4] = f1.x; q_reg[5] = f1.y; q_reg[6] = f1.z; q_reg[7] = f1.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    const int64_t p = pos0 + t;
    const bool sparse = (topk_idx != nullptr) && (p + 1 > topk);
    const int64_t n_keys = sparse ? topk : (p + 1);
    const int32_t *idx_row = sparse ? (topk_idx + t * topk) : nullptr;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int64_t j = 0; j < n_keys; ++j) {
        const int64_t s = sparse ? static_cast<int64_t>(idx_row[j]) : j;
        if (s < 0 || s > p) continue;
        const int64_t row_off = block_table
            ? (static_cast<int64_t>(block_table[s >> 8]) * page_stride_elems + (s & 255) * D)
            : (s * D);
        const T *k_ptr = k_cache + row_off + lane * 8;
        const T *v_ptr = v_cache + row_off + lane * 8;

        float dot = 0.0f;
        float v_reg[8];
        if constexpr (sizeof(T) == 2) {
            const uint4 k4 = *reinterpret_cast<const uint4 *>(k_ptr);
            const uint4 v4 = *reinterpret_cast<const uint4 *>(v_ptr);
            const uint32_t kw[4] = {k4.x, k4.y, k4.z, k4.w};
            const uint32_t vw[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot += q_reg[i * 2 + 0] * __uint_as_float(kw[i] << 16);
                dot += q_reg[i * 2 + 1] * __uint_as_float(kw[i] & 0xFFFF0000u);
                v_reg[i * 2 + 0] = __uint_as_float(vw[i] << 16);
                v_reg[i * 2 + 1] = __uint_as_float(vw[i] & 0xFFFF0000u);
            }
        } else {
            const float4 kf0 = *reinterpret_cast<const float4 *>(k_ptr);
            const float4 kf1 = *reinterpret_cast<const float4 *>(k_ptr + 4);
            const float4 vf0 = *reinterpret_cast<const float4 *>(v_ptr);
            const float4 vf1 = *reinterpret_cast<const float4 *>(v_ptr + 4);
            dot += q_reg[0] * kf0.x + q_reg[1] * kf0.y + q_reg[2] * kf0.z + q_reg[3] * kf0.w +
                   q_reg[4] * kf1.x + q_reg[5] * kf1.y + q_reg[6] * kf1.z + q_reg[7] * kf1.w;
            v_reg[0] = vf0.x; v_reg[1] = vf0.y; v_reg[2] = vf0.z; v_reg[3] = vf0.w;
            v_reg[4] = vf1.x; v_reg[5] = vf1.y; v_reg[6] = vf1.z; v_reg[7] = vf1.w;
        }
        dot = __shfl(wave32_sum(dot) * scale, 0, 32);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float pv = expf(dot - m_new);
        l_i = l_i * alpha + pv;
        m_i = m_new;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + pv * v_reg[i];
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    T *out_ptr = out + (t * Hq + h) * D + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        store(out_ptr, i, acc[i] * inv_l);
    }
}

__launch_bounds__(64) __global__
void dsa_mqa_prefill_wmma_kernel(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k_cache,
                                 const uint16_t *__restrict__ v_cache, const int32_t *__restrict__ topk_idx,
                                 uint16_t *__restrict__ out, int64_t T_len, int64_t pos0, int64_t topk,
                                 float scale, const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    constexpr int Bc = 32;
    constexpr int Hq = 16;
    constexpr int D = 256;

    alignas(16) __shared__ uint16_t s_Q[Hq][D];
    alignas(16) __shared__ union {
        alignas(16) uint16_t K[Bc][264];
        alignas(16) uint16_t Vt[D][40];
    } u_kv;
    alignas(16) __shared__ uint16_t s_P[Hq][32];
    __shared__ int32_t s_key_idx[Bc];
    __shared__ float s_m_wave[2][Hq];
    __shared__ float s_l_wave[2][Hq];
    __shared__ float s_m[Hq];
    __shared__ float s_l[Hq];
    __shared__ float s_rescale[Hq];

    // Load Q[t, 0..15, 0..255] coalesced (512 uint4s / 64 threads = 8 uint4s per thread)
    const uint4 *q_src = reinterpret_cast<const uint4 *>(q + t * (Hq * D));
    uint4 *q_dst = reinterpret_cast<uint4 *>(&s_Q[0][0]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_dst[tid + i * 64] = q_src[tid + i * 64];
    }
    if (tid < Hq) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
        s_rescale[tid] = 1.0f;
    }

    wmma_f32x8 O_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int v = 0; v < 8; ++v) O_acc[i][v] = 0.0f;
    }

    const int64_t pos = pos0 + t;
    const bool dense = (topk_idx == nullptr) || (pos < topk);
    const int64_t total_keys = dense ? (pos + 1) : topk;
    const int32_t *t_topk = dense ? nullptr : (topk_idx + t * topk);
    lds_barrier();

    for (int64_t j0 = 0; j0 < total_keys; j0 += Bc) {
        if (tid < Bc) {
            const int64_t idx = j0 + tid;
            int32_t k_pos = -1;
            if (idx < total_keys) {
                const int32_t raw = dense ? static_cast<int32_t>(idx) : t_topk[idx];
                if (raw >= 0 && static_cast<int64_t>(raw) <= pos) {
                    k_pos = block_table ? ((block_table[raw >> 8] << 8) | (raw & 255)) : raw;
                }
            }
            s_key_idx[tid] = k_pos;
        }
        lds_barrier();

        // 1. Load K[32, 256] into u_kv.K[32][264] (each wave loads 16 keys)
        for (int j_off = 0; j_off < 16; ++j_off) {
            const int j = wid * 16 + j_off;
            const int32_t k_pos = s_key_idx[j];
            uint4 val = {0, 0, 0, 0};
            if (k_pos >= 0) {
                const int64_t row_off = block_table
                    ? (static_cast<int64_t>(k_pos >> 8) * page_stride_elems + static_cast<int64_t>(k_pos & 255) * D)
                    : (static_cast<int64_t>(k_pos) * D);
                val = *reinterpret_cast<const uint4 *>(k_cache + row_off + lane * 8);
            }
            *reinterpret_cast<uint4 *>(&u_kv.K[j][lane * 8]) = val;
        }
        lds_barrier();

        // 2. S_tile = Q @ K^T via WMMA (wave `wid` handles key sub-tile `c = wid`, 16 keys)
        wmma_f32x8 S_acc = {};
#pragma unroll
        for (int k = 0; k < D; k += 16) {
            const wmma_bf16x16 a = wmma_load_rows_a16(&s_Q[0][k], D);
            const wmma_bf16x16 b = wmma_load_rows_a16(&u_kv.K[wid * 16][k], 264);
            S_acc = wmma_bf16(a, b, S_acc);
        }

        const int j_local = wid * 16 + (lane & 15);
        const bool key_valid = (s_key_idx[j_local] >= 0);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            float sc = key_valid ? (S_acc[v] * scale) : -FLT_MAX;
            S_acc[v] = sc;
            float mx = sc;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            }
            if ((lane & 15) == 0) {
                s_m_wave[wid][2 * v + (lane >> 4)] = mx;
            }
        }
        lds_barrier();

        if (tid < Hq) {
            const float m_old = s_m[tid];
            const float m_new = fmaxf(m_old, fmaxf(s_m_wave[0][tid], s_m_wave[1][tid]));
            s_rescale[tid] = (m_old > -1e30f && m_new > -1e30f) ? expf(m_old - m_new) : 0.0f;
            s_m[tid] = m_new;
        }
        lds_barrier();

#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = 2 * v + (lane >> 4);
            const float m_new = s_m[row];
            const float p = (key_valid && m_new > -1e30f) ? expf(S_acc[v] - m_new) : 0.0f;
            s_P[row][j_local] = f32_to_bf16_bits(p);
            float sm = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sm += __shfl_xor(sm, off, 32);
            }
            if ((lane & 15) == 0) {
                s_l_wave[wid][row] = sm;
            }
        }
        lds_barrier();

        if (tid < Hq) {
            s_l[tid] = s_l[tid] * s_rescale[tid] + (s_l_wave[0][tid] + s_l_wave[1][tid]);
        }

        // 4. Load V[32, 256] transposed into u_kv.Vt[256][40] with 0 LDS bank conflicts via 4x4 warp-butterfly
        const int k4 = lane & 3;
        const int j4 = (lane >> 2) & 3;
        const int half = lane >> 4;
        const int j_base = wid * 16 + j4 * 4;
        const int32_t k_pos = s_key_idx[j_base + k4];
        for (int d_iter = 0; d_iter < 16; ++d_iter) {
            const int d0 = d_iter * 16 + half * 8;
            uint4 val = {0, 0, 0, 0};
            if (k_pos >= 0) {
                const int64_t row_off = block_table
                    ? (static_cast<int64_t>(k_pos >> 8) * page_stride_elems +
                       static_cast<int64_t>(k_pos & 255) * D)
                    : (static_cast<int64_t>(k_pos) * D);
                val = *reinterpret_cast<const uint4 *>(v_cache + row_off + d0);
            }
            const uint32_t p0 = (k4 & 1) ? val.x : val.y;
            const uint32_t p1 = (k4 & 1) ? val.z : val.w;
            const uint32_t r0 = __shfl_xor(p0, 1, 32);
            const uint32_t r1 = __shfl_xor(p1, 1, 32);
            const uint32_t q_lo0 = (k4 & 1) ? r0 : val.x;
            const uint32_t q_lo1 = (k4 & 1) ? val.y : r0;
            const uint32_t q_hi0 = (k4 & 1) ? r1 : val.z;
            const uint32_t q_hi1 = (k4 & 1) ? val.w : r1;
            const uint32_t s0 = __shfl_xor((k4 & 2) ? q_lo0 : q_hi0, 2, 32);
            const uint32_t s1 = __shfl_xor((k4 & 2) ? q_lo1 : q_hi1, 2, 32);
            const uint32_t k0w = (k4 & 2) ? s0    : q_lo0;
            const uint32_t k1w = (k4 & 2) ? s1    : q_lo1;
            const uint32_t k2w = (k4 & 2) ? q_hi0 : s0;
            const uint32_t k3w = (k4 & 2) ? q_hi1 : s1;
            const uint2 row_even = make_uint2((k0w & 0xFFFFu) | (k1w << 16), (k2w & 0xFFFFu) | (k3w << 16));
            const uint2 row_odd  = make_uint2((k0w >> 16) | (k1w & 0xFFFF0000u), (k2w >> 16) | (k3w & 0xFFFF0000u));
            const int d_row = d0 + k4 * 2;
            *reinterpret_cast<uint2 *>(&u_kv.Vt[d_row + 0][j_base]) = row_even;
            *reinterpret_cast<uint2 *>(&u_kv.Vt[d_row + 1][j_base]) = row_odd;
        }
        lds_barrier();

        // 5. O_acc = rescale * O_acc + P @ V via WMMA (each wave handles 8 D-tiles, ds_read_b128)
#pragma unroll
        for (int dt_i = 0; dt_i < 8; ++dt_i) {
            const int d_tile = wid * 8 + dt_i;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                O_acc[dt_i][v] *= s_rescale[wmma_c_row(v)];
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const wmma_bf16x16 a = wmma_load_rows_a16(&s_P[0][c * 16], 32);
                const wmma_bf16x16 b = wmma_load_rows_a16(&u_kv.Vt[d_tile * 16][c * 16], 40);
                O_acc[dt_i] = wmma_bf16(a, b, O_acc[dt_i]);
            }
        }
        lds_barrier();
    }

#pragma unroll
    for (int dt_i = 0; dt_i < 8; ++dt_i) {
        const int col = (wid * 8 + dt_i) * 16 + (lane & 15);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = wmma_c_row(v);
            const float denom = s_l[row];
            const float val = (denom > 0.0f) ? (O_acc[dt_i][v] / denom) : 0.0f;
            out[(t * Hq + row) * D + col] = f32_to_bf16_bits(val);
        }
    }
}

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_split_kernel(const T *__restrict__ q, const T *__restrict__ k_cache, const T *__restrict__ v_cache,
                          const int32_t *__restrict__ topk_idx, float *__restrict__ split_ws, int64_t T_len,
                          int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale,
                          const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    const int64_t sp = static_cast<int64_t>(blockIdx.z);
    if (h >= Hq || t >= T_len || sp >= kDsaSplits) return;

    const T *q_ptr = q + (t * Hq + h) * D + lane * 8;
    float q_reg[8];
    float acc[8];
    if constexpr (sizeof(T) == 2) {
        const uint4 q4 = *reinterpret_cast<const uint4 *>(q_ptr);
        const uint32_t w4[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q_reg[j * 2 + 0] = __uint_as_float(w4[j] << 16);
            q_reg[j * 2 + 1] = __uint_as_float(w4[j] & 0xFFFF0000u);
        }
    } else {
        const float4 f0 = *reinterpret_cast<const float4 *>(q_ptr);
        const float4 f1 = *reinterpret_cast<const float4 *>(q_ptr + 4);
        q_reg[0] = f0.x; q_reg[1] = f0.y; q_reg[2] = f0.z; q_reg[3] = f0.w;
        q_reg[4] = f1.x; q_reg[5] = f1.y; q_reg[6] = f1.z; q_reg[7] = f1.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    const int64_t p = pos0 + t;
    const bool sparse = (topk_idx != nullptr) && (p + 1 > topk);
    const int64_t n_keys = sparse ? topk : (p + 1);
    const int32_t *idx_row = sparse ? (topk_idx + t * topk) : nullptr;
    const int64_t j0 = (n_keys * sp) / kDsaSplits;
    const int64_t j1 = (n_keys * (sp + 1)) / kDsaSplits;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int64_t j = j0; j < j1; ++j) {
        const int64_t s = sparse ? static_cast<int64_t>(idx_row[j]) : j;
        if (s < 0 || s > p) continue;
        const int64_t row_off = block_table
            ? (static_cast<int64_t>(block_table[s >> 8]) * page_stride_elems + (s & 255) * D)
            : (s * D);
        const T *k_ptr = k_cache + row_off + lane * 8;
        const T *v_ptr = v_cache + row_off + lane * 8;

        float dot = 0.0f;
        float v_reg[8];
        if constexpr (sizeof(T) == 2) {
            const uint4 k4 = *reinterpret_cast<const uint4 *>(k_ptr);
            const uint4 v4 = *reinterpret_cast<const uint4 *>(v_ptr);
            const uint32_t kw[4] = {k4.x, k4.y, k4.z, k4.w};
            const uint32_t vw[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot += q_reg[i * 2 + 0] * __uint_as_float(kw[i] << 16);
                dot += q_reg[i * 2 + 1] * __uint_as_float(kw[i] & 0xFFFF0000u);
                v_reg[i * 2 + 0] = __uint_as_float(vw[i] << 16);
                v_reg[i * 2 + 1] = __uint_as_float(vw[i] & 0xFFFF0000u);
            }
        } else {
            const float4 kf0 = *reinterpret_cast<const float4 *>(k_ptr);
            const float4 kf1 = *reinterpret_cast<const float4 *>(k_ptr + 4);
            const float4 vf0 = *reinterpret_cast<const float4 *>(v_ptr);
            const float4 vf1 = *reinterpret_cast<const float4 *>(v_ptr + 4);
            dot += q_reg[0] * kf0.x + q_reg[1] * kf0.y + q_reg[2] * kf0.z + q_reg[3] * kf0.w +
                   q_reg[4] * kf1.x + q_reg[5] * kf1.y + q_reg[6] * kf1.z + q_reg[7] * kf1.w;
            v_reg[0] = vf0.x; v_reg[1] = vf0.y; v_reg[2] = vf0.z; v_reg[3] = vf0.w;
            v_reg[4] = vf1.x; v_reg[5] = vf1.y; v_reg[6] = vf1.z; v_reg[7] = vf1.w;
        }
        dot = __shfl(wave32_sum(dot) * scale, 0, 32);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float pv = expf(dot - m_new);
        l_i = l_i * alpha + pv;
        m_i = m_new;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + pv * v_reg[i];
        }
    }

    const int64_t slot = ((t * Hq + h) * kDsaSplits + sp) * (2 + D);
    if (lane == 0) {
        split_ws[slot + 0] = m_i;
        split_ws[slot + 1] = l_i;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        split_ws[slot + 2 + lane * 8 + i] = acc[i];
    }
}

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_merge_kernel(const float *__restrict__ split_ws, T *__restrict__ out, int64_t T_len, int64_t Hq,
                          int64_t D) {
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (h >= Hq || t >= T_len) return;

    float m_max = -FLT_MAX;
    const int64_t base = (t * Hq + h) * kDsaSplits * (2 + D);
    for (int sp = 0; sp < kDsaSplits; ++sp) {
        const float l_sp = split_ws[base + sp * (2 + D) + 1];
        if (l_sp > 0.0f) {
            m_max = fmaxf(m_max, split_ws[base + sp * (2 + D) + 0]);
        }
    }

    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int sp = 0; sp < kDsaSplits; ++sp) {
        const int64_t slot = base + sp * (2 + D);
        const float m_sp = split_ws[slot + 0];
        const float l_sp = split_ws[slot + 1];
        if (l_sp <= 0.0f) continue;
        const float w = expf(m_sp - m_max);
        l_sum += w * l_sp;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] += w * split_ws[slot + 2 + lane * 8 + i];
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    T *out_ptr = out + (t * Hq + h) * D + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        store(out_ptr, i, acc[i] * inv_l);
    }
}

template <typename T>
__launch_bounds__(256) __global__
void split_dsa_qkv_and_cache_kernel(const T *__restrict__ qkv, T *__restrict__ q_out, T *__restrict__ k_cache,
                                    T *__restrict__ v_cache, int64_t T_len, int64_t pos0, int64_t q_dim,
                                    int64_t kv_dim, const int32_t *__restrict__ block_table,
                                    int64_t page_stride_elems) {
    const int64_t row_w = q_dim + 2 * kv_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= T_len * row_w) return;
    const int64_t t = idx / row_w;
    const int64_t c = idx - t * row_w;
    if (c < q_dim) {
        q_out[t * q_dim + c] = qkv[idx];
    } else {
        const int64_t p = pos0 + t;
        const int64_t dst_row = block_table
            ? (static_cast<int64_t>(block_table[p >> 8]) * page_stride_elems + (p & 255) * kv_dim)
            : (p * kv_dim);
        if (c < q_dim + kv_dim) {
            k_cache[dst_row + (c - q_dim)] = qkv[idx];
        } else {
            v_cache[dst_row + (c - q_dim - kv_dim)] = qkv[idx];
        }
    }
}

}  // namespace

size_t dsa_mqa_split_workspace_bytes(int64_t max_T, int64_t Hq, int64_t D) {
    return (max_T <= 0) ? 0 : static_cast<size_t>(max_T) * Hq * kDsaSplits * (2 + D) * sizeof(float);
}

void dsa_mqa_attention(const void *q, const void *k_cache, const void *v_cache, const int32_t *topk_idx, void *out,
                       int64_t T, int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                       hipStream_t stream, float *split_ws, const int32_t *block_table, int64_t page_stride_bytes) {
    if (T <= 0) return;
    STRIX_CHECK(D == 256, "dsa_mqa_attention: expected D=256, got ", D);
    const int64_t elem_bytes = (act == Act::BF16) ? 2 : 4;
    if (block_table != nullptr) {
        STRIX_CHECK(page_stride_bytes > 0 && (page_stride_bytes % elem_bytes) == 0,
                    "dsa_mqa_attention: invalid page_stride_bytes=", page_stride_bytes);
    }
    const int64_t page_stride_elems = block_table ? (page_stride_bytes / elem_bytes) : 0;
    if (act == Act::BF16 && Hq == 16 && D == 256 && T >= 32) {
        hipLaunchKernelGGL(dsa_mqa_prefill_wmma_kernel, dim3(static_cast<unsigned>(T)), dim3(64), 0, stream,
                           static_cast<const uint16_t *>(q), static_cast<const uint16_t *>(k_cache),
                           static_cast<const uint16_t *>(v_cache), topk_idx, static_cast<uint16_t *>(out), T, pos0,
                           topk, scale, block_table, page_stride_elems);
    } else if (split_ws != nullptr && T <= 8 && (pos0 + 1) >= 32) {
        const dim3 sgrid(static_cast<unsigned>(Hq), static_cast<unsigned>(T), static_cast<unsigned>(kDsaSplits));
        const dim3 mgrid(static_cast<unsigned>(Hq), static_cast<unsigned>(T));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(dsa_mqa_split_kernel<uint16_t>, sgrid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(q), static_cast<const uint16_t *>(k_cache),
                               static_cast<const uint16_t *>(v_cache), topk_idx, split_ws, T, pos0, Hq, D, topk, scale,
                               block_table, page_stride_elems);
            hipLaunchKernelGGL(dsa_mqa_merge_kernel<uint16_t>, mgrid, dim3(32), 0, stream, split_ws,
                               static_cast<uint16_t *>(out), T, Hq, D);
        } else {
            hipLaunchKernelGGL(dsa_mqa_split_kernel<float>, sgrid, dim3(32), 0, stream, static_cast<const float *>(q),
                               static_cast<const float *>(k_cache), static_cast<const float *>(v_cache), topk_idx,
                               split_ws, T, pos0, Hq, D, topk, scale, block_table, page_stride_elems);
            hipLaunchKernelGGL(dsa_mqa_merge_kernel<float>, mgrid, dim3(32), 0, stream, split_ws,
                               static_cast<float *>(out), T, Hq, D);
        }
    } else {
        const dim3 grid(static_cast<unsigned>(Hq), static_cast<unsigned>(T));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(dsa_mqa_attention_kernel<uint16_t>, grid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(q), static_cast<const uint16_t *>(k_cache),
                               static_cast<const uint16_t *>(v_cache), topk_idx, static_cast<uint16_t *>(out), T, pos0,
                               Hq, D, topk, scale, block_table, page_stride_elems);
        } else {
            hipLaunchKernelGGL(dsa_mqa_attention_kernel<float>, grid, dim3(32), 0, stream,
                               static_cast<const float *>(q), static_cast<const float *>(k_cache),
                               static_cast<const float *>(v_cache), topk_idx, static_cast<float *>(out), T, pos0, Hq, D,
                               topk, scale, block_table, page_stride_elems);
        }
    }
    STRIX_HIP_CHECK(hipGetLastError(), "dsa_mqa_attention launch");
}

void split_dsa_qkv_and_cache(const void *qkv, void *q_out, void *k_cache, void *v_cache, int64_t T, int64_t pos0,
                             int64_t q_dim, int64_t kv_dim, Act act, hipStream_t stream,
                             const int32_t *block_table, int64_t page_stride_bytes) {
    if (T <= 0) return;
    const int64_t elem_bytes = (act == Act::BF16) ? 2 : 4;
    if (block_table != nullptr) {
        STRIX_CHECK(page_stride_bytes > 0 && (page_stride_bytes % elem_bytes) == 0,
                    "split_dsa_qkv_and_cache: invalid page_stride_bytes=", page_stride_bytes);
    }
    const int64_t page_stride_elems = block_table ? (page_stride_bytes / elem_bytes) : 0;
    const int64_t total = T * (q_dim + 2 * kv_dim);
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(split_dsa_qkv_and_cache_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(qkv), static_cast<uint16_t *>(q_out),
                           static_cast<uint16_t *>(k_cache), static_cast<uint16_t *>(v_cache), T, pos0, q_dim, kv_dim,
                           block_table, page_stride_elems);
    } else {
        hipLaunchKernelGGL(split_dsa_qkv_and_cache_kernel<float>, grid, dim3(256), 0, stream,
                           static_cast<const float *>(qkv), static_cast<float *>(q_out),
                           static_cast<float *>(k_cache), static_cast<float *>(v_cache), T, pos0, q_dim, kv_dim,
                           block_table, page_stride_elems);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "split_dsa_qkv_and_cache launch");
}

namespace {

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_attention_kv8_kernel(const T *__restrict__ q, Kv8View kv, const int32_t *__restrict__ topk_idx,
                                  T *__restrict__ out, int64_t T_len, int64_t pos0, int64_t Hq, int64_t D,
                                  int64_t topk, float scale) {
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (h >= Hq || t >= T_len) return;

    const T *q_ptr = q + (t * Hq + h) * D + lane * 8;
    float q_reg[8];
    float acc[8];
    if constexpr (sizeof(T) == 2) {
        const uint4 q4 = *reinterpret_cast<const uint4 *>(q_ptr);
        const uint32_t w4[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q_reg[j * 2 + 0] = __uint_as_float(w4[j] << 16);
            q_reg[j * 2 + 1] = __uint_as_float(w4[j] & 0xFFFF0000u);
        }
    } else {
        const float4 f0 = *reinterpret_cast<const float4 *>(q_ptr);
        const float4 f1 = *reinterpret_cast<const float4 *>(q_ptr + 4);
        q_reg[0] = f0.x; q_reg[1] = f0.y; q_reg[2] = f0.z; q_reg[3] = f0.w;
        q_reg[4] = f1.x; q_reg[5] = f1.y; q_reg[6] = f1.z; q_reg[7] = f1.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    const int64_t p = pos0 + t;
    const int64_t g0 = kv8_math::exact_from(p);
    const kv8_math::Kv8Reader<T> reader(kv);
    const bool sparse = (topk_idx != nullptr) && (p + 1 > topk);
    const int64_t n_keys = sparse ? topk : (p + 1);
    const int32_t *idx_row = sparse ? (topk_idx + t * topk) : nullptr;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int64_t j = 0; j < n_keys; ++j) {
        const int64_t s = sparse ? static_cast<int64_t>(idx_row[j]) : j;
        if (s < 0 || s > p) continue;

        float dot = 0.0f;
        float v_reg[8];
        if constexpr (sizeof(T) == 2) {
            const uint4 k4 = reader.k(s, lane * 8, g0);
            const uint4 v4 = reader.v(s, lane * 8, g0);
            const uint32_t kw[4] = {k4.x, k4.y, k4.z, k4.w};
            const uint32_t vw[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot += q_reg[i * 2 + 0] * __uint_as_float(kw[i] << 16);
                dot += q_reg[i * 2 + 1] * __uint_as_float(kw[i] & 0xFFFF0000u);
                v_reg[i * 2 + 0] = __uint_as_float(vw[i] << 16);
                v_reg[i * 2 + 1] = __uint_as_float(vw[i] & 0xFFFF0000u);
            }
        } else {
            const uint4 k4_0 = reader.k(s, lane * 8, g0);
            const uint4 k4_1 = reader.k(s, lane * 8 + 4, g0);
            const uint4 v4_0 = reader.v(s, lane * 8, g0);
            const uint4 v4_1 = reader.v(s, lane * 8 + 4, g0);
            dot += q_reg[0] * __uint_as_float(k4_0.x) + q_reg[1] * __uint_as_float(k4_0.y) +
                   q_reg[2] * __uint_as_float(k4_0.z) + q_reg[3] * __uint_as_float(k4_0.w) +
                   q_reg[4] * __uint_as_float(k4_1.x) + q_reg[5] * __uint_as_float(k4_1.y) +
                   q_reg[6] * __uint_as_float(k4_1.z) + q_reg[7] * __uint_as_float(k4_1.w);
            v_reg[0] = __uint_as_float(v4_0.x); v_reg[1] = __uint_as_float(v4_0.y);
            v_reg[2] = __uint_as_float(v4_0.z); v_reg[3] = __uint_as_float(v4_0.w);
            v_reg[4] = __uint_as_float(v4_1.x); v_reg[5] = __uint_as_float(v4_1.y);
            v_reg[6] = __uint_as_float(v4_1.z); v_reg[7] = __uint_as_float(v4_1.w);
        }
        dot = __shfl(wave32_sum(dot) * scale, 0, 32);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float pv = expf(dot - m_new);
        l_i = l_i * alpha + pv;
        m_i = m_new;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + pv * v_reg[i];
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    T *out_ptr = out + (t * Hq + h) * D + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        store(out_ptr, i, acc[i] * inv_l);
    }
}

template <typename T>
__launch_bounds__(32) __global__
void dsa_mqa_split_kv8_kernel(const T *__restrict__ q, Kv8View kv, const int32_t *__restrict__ topk_idx,
                              float *__restrict__ split_ws, int64_t T_len, int64_t pos0, int64_t Hq, int64_t D,
                              int64_t topk, float scale) {
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    const int64_t sp = static_cast<int64_t>(blockIdx.z);
    if (h >= Hq || t >= T_len || sp >= kDsaSplits) return;

    const T *q_ptr = q + (t * Hq + h) * D + lane * 8;
    float q_reg[8];
    float acc[8];
    if constexpr (sizeof(T) == 2) {
        const uint4 q4 = *reinterpret_cast<const uint4 *>(q_ptr);
        const uint32_t w4[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q_reg[j * 2 + 0] = __uint_as_float(w4[j] << 16);
            q_reg[j * 2 + 1] = __uint_as_float(w4[j] & 0xFFFF0000u);
        }
    } else {
        const float4 f0 = *reinterpret_cast<const float4 *>(q_ptr);
        const float4 f1 = *reinterpret_cast<const float4 *>(q_ptr + 4);
        q_reg[0] = f0.x; q_reg[1] = f0.y; q_reg[2] = f0.z; q_reg[3] = f0.w;
        q_reg[4] = f1.x; q_reg[5] = f1.y; q_reg[6] = f1.z; q_reg[7] = f1.w;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    const int64_t p = pos0 + t;
    const int64_t g0 = kv8_math::exact_from(p);
    const kv8_math::Kv8Reader<T> reader(kv);
    const bool sparse = (topk_idx != nullptr) && (p + 1 > topk);
    const int64_t n_keys = sparse ? topk : (p + 1);
    const int32_t *idx_row = sparse ? (topk_idx + t * topk) : nullptr;
    const int64_t j0 = (n_keys * sp) / kDsaSplits;
    const int64_t j1 = (n_keys * (sp + 1)) / kDsaSplits;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int64_t j = j0; j < j1; ++j) {
        const int64_t s = sparse ? static_cast<int64_t>(idx_row[j]) : j;
        if (s < 0 || s > p) continue;

        float dot = 0.0f;
        float v_reg[8];
        if constexpr (sizeof(T) == 2) {
            const uint4 k4 = reader.k(s, lane * 8, g0);
            const uint4 v4 = reader.v(s, lane * 8, g0);
            const uint32_t kw[4] = {k4.x, k4.y, k4.z, k4.w};
            const uint32_t vw[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot += q_reg[i * 2 + 0] * __uint_as_float(kw[i] << 16);
                dot += q_reg[i * 2 + 1] * __uint_as_float(kw[i] & 0xFFFF0000u);
                v_reg[i * 2 + 0] = __uint_as_float(vw[i] << 16);
                v_reg[i * 2 + 1] = __uint_as_float(vw[i] & 0xFFFF0000u);
            }
        } else {
            const uint4 k4_0 = reader.k(s, lane * 8, g0);
            const uint4 k4_1 = reader.k(s, lane * 8 + 4, g0);
            const uint4 v4_0 = reader.v(s, lane * 8, g0);
            const uint4 v4_1 = reader.v(s, lane * 8 + 4, g0);
            dot += q_reg[0] * __uint_as_float(k4_0.x) + q_reg[1] * __uint_as_float(k4_0.y) +
                   q_reg[2] * __uint_as_float(k4_0.z) + q_reg[3] * __uint_as_float(k4_0.w) +
                   q_reg[4] * __uint_as_float(k4_1.x) + q_reg[5] * __uint_as_float(k4_1.y) +
                   q_reg[6] * __uint_as_float(k4_1.z) + q_reg[7] * __uint_as_float(k4_1.w);
            v_reg[0] = __uint_as_float(v4_0.x); v_reg[1] = __uint_as_float(v4_0.y);
            v_reg[2] = __uint_as_float(v4_0.z); v_reg[3] = __uint_as_float(v4_0.w);
            v_reg[4] = __uint_as_float(v4_1.x); v_reg[5] = __uint_as_float(v4_1.y);
            v_reg[6] = __uint_as_float(v4_1.z); v_reg[7] = __uint_as_float(v4_1.w);
        }
        dot = __shfl(wave32_sum(dot) * scale, 0, 32);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float pv = expf(dot - m_new);
        l_i = l_i * alpha + pv;
        m_i = m_new;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + pv * v_reg[i];
        }
    }

    const int64_t slot = ((t * Hq + h) * kDsaSplits + sp) * (2 + D);
    if (lane == 0) {
        split_ws[slot + 0] = m_i;
        split_ws[slot + 1] = l_i;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        split_ws[slot + 2 + lane * 8 + i] = acc[i];
    }
}

template <bool kStaged>
__launch_bounds__(64) __global__
void dsa_mqa_prefill_wmma_kv8_kernel(const uint16_t *__restrict__ q, Kv8View kv,
                                     const int32_t *__restrict__ topk_idx, uint16_t *__restrict__ out, int64_t T_len,
                                     int64_t pos0, int64_t topk, float scale) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    constexpr int Bc = 32;
    constexpr int Hq = 16;
    constexpr int D = 256;

    alignas(16) __shared__ uint16_t s_Q[Hq][D];
    alignas(16) __shared__ union {
        alignas(16) uint16_t K[Bc][264];
        alignas(16) uint16_t Vt[D][40];
    } u_kv;
    alignas(16) __shared__ uint16_t s_P[Hq][32];
    __shared__ int32_t s_key_idx[Bc];
    __shared__ float s_m_wave[2][Hq];
    __shared__ float s_l_wave[2][Hq];
    __shared__ float s_m[Hq];
    __shared__ float s_l[Hq];
    __shared__ float s_rescale[Hq];

    const uint4 *q_src = reinterpret_cast<const uint4 *>(q + t * (Hq * D));
    uint4 *q_dst = reinterpret_cast<uint4 *>(&s_Q[0][0]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_dst[tid + i * 64] = q_src[tid + i * 64];
    }
    if (tid < Hq) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
        s_rescale[tid] = 1.0f;
    }

    wmma_f32x8 O_acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int v = 0; v < 8; ++v) O_acc[i][v] = 0.0f;
    }

    const int64_t pos = pos0 + t;
    const int64_t g0 = kv8_math::exact_from(pos);
    const kv8_math::Kv8Reader<uint16_t> reader(kv);
    const uint16_t *staged_k = kStaged ? static_cast<const uint16_t *>(kv.staged_k) : nullptr;
    const uint16_t *staged_v = kStaged ? static_cast<const uint16_t *>(kv.staged_v) : nullptr;
    const bool dense = (topk_idx == nullptr) || (pos < topk);
    const int64_t total_keys = dense ? (pos + 1) : topk;
    const int32_t *t_topk = dense ? nullptr : (topk_idx + t * topk);
    lds_barrier();

    for (int64_t j0 = 0; j0 < total_keys; j0 += Bc) {
        if (tid < Bc) {
            const int64_t idx = j0 + tid;
            int32_t k_pos = -1;
            if (idx < total_keys) {
                const int32_t raw = dense ? static_cast<int32_t>(idx) : t_topk[idx];
                if (raw >= 0 && static_cast<int64_t>(raw) <= pos) k_pos = raw;
            }
            s_key_idx[tid] = k_pos;
        }
        lds_barrier();

        // 1. Load K[32, 256] in BF16 into u_kv.K[32][264]
        for (int j_off = 0; j_off < 16; ++j_off) {
            const int j = wid * 16 + j_off;
            const int32_t s = s_key_idx[j];
            uint4 val = {0, 0, 0, 0};
            if (s >= 0) {
                if (s >= g0) {
                    val = reader.kexact(s, lane * 8);
                } else if constexpr (kStaged) {
                    val = *reinterpret_cast<const uint4 *>(staged_k + static_cast<int64_t>(s) * D + lane * 8);
                } else {
                    const auto kr = reader.krow(s);
                    val = reader.k_at(kr, lane * 8);
                }
            }
            *reinterpret_cast<uint4 *>(&u_kv.K[j][lane * 8]) = val;
        }
        lds_barrier();

        // 2. S_tile = Q @ K^T via wmma_bf16
        wmma_f32x8 S_acc = {};
#pragma unroll
        for (int k = 0; k < D; k += 16) {
            const wmma_bf16x16 a = wmma_load_rows_a16(&s_Q[0][k], D);
            const wmma_bf16x16 b = wmma_load_rows_a16(&u_kv.K[wid * 16][k], 264);
            S_acc = wmma_bf16(a, b, S_acc);
        }

        const int j_local = wid * 16 + (lane & 15);
        const bool key_valid = (s_key_idx[j_local] >= 0);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            float sc = key_valid ? (S_acc[v] * scale) : -FLT_MAX;
            S_acc[v] = sc;
            float mx = sc;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            if ((lane & 15) == 0) s_m_wave[wid][2 * v + (lane >> 4)] = mx;
        }
        lds_barrier();

        if (tid < Hq) {
            const float m_old = s_m[tid];
            const float m_new = fmaxf(m_old, fmaxf(s_m_wave[0][tid], s_m_wave[1][tid]));
            s_rescale[tid] = (m_old > -1e30f && m_new > -1e30f) ? expf(m_old - m_new) : 0.0f;
            s_m[tid] = m_new;
        }
        lds_barrier();

#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = 2 * v + (lane >> 4);
            const float m_new = s_m[row];
            const float p = (key_valid && m_new > -1e30f) ? expf(S_acc[v] - m_new) : 0.0f;
            s_P[row][j_local] = f32_to_bf16_bits(p);
            float sm = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sm += __shfl_xor(sm, off, 32);
            if ((lane & 15) == 0) s_l_wave[wid][row] = sm;
        }
        lds_barrier();

        if (tid < Hq) {
            s_l[tid] = s_l[tid] * s_rescale[tid] + (s_l_wave[0][tid] + s_l_wave[1][tid]);
        }

        // 4. Load V[32, 256] transposed into u_kv.Vt[256][40] with 0 LDS bank conflicts via 4x4 warp-butterfly
        const int k4 = lane & 3;
        const int j4 = (lane >> 2) & 3;
        const int half = lane >> 4;
        const int j_base = wid * 16 + j4 * 4;
        const int32_t s = s_key_idx[j_base + k4];
        kv8_math::Kv8Reader<uint16_t>::Row vr{};
        if constexpr (!kStaged) {
            if (s >= 0 && s < g0) vr = reader.vrow(s);
        }
        for (int d_iter = 0; d_iter < 16; ++d_iter) {
            const int d0 = d_iter * 16 + half * 8;
            uint4 val = {0, 0, 0, 0};
            if (s >= 0) {
                if (s >= g0) {
                    val = reader.vexact(s, d0);
                } else if constexpr (kStaged) {
                    val = *reinterpret_cast<const uint4 *>(staged_v + static_cast<int64_t>(s) * D + d0);
                } else {
                    val = reader.v_at(vr, d0);
                }
            }
            const uint32_t p0 = (k4 & 1) ? val.x : val.y;
            const uint32_t p1 = (k4 & 1) ? val.z : val.w;
            const uint32_t r0 = __shfl_xor(p0, 1, 32);
            const uint32_t r1 = __shfl_xor(p1, 1, 32);
            const uint32_t q_lo0 = (k4 & 1) ? r0 : val.x;
            const uint32_t q_lo1 = (k4 & 1) ? val.y : r0;
            const uint32_t q_hi0 = (k4 & 1) ? r1 : val.z;
            const uint32_t q_hi1 = (k4 & 1) ? val.w : r1;
            const uint32_t s0 = __shfl_xor((k4 & 2) ? q_lo0 : q_hi0, 2, 32);
            const uint32_t s1 = __shfl_xor((k4 & 2) ? q_lo1 : q_hi1, 2, 32);
            const uint32_t k0w = (k4 & 2) ? s0    : q_lo0;
            const uint32_t k1w = (k4 & 2) ? s1    : q_lo1;
            const uint32_t k2w = (k4 & 2) ? q_hi0 : s0;
            const uint32_t k3w = (k4 & 2) ? q_hi1 : s1;
            const uint2 row_even = make_uint2((k0w & 0xFFFFu) | (k1w << 16), (k2w & 0xFFFFu) | (k3w << 16));
            const uint2 row_odd  = make_uint2((k0w >> 16) | (k1w & 0xFFFF0000u), (k2w >> 16) | (k3w & 0xFFFF0000u));
            const int d_row = d0 + k4 * 2;
            *reinterpret_cast<uint2 *>(&u_kv.Vt[d_row + 0][j_base]) = row_even;
            *reinterpret_cast<uint2 *>(&u_kv.Vt[d_row + 1][j_base]) = row_odd;
        }
        lds_barrier();

        // 5. O_acc = rescale * O_acc + P @ V via wmma_bf16
#pragma unroll
        for (int dt_i = 0; dt_i < 8; ++dt_i) {
            const int d_tile = wid * 8 + dt_i;
#pragma unroll
            for (int v = 0; v < 8; ++v) O_acc[dt_i][v] *= s_rescale[wmma_c_row(v)];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const wmma_bf16x16 a = wmma_load_rows_a16(&s_P[0][c * 16], 32);
                const wmma_bf16x16 b = wmma_load_rows_a16(&u_kv.Vt[d_tile * 16][c * 16], 40);
                O_acc[dt_i] = wmma_bf16(a, b, O_acc[dt_i]);
            }
        }
        lds_barrier();
    }

#pragma unroll
    for (int dt_i = 0; dt_i < 8; ++dt_i) {
        const int col = (wid * 8 + dt_i) * 16 + (lane & 15);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = wmma_c_row(v);
            const float denom = s_l[row];
            const float val = (denom > 0.0f) ? (O_acc[dt_i][v] / denom) : 0.0f;
            out[(t * Hq + row) * D + col] = f32_to_bf16_bits(val);
        }
    }
}

// Fast high-occupancy DSA MQA prefill WMMA kernel (gfx1151, 0 spills, <= 24 KiB LDS -> 2 WG/CU):
//  - 256 threads (8 waves), Bc = 128 keys/iter (4x fewer softmax/barrier iterations than Bc=32).
//  - ZERO s_K LDS when kStaged=true: Q@K^T loads K straight into wmma_bf16x16 regs with lane-half shfl_xor(16)
//    (halves L1 loads) and software-prefetches k+16 over WMMA.
//  - Streaming SLC|DLC load on topk_idx so 131 MiB of indices never evicts the 32 MiB kv8_stage_ from MALL.
//  - P@V uses 256B-contiguous V reads (2 halves of D=256) into s_Vt[128][40], O_acc[2] = 16 VGPRs/thread.
template <bool kStaged>
__launch_bounds__(256) __global__
void dsa_mqa_prefill_wmma_kv8_v2_kernel(const uint16_t *__restrict__ q, Kv8View kv,
                                        const int32_t *__restrict__ topk_idx, uint16_t *__restrict__ out,
                                        int64_t T_len, int64_t pos0, int64_t topk, float scale) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;
    const int tid = threadIdx.x;   // 0..255
    const int wid = tid >> 5;      // 0..7
    const int lane = tid & 31;     // 0..31

    constexpr int Bc = 128;
    constexpr int Hq = 16;
    constexpr int D = 256;
    constexpr int kSubJ = 32;

    alignas(16) __shared__ uint16_t s_Q[Hq][D];          // 8192 B
    alignas(16) __shared__ uint16_t s_P[Hq][Bc];         // 4096 B
    alignas(16) __shared__ uint16_t s_Vt[128][kSubJ + 8];// 10240 B (<= 24 KiB total -> 2 WG/CU)
    __shared__ int32_t s_key_idx[Bc];                    // 512 B
    __shared__ float s_m_wave[8][Hq];                    // 512 B
    __shared__ float s_l_wave[8][Hq];                    // 512 B
    __shared__ float s_m[Hq];
    __shared__ float s_l[Hq];
    __shared__ float s_rescale[Hq];

    // Load Q[16, 256] once (256 threads x 2 uint4 = 8192 B)
    const uint4 *q_src = reinterpret_cast<const uint4 *>(q + t * (Hq * D));
    uint4 *q_dst = reinterpret_cast<uint4 *>(&s_Q[0][0]);
    q_dst[tid] = q_src[tid];
    q_dst[tid + 256] = q_src[tid + 256];
    if (tid < Hq) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
        s_rescale[tid] = 1.0f;
    }

    // Each wave owns 2 output d-tiles (32 cols of D=256) -> only 16 VGPRs for O_acc!
    wmma_f32x8 O_acc[2] = {};

    const int64_t pos = pos0 + t;
    const int64_t g0 = kv8_math::exact_from(pos);
    const kv8_math::Kv8Reader<uint16_t> reader(kv);
    const uint16_t *staged_k = kStaged ? static_cast<const uint16_t *>(kv.staged_k) : nullptr;
    const uint16_t *staged_v = kStaged ? static_cast<const uint16_t *>(kv.staged_v) : nullptr;
    const bool dense = (topk_idx == nullptr) || (pos < topk);
    const int64_t total_keys = dense ? (pos + 1) : topk;
    const int32_t *t_topk = dense ? nullptr : (topk_idx + t * topk);
    const auto idx_rsrc = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<int32_t *>(t_topk), short(0), dense ? 0u : static_cast<unsigned>(topk * 4), 0x31004000);
    lds_barrier();

    const int r_lane = lane & 15;
    const int h_half = lane >> 4;  // 0 or 1
    const int d_off_q = h_half * 8;
    const int j_local = wid * 16 + r_lane;

    // Warp-butterfly coords for loading V[32][128] (8 waves x 4 keys/wave = 32 keys, 128 cols)
    const int k4 = lane & 3;
    const int j4 = (lane >> 2) & 3;
    const int half = lane >> 4;

    for (int64_t j0 = 0; j0 < total_keys; j0 += Bc) {
        if (tid < Bc) {
            const int64_t idx = j0 + tid;
            int32_t k_pos = -1;
            if (idx < total_keys) {
                const int32_t raw = dense
                                        ? static_cast<int32_t>(idx)
                                        : static_cast<int32_t>(__builtin_amdgcn_raw_buffer_load_b32(
                                              idx_rsrc, static_cast<unsigned>(idx * 4), 0, 6 /* SLC|DLC */));
                if (raw >= 0 && static_cast<int64_t>(raw) <= pos) k_pos = raw;
            }
            s_key_idx[tid] = k_pos;
        }
        lds_barrier();

        // 1. Q @ K^T: zero s_K LDS! Direct-to-register K fetch with software prefetch + half-wave shfl_xor(16).
        const int32_t sk = s_key_idx[j_local];
        const bool key_valid = (sk >= 0);
        const uint16_t *k_row_ptr = nullptr;
        kv8_math::Kv8Reader<uint16_t>::Row kr{};
        if (key_valid) {
            if (sk >= g0) k_row_ptr = nullptr;
            else if constexpr (kStaged) k_row_ptr = staged_k + static_cast<int64_t>(sk) * D;
            else kr = reader.krow(sk);
        }
        auto load_k8 = [&](int k) -> uint4 {
            if (!key_valid) return make_uint4(0u, 0u, 0u, 0u);
            if (sk >= g0) return reader.kexact(sk, k + d_off_q);
            if constexpr (kStaged) return *reinterpret_cast<const uint4 *>(k_row_ptr + k + d_off_q);
            else return reader.k_at(kr, k + d_off_q);
        };
        auto pack_k16 = [&](const uint4 &mine) -> wmma_bf16x16 {
            uint4 peer;
            peer.x = __shfl_xor(mine.x, 16, 32);
            peer.y = __shfl_xor(mine.y, 16, 32);
            peer.z = __shfl_xor(mine.z, 16, 32);
            peer.w = __shfl_xor(mine.w, 16, 32);
            const uint4 lo = h_half ? peer : mine;
            const uint4 hi = h_half ? mine : peer;
            uint32_t raw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            return __builtin_bit_cast(wmma_bf16x16, raw);
        };

        wmma_f32x8 S_acc = {};
        {
            uint4 k0 = load_k8(0);
            uint4 k1 = load_k8(16);
#pragma unroll
            for (int k = 0; k < D; k += 16) {
                uint4 k_next = make_uint4(0u, 0u, 0u, 0u);
                if (k + 32 < D) k_next = load_k8(k + 32);
                const wmma_bf16x16 a = wmma_load_rows_a16(&s_Q[0][k], D);
                const wmma_bf16x16 b = pack_k16(k0);
                S_acc = wmma_bf16(a, b, S_acc);
                k0 = k1;
                k1 = k_next;
            }
        }

        // 2. Online softmax across 8 waves (16 keys/wave = 128 keys)
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            float sc = key_valid ? (S_acc[v] * scale) : -FLT_MAX;
            S_acc[v] = sc;
            float mx = sc;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
            if (r_lane == 0) s_m_wave[wid][2 * v + h_half] = mx;
        }
        lds_barrier();

        if (tid < Hq) {
            const float m_old = s_m[tid];
            float mx = m_old;
#pragma unroll
            for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_m_wave[w][tid]);
            s_rescale[tid] = (m_old > -1e30f && mx > -1e30f) ? expf(m_old - mx) : 0.0f;
            s_m[tid] = mx;
        }
        lds_barrier();

#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = 2 * v + h_half;
            const float m_new = s_m[row];
            const float p = (key_valid && m_new > -1e30f) ? expf(S_acc[v] - m_new) : 0.0f;
            s_P[row][j_local] = f32_to_bf16_bits(p);
            float sm = p;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sm += __shfl_xor(sm, off, 32);
            if (r_lane == 0) s_l_wave[wid][row] = sm;
        }
        // Rescale O_acc once per 128 keys (before P@V)
#pragma unroll
        for (int dt = 0; dt < 2; ++dt)
#pragma unroll
            for (int v = 0; v < 8; ++v) O_acc[dt][v] *= s_rescale[wmma_c_row(v)];
        lds_barrier();

        if (tid < Hq) {
            float ls = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) ls += s_l_wave[w][tid];
            s_l[tid] = s_l[tid] * s_rescale[tid] + ls;
        }

        // 3. P @ V: 2 halves of D=256 (128 cols each), 4 j-subtiles of 32 keys.
        {
            for (int j_sub = 0; j_sub < Bc; j_sub += kSubJ) {
                const int j_key = j_sub + wid * 4 + k4;
                const int32_t sv = s_key_idx[j_key];
                kv8_math::Kv8Reader<uint16_t>::Row vr{};
                if constexpr (!kStaged) {
                    if (sv >= 0 && sv < g0) vr = reader.vrow(sv);
                }
                const int j_dst = wid * 4;
                auto load_v = [&](int d_half, int d_iter) -> uint4 {
                    const int d0 = d_half * 128 + d_iter * 64 + j4 * 16 + half * 8;
                    if (sv < 0) return make_uint4(0u, 0u, 0u, 0u);
                    if (sv >= g0) return reader.vexact(sv, d0);
                    if constexpr (kStaged) return *reinterpret_cast<const uint4 *>(staged_v + static_cast<int64_t>(sv) * D + d0);
                    return reader.v_at(vr, d0);
                };
                uint4 v_cur0 = load_v(0, 0);
                uint4 v_cur1 = load_v(0, 1);
#pragma unroll
                for (int d_half = 0; d_half < 2; ++d_half) {
                    uint4 v_nxt0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 v_nxt1 = make_uint4(0u, 0u, 0u, 0u);
                    if (d_half == 0) {
                        v_nxt0 = load_v(1, 0);
                        v_nxt1 = load_v(1, 1);
                    }
                    auto store_vt = [&](int d_iter, const uint4 &val) {
                        const uint32_t p0 = (k4 & 1) ? val.x : val.y;
                        const uint32_t p1 = (k4 & 1) ? val.z : val.w;
                        const uint32_t r0 = __shfl_xor(p0, 1, 32);
                        const uint32_t r1 = __shfl_xor(p1, 1, 32);
                        const uint32_t q_lo0 = (k4 & 1) ? r0 : val.x;
                        const uint32_t q_lo1 = (k4 & 1) ? val.y : r0;
                        const uint32_t q_hi0 = (k4 & 1) ? r1 : val.z;
                        const uint32_t q_hi1 = (k4 & 1) ? val.w : r1;
                        const uint32_t s0 = __shfl_xor((k4 & 2) ? q_lo0 : q_hi0, 2, 32);
                        const uint32_t s1 = __shfl_xor((k4 & 2) ? q_lo1 : q_hi1, 2, 32);
                        const uint32_t k0w = (k4 & 2) ? s0    : q_lo0;
                        const uint32_t k1w = (k4 & 2) ? s1    : q_lo1;
                        const uint32_t k2w = (k4 & 2) ? q_hi0 : s0;
                        const uint32_t k3w = (k4 & 2) ? q_hi1 : s1;
                        const uint2 row_even = make_uint2((k0w & 0xFFFFu) | (k1w << 16), (k2w & 0xFFFFu) | (k3w << 16));
                        const uint2 row_odd  = make_uint2((k0w >> 16) | (k1w & 0xFFFF0000u), (k2w >> 16) | (k3w & 0xFFFF0000u));
                        const int d_row = (d_iter * 64 + j4 * 16 + half * 8) + k4 * 2;
                        *reinterpret_cast<uint2 *>(&s_Vt[d_row + 0][j_dst]) = row_even;
                        *reinterpret_cast<uint2 *>(&s_Vt[d_row + 1][j_dst]) = row_odd;
                    };
                    store_vt(0, v_cur0);
                    store_vt(1, v_cur1);
                    lds_barrier();
                    const int vt_row = wid * 16;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const wmma_bf16x16 a = wmma_load_rows_a16(&s_P[0][j_sub + c * 16], Bc);
                        const wmma_bf16x16 b = wmma_load_rows_a16(&s_Vt[vt_row][c * 16], kSubJ + 8);
                        O_acc[d_half] = wmma_bf16(a, b, O_acc[d_half]);
                    }
                    lds_barrier();
                    v_cur0 = v_nxt0;
                    v_cur1 = v_nxt1;
                }
            }
        }
    }

#pragma unroll
    for (int d_half = 0; d_half < 2; ++d_half) {
        const int col = (d_half * 8 + wid) * 16 + r_lane;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int row = wmma_c_row(v);
            const float denom = s_l[row];
            const float val = (denom > 0.0f) ? (O_acc[d_half][v] / denom) : 0.0f;
            out[(t * Hq + row) * D + col] = f32_to_bf16_bits(val);
        }
    }
}

template <typename T>
__launch_bounds__(256) __global__
void split_dsa_q_kv8_kernel(const T *__restrict__ qkv, T *__restrict__ q_out, T *__restrict__ verify_kv_out,
                            int64_t T_len, int64_t q_dim, int64_t kv_dim) {
    const int64_t row_w = q_dim + 2 * kv_dim;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= T_len * row_w) return;
    const int64_t t = idx / row_w;
    const int64_t c = idx - t * row_w;
    if (c < q_dim) {
        q_out[t * q_dim + c] = qkv[idx];
    } else if (verify_kv_out != nullptr) {
        verify_kv_out[t * (2 * kv_dim) + (c - q_dim)] = qkv[idx];
    }
}

}  // namespace

void dsa_mqa_attention_kv8(const void *q, const Kv8View &kv, const int32_t *topk_idx, void *out, int64_t T,
                           int64_t pos0, int64_t Hq, int64_t D, int64_t topk, float scale, Act act,
                           hipStream_t stream, float *split_ws, AttnPrecision precision) {
    if (T <= 0) return;
    STRIX_CHECK(D == 256, "dsa_mqa_attention_kv8: expected D=256, got ", D);
    STRIX_CHECK(kv.W == D, "dsa_mqa_attention_kv8: expected kv.W=", D, ", got ", kv.W);
    if (act == Act::BF16 && Hq == 16 && D == 256 && T >= 32) {
        const bool staged = (kv.staged_k != nullptr && kv.staged_v != nullptr &&
                             kv.staged_rows >= kv8_exact_from(pos0 + T - 1));
        if (precision == AttnPrecision::Fast) {
            if (staged) {
                hipLaunchKernelGGL(dsa_mqa_prefill_wmma_kv8_v2_kernel<true>, dim3(static_cast<unsigned>(T)), dim3(256), 0,
                                   stream, static_cast<const uint16_t *>(q), kv, topk_idx, static_cast<uint16_t *>(out),
                                   T, pos0, topk, scale);
            } else {
                hipLaunchKernelGGL(dsa_mqa_prefill_wmma_kv8_v2_kernel<false>, dim3(static_cast<unsigned>(T)), dim3(256), 0,
                                   stream, static_cast<const uint16_t *>(q), kv, topk_idx, static_cast<uint16_t *>(out),
                                   T, pos0, topk, scale);
            }
        } else if (staged) {
            hipLaunchKernelGGL(dsa_mqa_prefill_wmma_kv8_kernel<true>, dim3(static_cast<unsigned>(T)), dim3(64), 0,
                               stream, static_cast<const uint16_t *>(q), kv, topk_idx, static_cast<uint16_t *>(out),
                               T, pos0, topk, scale);
        } else {
            hipLaunchKernelGGL(dsa_mqa_prefill_wmma_kv8_kernel<false>, dim3(static_cast<unsigned>(T)), dim3(64), 0,
                               stream, static_cast<const uint16_t *>(q), kv, topk_idx, static_cast<uint16_t *>(out),
                               T, pos0, topk, scale);
        }
    } else if (split_ws != nullptr && T <= 8 && (pos0 + 1) >= 32) {
        const dim3 sgrid(static_cast<unsigned>(Hq), static_cast<unsigned>(T), static_cast<unsigned>(kDsaSplits));
        const dim3 mgrid(static_cast<unsigned>(Hq), static_cast<unsigned>(T));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(dsa_mqa_split_kv8_kernel<uint16_t>, sgrid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(q), kv, topk_idx, split_ws, T, pos0, Hq, D, topk, scale);
            hipLaunchKernelGGL(dsa_mqa_merge_kernel<uint16_t>, mgrid, dim3(32), 0, stream, split_ws,
                               static_cast<uint16_t *>(out), T, Hq, D);
        } else {
            hipLaunchKernelGGL(dsa_mqa_split_kv8_kernel<float>, sgrid, dim3(32), 0, stream,
                               static_cast<const float *>(q), kv, topk_idx, split_ws, T, pos0, Hq, D, topk, scale);
            hipLaunchKernelGGL(dsa_mqa_merge_kernel<float>, mgrid, dim3(32), 0, stream, split_ws,
                               static_cast<float *>(out), T, Hq, D);
        }
    } else {
        const dim3 grid(static_cast<unsigned>(Hq), static_cast<unsigned>(T));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(dsa_mqa_attention_kv8_kernel<uint16_t>, grid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(q), kv, topk_idx, static_cast<uint16_t *>(out), T, pos0,
                               Hq, D, topk, scale);
        } else {
            hipLaunchKernelGGL(dsa_mqa_attention_kv8_kernel<float>, grid, dim3(32), 0, stream,
                               static_cast<const float *>(q), kv, topk_idx, static_cast<float *>(out), T, pos0, Hq, D,
                               topk, scale);
        }
    }
    STRIX_HIP_CHECK(hipGetLastError(), "dsa_mqa_attention_kv8 launch");
}

void split_dsa_q_kv8(const void *qkv, void *q_out, void *verify_kv_out, int64_t T, int64_t q_dim, int64_t kv_dim,
                     Act act, hipStream_t stream) {
    if (T <= 0) return;
    const int64_t total = T * (q_dim + 2 * kv_dim);
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(split_dsa_q_kv8_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(qkv), static_cast<uint16_t *>(q_out),
                           static_cast<uint16_t *>(verify_kv_out), T, q_dim, kv_dim);
    } else {
        hipLaunchKernelGGL(split_dsa_q_kv8_kernel<float>, grid, dim3(256), 0, stream, static_cast<const float *>(qkv),
                           static_cast<float *>(q_out), static_cast<float *>(verify_kv_out), T, q_dim, kv_dim);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "split_dsa_q_kv8 launch");
}

}  // namespace strix::kernels
