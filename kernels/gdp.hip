#include "kernels/gdp.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"

namespace strix::kernels {

namespace {

__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float softplus_f32(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float wave32_sum_all(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float gdp_conv_step(float &h0, float &h1, float &h2, const float4 &w, float rval) {
    const float y = silu(h0 * w.x + h1 * w.y + h2 * w.z + rval * w.w);
    h0 = h1;
    h1 = h2;
    h2 = rval;
    return y;
}

__device__ __forceinline__ void gdp_hh_upd(float4 &sr, const float4 &kv, float bt, float v_target) {
    const float vh = wave32_sum_all(sr.x * kv.x + sr.y * kv.y + sr.z * kv.z + sr.w * kv.w);
    const float del = bt * (v_target - vh);
    sr.x = fmaf(del, kv.x, sr.x);
    sr.y = fmaf(del, kv.y, sr.y);
    sr.z = fmaf(del, kv.z, sr.z);
    sr.w = fmaf(del, kv.w, sr.w);
}

constexpr int64_t kConvTile = 16;

template <typename T>
__launch_bounds__(256) __global__
void gdp_front_fused_kernel(const T *__restrict__ in_proj, int64_t in_ts, const float *__restrict__ conv_w,
                            const T *__restrict__ conv_state_in, T *__restrict__ conv_state_out, bool reset_state,
                            T *__restrict__ qkv_out, int64_t T_len, int64_t C, int64_t cblocks,
                            const T *__restrict__ decay_beta, int64_t db_ts, const float *__restrict__ A_log,
                            const float *__restrict__ dt_bias, float *__restrict__ beta, float *__restrict__ g,
                            int64_t Hv, int64_t nh) {
    const int64_t conv_blocks = cblocks * ((T_len + kConvTile - 1) / kConvTile);
    if (static_cast<int64_t>(blockIdx.x) >= conv_blocks) {
        const int64_t total = T_len * Hv;
        const int64_t idx = (static_cast<int64_t>(blockIdx.x) - conv_blocks) * blockDim.x + threadIdx.x;
        if (idx < total) {
            const int64_t t = idx / Hv;
            const int64_t h = idx - t * Hv;
            const float dec = load(decay_beta, t * db_ts + h);
            g[idx] = -expf(A_log[h]) * softplus_f32(dec + dt_bias[h]);
            for (int64_t hh = 0; hh < nh; ++hh) {
                const float bl = load(decay_beta, t * db_ts + Hv + h * nh + hh);
                beta[idx * nh + hh] = sigmoid_f32(bl);
            }
        }
        return;
    }

    const int64_t c = static_cast<int64_t>(blockIdx.x % cblocks) * blockDim.x + threadIdx.x;
    const int64_t tile = static_cast<int64_t>(blockIdx.x / cblocks);
    if (c >= C) return;

    const int64_t t0 = tile * kConvTile;
    const int64_t t1 = (t0 + kConvTile < T_len) ? (t0 + kConvTile) : T_len;

    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];

    float x[4];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int64_t i = t0 - 3 + j;
        x[j] = (i >= 0) ? load(in_proj, i * in_ts + c)
                        : (reset_state || conv_state_in == nullptr) ? 0.0f : load(conv_state_in, (3 + i) * C + c);
    }
    const float old0 = x[0], old1 = x[1], old2 = x[2];

    for (int64_t t = t0; t < t1; ++t) {
        x[3] = load(in_proj, t * in_ts + c);
        const float y = silu(x[0] * w0 + x[1] * w1 + x[2] * w2 + x[3] * w3);
        store(qkv_out, t * C + c, y);
        x[0] = x[1];
        x[1] = x[2];
        x[2] = x[3];
    }

    if (tile == 0 && conv_state_out != nullptr) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int64_t i = T_len - 3 + r;
            const int64_t k = 3 + i;
            const float from_old = (k == 0) ? old0 : (k == 1) ? old1 : old2;
            store(conv_state_out, r * C + c, (i >= 0) ? load(in_proj, i * in_ts + c) : from_old);
        }
    }
}

template <typename T>
__launch_bounds__(32) STRIX_CUMODE __global__
void gdp_front_from_ht4_kernel(const float *__restrict__ y_rot, const float *__restrict__ sv, int64_t in_ts,
                               T *__restrict__ z_out, const float *__restrict__ conv_w,
                               const T *__restrict__ conv_state_in, T *__restrict__ conv_state_out, bool reset_state,
                               T *__restrict__ qkv_out, int64_t T_len, int64_t C, int64_t total_fw_blocks,
                               const T *__restrict__ decay_beta, int64_t db_ts, const float *__restrict__ A_log,
                               const float *__restrict__ dt_bias, float *__restrict__ beta, float *__restrict__ g,
                               int64_t Hv, int64_t nh, bool write_all_proj) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    if (blk >= total_fw_blocks) {
        const int64_t total = T_len * Hv;
        const int64_t idx = (blk - total_fw_blocks) * 32 + threadIdx.x;
        if (idx < total) {
            const int64_t t = idx / Hv;
            const int64_t h = idx - t * Hv;
            const float dec = load(decay_beta, t * db_ts + h);
            g[idx] = -expf(A_log[h]) * softplus_f32(dec + dt_bias[h]);
            for (int64_t hh = 0; hh < nh; ++hh) {
                const float bl = load(decay_beta, t * db_ts + Hv + h * nh + hh);
                beta[idx * nh + hh] = sigmoid_f32(bl);
            }
        }
        return;
    }

    const int lane = threadIdx.x & 31;
    const int64_t c0 = (blk << 7) + (lane << 2);
    float4 sv4 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (sv != nullptr) sv4 = *reinterpret_cast<const float4 *>(sv + c0);

    if (c0 >= C) {
        for (int64_t t = 0; t < T_len; ++t) {
            const float4 y4 = *reinterpret_cast<const float4 *>(y_rot + t * in_ts + c0);
            float v0 = y4.x, v1 = y4.y, v2 = y4.z, v3 = y4.w;
            fwht128_wave(v0, v1, v2, v3, lane);
            store(z_out, t * in_ts + c0 + 0, v0 * kInvSqrt128 * sv4.x);
            store(z_out, t * in_ts + c0 + 1, v1 * kInvSqrt128 * sv4.y);
            store(z_out, t * in_ts + c0 + 2, v2 * kInvSqrt128 * sv4.z);
            store(z_out, t * in_ts + c0 + 3, v3 * kInvSqrt128 * sv4.w);
        }
        return;
    }

    float w[4][4];
    float x[3][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 cw = *reinterpret_cast<const float4 *>(conv_w + (c0 + j) * 4);
        w[j][0] = cw.x;
        w[j][1] = cw.y;
        w[j][2] = cw.z;
        w[j][3] = cw.w;
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[r][j] = (reset_state || conv_state_in == nullptr) ? 0.0f : load(conv_state_in, r * C + c0 + j);
        }
    }

    for (int64_t t = 0; t < T_len; ++t) {
        const float4 y4 = *reinterpret_cast<const float4 *>(y_rot + t * in_ts + c0);
        float v0 = y4.x, v1 = y4.y, v2 = y4.z, v3 = y4.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        const float cur[4] = {
            as_stored<T>(v0 * kInvSqrt128 * sv4.x),
            as_stored<T>(v1 * kInvSqrt128 * sv4.y),
            as_stored<T>(v2 * kInvSqrt128 * sv4.z),
            as_stored<T>(v3 * kInvSqrt128 * sv4.w),
        };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (write_all_proj) store(z_out, t * in_ts + c0 + j, cur[j]);
            const float out_v = silu(x[0][j] * w[j][0] + x[1][j] * w[j][1] + x[2][j] * w[j][2] + cur[j] * w[j][3]);
            store(qkv_out, t * C + c0 + j, out_v);
            x[0][j] = x[1][j];
            x[1][j] = x[2][j];
            x[2][j] = cur[j];
        }
    }

    if (conv_state_out != nullptr) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                store(conv_state_out, r * C + c0 + j, x[r][j]);
            }
        }
    }
}

// PerToken Householder-3 GDP recurrence:
// Grid: (Hv, Dv / 2), Block: 32 (1 Wave32). Each lane holds 4 rows of Dk=128 across 2 columns of Dv.
template <typename T>
__launch_bounds__(32) STRIX_CUMODE __global__
void gdp_per_token_kernel(const T *__restrict__ qkv, int64_t C, const float *__restrict__ beta,
                          const float *__restrict__ g, int64_t T_len, int64_t Hk, int64_t Dk, int64_t Hv, int64_t Dv,
                          int64_t nh, const float *__restrict__ state_in, float *__restrict__ state_out,
                          bool reset_state, T *__restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t v0 = static_cast<int64_t>(blockIdx.y) * 2;
    const int64_t v1 = v0 + 1;
    if (h >= Hv || v0 >= Dv) return;

    const int64_t d0 = lane * 4;
    const int64_t q_off = 0;
    const int64_t k_off = Hk * Dk;
    const int64_t v_off = k_off + Hk * nh * Dk;

    const int64_t s_base = h * Dv * Dk;
    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!reset_state && state_in != nullptr) {
        const float4 f0 = *reinterpret_cast<const float4 *>(state_in + s_base + v0 * Dk + d0);
        s0[0] = f0.x;
        s0[1] = f0.y;
        s0[2] = f0.z;
        s0[3] = f0.w;
        if (v1 < Dv) {
            const float4 f1 = *reinterpret_cast<const float4 *>(state_in + s_base + v1 * Dk + d0);
            s1[0] = f1.x;
            s1[1] = f1.y;
            s1[2] = f1.z;
            s1[3] = f1.w;
        }
    }

    const float q_scale = rsqrtf(static_cast<float>(Dk));

    for (int64_t t = 0; t < T_len; ++t) {
        const float decay = expf(g[t * Hv + h]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s0[i] *= decay;
            s1[i] *= decay;
        }

        const T *tok = qkv + t * C;
        for (int64_t hh = 0; hh < nh; ++hh) {
            const int64_t kb = k_off + (h * nh + hh) * Dk + d0;
            float kv[4];
            float ksq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv[i] = load(tok, kb + i);
                ksq += kv[i] * kv[i];
            }
            const float kinv = __shfl(rsqrtf(wave32_sum(ksq) + 1e-6f), 0, 32);
            float vh0 = 0.0f, vh1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv[i] *= kinv;
                vh0 += s0[i] * kv[i];
                vh1 += s1[i] * kv[i];
            }
            vh0 = __shfl(wave32_sum(vh0), 0, 32);
            vh1 = __shfl(wave32_sum(vh1), 0, 32);

            const float bt = beta[(t * Hv + h) * nh + hh];
            const int64_t vb = v_off + (h * nh + hh) * Dv;
            const float vv0 = load(tok, vb + v0);
            const float vv1 = (v1 < Dv) ? load(tok, vb + v1) : 0.0f;
            const float del0 = bt * (vv0 - vh0);
            const float del1 = bt * (vv1 - vh1);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s0[i] += kv[i] * del0;
                s1[i] += kv[i] * del1;
            }
        }

        const int64_t qb = q_off + h * Dk + d0;
        float qv[4];
        float qsq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] = load(tok, qb + i);
            qsq += qv[i] * qv[i];
        }
        const float qinv = __shfl(rsqrtf(wave32_sum(qsq) + 1e-6f), 0, 32) * q_scale;
        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i] *= qinv;
            o0 += s0[i] * qv[i];
            o1 += s1[i] * qv[i];
        }
        o0 = wave32_sum(o0);
        o1 = wave32_sum(o1);
        if (lane == 0) {
            store(out, (t * Hv + h) * Dv + v0, o0);
            if (v1 < Dv) store(out, (t * Hv + h) * Dv + v1, o1);
        }
    }

    if (state_out != nullptr) {
        *reinterpret_cast<float4 *>(state_out + s_base + v0 * Dk + d0) = make_float4(s0[0], s0[1], s0[2], s0[3]);
        if (v1 < Dv) {
            *reinterpret_cast<float4 *>(state_out + s_base + v1 * Dk + d0) = make_float4(s1[0], s1[1], s1[2], s1[3]);
        }
    }
}

// Grid: (Hv, Dv / 16) = (24, 4) = 96 blocks; Block: 128 threads (4 waves).
// Each thread holds 16 rows (r_grp + 8*i) of 1 column (v_base + col) of S[128, 64].
template <typename T>
__launch_bounds__(128) __global__
void gdp_chunked_8tok_kernel(const T *__restrict__ qkv, int64_t C, const float *__restrict__ beta,
                             const float *__restrict__ g, int64_t T_len, int64_t Hk, int64_t Dk, int64_t Hv, int64_t Dv,
                             int64_t nh, const float *__restrict__ state_in, float *__restrict__ state_out,
                             bool reset_state, T *__restrict__ out) {
    constexpr int kCTok = 8;
    constexpr int kSteps = 24;   // 8 * 3
    constexpr int kColTile = 16; // columns per block
    __shared__ __align__(16) float s_K[kSteps * 128];   // 12 KiB
    __shared__ __align__(16) float s_Q[kCTok * 128];    // 4 KiB
    __shared__ float s_U[kSteps * kColTile];            // 1.5 KiB
    __shared__ float s_M[kSteps * kSteps];              // 2.25 KiB
    __shared__ float s_P[kCTok * kSteps];               // 0.75 KiB
    __shared__ float s_red[8 * kColTile];               // 0.5 KiB
    __shared__ float s_G[kSteps];
    __shared__ float s_beta[kSteps];
    __shared__ float s_exp_g[kSteps];
    __shared__ float s_exp_last_diff[kSteps];

    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t v_base = static_cast<int64_t>(blockIdx.y) * kColTile;
    if (h >= Hv || v_base >= Dv) return;

    const int tid = threadIdx.x;  // 0..127
    const int col = tid & 15;     // 0..15
    const int r_grp = tid >> 4;   // 0..7
    const int64_t v_col = v_base + col;

    float S_reg[16];
    const int64_t s_base = h * Dv * Dk;
    if (!reset_state && state_in != nullptr) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            S_reg[i] = state_in[s_base + v_col * Dk + (r_grp + i * 8)];
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) S_reg[i] = 0.0f;
    }

    const int64_t k_off = Hk * Dk;
    const int64_t v_off = k_off + Hk * nh * Dk;
    const float q_scale = rsqrtf(static_cast<float>(Dk));

    for (int64_t t0 = 0; t0 < T_len; t0 += kCTok) {
        const int n_tok = static_cast<int>((T_len - t0 < kCTok) ? (T_len - t0) : kCTok);
        const int n_st = n_tok * 3;

        // 1. Load K[n_st, 128], Q[n_tok, 128], V->s_U[n_st, 16], beta
        for (int idx = tid; idx < n_st * 128; idx += 128) {
            const int st = idx >> 7;
            const int d = idx & 127;
            const int tok = st / 3;
            const int hh = st - tok * 3;
            s_K[idx] = load(qkv, (t0 + tok) * C + k_off + (h * 3 + hh) * 128 + d);
        }
        for (int idx = tid; idx < n_tok * 128; idx += 128) {
            const int tok = idx >> 7;
            const int d = idx & 127;
            s_Q[idx] = load(qkv, (t0 + tok) * C + (h * 128 + d));
        }
        for (int idx = tid; idx < n_st * kColTile; idx += 128) {
            const int st = idx >> 4;
            const int c_l = idx & 15;
            const int tok = st / 3;
            const int hh = st - tok * 3;
            s_U[idx] = load(qkv, (t0 + tok) * C + v_off + (h * 3 + hh) * Dv + v_base + c_l);
        }
        if (tid < n_st) {
            const int tok = tid / 3;
            const int hh = tid - tok * 3;
            s_beta[tid] = beta[((t0 + tok) * Hv + h) * 3 + hh];
        }
        __syncthreads();

        // L2-normalize s_K and s_Q across 4 waves
        {
            const int wid = tid >> 5;
            const int lane = tid & 31;
            for (int st = wid; st < n_st; st += 4) {
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = s_K[st * 128 + lane + i * 32];
                    sq += v * v;
                }
                const float inv = __shfl(rsqrtf(wave32_sum(sq) + 1e-6f), 0, 32);
#pragma unroll
                for (int i = 0; i < 4; ++i) s_K[st * 128 + lane + i * 32] *= inv;
            }
            for (int tok = wid; tok < n_tok; tok += 4) {
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float v = s_Q[tok * 128 + lane + i * 32];
                    sq += v * v;
                }
                const float inv = __shfl(rsqrtf(wave32_sum(sq) + 1e-6f), 0, 32) * q_scale;
#pragma unroll
                for (int i = 0; i < 4; ++i) s_Q[tok * 128 + lane + i * 32] *= inv;
            }
        }
        if (tid == 0) {
            float cum = 0.0f;
            for (int st = 0; st < n_st; ++st) {
                if (st % 3 == 0) cum += g[(t0 + st / 3) * Hv + h];
                s_G[st] = cum;
                s_exp_g[st] = expf(cum);
            }
            const float g_last = s_G[n_st - 1];
            for (int st = 0; st < n_st; ++st) {
                s_exp_last_diff[st] = expf(g_last - s_G[st]);
            }
        }
        __syncthreads();

        // 2. Build M = I + A in s_M[n_st, n_st] and P = exp(G_q - G_s) * (Q @ K^T) in s_P[n_tok, n_st] in parallel
        for (int idx = tid; idx < n_st * n_st; idx += 128) {
            const int r = idx / n_st;
            const int c_i = idx - r * n_st;
            if (r == c_i) {
                s_M[r * kSteps + c_i] = 1.0f;
            } else if (c_i < r) {
                const float4 *kr = reinterpret_cast<const float4 *>(s_K + r * 128);
                const float4 *kc = reinterpret_cast<const float4 *>(s_K + c_i * 128);
                float dot = 0.0f;
#pragma unroll
                for (int d4 = 0; d4 < 32; ++d4) {
                    const float4 a = kr[d4], b = kc[d4];
                    dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
                s_M[r * kSteps + c_i] = s_beta[r] * expf(s_G[r] - s_G[c_i]) * dot;
            } else {
                s_M[r * kSteps + c_i] = 0.0f;
            }
        }
        for (int idx = tid; idx < n_tok * n_st; idx += 128) {
            const int tok = idx / n_st;
            const int s = idx - tok * n_st;
            const int st_q = tok * 3 + 2;
            if (s <= st_q) {
                const float4 *qt = reinterpret_cast<const float4 *>(s_Q + tok * 128);
                const float4 *ks = reinterpret_cast<const float4 *>(s_K + s * 128);
                float dot = 0.0f;
#pragma unroll
                for (int d4 = 0; d4 < 32; ++d4) {
                    const float4 a = qt[d4], b = ks[d4];
                    dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
                s_P[tok * kSteps + s] = expf(s_G[st_q] - s_G[s]) * dot;
            } else {
                s_P[tok * kSteps + s] = 0.0f;
            }
        }
        __syncthreads();

        // 3. Compute rhs = beta * (V - exp(G) * K S0) into s_U[st, col]
        for (int st = 0; st < n_st; ++st) {
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                part += s_K[st * 128 + (r_grp + i * 8)] * S_reg[i];
            }
            s_red[r_grp * kColTile + col] = part;
            __syncthreads();
            if (r_grp == 0) {
                float kS = 0.0f;
#pragma unroll
                for (int rg = 0; rg < 8; ++rg) kS += s_red[rg * kColTile + col];
                s_U[st * kColTile + col] = s_beta[st] * (s_U[st * kColTile + col] - s_exp_g[st] * kS);
            }
            __syncthreads();
        }

        // 4. Solve (I + A) U = rhs in-place in s_U[n_st, 16] (16 columns in parallel)
        if (r_grp == 0) {
            for (int st = 1; st < n_st; ++st) {
                float u_val = s_U[st * kColTile + col];
                for (int prev = 0; prev < st; ++prev) {
                    u_val -= s_M[st * kSteps + prev] * s_U[prev * kColTile + col];
                }
                s_U[st * kColTile + col] = u_val;
            }
        }
        __syncthreads();

        // 5. Output for each token (no expf, no d=0..127 loop!)
        for (int tok = 0; tok < n_tok; ++tok) {
            const int st_q = tok * 3 + 2;
            float part = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                part += s_Q[tok * 128 + (r_grp + i * 8)] * S_reg[i];
            }
            s_red[r_grp * kColTile + col] = part;
            __syncthreads();
            if (r_grp == 0) {
                float qS = 0.0f;
#pragma unroll
                for (int rg = 0; rg < 8; ++rg) qS += s_red[rg * kColTile + col];
                float o_val = s_exp_g[st_q] * qS;
                for (int s = 0; s <= st_q; ++s) {
                    o_val += s_P[tok * kSteps + s] * s_U[s * kColTile + col];
                }
                store(out, ((t0 + tok) * Hv + h) * Dv + v_col, o_val);
            }
            __syncthreads();
        }

        // 6. State update (no expf inside loop!)
        const float exp_last = s_exp_g[n_st - 1];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float acc = S_reg[i] * exp_last;
            const int row = r_grp + i * 8;
            for (int s = 0; s < n_st; ++s) {
                acc += (s_K[s * 128 + row] * s_exp_last_diff[s]) * s_U[s * kColTile + col];
            }
            S_reg[i] = acc;
        }
        __syncthreads();
    }

    if (state_out != nullptr) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            state_out[s_base + v_col * Dk + (r_grp + i * 8)] = S_reg[i];
        }
    }
}

// Single-launch register-resident prefill GDP:
// Grid: Hv (24), Block: 512 (16 Wave32 waves).
// Holds S[64, 128] in registers (4 rows x 4 floats = 16 VGPRs/thread) + 3-tap conv1d history in registers.
template <typename T>
__launch_bounds__(128) __global__
void gdp_fused_scan_tile16_kernel(const T *__restrict__ in_proj, int64_t in_ts, const T *__restrict__ decay_beta,
                                  int64_t db_ts, const float *__restrict__ conv_w,
                                  const T *__restrict__ conv_state_in, T *__restrict__ conv_state_out,
                                  bool reset_state, const float *__restrict__ A_log,
                                  const float *__restrict__ dt_bias, const float *__restrict__ state_in,
                                  float *__restrict__ state_out, T *__restrict__ out_raw, int64_t T_len,
                                  int64_t Hk, int64_t Hv) {
    constexpr int kTileT = 8;
    constexpr int kDk = 128;
    constexpr int kDv = 64;
    constexpr int kNh = 3;
    constexpr int kTileV = 16;

    alignas(16) __shared__ float s_qk[kTileT][4][kDk];      // 16 KiB
    alignas(16) __shared__ float s_v[kTileT][kNh][kTileV];  // 1.5 KiB
    __shared__ float s_decay[kTileT];                       // 32 B
    __shared__ float s_beta[kTileT][kNh];                   // 96 B
    __shared__ float s_out[kTileT][kTileV];                 // 512 B

    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t vt = static_cast<int64_t>(blockIdx.y);
    if (h >= Hv || vt >= 4) return;

    const int tid = threadIdx.x;  // 0..127
    const int wid = tid >> 5;     // 0..3
    const int lane = tid & 31;    // 0..31
    const int v_tile_off = static_cast<int>(vt) * kTileV;
    const int v_local_base = wid * 4;
    const int v_base = v_tile_off + v_local_base;
    const int d0 = lane * 4;

    const int64_t k_off = Hk * kDk;
    const int64_t v_off = k_off + Hk * kNh * kDk;
    const int64_t C = v_off + Hv * kNh * kDv;
    const float q_scale = rsqrtf(static_cast<float>(kDk));

    // Load S[16, 128] slice into 4 float4 registers (layout [Hv, Dv, Dk])
    const int64_t s_base = h * kDv * kDk;
    float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 s3 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (!reset_state && state_in != nullptr) {
        s0 = *reinterpret_cast<const float4 *>(state_in + s_base + (v_base + 0) * kDk + d0);
        s1 = *reinterpret_cast<const float4 *>(state_in + s_base + (v_base + 1) * kDk + d0);
        s2 = *reinterpret_cast<const float4 *>(state_in + s_base + (v_base + 2) * kDk + d0);
        s3 = *reinterpret_cast<const float4 *>(state_in + s_base + (v_base + 3) * kDk + d0);
    }

    // Q + K[0..2] conv1d history & weights (all 128 threads active, 1 channel/kind each)
    const int64_t c_qk0 = h * kDk + tid;
    const int64_t c_qk1 = k_off + (h * kNh + 0) * kDk + tid;
    const int64_t c_qk2 = k_off + (h * kNh + 1) * kDk + tid;
    const int64_t c_qk3 = k_off + (h * kNh + 2) * kDk + tid;
    const float4 qk0_w = *reinterpret_cast<const float4 *>(conv_w + c_qk0 * 4);
    const float4 qk1_w = *reinterpret_cast<const float4 *>(conv_w + c_qk1 * 4);
    const float4 qk2_w = *reinterpret_cast<const float4 *>(conv_w + c_qk2 * 4);
    const float4 qk3_w = *reinterpret_cast<const float4 *>(conv_w + c_qk3 * 4);
    float qk0_h0 = 0.f, qk0_h1 = 0.f, qk0_h2 = 0.f;
    float qk1_h0 = 0.f, qk1_h1 = 0.f, qk1_h2 = 0.f;
    float qk2_h0 = 0.f, qk2_h1 = 0.f, qk2_h2 = 0.f;
    float qk3_h0 = 0.f, qk3_h1 = 0.f, qk3_h2 = 0.f;
    if (!reset_state && conv_state_in != nullptr) {
        qk0_h0 = load(conv_state_in, 0 * C + c_qk0); qk0_h1 = load(conv_state_in, 1 * C + c_qk0); qk0_h2 = load(conv_state_in, 2 * C + c_qk0);
        qk1_h0 = load(conv_state_in, 0 * C + c_qk1); qk1_h1 = load(conv_state_in, 1 * C + c_qk1); qk1_h2 = load(conv_state_in, 2 * C + c_qk1);
        qk2_h0 = load(conv_state_in, 0 * C + c_qk2); qk2_h1 = load(conv_state_in, 1 * C + c_qk2); qk2_h2 = load(conv_state_in, 2 * C + c_qk2);
        qk3_h0 = load(conv_state_in, 0 * C + c_qk3); qk3_h1 = load(conv_state_in, 1 * C + c_qk3); qk3_h2 = load(conv_state_in, 2 * C + c_qk3);
    }

    // V[0..2] conv1d history & weights for this 16-col Dv tile (48 threads)
    const bool has_v = (tid < kNh * kTileV);
    const int v_hh = tid >> 4;
    const int v_d = tid & 15;
    const int64_t c_v = v_off + (h * kNh + v_hh) * kDv + v_tile_off + v_d;
    float4 v_w = make_float4(0.f, 0.f, 0.f, 0.f);
    float v_h0 = 0.f, v_h1 = 0.f, v_h2 = 0.f;
    if (has_v) {
        v_w = *reinterpret_cast<const float4 *>(conv_w + c_v * 4);
        if (!reset_state && conv_state_in != nullptr) {
            v_h0 = load(conv_state_in, 0 * C + c_v);
            v_h1 = load(conv_state_in, 1 * C + c_v);
            v_h2 = load(conv_state_in, 2 * C + c_v);
        }
    }

    const float neg_exp_a = -expf(A_log[h]);
    const float dt_b = dt_bias[h];

    for (int64_t t0 = 0; t0 < T_len; t0 += kTileT) {
        const int nt = static_cast<int>((T_len - t0 < kTileT) ? (T_len - t0) : kTileT);

        // 1. Conv1d + SiLU + decay/beta into LDS
#pragma unroll
        for (int i = 0; i < kTileT; ++i) {
            if (i < nt) {
                const int64_t rb = (t0 + i) * in_ts;
                s_qk[i][0][tid] = gdp_conv_step(qk0_h0, qk0_h1, qk0_h2, qk0_w, load(in_proj, rb + c_qk0));
                s_qk[i][1][tid] = gdp_conv_step(qk1_h0, qk1_h1, qk1_h2, qk1_w, load(in_proj, rb + c_qk1));
                s_qk[i][2][tid] = gdp_conv_step(qk2_h0, qk2_h1, qk2_h2, qk2_w, load(in_proj, rb + c_qk2));
                s_qk[i][3][tid] = gdp_conv_step(qk3_h0, qk3_h1, qk3_h2, qk3_w, load(in_proj, rb + c_qk3));
                if (has_v) {
                    s_v[i][v_hh][v_d] = gdp_conv_step(v_h0, v_h1, v_h2, v_w, load(in_proj, rb + c_v));
                }
            }
        }
        if (tid >= 48 && tid < 56) {
            const int ti = tid - 48;
            if (ti < nt) s_decay[ti] = expf(neg_exp_a * softplus_f32(load(decay_beta, (t0 + ti) * db_ts + h) + dt_b));
        } else if (tid >= 56 && tid < 80) {
            const int u = tid - 56;
            const int ti = u / 3;
            const int hh = u - ti * 3;
            if (ti < nt) s_beta[ti][hh] = sigmoid_f32(load(decay_beta, (t0 + ti) * db_ts + Hv + h * kNh + hh));
        }
        lds_barrier();

        // 2. L2-normalize Q and K across 4 waves (wave wid handles kind = wid)
#pragma unroll
        for (int i = 0; i < kTileT; ++i) {
            if (i < nt) {
                float4 v4 = *reinterpret_cast<const float4 *>(&s_qk[i][wid][d0]);
                const float sq = wave32_sum_all(v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w);
                const float inv = rsqrtf(sq + 1e-6f) * (wid == 0 ? q_scale : 1.0f);
                v4.x *= inv; v4.y *= inv; v4.z *= inv; v4.w *= inv;
                *reinterpret_cast<float4 *>(&s_qk[i][wid][d0]) = v4;
            }
        }
        lds_barrier();

        // 3. 8-token FP32 Householder-3 recurrence (zero inter-wave barriers!)
        for (int i = 0; i < nt; ++i) {
            const float dec = s_decay[i];
            s0.x *= dec; s0.y *= dec; s0.z *= dec; s0.w *= dec;
            s1.x *= dec; s1.y *= dec; s1.z *= dec; s1.w *= dec;
            s2.x *= dec; s2.y *= dec; s2.z *= dec; s2.w *= dec;
            s3.x *= dec; s3.y *= dec; s3.z *= dec; s3.w *= dec;

#pragma unroll
            for (int hh = 0; hh < kNh; ++hh) {
                const float4 kv = *reinterpret_cast<const float4 *>(&s_qk[i][1 + hh][d0]);
                const float bt = s_beta[i][hh];
                gdp_hh_upd(s0, kv, bt, s_v[i][hh][v_local_base + 0]);
                gdp_hh_upd(s1, kv, bt, s_v[i][hh][v_local_base + 1]);
                gdp_hh_upd(s2, kv, bt, s_v[i][hh][v_local_base + 2]);
                gdp_hh_upd(s3, kv, bt, s_v[i][hh][v_local_base + 3]);
            }

            const float4 qv = *reinterpret_cast<const float4 *>(&s_qk[i][0][d0]);
            const float o0 = wave32_sum(s0.x * qv.x + s0.y * qv.y + s0.z * qv.z + s0.w * qv.w);
            const float o1 = wave32_sum(s1.x * qv.x + s1.y * qv.y + s1.z * qv.z + s1.w * qv.w);
            const float o2 = wave32_sum(s2.x * qv.x + s2.y * qv.y + s2.z * qv.z + s2.w * qv.w);
            const float o3 = wave32_sum(s3.x * qv.x + s3.y * qv.y + s3.z * qv.z + s3.w * qv.w);
            if (lane == 0) {
                s_out[i][v_local_base + 0] = o0;
                s_out[i][v_local_base + 1] = o1;
                s_out[i][v_local_base + 2] = o2;
                s_out[i][v_local_base + 3] = o3;
            }
        }
        lds_barrier();

        // 4. Coalesced write of raw pre-norm output (128 threads = 8 rows * 16 cols)
        const int oi = tid >> 4;
        const int oc = tid & 15;
        if (oi < nt) {
            store(out_raw, ((t0 + oi) * Hv + h) * kDv + v_tile_off + oc, s_out[oi][oc]);
        }
        lds_barrier();
    }

    // Store final conv1d history (only vt == 0 writes Q/K to avoid race; each vt writes its disjoint V)
    if (conv_state_out != nullptr) {
        if (vt == 0) {
            store(conv_state_out, 0 * C + c_qk0, qk0_h0); store(conv_state_out, 1 * C + c_qk0, qk0_h1); store(conv_state_out, 2 * C + c_qk0, qk0_h2);
            store(conv_state_out, 0 * C + c_qk1, qk1_h0); store(conv_state_out, 1 * C + c_qk1, qk1_h1); store(conv_state_out, 2 * C + c_qk1, qk1_h2);
            store(conv_state_out, 0 * C + c_qk2, qk2_h0); store(conv_state_out, 1 * C + c_qk2, qk2_h1); store(conv_state_out, 2 * C + c_qk2, qk2_h2);
            store(conv_state_out, 0 * C + c_qk3, qk3_h0); store(conv_state_out, 1 * C + c_qk3, qk3_h1); store(conv_state_out, 2 * C + c_qk3, qk3_h2);
        }
        if (has_v) {
            store(conv_state_out, 0 * C + c_v, v_h0);
            store(conv_state_out, 1 * C + c_v, v_h1);
            store(conv_state_out, 2 * C + c_v, v_h2);
        }
    }
    if (state_out != nullptr) {
        *reinterpret_cast<float4 *>(state_out + s_base + (v_base + 0) * kDk + d0) = s0;
        *reinterpret_cast<float4 *>(state_out + s_base + (v_base + 1) * kDk + d0) = s1;
        *reinterpret_cast<float4 *>(state_out + s_base + (v_base + 2) * kDk + d0) = s2;
        *reinterpret_cast<float4 *>(state_out + s_base + (v_base + 3) * kDk + d0) = s3;
    }
}

template <typename T>
__launch_bounds__(32) __global__
void gdp_gated_rmsnorm_kernel(const T *__restrict__ out_in, const T *__restrict__ gate, int64_t gate_ts,
                              int64_t gate_col, const float *__restrict__ o_norm_w, T *__restrict__ y_out,
                              int64_t T_len, int64_t Hv, int64_t Dv, float eps) {
    // 1 Wave32 per (t, h), Dv = 64 -> 2 elems per lane
    const int lane = threadIdx.x & 31;
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (h >= Hv || t >= T_len) return;

    const int64_t d0 = lane;
    const int64_t d1 = lane + 32;
    const int64_t o_base = (t * Hv + h) * Dv;
    const int64_t g_base = t * gate_ts + gate_col + h * Dv;

    const float z0 = load(out_in, o_base + d0) * silu(load(gate, g_base + d0));
    const float z1 = load(out_in, o_base + d1) * silu(load(gate, g_base + d1));
    const float sq = wave32_sum(z0 * z0 + z1 * z1);
    const float inv = __shfl(rsqrtf(sq / static_cast<float>(Dv) + eps), 0, 32);

    store(y_out, o_base + d0, z0 * inv * o_norm_w[h * Dv + d0]);
    store(y_out, o_base + d1, z1 * inv * o_norm_w[h * Dv + d1]);
}

template <typename T>
__launch_bounds__(32) STRIX_CUMODE __global__
void gdp_gated_rmsnorm_fwht128_in_f16_kernel(const T *__restrict__ out_in, const T *__restrict__ gate, int64_t gate_ts,
                                             int64_t gate_col, const float *__restrict__ o_norm_w,
                                             const float *__restrict__ wo_su, uint16_t *__restrict__ out_rot_f16,
                                             int64_t T_len, int64_t Hv, float eps) {
    // 1 Wave32 per (t, h_pair), Dv = 64 -> 2 heads * 64 = 128 elems -> 4 elems/lane
    const int lane = threadIdx.x & 31;
    const int64_t h_pair = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len || (h_pair * 2 + 1) >= Hv) return;

    const int sub_h = lane >> 4;     // 0 or 1
    const int sub_lane = lane & 15;  // 0..15
    const int64_t h = h_pair * 2 + sub_h;
    const int64_t d_in_h = sub_lane * 4;
    const int64_t o_base = (t * Hv + h) * 64 + d_in_h;
    const int64_t g_base = t * gate_ts + gate_col + h * 64 + d_in_h;

    float z[4];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        z[j] = load(out_in, o_base + j) * silu(load(gate, g_base + j));
        sq += z[j] * z[j];
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    const float inv = rsqrtf(sq / 64.0f + eps);

    const int64_t d_full = h_pair * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = as_stored<T>(z[j] * inv * o_norm_w[h * 64 + d_in_h + j]);
    }
    if (wo_su != nullptr) {
        const float4 suf = *reinterpret_cast<const float4 *>(wo_su + d_full);
        v[0] *= suf.x;
        v[1] *= suf.y;
        v[2] *= suf.z;
        v[3] *= suf.w;
    }
    fwht128_wave(v[0], v[1], v[2], v[3], lane);
    const uint64_t packed =
        static_cast<uint64_t>(fwht_f32_to_f16(v[0] * kInvSqrt128)) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v[1] * kInvSqrt128)) << 16) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v[2] * kInvSqrt128)) << 32) |
        (static_cast<uint64_t>(fwht_f32_to_f16(v[3] * kInvSqrt128)) << 48);
    *reinterpret_cast<uint64_t *>(out_rot_f16 + t * (Hv * 64) + d_full) = packed;
}

__device__ __forceinline__ float gdp_xor16(float x) {
    const int i = __float_as_int(x);
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, true, false));
}

__device__ __forceinline__ float gdp_wave_max(float m) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
    return m;
}

__device__ __forceinline__ int gdp_exp_f16(float m) { return m > 0.0f ? (ilogbf(m) - 14) : 0; }

template <bool One>
__device__ __forceinline__ void gdp_split_f16(float f, uint16_t &hi, uint16_t &lo) {
    const _Float16 h = static_cast<_Float16>(f);
    hi = __builtin_bit_cast(uint16_t, h);
    if constexpr (!One) lo = __builtin_bit_cast(uint16_t, static_cast<_Float16>(f - static_cast<float>(h)));
    else (void)lo;
}

template <bool One>
__device__ __forceinline__ void gdp_split_f16_lds(float f, uint16_t *hi, uint16_t *lo, int idx) {
    const _Float16 h = static_cast<_Float16>(f);
    hi[idx] = __builtin_bit_cast(uint16_t, h);
    if constexpr (!One) lo[idx] = __builtin_bit_cast(uint16_t, static_cast<_Float16>(f - static_cast<float>(h)));
    else (void)lo;
}

template <bool One>
__device__ __forceinline__ void gdp_c_to_b_f16(const wmma_f32x8 &c, wmma_bf16x16 &hi, wmma_bf16x16 &lo, float sc) {
    const bool upper = (threadIdx.x & 31) >= 16;
    wmma_u32x8 h, l;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const float own = c[v] * sc, other = gdp_xor16(own);
        uint16_t eh, el, oh, ol;
        gdp_split_f16<One>(upper ? other : own, eh, el);
        gdp_split_f16<One>(upper ? own : other, oh, ol);
        h[v] = static_cast<uint32_t>(eh) | (static_cast<uint32_t>(oh) << 16);
        l[v] = static_cast<uint32_t>(el) | (static_cast<uint32_t>(ol) << 16);
    }
    hi = __builtin_bit_cast(wmma_bf16x16, h);
    if constexpr (!One) lo = __builtin_bit_cast(wmma_bf16x16, l);
    else (void)l;
}

template <bool One>
__device__ __forceinline__ wmma_f32x8 gdp_wmma_f16_pair(const wmma_bf16x16 &ah, const wmma_bf16x16 &al,
                                                        const wmma_bf16x16 &bh, const wmma_bf16x16 &bl,
                                                        wmma_f32x8 acc) {
    acc = wmma_f16(__builtin_bit_cast(wmma_f16x16, ah), __builtin_bit_cast(wmma_f16x16, bh), acc);
    if constexpr (One) {
        (void)al;
        (void)bl;
        return acc;
    }
    acc = wmma_f16(__builtin_bit_cast(wmma_f16x16, ah), __builtin_bit_cast(wmma_f16x16, bl), acc);
    return wmma_f16(__builtin_bit_cast(wmma_f16x16, al), __builtin_bit_cast(wmma_f16x16, bh), acc);
}

template <bool One>
__device__ __forceinline__ wmma_bf16x16 gdp_load_lo_f16(const uint16_t *p, int ld) {
    if constexpr (One) return wmma_bf16x16{};
    else return wmma_load_rows(p, ld);
}

// 8-wave chunked WY/UT WMMA prefill for GDP (Householder nh=3, Dk=128, Dv=64, 0 spills, <= 29 KiB LDS -> 2 WG/CU):
//   BT = 10 tokens -> kM = 30 virtual steps padded to kWgC = 32 (padding 30..31: k=0, v=0, beta=0, g_v=0, eL=1).
//   4 waves on Dv (4x16=64) x 2 waves on Dk (2x64=128) -> S[4] = 32 VGPRs/thread.
//   Q and O kept [16, D] (1 WMMA tile, read strictly after 3rd reflection tau = 3*t + 2).
template <bool OneU>
__launch_bounds__(256) __global__
void gdp_wy_wmma_kernel(const uint16_t *__restrict__ qkv, int64_t qkv_ts, const float *__restrict__ beta,
                        const float *__restrict__ g, const float *__restrict__ state_in, float *__restrict__ state_out,
                        uint16_t *__restrict__ out_raw, int64_t T_len, int64_t Hk, int64_t Hv, bool reset_state) {
    constexpr int BT = 10;
    constexpr int kNh = 3;
    constexpr int kM = BT * kNh;   // 30
    constexpr int kWgC = 32;
    constexpr int kDk = 128;
    constexpr int kDv = 64;
    constexpr int kLdK = kDk + 8;  // 136
    constexpr int kLdT = kWgC + 2; // 34
    constexpr int kWaves = 8;

    const int64_t h = static_cast<int64_t>(blockIdx.x);
    if (h >= Hv) return;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    const int w_v = w & 3, w_k = w >> 2;
    const int dv_w = w_v * 16, dk_w = w_k * 64;

    const int64_t k_off = Hk * kDk, v_off = k_off + Hk * kNh * kDk;
    const int64_t s_base = h * kDv * kDk;
    const float q_scale = rsqrtf(static_cast<float>(kDk));

    alignas(16) __shared__ uint16_t Kh[kWgC * kLdK];
    alignas(16) __shared__ uint16_t Qh[16 * kLdK];
    alignas(16) __shared__ uint16_t Vs[kWgC * kDv];
    __shared__ struct {
        union {
            struct {
                alignas(16) uint16_t Th[kWgC * kLdT];
                alignas(16) uint16_t Tl[OneU ? 8 : (kWgC * kLdT)];
            };
            float Am[kWgC][kWgC + 1];
        } at;
        alignas(16) uint16_t Ph[16 * kLdT];
        alignas(16) uint16_t Pl[OneU ? 8 : (16 * kLdT)];
    } stp;
    alignas(16) __shared__ uint16_t s_kt1[64 * kLdT];
    __shared__ float G[kWgC], eG[kWgC], B[kWgC], eL[kWgC];
    __shared__ float Qsc[16], Ksc[kWgC];
    __shared__ float t_max[kWaves];

    wmma_f32x8 S[4];
#pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            S[rt][v] = (reset_state || state_in == nullptr)
                           ? 0.0f
                           : state_in[s_base + (dv_w + col) * kDk + dk_w + rt * 16 + 2 * v + half];
        }
    }

    for (int64_t t0 = 0; t0 < T_len; t0 += BT) {
        const int nt = static_cast<int>((T_len - t0 < BT) ? (T_len - t0) : BT);

        if (tid < BT * 16) {
            const int t = tid >> 4, d8 = tid & 15;
            *reinterpret_cast<uint4 *>(Qh + t * kLdK + d8 * 8) =
                (t < nt) ? *reinterpret_cast<const uint4 *>(qkv + (t0 + t) * qkv_ts + h * kDk + d8 * 8)
                         : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 6 * 16) {
            *reinterpret_cast<uint4 *>(Qh + (BT + (tid >> 4)) * kLdK + (tid & 15) * 8) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < kM * 16) {
            const int r = tid >> 4, d8 = tid & 15, t = r / 3, hh = r - t * 3;
            *reinterpret_cast<uint4 *>(Kh + r * kLdK + d8 * 8) =
                (t < nt) ? *reinterpret_cast<const uint4 *>(qkv + (t0 + t) * qkv_ts + k_off + (h * 3 + hh) * kDk + d8 * 8)
                         : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid + 256 < kM * 16) {
            const int idx = tid + 256, r = idx >> 4, d8 = idx & 15, t = r / 3, hh = r - t * 3;
            *reinterpret_cast<uint4 *>(Kh + r * kLdK + d8 * 8) =
                (t < nt) ? *reinterpret_cast<const uint4 *>(qkv + (t0 + t) * qkv_ts + k_off + (h * 3 + hh) * kDk + d8 * 8)
                         : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 2 * 16) {
            *reinterpret_cast<uint4 *>(Kh + (kM + (tid >> 4)) * kLdK + (tid & 15) * 8) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < kM * 8) {
            const int r = tid >> 3, d8 = tid & 7, t = r / 3, hh = r - t * 3;
            *reinterpret_cast<uint4 *>(Vs + r * kDv + d8 * 8) =
                (t < nt) ? *reinterpret_cast<const uint4 *>(qkv + (t0 + t) * qkv_ts + v_off + (h * 3 + hh) * kDv + d8 * 8)
                         : make_uint4(0u, 0u, 0u, 0u);
        } else if (tid < kWgC * 8) {
            *reinterpret_cast<uint4 *>(Vs + (tid >> 3) * kDv + (tid & 7) * 8) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (w == 0) {
            float gv = 0.0f, bv = 0.0f;
            if (lane < kM) {
                const int tok = lane / 3, hh = lane - tok * 3;
                if (tok < nt) {
                    if (hh == 0) gv = g[(t0 + tok) * Hv + h];
                    bv = beta[((t0 + tok) * Hv + h) * 3 + hh];
                }
            }
            float cum = gv;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float u = __shfl_up(cum, off, 32);
                if (lane >= off) cum += u;
            }
            const float last = __shfl(cum, 31, 32);
            G[lane] = cum;
            eG[lane] = expf(cum);
            B[lane] = bv;
            eL[lane] = expf(last - cum);
        }
        lds_barrier();

        auto norm_row = [&](uint16_t *base, float *sc_out, int r, float extra, bool active) {
            if (!active) {
                if (lane == 0) sc_out[r] = 0.0f;
                return;
            }
            const uint2 raw = *reinterpret_cast<const uint2 *>(base + r * kLdK + lane * 4);
            const float a0 = __uint_as_float(raw.x << 16);
            const float a1 = __uint_as_float(raw.x & 0xFFFF0000u);
            const float a2 = __uint_as_float(raw.y << 16);
            const float a3 = __uint_as_float(raw.y & 0xFFFF0000u);
            const float sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
            const float mx = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
            const float inv = rsqrtf(wave32_sum_all(sq) + 1e-6f) * extra;
            const int e = gdp_exp_f16(gdp_wave_max(mx));
            const float s_in = ldexpf(1.0f, -e);
            if (lane == 0) sc_out[r] = ldexpf(inv, e);
            const uint16_t h0 = __builtin_bit_cast(uint16_t, static_cast<_Float16>(a0 * s_in));
            const uint16_t h1 = __builtin_bit_cast(uint16_t, static_cast<_Float16>(a1 * s_in));
            const uint16_t h2 = __builtin_bit_cast(uint16_t, static_cast<_Float16>(a2 * s_in));
            const uint16_t h3 = __builtin_bit_cast(uint16_t, static_cast<_Float16>(a3 * s_in));
            *reinterpret_cast<uint2 *>(base + r * kLdK + lane * 4) =
                make_uint2(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                           static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        };
        for (int r = w; r < 16; r += 8) norm_row(Qh, Qsc, r, q_scale, r < nt);
        for (int r = w; r < kWgC; r += 8) norm_row(Kh, Ksc, r, 1.0f, r < nt * 3);
        lds_barrier();

        {
            const bool isA = (w < 4);
            const int ti = (w & 3) >> 1, tj = w & 1;
            const uint16_t *X = isA ? Kh : Qh;
            if (isA || ti == 0) {
                wmma_f32x8 acc = {};
#pragma unroll
                for (int d0 = 0; d0 < kDk; d0 += 16) {
                    acc = wmma_f16(wmma_load_rows_a16_f16(X + ti * 16 * kLdK + d0, kLdK),
                                   wmma_load_rows_a16_f16(Kh + tj * 16 * kLdK + d0, kLdK), acc);
                    __builtin_amdgcn_sched_barrier(0);
                }
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int r = ti * 16 + 2 * v + half, c = tj * 16 + col;
                    if (isA) {
                        stp.at.Am[r][c] =
                            (c < r && r < kM && c < kM) ? (B[r] * expf(G[r] - G[c]) * acc[v] * Ksc[r] * Ksc[c]) : 0.0f;
                    } else {
                        const float pv_val = (r < nt && c <= r * 3 + 2 && c < kM)
                                                 ? (expf(G[r * 3 + 2] - G[c]) * acc[v] * Qsc[r] * Ksc[c])
                                                 : 0.0f;
                        gdp_split_f16_lds<OneU>(pv_val, stp.Ph, stp.Pl, r * kLdT + c);
                    }
                }
            }
        }
        lds_barrier();

        int e_T = 0;
        {
            constexpr int kCpw = 4;
            const int j0 = w * kCpw;
            float x[kCpw];
#pragma unroll
            for (int c = 0; c < kCpw; ++c) x[c] = (lane == j0 + c) ? 1.0f : 0.0f;
#pragma unroll
            for (int q = 0; q < 31; ++q) {
                if (q < j0) continue;
                const float a = stp.at.Am[lane][q];
#pragma unroll
                for (int c = 0; c < kCpw; ++c)
                    x[c] = fmaf(-a, __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x[c]), q)), x[c]);
            }
            float mx = 0.0f;
#pragma unroll
            for (int c = 0; c < kCpw; ++c) mx = fmaxf(mx, fabsf(x[c]));
            if (lane == 0) t_max[w] = gdp_wave_max(mx);
            lds_barrier();
            float mt = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) mt = fmaxf(mt, t_max[i]);
            e_T = gdp_exp_f16(mt);
            const float sT = ldexpf(1.0f, -e_T);
#pragma unroll
            for (int c = 0; c < kCpw; ++c)
                gdp_split_f16_lds<OneU>(x[c] * sT, stp.at.Th, stp.at.Tl, lane * kLdT + j0 + c);
        }

        float mS = 0.0f;
#pragma unroll
        for (int rt = 0; rt < 4; ++rt)
#pragma unroll
            for (int v = 0; v < 8; ++v) mS = fmaxf(mS, fabsf(S[rt][v]));
        const int e_S = gdp_exp_f16(gdp_wave_max(mS));
        const float sS = ldexpf(1.0f, -e_S);
        wmma_f32x8 W[2] = {}, QS = {};
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) {
            wmma_bf16x16 bh, bl;
            gdp_c_to_b_f16<true>(S[rt], bh, bl, sS);
            const int d0 = dk_w + rt * 16;
            W[0] = gdp_wmma_f16_pair<true>(wmma_load_rows(Kh + d0, kLdK), wmma_bf16x16{}, bh, bl, W[0]);
            W[1] = gdp_wmma_f16_pair<true>(wmma_load_rows(Kh + 16 * kLdK + d0, kLdK), wmma_bf16x16{}, bh, bl, W[1]);
            QS = gdp_wmma_f16_pair<true>(wmma_load_rows(Qh + d0, kLdK), wmma_bf16x16{}, bh, bl, QS);
            __builtin_amdgcn_sched_barrier(0);
        }

        float *s_red = reinterpret_cast<float *>(s_kt1);
        if (w_k == 1) {
#pragma unroll
            for (int v = 0; v < 8; ++v)
                s_red[(2 * v + half) * 64 + dv_w + col] = ldexpf(W[0][v], e_S) * Ksc[2 * v + half];
        }
        lds_barrier();
        if (w_k == 0) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int r = 2 * v + half;
                const float vf = __uint_as_float(static_cast<uint32_t>(Vs[r * kDv + dv_w + col]) << 16);
                W[0][v] = B[r] * (vf - eG[r] * (ldexpf(W[0][v], e_S) * Ksc[r] + s_red[r * 64 + dv_w + col]));
            }
        }
        lds_barrier();
        if (w_k == 1) {
#pragma unroll
            for (int v = 0; v < 8; ++v)
                s_red[(2 * v + half) * 64 + dv_w + col] = ldexpf(W[1][v], e_S) * Ksc[16 + 2 * v + half];
        }
        lds_barrier();
        if (w_k == 0) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int r0 = 2 * v + half, r = 16 + r0;
                const float vf = __uint_as_float(static_cast<uint32_t>(Vs[r * kDv + dv_w + col]) << 16);
                W[1][v] = B[r] * (vf - eG[r] * (ldexpf(W[1][v], e_S) * Ksc[r] + s_red[r0 * 64 + dv_w + col]));
            }
        }
        lds_barrier();
        if (w_k == 1) {
#pragma unroll
            for (int v = 0; v < 8; ++v)
                s_red[(2 * v + half) * 64 + dv_w + col] = ldexpf(QS[v], e_S) * Qsc[2 * v + half];
        }
        lds_barrier();
        if (w_k == 0) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int r = 2 * v + half;
                QS[v] = ldexpf(QS[v], e_S) * Qsc[r] + s_red[r * 64 + dv_w + col];
            }
        }
        lds_barrier();

        int e_U = 0;
        if (w_k == 0) {
            float mR = 0.0f;
#pragma unroll
            for (int ti = 0; ti < 2; ++ti)
#pragma unroll
                for (int v = 0; v < 8; ++v) mR = fmaxf(mR, fabsf(W[ti][v]));
            const int e_R = gdp_exp_f16(gdp_wave_max(mR));
            const float sR = ldexpf(1.0f, -e_R);
            wmma_f32x8 U[2] = {};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                wmma_bf16x16 rbh, rbl;
                gdp_c_to_b_f16<OneU>(W[ks], rbh, rbl, sR);
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
                    const int off = ti * 16 * kLdT + ks * 16;
                    U[ti] = gdp_wmma_f16_pair<OneU>(wmma_load_rows(stp.at.Th + off, kLdT),
                                                    gdp_load_lo_f16<OneU>(stp.at.Tl + off, kLdT), rbh, rbl, U[ti]);
                }
            }
            const int eTR = e_T + e_R;
            float mU = 0.0f;
#pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    U[ti][v] = ldexpf(U[ti][v], eTR);
                    mU = fmaxf(mU, fabsf(U[ti][v]));
                }
            }
            e_U = gdp_exp_f16(gdp_wave_max(mU));
            if (lane == 0) t_max[w_v] = __int_as_float(e_U);
            const float sU = ldexpf(1.0f, -e_U);
            wmma_f32x8 PU = {};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                wmma_bf16x16 ubh_k, ubl_k;
                gdp_c_to_b_f16<OneU>(U[ks], ubh_k, ubl_k, sU);
                PU = gdp_wmma_f16_pair<OneU>(wmma_load_rows(stp.Ph + ks * 16, kLdT),
                                             gdp_load_lo_f16<OneU>(stp.Pl + ks * 16, kLdT), ubh_k, ubl_k, PU);
            }
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = 2 * v + half;
                if (t < nt) {
                    out_raw[((t0 + t) * Hv + h) * kDv + dv_w + col] =
                        f32_to_bf16_bits(eG[t * 3 + 2] * QS[v] + ldexpf(PU[v], e_U));
                }
            }
#pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int r = ti * 16 + 2 * v + half;
                    uint16_t uh, ul;
                    gdp_split_f16<OneU>(U[ti][v] * sU, uh, ul);
                    Vs[r * kDv + dv_w + col] = uh;
                }
            }
            if constexpr (!OneU) {
                W[0] = U[0];
                W[1] = U[1];
            }
        }
        lds_barrier();
        if constexpr (!OneU) {
            if (w_k == 0) {
                const float sU0 = ldexpf(1.0f, -__float_as_int(t_max[w_v]));
                uint16_t *ul_buf = stp.at.Th;
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const int r = ti * 16 + 2 * v + half;
                        uint16_t uh, ul;
                        gdp_split_f16<false>(W[ti][v] * sU0, uh, ul);
                        ul_buf[r * kDv + dv_w + col] = ul;
                    }
                }
            }
            lds_barrier();
        }
        e_U = __float_as_int(t_max[w_v]);
        const float e_last = eG[kWgC - 1];
        const float pre = ldexpf(e_last, -e_U);

        wmma_bf16x16 ubh[2], ubl[2];
        const uint16_t *ul_buf = stp.at.Th;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t rh[8], rl[8];
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int r0 = ks * 16 + p * 2;
                rh[p] = static_cast<uint32_t>(Vs[r0 * kDv + dv_w + col]) |
                        (static_cast<uint32_t>(Vs[(r0 + 1) * kDv + dv_w + col]) << 16);
                if constexpr (!OneU) {
                    rl[p] = static_cast<uint32_t>(ul_buf[r0 * kDv + dv_w + col]) |
                            (static_cast<uint32_t>(ul_buf[(r0 + 1) * kDv + dv_w + col]) << 16);
                }
            }
            ubh[ks] = __builtin_bit_cast(wmma_bf16x16, rh);
            if constexpr (!OneU) ubl[ks] = __builtin_bit_cast(wmma_bf16x16, rl);
        }

        if constexpr (OneU) {
            for (int i = tid; i < 64 * kWgC; i += 256) {
                const int rk = i >> 5, j = i & 31;
                uint16_t h0, l0, h1, l1;
                gdp_split_f16<true>(eL[j] * static_cast<float>(__builtin_bit_cast(_Float16, Kh[j * kLdK + rk])) * Ksc[j], h0, l0);
                gdp_split_f16<true>(eL[j] * static_cast<float>(__builtin_bit_cast(_Float16, Kh[j * kLdK + 64 + rk])) * Ksc[j], h1, l1);
                Qh[rk * kLdT + j] = h0;
                s_kt1[rk * kLdT + j] = h1;
            }
            lds_barrier();
            const uint16_t *kt_buf = (w_k == 0) ? Qh : s_kt1;
#pragma unroll
            for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
                for (int v = 0; v < 8; ++v) S[rt][v] *= pre;
                S[rt] = gdp_wmma_f16_pair<true>(wmma_load_rows(kt_buf + rt * 16 * kLdT + 0, kLdT), wmma_bf16x16{}, ubh[0], wmma_bf16x16{}, S[rt]);
                S[rt] = gdp_wmma_f16_pair<true>(wmma_load_rows(kt_buf + rt * 16 * kLdT + 16, kLdT), wmma_bf16x16{}, ubh[1], wmma_bf16x16{}, S[rt]);
#pragma unroll
                for (int v = 0; v < 8; ++v) S[rt][v] = ldexpf(S[rt][v], e_U);
                __builtin_amdgcn_sched_barrier(0);
            }
            lds_barrier();
        } else {
            uint16_t *kth_0 = Qh, *ktl_0 = Qh + 32 * kLdT;
            uint16_t *kth_1 = s_kt1, *ktl_1 = s_kt1 + 32 * kLdT;
#pragma unroll
            for (int p2 = 0; p2 < 2; ++p2) {
                const int k_sub = p2 * 32;
                for (int i = tid; i < 32 * kWgC; i += 256) {
                    const int rk = i >> 5, j = i & 31;
                    uint16_t h0, l0, h1, l1;
                    gdp_split_f16<false>(eL[j] * static_cast<float>(__builtin_bit_cast(_Float16, Kh[j * kLdK + k_sub + rk])) * Ksc[j], h0, l0);
                    gdp_split_f16<false>(eL[j] * static_cast<float>(__builtin_bit_cast(_Float16, Kh[j * kLdK + 64 + k_sub + rk])) * Ksc[j], h1, l1);
                    kth_0[rk * kLdT + j] = h0;
                    ktl_0[rk * kLdT + j] = l0;
                    kth_1[rk * kLdT + j] = h1;
                    ktl_1[rk * kLdT + j] = l1;
                }
                lds_barrier();
                const uint16_t *kth = (w_k == 0) ? kth_0 : kth_1;
                const uint16_t *ktl = (w_k == 0) ? ktl_0 : ktl_1;
#pragma unroll
                for (int rti = 0; rti < 2; ++rti) {
                    const int rt = p2 * 2 + rti;
#pragma unroll
                    for (int v = 0; v < 8; ++v) S[rt][v] *= pre;
                    S[rt] = gdp_wmma_f16_pair<false>(wmma_load_rows(kth + rti * 16 * kLdT + 0, kLdT),
                                                     wmma_load_rows(ktl + rti * 16 * kLdT + 0, kLdT), ubh[0], ubl[0], S[rt]);
                    S[rt] = gdp_wmma_f16_pair<false>(wmma_load_rows(kth + rti * 16 * kLdT + 16, kLdT),
                                                     wmma_load_rows(ktl + rti * 16 * kLdT + 16, kLdT), ubh[1], ubl[1], S[rt]);
#pragma unroll
                    for (int v = 0; v < 8; ++v) S[rt][v] = ldexpf(S[rt][v], e_U);
                }
                lds_barrier();
            }
        }
    }

    if (state_out != nullptr) {
#pragma unroll
        for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                state_out[s_base + (dv_w + col) * kDk + dk_w + rt * 16 + 2 * v + half] = S[rt][v];
            }
        }
    }
}

}  // namespace

void gdp_front(const void *in_proj, const void *decay_beta, const GdpFrontShape &s, const float *conv_w,
               const void *conv_state_in, void *conv_state_out, bool reset_state, const float *A_log,
               const float *dt_bias, void *qkv_out, float *beta, float *g, Act act, hipStream_t stream) {
    if (s.T <= 0) return;
    const int64_t C = s.channels();
    const int64_t cblocks = (C + 255) / 256;
    const int64_t t_tiles = (s.T + kConvTile - 1) / kConvTile;
    const int64_t conv_blocks = cblocks * t_tiles;
    const int64_t gate_blocks = (s.T * s.Hv + 255) / 256;
    const dim3 grid_fused(static_cast<unsigned>(conv_blocks + gate_blocks));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(gdp_front_fused_kernel<uint16_t>, grid_fused, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(in_proj), s.in_ts, conv_w,
                           static_cast<const uint16_t *>(conv_state_in), static_cast<uint16_t *>(conv_state_out),
                           reset_state, static_cast<uint16_t *>(qkv_out), s.T, C, cblocks,
                           static_cast<const uint16_t *>(decay_beta), s.db_ts, A_log, dt_bias, beta, g, s.Hv, s.nh);
    } else {
        hipLaunchKernelGGL(gdp_front_fused_kernel<float>, grid_fused, dim3(256), 0, stream,
                           static_cast<const float *>(in_proj), s.in_ts, conv_w,
                           static_cast<const float *>(conv_state_in), static_cast<float *>(conv_state_out),
                           reset_state, static_cast<float *>(qkv_out), s.T, C, cblocks,
                           static_cast<const float *>(decay_beta), s.db_ts, A_log, dt_bias, beta, g, s.Hv, s.nh);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "gdp launch");
}

void gdp_front_from_ht4(const float *y_rot, const float *sv, void *z_out, const void *decay_beta,
                        const GdpFrontShape &s, const float *conv_w, const void *conv_state_in, void *conv_state_out,
                        bool reset_state, const float *A_log, const float *dt_bias, void *qkv_out, float *beta,
                        float *g, Act act, hipStream_t stream, bool write_all_proj) {
    if (s.T <= 0) return;
    const int64_t C = s.channels();
    STRIX_CHECK((C % 128) == 0 && (s.in_ts % 128) == 0, "gdp_front_from_ht4: C and in_ts must be multiples of 128");
    const int64_t fw_blocks = s.in_ts / 128;
    const int64_t gate_blocks = (s.T * s.Hv + 31) / 32;
    const dim3 grid(static_cast<unsigned>(fw_blocks + gate_blocks));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(gdp_front_from_ht4_kernel<uint16_t>, grid, dim3(32), 0, stream, y_rot, sv, s.in_ts,
                           static_cast<uint16_t *>(z_out), conv_w, static_cast<const uint16_t *>(conv_state_in),
                           static_cast<uint16_t *>(conv_state_out), reset_state, static_cast<uint16_t *>(qkv_out),
                           s.T, C, fw_blocks, static_cast<const uint16_t *>(decay_beta), s.db_ts, A_log, dt_bias, beta,
                           g, s.Hv, s.nh, write_all_proj);
    } else {
        hipLaunchKernelGGL(gdp_front_from_ht4_kernel<float>, grid, dim3(32), 0, stream, y_rot, sv, s.in_ts,
                           static_cast<float *>(z_out), conv_w, static_cast<const float *>(conv_state_in),
                           static_cast<float *>(conv_state_out), reset_state, static_cast<float *>(qkv_out), s.T, C,
                           fw_blocks, static_cast<const float *>(decay_beta), s.db_ts, A_log, dt_bias, beta, g, s.Hv,
                           s.nh, write_all_proj);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "gdp_front_from_ht4 launch");
}

void gdp_delta_rule(const void *qkv, const float *beta, const float *g, int64_t T, int64_t Hk, int64_t Dk, int64_t Hv,
                    int64_t Dv, int64_t nh, const float *state_in, float *state_out, bool reset_state, void *out,
                    Act act, hipStream_t stream, GdpPath path) {
    if (T <= 0) return;
    STRIX_CHECK(Hk == Hv && Dk == 128 && Dv == 64 && nh == 3,
                "gdp_delta_rule: expected Hk=Hv, Dk=128, Dv=64, nh=3");
    const int64_t C = Hk * Dk + Hk * nh * Dk + Hv * nh * Dv;
    const bool use_chunked = (path == GdpPath::Chunked) || (path == GdpPath::Auto && T >= 32);
    if (use_chunked) {
        const dim3 grid_ch(static_cast<unsigned>(Hv), static_cast<unsigned>(Dv / 16));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(gdp_chunked_8tok_kernel<uint16_t>, grid_ch, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(qkv), C, beta, g, T, Hk, Dk, Hv, Dv, nh, state_in,
                               state_out, reset_state, static_cast<uint16_t *>(out));
        } else {
            hipLaunchKernelGGL(gdp_chunked_8tok_kernel<float>, grid_ch, dim3(128), 0, stream,
                               static_cast<const float *>(qkv), C, beta, g, T, Hk, Dk, Hv, Dv, nh, state_in,
                               state_out, reset_state, static_cast<float *>(out));
        }
    } else {
        const dim3 grid(static_cast<unsigned>(Hv), static_cast<unsigned>((Dv + 1) / 2));
        if (act == Act::BF16) {
            hipLaunchKernelGGL(gdp_per_token_kernel<uint16_t>, grid, dim3(32), 0, stream,
                               static_cast<const uint16_t *>(qkv), C, beta, g, T, Hk, Dk, Hv, Dv, nh, state_in,
                               state_out, reset_state, static_cast<uint16_t *>(out));
        } else {
            hipLaunchKernelGGL(gdp_per_token_kernel<float>, grid, dim3(32), 0, stream,
                               static_cast<const float *>(qkv), C, beta, g, T, Hk, Dk, Hv, Dv, nh, state_in,
                               state_out, reset_state, static_cast<float *>(out));
        }
    }
    STRIX_HIP_CHECK(hipGetLastError(), "gdp launch");
}

void gdp_wy_wmma_prefill(const void *qkv, int64_t qkv_ts, const float *beta, const float *g,
                         const float *state_in, float *state_out, void *out_raw, int64_t T, int64_t Hk, int64_t Hv,
                         bool reset_state, bool half_u, hipStream_t stream) {
    if (T <= 0) return;
    STRIX_CHECK(Hk == Hv, "gdp_wy_wmma_prefill: expected Hk=Hv");
    const dim3 grid(static_cast<unsigned>(Hv));
    if (half_u) {
        hipLaunchKernelGGL(gdp_wy_wmma_kernel<false>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(qkv), qkv_ts, beta, g, state_in, state_out,
                           static_cast<uint16_t *>(out_raw), T, Hk, Hv, reset_state);
    } else {
        hipLaunchKernelGGL(gdp_wy_wmma_kernel<true>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(qkv), qkv_ts, beta, g, state_in, state_out,
                           static_cast<uint16_t *>(out_raw), T, Hk, Hv, reset_state);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "gdp_wy_wmma_prefill launch");
}

void gdp_fused_scan(const void *in_proj, const void *decay_beta, const GdpFrontShape &s, const float *conv_w,
                    const void *conv_state_in, void *conv_state_out, bool reset_state, const float *A_log,
                    const float *dt_bias, const float *state_in, float *state_out, const float *o_norm_w,
                    void *y_out, float eps, Act act, hipStream_t stream) {
    if (s.T <= 0) return;
    STRIX_CHECK(s.Hk == s.Hv && s.Dk == 128 && s.Dv == 64 && s.nh == 3,
                "gdp_fused_scan: expected Hk=Hv, Dk=128, Dv=64, nh=3");
    const dim3 grid(static_cast<unsigned>(s.Hv), 4);
    if (act == Act::BF16) {
        hipLaunchKernelGGL(gdp_fused_scan_tile16_kernel<uint16_t>, grid, dim3(128), 0, stream,
                           static_cast<const uint16_t *>(in_proj), s.in_ts, static_cast<const uint16_t *>(decay_beta),
                           s.db_ts, conv_w, static_cast<const uint16_t *>(conv_state_in),
                           static_cast<uint16_t *>(conv_state_out), reset_state, A_log, dt_bias, state_in, state_out,
                           static_cast<uint16_t *>(y_out), s.T, s.Hk, s.Hv);
    } else {
        hipLaunchKernelGGL(gdp_fused_scan_tile16_kernel<float>, grid, dim3(128), 0, stream,
                           static_cast<const float *>(in_proj), s.in_ts, static_cast<const float *>(decay_beta),
                           s.db_ts, conv_w, static_cast<const float *>(conv_state_in),
                           static_cast<float *>(conv_state_out), reset_state, A_log, dt_bias, state_in, state_out,
                           static_cast<float *>(y_out), s.T, s.Hk, s.Hv);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "gdp_fused_scan launch");
    if (o_norm_w != nullptr) {
        gdp_gated_rmsnorm(y_out, in_proj, s.in_ts, s.channels(), o_norm_w, y_out, s.T, s.Hv, s.Dv, eps, act, stream);
    }
}

void gdp_gated_rmsnorm(const void *out_in, const void *gate, int64_t gate_ts, int64_t gate_col, const float *o_norm_w,
                       void *y_out, int64_t T, int64_t Hv, int64_t Dv, float eps, Act act, hipStream_t stream) {
    if (T <= 0) return;
    STRIX_CHECK(Dv == 64, "gdp_gated_rmsnorm: expected Dv=64");
    const dim3 grid(static_cast<unsigned>(Hv), static_cast<unsigned>(T));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(gdp_gated_rmsnorm_kernel<uint16_t>, grid, dim3(32), 0, stream,
                           static_cast<const uint16_t *>(out_in), static_cast<const uint16_t *>(gate), gate_ts,
                           gate_col, o_norm_w, static_cast<uint16_t *>(y_out), T, Hv, Dv, eps);
    } else {
        hipLaunchKernelGGL(gdp_gated_rmsnorm_kernel<float>, grid, dim3(32), 0, stream,
                           static_cast<const float *>(out_in), static_cast<const float *>(gate), gate_ts, gate_col,
                           o_norm_w, static_cast<float *>(y_out), T, Hv, Dv, eps);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "gdp launch");
}

void gdp_gated_rmsnorm_fwht128_in_f16(const void *out_in, const void *gate, int64_t gate_ts, int64_t gate_col,
                                      const float *o_norm_w, const float *wo_su, uint16_t *out_rot_f16, int64_t T,
                                      int64_t Hv, int64_t Dv, float eps, Act act, hipStream_t stream) {
    if (T <= 0) return;
    STRIX_CHECK(Dv == 64 && (Hv % 2) == 0, "gdp_gated_rmsnorm_fwht128_in_f16: expected Dv=64, even Hv");
    const dim3 grid(static_cast<unsigned>(Hv / 2), static_cast<unsigned>(T));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(gdp_gated_rmsnorm_fwht128_in_f16_kernel<uint16_t>, grid, dim3(32), 0, stream,
                           static_cast<const uint16_t *>(out_in), static_cast<const uint16_t *>(gate), gate_ts,
                           gate_col, o_norm_w, wo_su, out_rot_f16, T, Hv, eps);
    } else {
        hipLaunchKernelGGL(gdp_gated_rmsnorm_fwht128_in_f16_kernel<float>, grid, dim3(32), 0, stream,
                           static_cast<const float *>(out_in), static_cast<const float *>(gate), gate_ts, gate_col,
                           o_norm_w, wo_su, out_rot_f16, T, Hv, eps);
    }
    STRIX_HIP_CHECK(hipGetLastError(), "gdp fused norm_rot launch");
}

}  // namespace strix::kernels
