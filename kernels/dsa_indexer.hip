#include "kernels/dsa_indexer.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"

#include <cfloat>

namespace faf::kernels {

namespace {

__device__ __forceinline__ float wave32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float *smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = wave32_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot = wave32_sum(tot);
    if (threadIdx.x == 0) smem[0] = tot;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ uint16_t float_to_ordered_u16(float f) {
    const uint32_t b = __float_as_uint(f);
    const uint32_t ord = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
    return static_cast<uint16_t>(ord >> 16);
}

template <typename T, int kQT, int kMaxH>
__launch_bounds__(256) __global__
void dsa_indexer_scores_coalesced_kernel(const T *__restrict__ q_idx, const T *__restrict__ k_cache,
                                         const float *__restrict__ w_idx, uint16_t *__restrict__ scores,
                                         int64_t scores_ld, int64_t T_len, int64_t pos0, int64_t H_idx, int64_t D_idx,
                                         int64_t topk, float weights_scale,
                                         const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
    __shared__ __align__(16) float s_q[kQT * kMaxH * 128];  // 32 KiB for (8,8) and (16,4)
    __shared__ float s_w[kQT * kMaxH];
    const int64_t q0 = static_cast<int64_t>(blockIdx.y) * kQT;
    const int64_t n_qt = (T_len - q0 < kQT) ? (T_len - q0) : kQT;
    if (n_qt <= 0) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int k_in_w = lane >> 4;   // 0 or 1 (2 keys per wave)
    const int k_lane = lane & 15;   // 0..15 (8 dims per lane)
    const int64_t s = static_cast<int64_t>(blockIdx.x) * 16 + wid * 2 + k_in_w;
    const int64_t p_max = pos0 + q0 + n_qt - 1;

    for (int idx = tid; idx < n_qt * H_idx * D_idx; idx += blockDim.x) {
        s_q[idx] = load(q_idx, q0 * H_idx * D_idx + idx);
    }
    for (int idx = tid; idx < n_qt * H_idx; idx += blockDim.x) {
        s_w[idx] = w_idx[q0 * H_idx + idx] * weights_scale;
    }
    __syncthreads();

    if (s > p_max) return;

    float k_reg[8];
    const int64_t k_off = block_table
        ? (static_cast<int64_t>(block_table[s >> 8]) * page_stride_elems + (s & 255) * D_idx)
        : (s * D_idx);
    const T *kp = k_cache + k_off + k_lane * 8;
    if constexpr (sizeof(T) == 2) {
        const uint4 u = *reinterpret_cast<const uint4 *>(kp);
        const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            k_reg[j * 2 + 0] = __uint_as_float(w4[j] << 16);
            k_reg[j * 2 + 1] = __uint_as_float(w4[j] & 0xFFFF0000u);
        }
    } else {
        const float4 f0 = *reinterpret_cast<const float4 *>(kp);
        const float4 f1 = *reinterpret_cast<const float4 *>(kp + 4);
        k_reg[0] = f0.x; k_reg[1] = f0.y; k_reg[2] = f0.z; k_reg[3] = f0.w;
        k_reg[4] = f1.x; k_reg[5] = f1.y; k_reg[6] = f1.z; k_reg[7] = f1.w;
    }

    for (int64_t qt = 0; qt < n_qt; ++qt) {
        const int64_t p = pos0 + q0 + qt;
        if (p + 1 <= topk || s > p) continue;
        float sc = 0.0f;
        for (int64_t h = 0; h < H_idx; ++h) {
            const float *qp = s_q + (qt * H_idx + h) * D_idx + k_lane * 8;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot += qp[i] * k_reg[i];
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
            sc += s_w[qt * H_idx + h] * fmaxf(0.0f, dot);
        }
        if (k_lane == 0) scores[(q0 + qt) * scores_ld + s] = float_to_ordered_u16(sc);
    }
}

__launch_bounds__(128) __global__
void dsa_indexer_scores_wmma_kernel(const uint16_t *__restrict__ q_idx, const uint16_t *__restrict__ k_cache,
                                    const float *__restrict__ w_idx, uint16_t *__restrict__ scores, int64_t scores_ld,
                                    int64_t T_len, int64_t pos0, int64_t H_idx, int64_t topk, float weights_scale,
                                    const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
    constexpr int kTM = 64;
    const int64_t k0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kTM;
    const int n_tok = static_cast<int>((T_len - t0 < kTM) ? (T_len - t0) : kTM);
    if (n_tok <= 0) return;
    const int64_t p_max = pos0 + t0 + n_tok - 1;
    if (p_max + 1 <= topk || k0 > p_max) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    alignas(16) __shared__ uint16_t s_Q[kTM][136];
    __shared__ float s_w[kTM][8];

    // k0 is a multiple of 64, which divides 256: all 64 keys in this block reside on one physical page.
    const uint16_t *k_base = block_table
        ? (k_cache + static_cast<int64_t>(block_table[k0 >> 8]) * page_stride_elems + (k0 & 255) * 128)
        : (k_cache + k0 * 128);

    // Load all 8 K fragments (D_idx = 128) for this wave's 16 keys into registers ONCE across all H_idx heads.
    const int k_row_idx = wid * 16 + (lane & 15);
    const int64_t s = k0 + k_row_idx;
    const bool k_valid = (s <= p_max);
    const uint4 *k_ptr = k_valid ? reinterpret_cast<const uint4 *>(k_base + k_row_idx * 128) : nullptr;
    wmma_bf16x16 k_frag[8];
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const uint4 lo = k_valid ? k_ptr[kt * 2 + 0] : make_uint4(0, 0, 0, 0);
        const uint4 hi = k_valid ? k_ptr[kt * 2 + 1] : make_uint4(0, 0, 0, 0);
        const wmma_u32x8 v = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        k_frag[kt] = __builtin_bit_cast(wmma_bf16x16, v);
    }

    for (int idx = tid; idx < n_tok * H_idx; idx += 128) {
        const int qt = idx / H_idx;
        const int h = idx - qt * H_idx;
        s_w[qt][h] = w_idx[(t0 + qt) * H_idx + h] * weights_scale;
    }

    wmma_f32x8 acc_total[4] = {};
    const int live_tm = (n_tok + 15) >> 4;
    for (int64_t h = 0; h < H_idx; ++h) {
        for (int idx = tid; idx < live_tm * 16 * 16; idx += 128) {
            const int qt = idx >> 4;
            const int d8 = (idx & 15) * 8;
            uint4 val = {0, 0, 0, 0};
            if (qt < n_tok) {
                val = *reinterpret_cast<const uint4 *>(q_idx + ((t0 + qt) * H_idx + h) * 128 + d8);
            }
            *reinterpret_cast<uint4 *>(&s_Q[qt][d8]) = val;
        }
        lds_barrier();

#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            if (tm >= live_tm) break;
            wmma_f32x8 dot = {};
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                dot = wmma_bf16(wmma_load_rows_a16(&s_Q[tm * 16][kt * 16], 136), k_frag[kt], dot);
            }
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int qt = tm * 16 + wmma_c_row(v);
                if (qt < n_tok) acc_total[tm][v] += s_w[qt][h] * fmaxf(0.0f, dot[v]);
            }
        }
        if (h + 1 < H_idx) lds_barrier();
    }

#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
        if (tm >= live_tm) break;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int qt = tm * 16 + wmma_c_row(v);
            if (qt < n_tok) {
                const int64_t p = pos0 + t0 + qt;
                if (p + 1 > topk && s <= p) scores[(t0 + qt) * scores_ld + s] = float_to_ordered_u16(acc_total[tm][v]);
            }
        }
    }
}

__device__ __forceinline__ int32_t topk_block_excl_scan(int32_t v, int lane, int warp, int32_t *warp_sums,
                                                        int32_t *warp_offs) {
    int32_t incl = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int32_t add = __shfl_up(incl, off, 32);
        if (lane >= off) incl += add;
    }
    if (lane == 31) warp_sums[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int32_t wv = (lane < 8) ? warp_sums[lane] : 0;
        const int32_t orig = wv;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t add = __shfl_up(wv, off, 32);
            if (lane >= off) wv += add;
        }
        if (lane < 8) warp_offs[lane] = wv - orig;
    }
    __syncthreads();
    return warp_offs[warp] + incl - v;
}

// Warp-private 8-bit 2-pass radix select with ballot/popcll fast-path for 0x8000u (0.0f).
// Writes selected indices in strictly ascending logical position order (lowest s breaks ties).
struct DsaRowSelectSmem {
    uint32_t whist[8][256];
    uint32_t hist[256];
    uint32_t wzero[8];
    int32_t wsum_hi[8];
    int32_t woff_hi[8];
    int32_t wsum_tie[8];
    int32_t woff_tie[8];
    uint32_t hi_bucket;
    int32_t rem;
    uint32_t cutoff;
    uint32_t zero_total;
    int32_t ties_needed;
    int32_t total_selected;
    bool skip_lo;
};

__device__ __forceinline__ void dsa_topk_row_select(const uint16_t *__restrict__ sc_row, int64_t P, int64_t topk,
                                                    int32_t *__restrict__ out_row, DsaRowSelectSmem &sm) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u;
    const int64_t P8 = aligned16 ? (P & ~7LL) : 0LL;

    for (int w = 0; w < 8; ++w) sm.whist[w][tid] = 0u;
    __syncthreads();

    uint32_t zero_cnt = 0u;
    if (aligned16) {
        const uint4 *sc_v = reinterpret_cast<const uint4 *>(sc_row);
        const int64_t n8 = P8 >> 3;
        for (int64_t i = tid; i < n8; i += 256) {
            const uint4 v = sc_v[i];
            const uint16_t keys[8] = {
                static_cast<uint16_t>(v.x & 0xFFFFu), static_cast<uint16_t>(v.x >> 16),
                static_cast<uint16_t>(v.y & 0xFFFFu), static_cast<uint16_t>(v.y >> 16),
                static_cast<uint16_t>(v.z & 0xFFFFu), static_cast<uint16_t>(v.z >> 16),
                static_cast<uint16_t>(v.w & 0xFFFFu), static_cast<uint16_t>(v.w >> 16),
            };
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint16_t key = keys[j];
                if (key == 0x8000u) ++zero_cnt;
                else atomicAdd(&sm.whist[wid][key >> 8], 1u);
            }
        }
    }
    for (int64_t s = P8 + tid; s < P; s += 256) {
        const uint16_t key = sc_row[s];
        if (key == 0x8000u) ++zero_cnt;
        else atomicAdd(&sm.whist[wid][key >> 8], 1u);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) zero_cnt += __shfl_down(zero_cnt, off, 32);
    if (lane == 0) sm.wzero[wid] = zero_cnt;
    __syncthreads();

    uint32_t h = 0u;
    for (int w = 0; w < 8; ++w) h += sm.whist[w][tid];
    sm.hist[tid] = h;
    if (tid == 0) {
        uint32_t zt = 0u;
        for (int w = 0; w < 8; ++w) zt += sm.wzero[w];
        sm.zero_total = zt;
    }
    __syncthreads();

    if (tid == 0) {
        const uint32_t nz_128 = sm.hist[128];
        sm.hist[128] = nz_128 + sm.zero_total;
        int32_t rem = static_cast<int32_t>(topk);
        uint32_t hb = 0u;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = static_cast<int32_t>(sm.hist[b]);
            if (c >= rem) {
                hb = static_cast<uint32_t>(b);
                break;
            }
            rem -= c;
        }
        sm.hi_bucket = hb;
        sm.rem = rem;
        if (hb == 128u && nz_128 < static_cast<uint32_t>(rem)) {
            sm.cutoff = 0x8000u;
            sm.ties_needed = rem - static_cast<int32_t>(nz_128);
            sm.skip_lo = true;
        } else {
            sm.skip_lo = false;
        }
    }
    __syncthreads();

    if (!sm.skip_lo) {
        const uint32_t hb = sm.hi_bucket;
        for (int w = 0; w < 8; ++w) sm.whist[w][tid] = 0u;
        __syncthreads();

        if (aligned16) {
            const uint4 *sc_v = reinterpret_cast<const uint4 *>(sc_row);
            const int64_t n8 = P8 >> 3;
            for (int64_t i = tid; i < n8; i += 256) {
                const uint4 v = sc_v[i];
                const uint16_t keys[8] = {
                    static_cast<uint16_t>(v.x & 0xFFFFu), static_cast<uint16_t>(v.x >> 16),
                    static_cast<uint16_t>(v.y & 0xFFFFu), static_cast<uint16_t>(v.y >> 16),
                    static_cast<uint16_t>(v.z & 0xFFFFu), static_cast<uint16_t>(v.z >> 16),
                    static_cast<uint16_t>(v.w & 0xFFFFu), static_cast<uint16_t>(v.w >> 16),
                };
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint16_t key = keys[j];
                    if ((key >> 8) == hb && !(hb == 128u && key == 0x8000u)) {
                        atomicAdd(&sm.whist[wid][key & 0xFFu], 1u);
                    }
                }
            }
        }
        for (int64_t s = P8 + tid; s < P; s += 256) {
            const uint16_t key = sc_row[s];
            if ((key >> 8) == hb && !(hb == 128u && key == 0x8000u)) {
                atomicAdd(&sm.whist[wid][key & 0xFFu], 1u);
            }
        }
        __syncthreads();

        uint32_t hlo = 0u;
        for (int w = 0; w < 8; ++w) hlo += sm.whist[w][tid];
        sm.hist[tid] = hlo;
        __syncthreads();

        if (tid == 0) {
            if (hb == 128u) sm.hist[0] += sm.zero_total;
            int32_t rem = sm.rem;
            uint32_t lb = 0u;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = static_cast<int32_t>(sm.hist[b]);
                if (c >= rem) {
                    lb = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            sm.cutoff = (hb << 8) | lb;
            sm.ties_needed = rem;
        }
        __syncthreads();
    }

    // Coalesced wave-contiguous Pass 3 (counts) + Pass 4 (ascending scatter via ballot/popcll).
    const uint32_t cutoff = sm.cutoff;
    const int32_t ties_needed = sm.ties_needed;
    const int64_t wb = (P * wid) / 8;
    const int64_t we = (P * (wid + 1)) / 8;
    const unsigned long long lane_lt = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);

    int32_t w_hi = 0, w_tie = 0;
    for (int64_t base = wb; base < we; base += 32) {
        const int64_t s = base + lane;
        const bool ok = s < we;
        const uint16_t key = ok ? sc_row[s] : 0u;
        const unsigned long long m_hi = __ballot(ok && (key > cutoff));
        const unsigned long long m_tie = __ballot(ok && (key == cutoff));
        if (lane == 0) {
            w_hi += static_cast<int32_t>(__popcll(m_hi));
            w_tie += static_cast<int32_t>(__popcll(m_tie));
        }
    }
    if (lane == 0) {
        sm.wsum_hi[wid] = w_hi;
        sm.wsum_tie[wid] = w_tie;
    }
    __syncthreads();

    if (wid == 0) {
        const int32_t vh = (lane < 8) ? sm.wsum_hi[lane] : 0;
        const int32_t vt = (lane < 8) ? sm.wsum_tie[lane] : 0;
        int32_t ih = vh, it = vt;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t ah = __shfl_up(ih, off, 32);
            const int32_t at = __shfl_up(it, off, 32);
            if (lane >= off) { ih += ah; it += at; }
        }
        if (lane < 8) {
            sm.woff_hi[lane] = ih - vh;
            sm.woff_tie[lane] = it - vt;
        }
        if (lane == 7) {
            const int32_t used_tie = (it < ties_needed) ? it : ties_needed;
            sm.total_selected = ih + used_tie;
        }
    }
    __syncthreads();

    int32_t cur_hi = sm.woff_hi[wid];
    int32_t cur_tie = sm.woff_tie[wid];
    const int32_t topk_i = static_cast<int32_t>(topk);
    for (int64_t base = wb; base < we; base += 32) {
        const int64_t s = base + lane;
        const bool ok = s < we;
        const uint16_t key = ok ? sc_row[s] : 0u;
        const bool is_hi = ok && (key > cutoff);
        const bool is_tie = ok && (key == cutoff);
        const unsigned long long m_hi = __ballot(is_hi);
        const unsigned long long m_tie = __ballot(is_tie);
        const int32_t n_hi = static_cast<int32_t>(__popcll(m_hi));
        const int32_t n_tie = static_cast<int32_t>(__popcll(m_tie));
        const int32_t hi_before = static_cast<int32_t>(__popcll(m_hi & lane_lt));
        const int32_t tie_before = static_cast<int32_t>(__popcll(m_tie & lane_lt));
        const int32_t p_hi = cur_hi + hi_before;
        const int32_t p_tie = cur_tie + tie_before;
        if (is_hi) {
            const int32_t eff_tie = (p_tie < ties_needed) ? p_tie : ties_needed;
            const int32_t dst = p_hi + eff_tie;
            if (dst < topk_i) out_row[dst] = static_cast<int32_t>(s);
        } else if (is_tie && p_tie < ties_needed) {
            const int32_t dst = p_hi + p_tie;
            if (dst < topk_i) out_row[dst] = static_cast<int32_t>(s);
        }
        cur_hi += n_hi;
        cur_tie += n_tie;
    }
    const int32_t total_selected = sm.total_selected;
    for (int64_t j = total_selected + tid; j < topk; j += 256) {
        out_row[j] = -1;
    }
}

__launch_bounds__(256) __global__
void dsa_topk_row_kernel(const uint16_t *__restrict__ scores, int64_t scores_ld, int32_t *__restrict__ topk_out,
                         int64_t T_len, int64_t pos0, int64_t topk) {
    __shared__ DsaRowSelectSmem sm;
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;
    const int64_t P = pos0 + t + 1;
    int32_t *out_row = topk_out + t * topk;

    if (P <= topk) {
        for (int64_t j = threadIdx.x; j < topk; j += 256) {
            out_row[j] = (j < P) ? static_cast<int32_t>(j) : -1;
        }
        return;
    }
    dsa_topk_row_select(scores + t * scores_ld, P, topk, out_row, sm);
}

// Parallel Filter Top-K for long contexts (P > 32768): 0 hipMemsetAsync, ~1.06 passes over scores_ws.
constexpr int64_t kFilterSeg = 64;
constexpr int64_t kFilterStride = 1024;
constexpr int64_t kFilterCap = 8192;
constexpr int64_t kCollectChunk = 2048;
constexpr double kFilterAim = 2.0;

constexpr int64_t kFwBound = 0;
constexpr int64_t kFwCount = 1;
constexpr int64_t kFwZeroCount = 2;
constexpr int64_t kFwCand = 4;
constexpr int64_t kFwStride = 4 + 2 * kFilterCap;

__device__ __forceinline__ int64_t dsa_filter_sample_pos(int64_t j) {
    return (j / kFilterSeg) * kFilterStride + (j % kFilterSeg);
}
__device__ __forceinline__ int64_t dsa_filter_samples(int64_t P) {
    return (P / kFilterStride) * kFilterSeg + ((P % kFilterStride < kFilterSeg) ? (P % kFilterStride) : kFilterSeg);
}

__launch_bounds__(256) __global__
void dsa_topk_filter_bound_kernel(const uint16_t *__restrict__ scores, int64_t scores_ld, uint32_t *__restrict__ fw,
                                  int64_t T_len, int64_t pos0, int64_t topk) {
    __shared__ uint32_t s_whist[8][256];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hb;
    __shared__ int32_t s_rem;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    uint32_t *w = fw + t * kFwStride;
    if (tid == 0) {
        w[kFwCount] = 0u;
        w[kFwZeroCount] = 0u;
    }

    const int64_t P = pos0 + t + 1;
    if (P <= topk) return;

    const int64_t ns = dsa_filter_samples(P);
    int64_t r = static_cast<int64_t>(kFilterAim * static_cast<double>(topk) * static_cast<double>(ns) /
                                     static_cast<double>(P)) +
                1;
    if (r < 1) r = 1;
    constexpr int kBoundPer = 4;
    if (r >= ns || r > 256 * kBoundPer) {
        if (tid == 0) w[kFwBound] = 0u;
        return;
    }

    const uint16_t *sc_row = scores + t * scores_ld;
    uint32_t best[kBoundPer] = {0u, 0u, 0u, 0u};  // stored as key + 1 (0 = empty)
    for (int64_t j = tid; j < ns; j += 256) {
        uint32_t val = static_cast<uint32_t>(sc_row[dsa_filter_sample_pos(j)]) + 1u;
#pragma unroll
        for (int b = 0; b < kBoundPer; ++b) {
            if (val > best[b]) {
                const uint32_t tmp = best[b];
                best[b] = val;
                val = tmp;
            }
        }
    }

    for (int widx = 0; widx < 8; ++widx) s_whist[widx][tid] = 0u;
    __syncthreads();
#pragma unroll
    for (int b = 0; b < kBoundPer; ++b) {
        if (best[b] != 0u) atomicAdd(&s_whist[wid][(best[b] - 1u) >> 8], 1u);
    }
    __syncthreads();
    uint32_t h = 0u;
    for (int widx = 0; widx < 8; ++widx) h += s_whist[widx][tid];
    s_hist[tid] = h;
    __syncthreads();

    if (tid == 0) {
        int32_t rem = static_cast<int32_t>(r);
        uint32_t hb = 0u;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = static_cast<int32_t>(s_hist[b]);
            if (c >= rem) {
                hb = static_cast<uint32_t>(b);
                break;
            }
            rem -= c;
        }
        s_hb = hb;
        s_rem = rem;
    }
    __syncthreads();

    const uint32_t hb = s_hb;
    for (int widx = 0; widx < 8; ++widx) s_whist[widx][tid] = 0u;
    __syncthreads();
#pragma unroll
    for (int b = 0; b < kBoundPer; ++b) {
        if (best[b] != 0u) {
            const uint32_t key = best[b] - 1u;
            if ((key >> 8) == hb) atomicAdd(&s_whist[wid][key & 0xFFu], 1u);
        }
    }
    __syncthreads();
    uint32_t hlo = 0u;
    for (int widx = 0; widx < 8; ++widx) hlo += s_whist[widx][tid];
    s_hist[tid] = hlo;
    __syncthreads();

    if (tid == 0) {
        int32_t rem = s_rem;
        uint32_t lb = 0u;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = static_cast<int32_t>(s_hist[b]);
            if (c >= rem) {
                lb = static_cast<uint32_t>(b);
                break;
            }
            rem -= c;
        }
        w[kFwBound] = (hb << 8) | lb;
    }
}

__launch_bounds__(256) __global__
void dsa_topk_filter_collect_kernel(const uint16_t *__restrict__ scores, int64_t scores_ld, uint32_t *__restrict__ fw,
                                    int64_t T_len, int64_t pos0, int64_t topk) {
    __shared__ uint16_t s_key[kCollectChunk];
    __shared__ int32_t s_id[kCollectChunk];
    __shared__ uint32_t s_wzero[8];
    __shared__ uint32_t s_n, s_at;

    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (t >= T_len) return;
    const int64_t P = pos0 + t + 1;
    const int64_t i0 = static_cast<int64_t>(blockIdx.x) * kCollectChunk;
    if (P <= topk || i0 >= P) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    uint32_t *w = fw + t * kFwStride;
    const uint32_t bound = w[kFwBound];
    const bool zero_bound = (bound == 0x8000u);

    if (tid == 0) s_n = 0u;
    __syncthreads();

    const int64_t i1 = (P < i0 + kCollectChunk) ? P : (i0 + kCollectChunk);
    const uint16_t *sc_row = scores + t * scores_ld;
    uint32_t zero_cnt = 0u;

    for (int64_t base = i0; base < i1; base += 256) {
        const int64_t i = base + tid;
        const bool valid = i < i1;
        const uint16_t key = valid ? sc_row[i] : 0u;
        if (zero_bound) {
            const bool is_z = valid && (key == 0x8000u);
            const unsigned long long zm = __ballot(is_z);
            if (lane == 0) zero_cnt += static_cast<uint32_t>(__popcll(zm));
        }
        const bool keep = valid && (zero_bound ? (key > 0x8000u) : (key >= bound));
        const unsigned long long bm = __ballot(keep);
        const uint32_t wcnt = static_cast<uint32_t>(__popcll(bm));
        uint32_t wbase = 0u;
        if (lane == 0 && wcnt) wbase = atomicAdd(&s_n, wcnt);
        wbase = static_cast<uint32_t>(__shfl(static_cast<int>(wbase), 0));
        if (keep) {
            const uint32_t at = wbase + static_cast<uint32_t>(__popcll(bm & ((1ull << lane) - 1ull)));
            s_key[at] = key;
            s_id[at] = static_cast<int32_t>(i);
        }
    }
    if (zero_bound && lane == 0) s_wzero[wid] = zero_cnt;
    __syncthreads();

    if (zero_bound && tid == 0) {
        uint32_t ztot = 0u;
        for (int widx = 0; widx < 8; ++widx) ztot += s_wzero[widx];
        if (ztot) atomicAdd(&w[kFwZeroCount], ztot);
    }

    const uint32_t m = s_n;
    if (m == 0u) return;
    if (tid == 0) s_at = atomicAdd(&w[kFwCount], m);
    __syncthreads();
    const uint32_t at = s_at;
    for (uint32_t c = tid; c < m; c += 256) {
        if (static_cast<int64_t>(at + c) < kFilterCap) {
            w[kFwCand + 2 * (at + c)] = static_cast<uint32_t>(s_key[c]);
            w[kFwCand + 2 * (at + c) + 1] = static_cast<uint32_t>(s_id[c]);
        }
    }
}

__device__ __forceinline__ void dsa_bitonic_sort_i32(int32_t *arr, int n, int n_pow2) {
    const int tid = threadIdx.x;
    for (int i = n + tid; i < n_pow2; i += 256) arr[i] = 0x7FFFFFFF;
    __syncthreads();
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < (n_pow2 >> 1); p += 256) {
                const int i = (p & ~(j - 1)) * 2 + (p & (j - 1));
                const int ixj = i ^ j;
                const int32_t a = arr[i];
                const int32_t b = arr[ixj];
                const bool up = ((i & k) == 0);
                if ((a > b) == up) {
                    arr[i] = b;
                    arr[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

__launch_bounds__(256) __global__
void dsa_topk_filter_exact_kernel(const uint16_t *__restrict__ scores, int64_t scores_ld, const uint32_t *__restrict__ fw,
                                   int32_t *__restrict__ topk_out, int64_t T_len, int64_t pos0, int64_t topk) {
    __shared__ union {
        struct {
            uint16_t c_key[kFilterCap];
            union {
                int32_t c_id[kFilterCap];
                struct {
                    uint32_t whist[8][256];
                    uint32_t hist[256];
                } h;
            };
        } cand;
        DsaRowSelectSmem fb;
    } u;
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_woff[8];
    __shared__ uint16_t s_wzero16[8];
    __shared__ uint32_t s_hb, s_cutoff, s_zero_total;
    __shared__ int32_t s_rem, s_n_hi, s_eq_total, s_blk_tot;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t P = pos0 + t + 1;
    int32_t *out_row = topk_out + t * topk;

    if (P <= topk) {
        for (int64_t j = tid; j < topk; j += 256) {
            out_row[j] = (j < P) ? static_cast<int32_t>(j) : -1;
        }
        return;
    }

    const uint32_t *w = fw + t * kFwStride;
    const uint32_t bound = w[kFwBound];
    const int64_t m = static_cast<int64_t>(w[kFwCount]);
    const int64_t zero_cnt = static_cast<int64_t>(w[kFwZeroCount]);
    const uint16_t *sc_row = scores + t * scores_ld;

    int topk_pow2 = 1;
    while (topk_pow2 < static_cast<int>(topk)) topk_pow2 <<= 1;

    // Fast zero-tie case: bound == 0x8000u and all > 0x8000u items fit in < topk, rest are earliest 0x8000u positions.
    if (bound == 0x8000u && m < topk && (m + zero_cnt) >= topk) {
        for (int64_t i = tid; i < m; i += 256) {
            u.cand.c_id[i] = static_cast<int32_t>(w[kFwCand + 2 * i + 1]);
        }
        __syncthreads();
        const int32_t ties_needed = static_cast<int32_t>(topk - m);
        int32_t found = 0;
        for (int64_t base = 0; base < P && found < ties_needed; base += 256) {
            const int64_t s = base + tid;
            const bool is_z = (s < P) && (sc_row[s] == 0x8000u);
            const int32_t off = topk_block_excl_scan(is_z ? 1 : 0, lane, wid, s_wsum, s_woff);
            if (tid == 255) s_blk_tot = off + (is_z ? 1 : 0);
            __syncthreads();
            if (is_z && (found + off) < ties_needed) {
                u.cand.c_id[m + found + off] = static_cast<int32_t>(s);
            }
            found += s_blk_tot;
            __syncthreads();
        }
        dsa_bitonic_sort_i32(u.cand.c_id, static_cast<int>(topk), topk_pow2);
        for (int64_t j = tid; j < topk; j += 256) out_row[j] = u.cand.c_id[j];
        return;
    }

    if (m < topk || m > kFilterCap) {
        dsa_topk_row_select(sc_row, P, topk, out_row, u.fb);
        return;
    }

    // Normal Filter hit: load candidate keys into LDS and run 2-pass 8-bit radix select.
    for (int64_t i = tid; i < m; i += 256) {
        u.cand.c_key[i] = static_cast<uint16_t>(w[kFwCand + 2 * i]);
    }
    for (int widx = 0; widx < 8; ++widx) u.cand.h.whist[widx][tid] = 0u;
    __syncthreads();

    uint16_t zc = 0u;
    for (int64_t base = 0; base < m; base += 256) {
        const int64_t i = base + tid;
        const bool valid = i < m;
        const uint16_t key = valid ? u.cand.c_key[i] : 0u;
        const bool is_zero = valid && (key == 0x8000u);
        const unsigned long long zm = __ballot(is_zero);
        if (lane == 0) zc += static_cast<uint16_t>(__popcll(zm));
        if (valid && !is_zero) {
            atomicAdd(&u.cand.h.whist[wid][key >> 8], 1u);
        }
    }
    if (lane == 0) s_wzero16[wid] = zc;
    __syncthreads();

    uint32_t h = 0u;
    for (int widx = 0; widx < 8; ++widx) h += u.cand.h.whist[widx][tid];
    u.cand.h.hist[tid] = h;
    if (tid == 0) {
        uint32_t zt = 0u;
        for (int widx = 0; widx < 8; ++widx) zt += s_wzero16[widx];
        s_zero_total = zt;
    }
    __syncthreads();

    bool skip_lo = false;
    if (tid == 0) {
        const uint32_t nz_128 = u.cand.h.hist[128];
        u.cand.h.hist[128] = nz_128 + s_zero_total;
        int32_t rem = static_cast<int32_t>(topk);
        uint32_t hb = 0u;
        for (int b = 255; b >= 0; --b) {
            const int32_t c = static_cast<int32_t>(u.cand.h.hist[b]);
            if (c >= rem) {
                hb = static_cast<uint32_t>(b);
                break;
            }
            rem -= c;
        }
        s_hb = hb;
        s_rem = rem;
        if (hb == 128u && nz_128 < static_cast<uint32_t>(rem)) {
            s_cutoff = 0x8000u;
            skip_lo = true;
        }
    }
    __syncthreads();

    if (tid == 0 && skip_lo) s_rem = -1;
    __syncthreads();

    if (s_rem >= 0) {
        const uint32_t hb = s_hb;
        for (int widx = 0; widx < 8; ++widx) u.cand.h.whist[widx][tid] = 0u;
        __syncthreads();
        for (int64_t base = 0; base < m; base += 256) {
            const int64_t i = base + tid;
            const bool valid = i < m;
            const uint16_t key = valid ? u.cand.c_key[i] : 0u;
            if (valid && (key >> 8) == hb && !(hb == 128u && key == 0x8000u)) {
                atomicAdd(&u.cand.h.whist[wid][key & 0xFFu], 1u);
            }
        }
        __syncthreads();
        uint32_t hlo = 0u;
        for (int widx = 0; widx < 8; ++widx) hlo += u.cand.h.whist[widx][tid];
        u.cand.h.hist[tid] = hlo;
        __syncthreads();
        if (tid == 0) {
            if (hb == 128u) u.cand.h.hist[0] += s_zero_total;
            int32_t rem = s_rem;
            uint32_t lb = 0u;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = static_cast<int32_t>(u.cand.h.hist[b]);
                if (c >= rem) {
                    lb = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_cutoff = (hb << 8) | lb;
        }
        __syncthreads();
    }

    const uint32_t cutoff = s_cutoff;
    int32_t c_hi = 0, c_tie = 0;
    for (int64_t i = tid; i < m; i += 256) {
        const uint16_t key = u.cand.c_key[i];
        if (key > cutoff) ++c_hi;
        else if (key == cutoff) ++c_tie;
    }
    const int32_t off_hi = topk_block_excl_scan(c_hi, lane, wid, s_wsum, s_woff);
    const int32_t off_tie = topk_block_excl_scan(c_tie, lane, wid, s_wsum, s_woff);
    if (tid == 255) {
        s_n_hi = off_hi + c_hi;
        s_eq_total = off_tie + c_tie;
    }
    __syncthreads();

    const int32_t n_hi = s_n_hi;
    const int32_t eq_total = s_eq_total;
    const int32_t ties_needed = static_cast<int32_t>(topk) - n_hi;

    if (eq_total <= ties_needed) {
        int32_t write_pos = 0;
        for (int64_t base = 0; base < m; base += 256) {
            const int64_t i = base + tid;
            const bool keep = (i < m) && (w[kFwCand + 2 * i] >= cutoff);
            const int32_t off = topk_block_excl_scan(keep ? 1 : 0, lane, wid, s_wsum, s_woff);
            if (tid == 255) s_blk_tot = off + (keep ? 1 : 0);
            __syncthreads();
            if (keep && (write_pos + off) < static_cast<int32_t>(topk)) {
                u.cand.c_id[write_pos + off] = static_cast<int32_t>(w[kFwCand + 2 * i + 1]);
            }
            write_pos += s_blk_tot;
            __syncthreads();
        }
    } else {
        // Tie-break by lowest logical position: sort all (key == cutoff) IDs ascending, keep first ties_needed.
        int32_t tie_pos = 0;
        for (int64_t base = 0; base < m; base += 256) {
            const int64_t i = base + tid;
            const bool keep = (i < m) && (w[kFwCand + 2 * i] == cutoff);
            const int32_t off = topk_block_excl_scan(keep ? 1 : 0, lane, wid, s_wsum, s_woff);
            if (tid == 255) s_blk_tot = off + (keep ? 1 : 0);
            __syncthreads();
            if (keep && (tie_pos + off) < eq_total) {
                u.cand.c_id[tie_pos + off] = static_cast<int32_t>(w[kFwCand + 2 * i + 1]);
            }
            tie_pos += s_blk_tot;
            __syncthreads();
        }
        int eq_pow2 = 1;
        while (eq_pow2 < eq_total) eq_pow2 <<= 1;
        dsa_bitonic_sort_i32(u.cand.c_id, eq_total, eq_pow2);

        int32_t write_pos = ties_needed;
        for (int64_t base = 0; base < m; base += 256) {
            const int64_t i = base + tid;
            const bool keep = (i < m) && (w[kFwCand + 2 * i] > cutoff);
            const int32_t off = topk_block_excl_scan(keep ? 1 : 0, lane, wid, s_wsum, s_woff);
            if (tid == 255) s_blk_tot = off + (keep ? 1 : 0);
            __syncthreads();
            if (keep && (write_pos + off) < static_cast<int32_t>(topk)) {
                u.cand.c_id[write_pos + off] = static_cast<int32_t>(w[kFwCand + 2 * i + 1]);
            }
            write_pos += s_blk_tot;
            __syncthreads();
        }
    }

    dsa_bitonic_sort_i32(u.cand.c_id, static_cast<int>(topk), topk_pow2);
    for (int64_t j = tid; j < topk; j += 256) out_row[j] = u.cand.c_id[j];
}

template <typename T>
__launch_bounds__(256) __global__
void dsa_indexer_weights_proj_kernel(const T *__restrict__ x, const float *__restrict__ w_f32, float *__restrict__ out,
                                     int64_t T_len, int64_t H_idx, int64_t D, float scale) {
    __shared__ float smem[8];
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    if (h >= H_idx || t >= T_len) return;
    float dot = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        dot += load(x, t * D + d) * w_f32[h * D + d];
    }
    const float tot = block_sum_256(dot, smem);
    if (threadIdx.x == 0) out[t * H_idx + h] = tot * scale;
}

template <typename T>
__launch_bounds__(256) __global__
void copy_k_idx_kernel(const T *__restrict__ k_in, T *__restrict__ k_cache, int64_t T_len, int64_t pos0, int64_t D,
                       const int32_t *__restrict__ block_table, int64_t page_stride_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= T_len * D) return;
    const int64_t t = idx / D;
    const int64_t d = idx - t * D;
    const int64_t p = pos0 + t;
    const int64_t dst = block_table
        ? (static_cast<int64_t>(block_table[p >> 8]) * page_stride_elems + (p & 255) * D + d)
        : (p * D + d);
    k_cache[dst] = k_in[idx];
}

template <typename T>
__launch_bounds__(128) __global__
void layernorm_f32_copy_k_idx_kernel(const T *__restrict__ k_in, const float *__restrict__ norm_w,
                                     const float *__restrict__ norm_b, T *__restrict__ k_cache, int64_t T_len,
                                     int64_t pos0, float eps, const int32_t *__restrict__ block_table,
                                     int64_t page_stride_elems) {
    __shared__ float sm[4];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;
    const int d = threadIdx.x;  // 0..127
    const int wave = d >> 5;
    const int lane = d & 31;

    const uint16_t *k_bf16 = reinterpret_cast<const uint16_t *>(k_in);
    const float *k_f32 = reinterpret_cast<const float *>(k_in);
    float x = (sizeof(T) == 2) ? bf16_bits_to_f32(k_bf16[t * 128 + d]) : k_f32[t * 128 + d];
    float s = x;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down(s, off, 32);
    if (lane == 0) sm[wave] = s;
    __syncthreads();
    const float mean = (sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f);

    const float dx = x - mean;
    float ss = dx * dx;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off, 32);
    if (lane == 0) sm[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + eps);

    const float y = dx * inv * norm_w[d] + norm_b[d];
    const int64_t p = pos0 + t;
    const int64_t dst = block_table
        ? (static_cast<int64_t>(block_table[p >> 8]) * page_stride_elems + (p & 255) * 128 + d)
        : (p * 128 + d);
    if constexpr (sizeof(T) == 2) {
        k_cache[dst] = f32_to_bf16_bits(y);
    } else {
        k_cache[dst] = y;
    }
}

}  // namespace

size_t dsa_topk_workspace_bytes(int64_t max_T) {
    return (max_T <= 0) ? 0 : static_cast<size_t>(max_T) * kFwStride * sizeof(uint32_t);
}

void dsa_indexer_scores_topk(const void *q_idx, const void *k_cache, const float *w_idx, int32_t *topk_out,
                             uint16_t *scores_ws, int64_t scores_ld, int64_t T, int64_t pos0, int64_t H_idx,
                             int64_t D_idx, int64_t topk, float weights_scale, Act act, hipStream_t stream,
                             void *topk_ws, const int32_t *block_table, int64_t page_stride_bytes) {
    if (T <= 0) return;
    FAF_CHECK(H_idx <= 8 && D_idx == 128, "dsa_indexer_scores_topk: expected H_idx<=8, D_idx=128");
    const int64_t elem_bytes = (act == Act::BF16) ? 2 : 4;
    if (block_table != nullptr) {
        FAF_CHECK(page_stride_bytes > 0 && (page_stride_bytes % elem_bytes) == 0,
                    "dsa_indexer_scores_topk: invalid page_stride_bytes=", page_stride_bytes);
    }
    const int64_t page_stride_elems = block_table ? (page_stride_bytes / elem_bytes) : 0;
    if (pos0 + T > topk && q_idx != nullptr) {
        FAF_CHECK(scores_ws != nullptr && scores_ld >= pos0 + T,
                    "dsa_indexer_scores_topk: scores_ws required when pos0 + T > topk");
        // Up to 16 rows add in the T=1 order: a verify must pick the keys that solo decode picks (AGENTS.md 4.3).
        if (act == Act::BF16 && T > 16) {
            const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 63) / 64), static_cast<unsigned>((T + 63) / 64));
            hipLaunchKernelGGL(dsa_indexer_scores_wmma_kernel, grid_sc, dim3(128), 0, stream,
                               static_cast<const uint16_t *>(q_idx), static_cast<const uint16_t *>(k_cache), w_idx,
                               scores_ws, scores_ld, T, pos0, H_idx, topk, weights_scale, block_table,
                               page_stride_elems);
        } else if (H_idx <= 4) {
            if (act == Act::BF16) {
                if (T == 1) {
                    const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 15) / 16), 1u);
                    hipLaunchKernelGGL((dsa_indexer_scores_coalesced_kernel<uint16_t, 1, 4>), grid_sc, dim3(256), 0,
                                       stream, static_cast<const uint16_t *>(q_idx),
                                       static_cast<const uint16_t *>(k_cache), w_idx, scores_ws, scores_ld, T, pos0,
                                       H_idx, D_idx, topk, weights_scale, block_table, page_stride_elems);
                } else if (T == 2) {
                    const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 15) / 16), 1u);
                    hipLaunchKernelGGL((dsa_indexer_scores_coalesced_kernel<uint16_t, 2, 4>), grid_sc, dim3(256), 0,
                                       stream, static_cast<const uint16_t *>(q_idx),
                                       static_cast<const uint16_t *>(k_cache), w_idx, scores_ws, scores_ld, T, pos0,
                                       H_idx, D_idx, topk, weights_scale, block_table, page_stride_elems);
                } else if (T <= 4) {
                    const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 15) / 16), 1u);
                    hipLaunchKernelGGL((dsa_indexer_scores_coalesced_kernel<uint16_t, 4, 4>), grid_sc, dim3(256), 0,
                                       stream, static_cast<const uint16_t *>(q_idx),
                                       static_cast<const uint16_t *>(k_cache), w_idx, scores_ws, scores_ld, T, pos0,
                                       H_idx, D_idx, topk, weights_scale, block_table, page_stride_elems);
                } else if (T <= 8) {
                    const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 15) / 16), 1u);
                    hipLaunchKernelGGL((dsa_indexer_scores_coalesced_kernel<uint16_t, 8, 4>), grid_sc, dim3(256), 0,
                                       stream, static_cast<const uint16_t *>(q_idx),
                                       static_cast<const uint16_t *>(k_cache), w_idx, scores_ws, scores_ld, T, pos0,
                                       H_idx, D_idx, topk, weights_scale, block_table, page_stride_elems);
                } else if (T <= 15) {
                    const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 15) / 16), 1u);
                    hipLaunchKernelGGL((dsa_indexer_scores_coalesced_kernel<uint16_t, 15, 4>), grid_sc, dim3(256), 0,
                                       stream, static_cast<const uint16_t *>(q_idx),
                                       static_cast<const uint16_t *>(k_cache), w_idx, scores_ws, scores_ld, T, pos0,
                                       H_idx, D_idx, topk, weights_scale, block_table, page_stride_elems);
                } else {
                    const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 15) / 16),
                                       static_cast<unsigned>((T + 15) / 16));
                    hipLaunchKernelGGL((dsa_indexer_scores_coalesced_kernel<uint16_t, 16, 4>), grid_sc, dim3(256), 0,
                                       stream, static_cast<const uint16_t *>(q_idx),
                                       static_cast<const uint16_t *>(k_cache), w_idx, scores_ws, scores_ld, T, pos0,
                                       H_idx, D_idx, topk, weights_scale, block_table, page_stride_elems);
                }
            } else {
                const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 15) / 16), static_cast<unsigned>((T + 15) / 16));
                hipLaunchKernelGGL((dsa_indexer_scores_coalesced_kernel<float, 16, 4>), grid_sc, dim3(256), 0, stream,
                                   static_cast<const float *>(q_idx), static_cast<const float *>(k_cache), w_idx,
                                   scores_ws, scores_ld, T, pos0, H_idx, D_idx, topk, weights_scale, block_table,
                                   page_stride_elems);
            }
        } else {
            const dim3 grid_sc(static_cast<unsigned>((pos0 + T + 15) / 16), static_cast<unsigned>((T + 7) / 8));
            if (act == Act::BF16) {
                hipLaunchKernelGGL((dsa_indexer_scores_coalesced_kernel<uint16_t, 8, 8>), grid_sc, dim3(256), 0,
                                   stream, static_cast<const uint16_t *>(q_idx),
                                   static_cast<const uint16_t *>(k_cache), w_idx, scores_ws, scores_ld, T, pos0,
                                   H_idx, D_idx, topk, weights_scale, block_table, page_stride_elems);
            } else {
                hipLaunchKernelGGL((dsa_indexer_scores_coalesced_kernel<float, 8, 8>), grid_sc, dim3(256), 0, stream,
                                   static_cast<const float *>(q_idx), static_cast<const float *>(k_cache), w_idx,
                                   scores_ws, scores_ld, T, pos0, H_idx, D_idx, topk, weights_scale, block_table,
                                   page_stride_elems);
            }
        }
        FAF_HIP_CHECK(hipGetLastError(), "dsa_indexer_scores launch");
    }

    const int64_t P_max = pos0 + T;
    if (P_max > 32768 && topk <= 4096 && topk_ws != nullptr && P_max > topk) {
        uint32_t *fw = static_cast<uint32_t *>(topk_ws);
        const int nb = static_cast<int>((P_max + kCollectChunk - 1) / kCollectChunk);
        hipLaunchKernelGGL(dsa_topk_filter_bound_kernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                           scores_ws, scores_ld, fw, T, pos0, topk);
        hipLaunchKernelGGL(dsa_topk_filter_collect_kernel,
                           dim3(static_cast<unsigned>(nb), static_cast<unsigned>(T)), dim3(256), 0, stream, scores_ws,
                           scores_ld, fw, T, pos0, topk);
        hipLaunchKernelGGL(dsa_topk_filter_exact_kernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream,
                           scores_ws, scores_ld, fw, topk_out, T, pos0, topk);
    } else {
        hipLaunchKernelGGL(dsa_topk_row_kernel, dim3(static_cast<unsigned>(T)), dim3(256), 0, stream, scores_ws,
                           scores_ld, topk_out, T, pos0, topk);
    }
    FAF_HIP_CHECK(hipGetLastError(), "dsa_topk launch");
}

void dsa_indexer_weights_proj(const void *x, const float *w_f32, float *out_f32, int64_t T, int64_t H_idx, int64_t D,
                              float scale, Act act, hipStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(static_cast<unsigned>(H_idx), static_cast<unsigned>(T));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(dsa_indexer_weights_proj_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(x), w_f32, out_f32, T, H_idx, D, scale);
    } else {
        hipLaunchKernelGGL(dsa_indexer_weights_proj_kernel<float>, grid, dim3(256), 0, stream,
                           static_cast<const float *>(x), w_f32, out_f32, T, H_idx, D, scale);
    }
    FAF_HIP_CHECK(hipGetLastError(), "dsa_indexer_weights_proj launch");
}

void copy_k_idx(const void *k_in, void *k_cache, int64_t T, int64_t pos0, int64_t D, Act act, hipStream_t stream,
                const int32_t *block_table, int64_t page_stride_bytes) {
    if (T <= 0) return;
    const int64_t elem_bytes = (act == Act::BF16) ? 2 : 4;
    if (block_table != nullptr) {
        FAF_CHECK(page_stride_bytes > 0 && (page_stride_bytes % elem_bytes) == 0,
                    "copy_k_idx: invalid page_stride_bytes=", page_stride_bytes);
    }
    const int64_t page_stride_elems = block_table ? (page_stride_bytes / elem_bytes) : 0;
    const dim3 grid(static_cast<unsigned>((T * D + 255) / 256));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(copy_k_idx_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(k_in), static_cast<uint16_t *>(k_cache), T, pos0, D,
                           block_table, page_stride_elems);
    } else {
        hipLaunchKernelGGL(copy_k_idx_kernel<float>, grid, dim3(256), 0, stream, static_cast<const float *>(k_in),
                           static_cast<float *>(k_cache), T, pos0, D, block_table, page_stride_elems);
    }
    FAF_HIP_CHECK(hipGetLastError(), "copy_k_idx launch");
}

void layernorm_f32_copy_k_idx(const void *k_in, const float *norm_w, const float *norm_b, void *k_cache, int64_t T,
                              int64_t pos0, int64_t D, float eps, Act act, hipStream_t stream,
                              const int32_t *block_table, int64_t page_stride_bytes) {
    if (T <= 0) return;
    FAF_CHECK(D == 128, "layernorm_f32_copy_k_idx: expected D=128, got ", D);
    const int64_t elem_bytes = (act == Act::BF16) ? 2 : 4;
    if (block_table != nullptr) {
        FAF_CHECK(page_stride_bytes > 0 && (page_stride_bytes % elem_bytes) == 0,
                    "layernorm_f32_copy_k_idx: invalid page_stride_bytes=", page_stride_bytes);
    }
    const int64_t page_stride_elems = block_table ? (page_stride_bytes / elem_bytes) : 0;
    const dim3 grid(static_cast<unsigned>(T));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(layernorm_f32_copy_k_idx_kernel<uint16_t>, grid, dim3(128), 0, stream,
                           static_cast<const uint16_t *>(k_in), norm_w, norm_b, static_cast<uint16_t *>(k_cache), T,
                           pos0, eps, block_table, page_stride_elems);
    } else {
        hipLaunchKernelGGL(layernorm_f32_copy_k_idx_kernel<float>, grid, dim3(128), 0, stream,
                           static_cast<const float *>(k_in), norm_w, norm_b, static_cast<float *>(k_cache), T, pos0,
                           eps, block_table, page_stride_elems);
    }
    FAF_HIP_CHECK(hipGetLastError(), "layernorm_f32_copy_k_idx launch");
}

}  // namespace faf::kernels
