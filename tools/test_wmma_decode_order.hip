// Does the gfx11 matrix unit give the decode path's bits when it visits K in the decode path's order, and is it faster?
//
// The decode kernels add up K in fixed dot2 chains, so 1..16 rows give the same bits. The WMMA kernels visit K in
// another order (Q8..Q4 also round each weight to FP16) and give other bits, which is why solo verifies stop at 16
// rows. If one WMMA is the same as eight dot2 steps from C (pairs 0-1, 2-3, ... 14-15), a WMMA kernel that follows
// the decode arithmetic and order repeats those bits.
//
// 1. Instruction: v_wmma_f32_16x16x16_{bf16,f16} against the dot2 chain, one tile and two chained tiles.
// 2. Kernels: probe kernels in decode order against linear_ht4_raw_decode and linear_q{8,6,5,4} at M = 1.
//    Controls that must differ: the probe kernels with the pairs of a tile reversed (order alone), and today's WMMA
//    kernels. The relative error of the latter shows that they compute the same product.
// 3. Timing: decode path, probe kernel and today's WMMA kernel. Weight copies rotate, so no launch finds its weights
//    in MALL (32 MB). The affine probe time includes its xsum pass, and today's affine time includes linear_pack_x_f16.
//
// Everything is generated here. The probe kernels are a first version: a slow one does not prove the order is slow.
//
// Run: test_wmma_decode_order [--small] [--trials N]
//   --small   128 output rows and two weight copies (emulator). Times are then meaningless.
//   --trials  timed trials after two warm-up rounds (default 7, 0 = no timing)
// Exit: 0 = same bits and all controls differ, 1 = mismatch on a finite output, 2 = a control did not differ.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/ht4_device.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/linear_q5.hpp"
#include "kernels/linear_q6.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/linear_q_common.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/math_utils.hpp"
#include "kernels/wmma.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace faf::kernels::decode_order {

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

template <bool BF>
__device__ __forceinline__ float chain_dot2(uint32_t a, uint32_t b, float c) {
    if constexpr (BF) return dot2(a, b, c);
    else return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2, a), __builtin_bit_cast(f16x2, b), c, false);
}

template <bool BF>
__device__ __forceinline__ wmma_f32x8 tile_mul(const wmma_u32x8 &a, const wmma_u32x8 &b, const wmma_f32x8 &c) {
    if constexpr (BF) return wmma_bf16(__builtin_bit_cast(wmma_bf16x16, a), __builtin_bit_cast(wmma_bf16x16, b), c);
    else return wmma_f16(__builtin_bit_cast(wmma_f16x16, a), __builtin_bit_cast(wmma_f16x16, b), c);
}

template <bool BF>
__device__ __forceinline__ float half_to_f32(uint32_t pair, int i) {
    const uint32_t h = (pair >> (16 * i)) & 0xffffu;
    if constexpr (BF) return __uint_as_float(h << 16);
    else return (float)__builtin_bit_cast(_Float16, (uint16_t)h);
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Instruction. x, w: [T][TK][16 rows][8 pairs]. out: [4][T][256] = WMMA, dot2 chain, reversed chain, FMA chain.
// ---------------------------------------------------------------------------------------------------------------------
template <bool BF, int TK>
__global__ void __launch_bounds__(32) instr_wmma_kernel(const uint32_t *x, const uint32_t *w, float *out) {
    const int lane = (int)threadIdx.x, r = lane % 16;
    const int64_t t = blockIdx.x;
    wmma_f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < TK; ++k) {
        wmma_u32x8 a, b;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            a[p] = x[((t * TK + k) * 16 + r) * 8 + p];
            b[p] = w[((t * TK + k) * 16 + r) * 8 + p];
        }
        acc = tile_mul<BF>(a, b, acc);
    }
#pragma unroll
    for (int v = 0; v < 8; ++v) out[t * 256 + wmma_c_row(v) * 16 + r] = acc[v];
}

template <bool BF, int TK>
__global__ void __launch_bounds__(256) instr_dot2_kernel(const uint32_t *x, const uint32_t *w, float *out, int64_t T) {
    const int m = (int)threadIdx.x / 16, n = (int)threadIdx.x % 16;
    const int64_t t = blockIdx.x;
    const auto at = [&](const uint32_t *v, int row, int p) { return v[((t * TK + p / 8) * 16 + row) * 8 + p % 8]; };
    float fwd = 0.f, rev = 0.f, fma = 0.f;
    for (int p = 0; p < TK * 8; ++p) {
        const uint32_t a = at(x, m, p), b = at(w, n, p);
        const int q = TK * 8 - 1 - p;
        fwd = chain_dot2<BF>(a, b, fwd);
        rev = chain_dot2<BF>(at(x, m, q), at(w, n, q), rev);
        fma = fmaf(half_to_f32<BF>(a, 0), half_to_f32<BF>(b, 0), fma);
        fma = fmaf(half_to_f32<BF>(a, 1), half_to_f32<BF>(b, 1), fma);
    }
    const int64_t at_out = t * 256 + threadIdx.x;
    out[T * 256 + at_out] = fwd;
    out[2 * T * 256 + at_out] = rev;
    out[3 * T * 256 + at_out] = fma;
}

// ---------------------------------------------------------------------------------------------------------------------
// 2a. HT4. linear_ht4_decode_*: wave w of KS holds two chains per output (tile halves) over tiles w, w + KS, ...;
// then half 0 + half 1, then the waves in order from 0. Two steps of one chain make one K = 16 WMMA.
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t prev_lane(uint32_t x, int lane) {  // ht4_prev_lane_dpp (kernels/linear_ht4.hip)
    uint32_t shr;
    asm("v_mov_b32_dpp %0, %1 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(shr) : "v"(x));
    const uint32_t seam = (uint32_t)__builtin_amdgcn_permlanex16((int)x, (int)x, 0x0000000fu, 0x0000000fu, true, false);
    return ((lane & 15) == 0) ? seam : shr;
}

__device__ __forceinline__ uint32_t other_half(uint32_t v) {  // the same word of lane ^ 16
    return (uint32_t)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210u, 0xfedcba98u, true, false);
}

template <int KS, int MT, bool REV>
__global__ void __launch_bounds__(KS * 32) FAF_CUMODE
    ht4_order_kernel(const uint16_t *__restrict__ x, const uint32_t *__restrict__ q, float *__restrict__ y, int64_t M,
                     int64_t N, int64_t K) {
    __shared__ float red[KS][MT][8][32];
    const int wave = faf_uniform_i32((int)(threadIdx.x >> 5)), lane = (int)(threadIdx.x & 31), r = lane % 16;
    const int64_t nt = blockIdx.x, kT = K >> 4;
    const uint32_t *w = q + (nt * kT) * 32 + lane;

    struct Step {
        uint32_t code[2];
        uint4 x[MT][2][2];  // [row tile][chain step][tile half]
    };
    const auto load = [&](int64_t kt) {
        Step s;
        const uint4 zero = make_uint4(0, 0, 0, 0);
        const bool two = kt + KS < kT;  // an odd chain ends in a zero step, which changes nothing
        s.code[0] = w[kt * 32];
        s.code[1] = two ? w[(kt + KS) * 32] : 0u;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int64_t m = mt * 16 + r;
            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m < M ? m : 0) * K + kt * 16);
            s.x[mt][0][0] = m < M ? xp[0] : zero;
            s.x[mt][0][1] = m < M ? xp[1] : zero;
            s.x[mt][1][0] = m < M && two ? xp[KS * 2] : zero;
            s.x[mt][1][1] = m < M && two ? xp[KS * 2 + 1] : zero;
        }
        return s;
    };

    wmma_f32x8 acc[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
    if (wave < kT) {
        Step cur = load(wave);
        for (int64_t kt = wave; kt < kT; kt += 2 * KS) {
            const int64_t next_kt = kt + 2 * KS;
            Step next = cur;
            if (next_kt < kT) next = load(next_kt);
            uint32_t d[8];
            ht4_decode_u32_to_f16x2_4<true>(prev_lane(cur.code[0], lane), cur.code[0], d[0], d[1], d[2], d[3]);
            ht4_decode_u32_to_f16x2_4<true>(prev_lane(cur.code[1], lane), cur.code[1], d[4], d[5], d[6], d[7]);
            wmma_u32x8 b[2];
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t o = other_half(d[p]);
                const int at = REV ? 7 - p : p;
                b[0][at] = lane < 16 ? d[p] : o;
                b[1][at] = lane < 16 ? o : d[p];
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 u = cur.x[mt][0][h], v = cur.x[mt][1][h];
                    const wmma_u32x8 a = REV ? wmma_u32x8{v.w, v.z, v.y, v.x, u.w, u.z, u.y, u.x}
                                             : wmma_u32x8{u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
                    acc[mt][h] = tile_mul<false>(a, b[h], acc[mt][h]);
                }
            }
            cur = next;
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int v = 0; v < 8; ++v) red[wave][mt][v][lane] = acc[mt][0][v] + acc[mt][1][v];
    lds_barrier();
    if (wave >= 8) return;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int64_t m = mt * 16 + wmma_c_row(wave);
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < KS; ++k) s += red[k][mt][wave][lane];
        if (m < M) y[m * N + nt * 16 + r] = s;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2b. Q8/Q6/Q5/Q4, Panel16. linear_q_dense_kernel: chunk c belongs to lane c % 32 of split c / 32 % KS. A chain starts
// from 0 for every 16 codes (Q4: 32), enters the lane's sum as fma(s, dot, fma(mn, xsum, acc)), then the xor tree joins
// the 32 lanes and the splits are added in order. xsum does not depend on the output row, so one pass computes it.
// ---------------------------------------------------------------------------------------------------------------------
template <int Bits> constexpr int kChainCodes = Bits == 4 ? 32 : 16;  // codes per dot2 chain
template <int Bits> constexpr int kGroup = Bits == 4 ? 128 : 64;      // scale groups as served

// xs: [M / 16][chain][16], rows in the order of the WMMA accumulator: even rows of the tile, then odd rows.
template <int CODES>
__global__ void __launch_bounds__(256) xsum_kernel(const uint16_t *__restrict__ x, float *__restrict__ xs, int64_t M,
                                                   int64_t K) {
    const int64_t chains = K / CODES, i = (int64_t)blockIdx.x * 256 + threadIdx.x, m = i / chains, c = i % chains;
    if (m >= (M + 15) / 16 * 16) return;
    float s = 0.f;
    if (m < M) {
        const uint4 *xp = reinterpret_cast<const uint4 *>(x + m * K + c * CODES);
#pragma unroll
        for (int j = 0; j < CODES / 8; ++j) {
            const uint4 u = xp[j];
            s = dot2(u.w, kOnePair, dot2(u.z, kOnePair, dot2(u.y, kOnePair, dot2(u.x, kOnePair, s))));
        }
    }
    xs[(m / 16 * chains + c) * 16 + (m & 1) * 8 + (m & 15) / 2] = s;
}

template <int Bits, int MT, bool REV>
__global__ void __launch_bounds__(256) FAF_CUMODE
    affine_order_kernel(const uint16_t *__restrict__ x, const float *__restrict__ xs, const uint8_t *__restrict__ q,
                        const uint16_t *__restrict__ scale, const uint16_t *__restrict__ minv, float *__restrict__ y,
                        int64_t M, int64_t N, int64_t K, int KS) {
    using Traits = QuantTraits<Bits>;
    constexpr int kCodes = Traits::kChunk, kTiles = kCodes / 16;         // per chunk
    constexpr int kChains = kCodes / kChainCodes<Bits>, kTk = kTiles / kChains;  // chains per chunk, WMMAs per chain
    __shared__ float red[8][MT][8][32];
    const int wave = faf_uniform_i32((int)(threadIdx.x >> 5)), lane = (int)(threadIdx.x & 31), r = lane % 16;
    const int64_t nt = blockIdx.x, n = nt * 16 + r, chunks = K / kCodes, chains = K / kChainCodes<Bits>;

    // Weights are always fetched one chunk ahead. The rows are shared by all output tiles and stay cached, so the
    // variants that would need more than 200 VGPRs for them fetch them late.
    constexpr bool kRowsAhead = MT == 1 || kTiles == 1;
    struct Weights {
        uint4 lo;
        typename Traits::HighBits hb;
        float s, mn;
    };
    struct Rows {
        uint4 x[MT][kTiles][2], xsum[MT][kChains][2];
    };
    const auto load_weights = [&](int64_t c) {
        Weights d;
        Traits::template load_w<kGroup<Bits>, true>(q, scale, minv, n, K, c * kCodes, d.lo, d.hb, d.s, d.mn);
        return d;
    };
    const auto load_rows = [&](int64_t c) {
        Rows d;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int64_t m = mt * 16 + r;
            const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m < M ? m : 0) * K + c * kCodes);
            const uint4 *sp =
                reinterpret_cast<const uint4 *>(xs + ((mt * chains + c * kChains) * 16 + (lane / 16) * 8));
#pragma unroll
            for (int j = 0; j < kTiles * 2; ++j) d.x[mt][j / 2][j % 2] = m < M ? xp[j] : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int j = 0; j < kChains; ++j) d.xsum[mt][j][0] = sp[j * 4], d.xsum[mt][j][1] = sp[j * 4 + 1];
        }
        return d;
    };

    float total[MT] = {};
    for (int ks = 0; ks < KS; ++ks) {
        // This wave runs lanes wave + {0, 16, 8, 24} of the split and joins them as the xor tree does.
        const auto first = [&](int j) { return (int64_t)ks * 32 + wave + (j & 1) * 16 + (j >> 1) * 8; };
        const auto settle = [&](int &j, int64_t &c) {
            while (j < 4 && c >= chunks) {
                if (++j < 4) c = first(j);
            }
        };
        wmma_f32x8 acc[MT], s0[MT], s1[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) acc[mt] = s0[mt] = s1[mt] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
        const auto join = [&](int j) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (j == 0) s0[mt] = acc[mt];
                else if (j == 1) s0[mt] += acc[mt];
                else if (j == 2) s1[mt] = acc[mt];
                else s0[mt] += s1[mt] + acc[mt];
                acc[mt] = wmma_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        };
        int j = 0, next_j = 0;
        int64_t c = first(0);
        settle(next_j, c);
        for (; j < next_j; ++j) join(j);
        if (j < 4) {
            Rows rows = load_rows(c);
            Weights cur = load_weights(c);
            while (j < 4) {
                int64_t next_c = c + (int64_t)KS * 32;
                settle(next_j, next_c);
                Rows next_rows = rows;
                Weights next = cur;
                if (next_j < 4) {
                    if constexpr (kRowsAhead) next_rows = load_rows(next_c);
                    next = load_weights(next_c);
                }
                const uint32_t words[4] = {cur.lo.x, cur.lo.y, cur.lo.z, cur.lo.w};
                uint32_t cp[kCodes / 2];
#pragma unroll
                for (int p = 0; p < kCodes / 2; ++p) cp[p] = Traits::code_pair(words, cur.hb, p);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                    for (int ch = 0; ch < kChains; ++ch) {
                        wmma_f32x8 dot = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                        for (int k = 0; k < kTk; ++k) {
                            const int tile = ch * kTk + (REV ? kTk - 1 - k : k);
                            const uint4 u = rows.x[mt][tile][0], v = rows.x[mt][tile][1];
                            const wmma_u32x8 a = REV ? wmma_u32x8{v.w, v.z, v.y, v.x, u.w, u.z, u.y, u.x}
                                                     : wmma_u32x8{u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
                            wmma_u32x8 b;
#pragma unroll
                            for (int p = 0; p < 8; ++p) b[p] = cp[tile * 8 + (REV ? 7 - p : p)];
                            dot = tile_mul<true>(a, b, dot);
                        }
                        const uint4 e = rows.xsum[mt][ch][0], f = rows.xsum[mt][ch][1];
                        const wmma_u32x8 sum_bits = {e.x, e.y, e.z, e.w, f.x, f.y, f.z, f.w};
                        const wmma_f32x8 xsum = __builtin_bit_cast(wmma_f32x8, sum_bits);
#pragma unroll
                        for (int v8 = 0; v8 < 8; ++v8)
                            acc[mt][v8] = fmaf(cur.s, dot[v8], fmaf(cur.mn, xsum[v8], acc[mt][v8]));
                    }
                }
                for (; j < next_j; ++j) join(j);
                c = next_c;
                cur = next;
                if constexpr (kRowsAhead) rows = next_rows;
                else if (j < 4) rows = load_rows(c);
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int v = 0; v < 8; ++v) red[wave][mt][v][lane] = s0[mt][v];
        lds_barrier();
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const auto a = [&](int b) { return red[b][mt][wave][lane]; };
            const float t = ((a(0) + a(4)) + (a(2) + a(6))) + ((a(1) + a(5)) + (a(3) + a(7)));
            total[mt] = KS == 1 ? t : total[mt] + t;
        }
        if (ks + 1 < KS) lds_barrier();
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int64_t m = mt * 16 + wmma_c_row(wave);
        if (m < M) y[m * N + n] = total[mt];
    }
}

}  // namespace faf::kernels::decode_order

using namespace faf;
using namespace faf::kernels;
namespace probe = faf::kernels::decode_order;

namespace {

constexpr int64_t kRows = 32;
constexpr int64_t kM[] = {1, 2, 4, 8, 12, 16, 24, 32};
constexpr size_t kColdBytes = 96ull << 20;  // weight bytes per timed lap: three times MALL
constexpr int kKinds = 4;
constexpr const char *kKindName[kKinds] = {"gaussian", "mixed exponents", "cancelling pairs", "70% +0 or -0"};

bool g_small = false;
int g_trials = 7;
int64_t g_outputs = 0, g_finite = 0, g_wrong = 0, g_wrong_finite = 0;
int g_dead_controls = 0;
std::string g_summary;

template <typename T>
struct Dev {
    T *p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { FAF_HIP_CHECK(hipMalloc(&p, n * sizeof(T)), "hipMalloc"); }
    explicit Dev(const std::vector<T> &h) : Dev(h.size()) {
        FAF_HIP_CHECK(hipMemcpy(p, h.data(), n * sizeof(T), hipMemcpyHostToDevice), "h2d");
    }
    ~Dev() {
        if (p) (void)hipFree(p);
    }
    Dev(Dev &&o) noexcept : p(std::exchange(o.p, nullptr)), n(o.n) {}
    Dev &operator=(Dev &&) = delete;
    std::vector<T> host() const {
        std::vector<T> h(n);
        FAF_HIP_CHECK(hipDeviceSynchronize(), "sync");
        FAF_HIP_CHECK(hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "d2h");
        return h;
    }
};

uint16_t to_half(float f, bool bf) {
    uint16_t b;
    if (!bf) {
        const _Float16 h = (_Float16)f;
        std::memcpy(&b, &h, 2);
        return b;
    }
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);  // finite inputs only
}

// One value of input kind `kind`; prev is the value before it. No kind can overflow FP32, so the outputs stay finite.
float draw(std::mt19937 &rng, int kind, int64_t k, float prev, float row_scale) {
    std::normal_distribution<float> gauss;
    if (kind == 0) return gauss(rng) * row_scale;
    if (kind == 2 && (k & 1)) return -prev;
    if (kind == 3 && rng() % 10 < 7) return (rng() & 1) ? 0.f : -0.f;
    return gauss(rng) * std::ldexp(1.f, (int)(rng() % 14) - 8);
}

std::vector<uint16_t> make_x(std::mt19937 &rng, int kind, int64_t rows, int64_t K, bool bf) {
    std::vector<uint16_t> x((size_t)(rows * K));
    for (int64_t m = 0; m < rows; ++m) {
        const float scale = std::ldexp(1.f, (int)(rng() % 9) - 4);
        float v = 0.f;
        for (int64_t k = 0; k < K; ++k) {
            v = draw(rng, kind, k, v, scale);
            x[(size_t)(m * K + k)] = to_half(v, bf);
        }
    }
    return x;
}

struct Diff {
    int64_t n = 0, finite = 0, wrong = 0, wrong_finite = 0;
    double err2 = 0, ref2 = 0;
    void add(const Diff &d) {
        n += d.n, finite += d.finite, wrong += d.wrong, wrong_finite += d.wrong_finite, err2 += d.err2, ref2 += d.ref2;
    }
    double rel() const { return std::sqrt(err2 / ref2); }
};

Diff compare(const float *ref, const float *got, int64_t n, const char *what = nullptr) {
    Diff d;
    d.n = n;
    for (int64_t i = 0; i < n; ++i) {
        const bool fin = std::isfinite(ref[i]), bad = std::memcmp(ref + i, got + i, 4) != 0;
        d.finite += fin;
        if (fin) {
            d.err2 += ((double)got[i] - ref[i]) * ((double)got[i] - ref[i]);
            d.ref2 += (double)ref[i] * ref[i];
        }
        d.wrong_finite += fin && bad;
        if (bad && !d.wrong++ && what) {
            uint32_t a, b;
            std::memcpy(&a, ref + i, 4);
            std::memcpy(&b, got + i, 4);
            std::printf("  MISMATCH %s: output %lld, decode %08x, matrix unit %08x\n", what, (long long)i, a, b);
        }
    }
    return d;
}

void count(const Diff &d) {
    g_outputs += d.n, g_finite += d.finite, g_wrong += d.wrong, g_wrong_finite += d.wrong_finite;
}

double pct(const Diff &d) { return 100.0 * (double)d.wrong / (double)d.n; }

// --- 1. instruction --------------------------------------------------------------------------------------------------

template <bool BF, int TK>
void instruction_case(std::mt19937 &rng, int kind) {
    const int64_t T = g_small ? 64 : 4096;
    const std::vector<uint16_t> hx = make_x(rng, kind, T * TK * 16, 16, BF);
    std::vector<uint16_t> hw((size_t)(T * TK * 256));  // integer codes (affine) and small signed values (HT4, MXFP4)
    for (size_t i = 0; i < hw.size(); ++i)
        hw[i] = to_half((i / 256) & 1 ? (float)(rng() % 256) : ((float)(rng() % 129) - 64.f) / 32.f, BF);
    std::vector<uint32_t> px(hx.size() / 2), pw(hw.size() / 2);
    std::memcpy(px.data(), hx.data(), hx.size() * 2);
    std::memcpy(pw.data(), hw.data(), hw.size() * 2);
    Dev<uint32_t> x(px), w(pw);
    Dev<float> out((size_t)(4 * T * 256));
    const dim3 grid((unsigned)T);
    hipLaunchKernelGGL((probe::instr_wmma_kernel<BF, TK>), grid, dim3(32), 0, nullptr, x.p, w.p, out.p);
    hipLaunchKernelGGL((probe::instr_dot2_kernel<BF, TK>), grid, dim3(256), 0, nullptr, x.p, w.p, out.p, T);
    FAF_HIP_CHECK_LAUNCH("instruction_case");
    const std::vector<float> o = out.host();
    const int64_t n = T * 256;
    const std::string name = std::string(BF ? "BF16" : "F16") + " K=" + std::to_string(TK * 16) + " " + kKindName[kind];
    const Diff d = compare(&o[(size_t)n], &o[0], n, name.c_str());
    const Diff rev = compare(&o[(size_t)n], &o[(size_t)(2 * n)], n);
    const Diff fma = compare(&o[(size_t)n], &o[(size_t)(3 * n)], n);
    count(d);
    if (!rev.wrong || !fma.wrong) ++g_dead_controls;
    std::printf("%-4s %2d  %-17s %9lld %9lld %10lld | %8.1f%% %8.1f%%\n", BF ? "BF16" : "F16", TK * 16, kKindName[kind],
                (long long)d.n, (long long)d.finite, (long long)d.wrong, pct(rev), pct(fma));
}

// --- 2. and 3. kernels -----------------------------------------------------------------------------------------------

struct Paths {
    // (first input row, rows, weight copy, y): launches on the null stream
    using Run = std::function<void(int64_t, int64_t, int, float *)>;
    Run decode, order, reversed, today;
};

struct Stat {
    double mean = 0, sd = 0;
};

Stat stat(const std::vector<double> &v) {
    Stat s;
    for (double x : v) s.mean += x / (double)v.size();
    for (double x : v) s.sd += (x - s.mean) * (x - s.mean) / (double)v.size();
    s.sd = std::sqrt(s.sd);
    return s;
}

void kernel_case(const char *name, int64_t N, int64_t K, bool bf, int copies, std::mt19937 &rng, Dev<uint16_t> &x,
                 const Paths &paths) {
    constexpr int nM = (int)std::size(kM);
    std::array<Diff, nM> same{}, self{}, rev{}, today{};
    Dev<float> y((size_t)(kRows * N));
    for (int kind = 0; kind < kKinds; ++kind) {
        const std::vector<uint16_t> hx = make_x(rng, kind, kRows, K, bf);
        FAF_HIP_CHECK(hipMemcpy(x.p, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "x h2d");
        for (int64_t m = 0; m < kRows; ++m) paths.decode(m, 1, 0, y.p + m * N);
        const std::vector<float> ref = y.host();
        const auto run = [&](const Paths::Run &path, int64_t M) {
            FAF_HIP_CHECK(hipMemset(y.p, 0x7b, y.n * 4), "memset");
            path(0, M, copies - 1, y.p);  // the reference reads the first weight copy, everything else the last
            return y.host();
        };
        for (int i = 0; i < nM; ++i) {
            const int64_t M = kM[i];
            const std::string at = std::string(name) + " M=" + std::to_string(M) + " " + kKindName[kind];
            same[i].add(compare(ref.data(), run(paths.order, M).data(), M * N, at.c_str()));
            self[i].add(compare(ref.data(), run(paths.decode, M).data(), M * N));
            rev[i].add(compare(ref.data(), run(paths.reversed, M).data(), M * N));
            today[i].add(compare(ref.data(), run(paths.today, M).data(), M * N));
        }
    }

    std::printf("\n%s, N = %lld, K = %lld\n", name, (long long)N, (long long)K);
    std::string ratios;
    std::printf("   M   outputs    finite mismatch | reversed    today rel.err |"
                "   decode us        decode order us    today us\n");
    hipEvent_t e0, e1;
    FAF_HIP_CHECK(hipEventCreate(&e0), "event");
    FAF_HIP_CHECK(hipEventCreate(&e1), "event");
    for (int i = 0; i < nM; ++i) {
        const int64_t M = kM[i];
        count(same[i]);
        FAF_CHECK(self[i].wrong == 0, name, ": the decode path itself differs between M = 1 and M = ", M);
        // A control that computes something else entirely would differ too: today's kernels must be close.
        if (!rev[i].wrong || !today[i].wrong || !(today[i].rel() < 1e-2)) ++g_dead_controls;
        std::printf("  %2lld %9lld %9lld %8lld | %7.1f%% %7.1f%% %7.0e |", (long long)M, (long long)same[i].n,
                    (long long)same[i].finite, (long long)same[i].wrong, pct(rev[i]), pct(today[i]), today[i].rel());
        if (g_trials > 0) {
            const Paths::Run *path[3] = {&paths.decode, &paths.order, &paths.today};
            std::vector<double> us[3];
            for (int t = -2; t < g_trials; ++t) {
                for (int s = 0; s < 3; ++s) {
                    const int which = (s + t + 3) % 3;  // interleaved, and each path takes each place in turn
                    FAF_HIP_CHECK(hipEventRecord(e0, nullptr), "record");
                    for (int c = 0; c < copies; ++c) (*path[which])(0, M, c, y.p);
                    FAF_HIP_CHECK(hipEventRecord(e1, nullptr), "record");
                    FAF_HIP_CHECK(hipEventSynchronize(e1), "sync");
                    float ms = 0.f;
                    FAF_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1), "elapsed");
                    if (t >= 0) us[which].push_back((double)ms * 1000.0 / copies);
                }
            }
            const Stat a = stat(us[0]), b = stat(us[1]), c = stat(us[2]);
            std::printf(" %7.1f ± %-5.1f %7.1f ± %-5.1f %5.2fx %7.1f ± %-5.1f", a.mean, a.sd, b.mean, b.sd,
                        a.mean / b.mean, c.mean, c.sd);
            char cell[16];
            std::snprintf(cell, sizeof cell, "%7.2f", a.mean / b.mean);
            ratios += cell;
        }
        std::printf("\n");
    }
    FAF_HIP_CHECK(hipEventDestroy(e0), "event");
    FAF_HIP_CHECK(hipEventDestroy(e1), "event");
    if (g_trials > 0) {
        char head[64];
        std::snprintf(head, sizeof head, "%-28s", name);
        g_summary += head + ratios + "\n";
    }
    std::fflush(stdout);
}

int copies_for(size_t bytes) { return g_small ? 2 : (int)std::max<size_t>(2, (kColdBytes + bytes - 1) / bytes); }

template <typename T>
Dev<T> replicate(const std::vector<T> &h, int copies) {
    Dev<T> d(h.size() * (size_t)copies);
    for (int c = 0; c < copies; ++c)
        FAF_HIP_CHECK(hipMemcpy(d.p + h.size() * (size_t)c, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
                      "h2d");
    return d;
}

void ht4_case(const char *name, int64_t N, int64_t K, std::mt19937 &rng) {
    if (g_small) N = 128;
    std::vector<uint8_t> hq((size_t)(N * K / 2));  // every 4-bit code is valid
    for (size_t i = 0; i < hq.size(); i += 4) {
        const uint32_t v = rng();
        std::memcpy(&hq[i], &v, 4);
    }
    const int copies = copies_for(hq.size());
    Dev<uint8_t> q = replicate(hq, copies);
    Dev<uint16_t> x((size_t)(kRows * K));
    const auto view = [&](int c) {
        Ht4DeviceView w;
        w.q = q.p + hq.size() * (size_t)c, w.N = N, w.K = K;
        return w;
    };
    const auto order = [&](auto rev_c, int64_t m0, int64_t M, int c, float *y) {
        constexpr bool REV = decltype(rev_c)::value;
        const auto *codes = reinterpret_cast<const uint32_t *>(view(c).q);
        const uint16_t *xr = x.p + m0 * K;
        const auto go = [&](auto ks_c, auto mt_c) {
            constexpr int KS = decltype(ks_c)::value, MT = decltype(mt_c)::value;
            const dim3 grid((unsigned)(N / 16)), block(KS * 32);
            hipLaunchKernelGGL((probe::ht4_order_kernel<KS, MT, REV>), grid, block, 0, nullptr, xr, codes, y, M, N, K);
        };
        const auto rows = [&](auto ks_c) {
            if (M <= 16) go(ks_c, std::integral_constant<int, 1>{});
            else go(ks_c, std::integral_constant<int, 2>{});
        };
        if (N <= 4096 && K >= 8192) rows(std::integral_constant<int, 8>{});  // linear_ht4_raw_decode's split
        else rows(std::integral_constant<int, 16>{});
        FAF_HIP_CHECK_LAUNCH("ht4_order_kernel");
    };
    Paths p;
    p.decode = [&](int64_t m0, int64_t M, int c, float *y) {
        for (int64_t m = 0; m < M; m += 16)
            linear_ht4_raw_decode(x.p + (m0 + m) * K, view(c), y + m * N, std::min<int64_t>(16, M - m), nullptr);
    };
    p.order = [&](int64_t m0, int64_t M, int c, float *y) { order(std::false_type{}, m0, M, c, y); };
    p.reversed = [&](int64_t m0, int64_t M, int c, float *y) { order(std::true_type{}, m0, M, c, y); };
    p.today = [&](int64_t m0, int64_t M, int c, float *y) {
        linear_ht4_raw_wmma(x.p + m0 * K, view(c), y, M, nullptr);
    };
    kernel_case(name, N, K, false, copies, rng, x, p);
}

template <int Bits>
void affine_case(const char *name, int64_t N, int64_t K, std::mt19937 &rng) {
    if (g_small) N = 128;
    constexpr int64_t G = probe::kGroup<Bits>;
    constexpr int kCodes = probe::kChainCodes<Bits>;
    std::vector<uint8_t> hq((size_t)(N * K * Bits / 8));  // every code is valid
    for (auto &b : hq) b = (uint8_t)rng();
    std::vector<uint16_t> hs((size_t)(N * K / G)), hm(hs.size());
    for (size_t i = 0; i < hs.size(); ++i) {
        const bool constant = rng() % 64 == 0;  // a group with scale 0
        const float s = constant ? 0.f : std::ldexp(1.f + (float)(rng() % 128) / 128.f, -5 - Bits);
        hs[i] = to_half(s, true);
        const float middle = 0.9f + 0.2f * (float)(rng() % 256) / 256.f;
        hm[i] = to_half(constant ? middle / 64.f : -s * (float)(1 << (Bits - 1)) * middle, true);
    }
    const int copies = copies_for(hq.size());
    Dev<uint8_t> q = replicate(hq, copies);
    Dev<uint16_t> s = replicate(hs, copies), mn = replicate(hm, copies);
    Dev<uint16_t> x((size_t)(kRows * K)), packed((size_t)(kRows * K));
    Dev<float> xs((size_t)(kRows * K / kCodes));
    const auto view = [&](int c) {
        QDeviceViewT<Bits> w;
        w.q = q.p + hq.size() * (size_t)c, w.scale = s.p + hs.size() * (size_t)c, w.minv = mn.p + hs.size() * (size_t)c;
        w.N = N, w.K = K, w.G = G, w.layout = WeightLayout::Panel16;
        return w;
    };
    const auto order = [&](auto rev_c, int64_t m0, int64_t M, int c, float *y) {
        constexpr bool REV = decltype(rev_c)::value;
        const auto w = view(c);
        const uint16_t *xr = x.p + m0 * K;
        const int KS = linear_q_split_k<Bits>(K);
        const int64_t sums = (M + 15) / 16 * 16 * (K / kCodes);
        const dim3 sum_grid((unsigned)((sums + 255) / 256)), grid((unsigned)(N / 16)), block(256);
        hipLaunchKernelGGL((probe::xsum_kernel<kCodes>), sum_grid, block, 0, nullptr, xr, xs.p, M, K);
        const auto go = [&](auto mt_c) {
            constexpr int MT = decltype(mt_c)::value;
            hipLaunchKernelGGL((probe::affine_order_kernel<Bits, MT, REV>), grid, block, 0, nullptr, xr, xs.p, w.q,
                               w.scale, w.minv, y, M, N, K, KS);
        };
        if (M <= 16) go(std::integral_constant<int, 1>{});
        else go(std::integral_constant<int, 2>{});
        FAF_HIP_CHECK_LAUNCH("affine_order_kernel");
    };
    Paths p;
    p.decode = [&](int64_t m0, int64_t M, int c, float *y) {
        const uint16_t *xr = x.p + m0 * K;
        if constexpr (Bits == 8) linear_q8(xr, view(c), y, M, Act::BF16, Act::F32, nullptr);
        else if constexpr (Bits == 6) linear_q6(xr, view(c), y, M, Act::BF16, Act::F32, nullptr);
        else if constexpr (Bits == 5) linear_q5(xr, view(c), y, M, Act::BF16, Act::F32, nullptr);
        else linear_q4(xr, view(c), y, M, Act::BF16, Act::F32, nullptr);
    };
    p.order = [&](int64_t m0, int64_t M, int c, float *y) { order(std::false_type{}, m0, M, c, y); };
    p.reversed = [&](int64_t m0, int64_t M, int c, float *y) { order(std::true_type{}, m0, M, c, y); };
    p.today = [&](int64_t m0, int64_t M, int c, float *y) {
        linear_pack_x_f16(x.p + m0 * K, packed.p, M, K, Act::BF16, nullptr);
        if constexpr (Bits == 8) linear_q8_wmma_packed(packed.p, view(c), y, M, Act::F32, nullptr);
        else if constexpr (Bits == 6) linear_q6_wmma_packed(packed.p, view(c), y, M, Act::F32, nullptr);
        else if constexpr (Bits == 5) linear_q5_wmma_packed(packed.p, view(c), y, M, Act::F32, nullptr);
        else linear_q4_wmma_packed(packed.p, view(c), y, M, Act::F32, nullptr);
    };
    kernel_case(name, N, K, true, copies, rng, x, p);
}

}  // namespace

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--small") g_small = true;
        else if (a == "--trials" && i + 1 < argc) g_trials = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s [--small] [--trials N]\n", argv[0]);
            return 64;
        }
    }
    hipDeviceProp_t prop;
    FAF_HIP_CHECK(hipGetDeviceProperties(&prop, 0), "device");
    std::printf("%s, %s%s, %d trials after 2 warm-up rounds\n", prop.gcnArchName, prop.name,
                g_small ? " (--small: times are meaningless)" : "", g_trials);
    std::mt19937 rng(20261224);

    std::printf("\nInstruction: WMMA against the dot2 chain. Controls that must differ: reversed chain, FMA chain.\n");
    std::printf("type  K  inputs              outputs    finite mismatches | reversed      fma\n");
    for (int kind = 0; kind < kKinds; ++kind) {
        instruction_case<true, 1>(rng, kind);
        instruction_case<true, 2>(rng, kind);
        instruction_case<false, 1>(rng, kind);
        instruction_case<false, 2>(rng, kind);
    }

    std::printf("\nKernels: matrix unit in decode order against the decode path at M = 1, FP32 output, %d input kinds\n"
                "Controls must differ: pairs reversed, and today's WMMA kernels. Speed-up = decode / decode order.\n",
                kKinds);
    ht4_case("HT4 (Mistral 5 shared W1)", 4096, 3072, rng);
    ht4_case("HT4 (Mistral 5 shared W2)", 3072, 4096, rng);
    ht4_case("HT4 (Mistral 5 dense W2)", 3072, 12288, rng);
    affine_case<8>("Q8 G64 (Mistral 5 MoE up)", 3072, 768, rng);
    affine_case<8>("Q8 G64 (Mistral 5 MoE down)", 768, 3072, rng);
    affine_case<6>("Q6 G64 (Qwen 3.8 GDN out)", 2560, 6144, rng);
    affine_case<5>("Q5 G64 (same shape)", 2560, 6144, rng);
    affine_case<4>("Q4 G128 (Qwen 3.8 GDN in)", 16480, 2560, rng);

    if (g_trials > 0) {
        std::printf("\nSPEED: time of the decode path / time in decode order%s\n%-28s",
                    g_small ? " (meaningless with --small)" : "", "M");
        for (int64_t M : kM) std::printf("%7lld", (long long)M);
        std::printf("\n%s", g_summary.c_str());
    }
    std::printf("\nBITS: %lld of %lld outputs differ (%lld of %lld finite ones): the matrix unit %s the decode bits\n",
                (long long)g_wrong, (long long)g_outputs, (long long)g_wrong_finite, (long long)g_finite,
                g_wrong_finite ? "does NOT repeat" : "repeats");
    std::printf("CONTROLS: %s\n",
                g_dead_controls ? "FAILED, a control did not differ (or is not close), so this run proves nothing"
                                : "all differ");
    return g_wrong_finite ? 1 : g_dead_controls ? 2 : 0;
}
