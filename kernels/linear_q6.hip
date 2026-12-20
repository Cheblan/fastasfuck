#include "kernels/linear_q6.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/linear_q_common.hpp"

#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace faf::kernels {

namespace {

constexpr int kThreads = kDenseQThreads;
constexpr int kWideRowsPerPass = kDenseQWideRowsPerPass;
constexpr int kChunk = 32;  // 32 codes per lane per load (16 bytes lo + 8 bytes hi)

using HighBitsQ6 = QuantTraits<6>::HighBits;

template <typename TY, int G, bool P16 = false>
__global__ void __launch_bounds__(kThreads)
    linear_q6_wide_rw2_kernel(const uint16_t *x, const uint8_t *q, const uint16_t *scale, const uint16_t *minv, TY *y,
                              int64_t M, int64_t N, int64_t K, int KS) {
    __shared__ float part[kThreads / 32][2][kWideRowsPerPass];
    const int lane = threadIdx.x % warpSize;
    const int wave = faf_uniform_i32(threadIdx.x / warpSize);
    const int64_t n0 = ((int64_t)blockIdx.x * (blockDim.x / warpSize / KS) + wave / KS) * 2;
    const int ks = wave % KS;
    const int64_t m0 = (int64_t)blockIdx.y * kWideRowsPerPass;
    const int rows = (int)((M - m0) < kWideRowsPerPass ? (M - m0) : kWideRowsPerPass);

    float acc[2][kWideRowsPerPass];
#pragma unroll
    for (int rw = 0; rw < 2; ++rw)
#pragma unroll
        for (int r = 0; r < kWideRowsPerPass; ++r) acc[rw][r] = 0.f;

    if (n0 < N) {
        for (int64_t k = ((int64_t)ks * warpSize + lane) * kChunk; k < K; k += (int64_t)KS * warpSize * kChunk) {
            uint32_t cp[2][kChunk / 2];
            float s_v[2], mn_v[2];
#pragma unroll
            for (int rw = 0; rw < 2; ++rw) {
                const int64_t n = n0 + rw;
                if (n < N) {
                    uint4 lo;
                    HighBitsQ6 hb;
                    QuantTraits<6>::load_w<G, P16>(q, scale, minv, n, K, k, lo, hb, s_v[rw], mn_v[rw]);
                    const uint32_t words[4] = {lo.x, lo.y, lo.z, lo.w};
#pragma unroll
                    for (int p = 0; p < kChunk / 2; ++p) cp[rw][p] = QuantTraits<6>::code_pair(words, hb, p);
                }
            }
            for (int r = 0; r < rows; ++r) {
                const uint4 *xp = reinterpret_cast<const uint4 *>(x + (m0 + r) * K + k);
                const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3];
                const uint32_t xw0[4] = {u0.x, u0.y, u0.z, u0.w};
                const uint32_t xw1[4] = {u1.x, u1.y, u1.z, u1.w};
                const uint32_t xw2[4] = {u2.x, u2.y, u2.z, u2.w};
                const uint32_t xw3[4] = {u3.x, u3.y, u3.z, u3.w};
                float xs0 = 0.f, xs1 = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) xs0 = dot2(xw0[j], kOnePair, xs0);
#pragma unroll
                for (int j = 0; j < 4; ++j) xs0 = dot2(xw1[j], kOnePair, xs0);
#pragma unroll
                for (int j = 0; j < 4; ++j) xs1 = dot2(xw2[j], kOnePair, xs1);
#pragma unroll
                for (int j = 0; j < 4; ++j) xs1 = dot2(xw3[j], kOnePair, xs1);
#pragma unroll
                for (int rw = 0; rw < 2; ++rw) {
                    if (n0 + rw < N) {
                        float d0 = 0.f, d1 = 0.f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) d0 = dot2(xw0[j], cp[rw][j], d0);
#pragma unroll
                        for (int j = 0; j < 4; ++j) d0 = dot2(xw1[j], cp[rw][4 + j], d0);
                        acc[rw][r] = fmaf(s_v[rw], d0, fmaf(mn_v[rw], xs0, acc[rw][r]));
#pragma unroll
                        for (int j = 0; j < 4; ++j) d1 = dot2(xw2[j], cp[rw][8 + j], d1);
#pragma unroll
                        for (int j = 0; j < 4; ++j) d1 = dot2(xw3[j], cp[rw][12 + j], d1);
                        acc[rw][r] = fmaf(s_v[rw], d1, fmaf(mn_v[rw], xs1, acc[rw][r]));
                    }
                }
            }
        }
    }
#pragma unroll
    for (int rw = 0; rw < 2; ++rw)
#pragma unroll
        for (int r = 0; r < kWideRowsPerPass; ++r)
            for (int off = warpSize / 2; off > 0; off >>= 1) acc[rw][r] += __shfl_xor(acc[rw][r], off);
    if (KS == 1) {
        if (lane == 0)
            for (int rw = 0; rw < 2; ++rw)
                if (n0 + rw < N)
                    for (int r = 0; r < rows; ++r) store(y, (m0 + r) * N + n0 + rw, acc[rw][r]);
        return;
    }
    if (lane == 0)
#pragma unroll
        for (int rw = 0; rw < 2; ++rw)
#pragma unroll
            for (int r = 0; r < kWideRowsPerPass; ++r) part[wave][rw][r] = acc[rw][r];
    __syncthreads();
    if (lane == 0 && ks == 0)
        for (int rw = 0; rw < 2; ++rw)
            if (n0 + rw < N)
                for (int r = 0; r < rows; ++r) {
                    float v = 0.f;
                    for (int i = 0; i < KS; ++i) v += part[wave + i][rw][r];
                    store(y, (m0 + r) * N + n0 + rw, v);
                }
}

// Split-K factor: waves per output row, ~2048 codes a wave - linear_q4's rule (the same 32 codes per lane step).
template <typename TY>
void launch_wide_rw2(const char *fn, const uint16_t *x, const Q6DeviceView &w, TY *y, int64_t M, int KS,
                     hipStream_t stream) {
    const int waves = kThreads / device_warp_size(kThreads);
    FAF_CHECK(KS >= 1 && waves % KS == 0, fn, ": split-K factor ", KS, " must divide the ", waves, " waves of a block");
    const int64_t rows_per_block = (waves / KS) * 2;
    const dim3 grid((unsigned)((w.N + rows_per_block - 1) / rows_per_block),
                    (unsigned)((M + kWideRowsPerPass - 1) / kWideRowsPerPass)),
        block(kThreads);
    auto go = [&](auto p16_c) {
        constexpr bool P16 = decltype(p16_c)::value;
        switch (w.G) {
            case 32: linear_q6_wide_rw2_kernel<TY, 32, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            case 64: linear_q6_wide_rw2_kernel<TY, 64, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            case 128: linear_q6_wide_rw2_kernel<TY, 128, P16><<<grid, block, 0, stream>>>(x, w.q, w.scale, w.minv, y, M, w.N, w.K, KS); break;
            default: FAF_FAIL(fn, ": group size ", w.G, " unsupported (32, 64 or 128)");
        }
    };
    if (w.layout == WeightLayout::Panel16) go(std::true_type{});
    else go(std::false_type{});
}

template <typename TX, typename TY>
void launch(const char *fn, const TX *x, const Q6DeviceView &w, TY *y, int64_t M, hipStream_t stream) {
    if constexpr (std::is_same_v<TX, uint16_t>) {
        if (M >= 10) {
            launch_wide_rw2<TY>(fn, x, w, y, M, linear_q_split_k<6>(w.K), stream);
            return;
        }
    }
    linear_q_launch_dense<6>(fn, x, w, y, M, stream);
}

}  // namespace

void linear_q6(const void *x, const Q6DeviceView &w, void *y, int64_t M, Act act, hipStream_t stream) {
    linear_q6(x, w, y, M, act, act, stream);
}

void linear_q6(const void *x, const Q6DeviceView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    constexpr const char *fn = "linear_q6";
    linear_q_validate_dense<6>(fn, x, w, y, M, act, out_act);

    if (act == Act::F32) launch<float, float>(fn, static_cast<const float *>(x), w, static_cast<float *>(y), M, stream);
    else if (out_act == Act::F32)
        launch<uint16_t, float>(fn, static_cast<const uint16_t *>(x), w, static_cast<float *>(y), M, stream);
    else launch<uint16_t, uint16_t>(fn, static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(y), M, stream);
    FAF_HIP_CHECK_LAUNCH(fn, " ", act_name(act), "->", act_name(out_act), " M=", M, " N=", w.N, " K=", w.K, " G=", w.G);
}

}  // namespace faf::kernels
