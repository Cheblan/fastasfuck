#include "kernels/fwht.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/ht4_device.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <cstdint>

namespace strix::kernels {

namespace {

constexpr int kFwhtWaves = 4;
constexpr int kFwhtThreads = kFwhtWaves * 32;
constexpr int64_t kMaxGridY = 65535;

template <typename InT>
__device__ __forceinline__ void fwht_load4_scale_rot_f16(const InT *xp, const float *su_row, int64_t col0, int lane,
                                                         uint16_t *dst) {
    float v0, v1, v2, v3;
    if constexpr (sizeof(InT) == 2) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(xp + col0);
        v0 = fwht_bf16_to_f32((uint16_t)(raw.x & 0xFFFFu));
        v1 = fwht_bf16_to_f32((uint16_t)(raw.x >> 16));
        v2 = fwht_bf16_to_f32((uint16_t)(raw.y & 0xFFFFu));
        v3 = fwht_bf16_to_f32((uint16_t)(raw.y >> 16));
    } else {
        const float4 raw = *reinterpret_cast<const float4 *>(xp + col0);
        v0 = raw.x;
        v1 = raw.y;
        v2 = raw.z;
        v3 = raw.w;
    }

    if (su_row != nullptr) {
        const float4 s = *reinterpret_cast<const float4 *>(su_row + col0);
        v0 *= s.x;
        v1 *= s.y;
        v2 *= s.z;
        v3 *= s.w;
    }

    fwht128_wave(v0, v1, v2, v3, lane);

    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;

    uint2 out;
    out.x = (uint32_t)fwht_f32_to_f16(v0) | ((uint32_t)fwht_f32_to_f16(v1) << 16);
    out.y = (uint32_t)fwht_f32_to_f16(v2) | ((uint32_t)fwht_f32_to_f16(v3) << 16);
    *reinterpret_cast<uint2 *>(dst + col0) = out;
}

template <typename OutT>
__device__ __forceinline__ void fwht_store4(OutT *yp, float v0, float v1, float v2, float v3) {
    if constexpr (sizeof(OutT) == 2) {
        uint2 out;
        out.x = (uint32_t)fwht_f32_to_bf16(v0) | ((uint32_t)fwht_f32_to_bf16(v1) << 16);
        out.y = (uint32_t)fwht_f32_to_bf16(v2) | ((uint32_t)fwht_f32_to_bf16(v3) << 16);
        *reinterpret_cast<uint2 *>(yp) = out;
    } else {
        *reinterpret_cast<float4 *>(yp) = make_float4(v0, v1, v2, v3);
    }
}

template <typename InT>
__global__ void __launch_bounds__(kFwhtThreads, 4)
    fwht128_in_f16_kernel(const InT *__restrict__ x, const float *__restrict__ su, uint16_t *__restrict__ x_rot_f16,
                          int64_t M, int64_t K) {
    const int64_t blk = (int64_t)blockIdx.x * kFwhtWaves + (int64_t)(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= K) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + (int64_t)lane * 4;
    for (int64_t m = (int64_t)blockIdx.y; m < M; m += (int64_t)gridDim.y) {
        fwht_load4_scale_rot_f16(x + m * K, su, col0, lane, x_rot_f16 + m * K);
    }
}

template <typename InT>
__global__ void __launch_bounds__(kFwhtThreads, 4)
    fwht128_in_f16_experts_kernel(const InT *__restrict__ in, const float *__restrict__ su, const int32_t *__restrict__ ids,
                                  int64_t E, int64_t A, uint16_t *__restrict__ x_rot_f16, int64_t S, int64_t K,
                                  bool su_per_expert, bool in_stride_by_slot, uint32_t *__restrict__ err) {
    const int64_t blk = (int64_t)blockIdx.x * kFwhtWaves + (int64_t)(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= K) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + (int64_t)lane * 4;
    for (int64_t slot = (int64_t)blockIdx.y; slot < S; slot += (int64_t)gridDim.y) {
        const int32_t id = ids[slot];
        if (id < 0 || id >= E) {
            if (blk == 0 && lane == 0) ht4_record_bad_expert(err, id, slot);
            const uint32_t nan16 = 0x7e007e00u;
            *reinterpret_cast<uint2 *>(x_rot_f16 + slot * K + col0) = make_uint2(nan16, nan16);
            continue;
        }
        const int64_t in_row = in_stride_by_slot ? slot : (slot / A);
        const float *su_row = (su != nullptr) ? (su_per_expert ? su + (int64_t)id * K : su) : nullptr;
        fwht_load4_scale_rot_f16(in + in_row * K, su_row, col0, lane, x_rot_f16 + slot * K);
    }
}

template <typename OutT>
__global__ void __launch_bounds__(kFwhtThreads, 4)
    fwht128_out_kernel(const float *__restrict__ y_rot, const float *__restrict__ sv, OutT *__restrict__ y, int64_t M,
                       int64_t N) {
    const int64_t blk = (int64_t)blockIdx.x * kFwhtWaves + (int64_t)(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= N) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + (int64_t)lane * 4;
    for (int64_t m = (int64_t)blockIdx.y; m < M; m += (int64_t)gridDim.y) {
        const float4 raw = *reinterpret_cast<const float4 *>(y_rot + m * N + col0);
        float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
        fwht128_wave(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        if (sv != nullptr) {
            const float4 s = *reinterpret_cast<const float4 *>(sv + col0);
            v0 *= s.x;
            v1 *= s.y;
            v2 *= s.z;
            v3 *= s.w;
        }
        fwht_store4(y + m * N + col0, v0, v1, v2, v3);
    }
}

template <typename OutT, bool OutRotF16>
__global__ void __launch_bounds__(kFwhtThreads, 4)
    fwht128_out_swiglu_kernel(const float *__restrict__ y_rot, const float *__restrict__ sv, OutT *__restrict__ h,
                              int64_t S, int64_t I, const int32_t *__restrict__ ids, int64_t E,
                              uint32_t *__restrict__ err, const float *__restrict__ down_su, bool down_su_per_expert) {
    static_assert(!OutRotF16 || sizeof(OutT) == 2, "OutRotF16 requires 16-bit h output");
    const int64_t blk = (int64_t)blockIdx.x * kFwhtWaves + (int64_t)(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= I) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + (int64_t)lane * 4;
    const int64_t N = 2 * I;

    for (int64_t slot = (int64_t)blockIdx.y; slot < S; slot += (int64_t)gridDim.y) {
        int32_t id = 0;
        if (ids != nullptr) {
            id = ids[slot];
            if (id < 0 || id >= E) {
                if (blk == 0 && lane == 0) ht4_record_bad_expert(err, id, slot);
                if constexpr (sizeof(OutT) == 2) {
                    const uint32_t nan16 = OutRotF16 ? 0x7e007e00u : 0x7fc07fc0u;
                    *reinterpret_cast<uint2 *>(h + slot * I + col0) = make_uint2(nan16, nan16);
                } else {
                    const float qnan = __int_as_float(0x7fc00000);
                    *reinterpret_cast<float4 *>(h + slot * I + col0) = make_float4(qnan, qnan, qnan, qnan);
                }
                continue;
            }
        }

        const float4 rg = *reinterpret_cast<const float4 *>(y_rot + slot * N + col0);
        const float4 ru = *reinterpret_cast<const float4 *>(y_rot + slot * N + I + col0);
        float g0 = rg.x, g1 = rg.y, g2 = rg.z, g3 = rg.w;
        float u0 = ru.x, u1 = ru.y, u2 = ru.z, u3 = ru.w;
        fwht128_wave(g0, g1, g2, g3, lane);
        fwht128_wave(u0, u1, u2, u3, lane);

        g0 *= kInvSqrt128;
        g1 *= kInvSqrt128;
        g2 *= kInvSqrt128;
        g3 *= kInvSqrt128;
        u0 *= kInvSqrt128;
        u1 *= kInvSqrt128;
        u2 *= kInvSqrt128;
        u3 *= kInvSqrt128;

        if (sv != nullptr) {
            const float *sv_row = (ids != nullptr) ? (sv + (int64_t)id * N) : sv;
            const float4 sg = *reinterpret_cast<const float4 *>(sv_row + col0);
            const float4 su = *reinterpret_cast<const float4 *>(sv_row + I + col0);
            g0 *= sg.x;
            g1 *= sg.y;
            g2 *= sg.z;
            g3 *= sg.w;
            u0 *= su.x;
            u1 *= su.y;
            u2 *= su.z;
            u3 *= su.w;
        }

        constexpr bool kBf16Round = (sizeof(OutT) == 2);
        float h0 = ht4_swiglu_val<kBf16Round>(g0, u0);
        float h1 = ht4_swiglu_val<kBf16Round>(g1, u1);
        float h2 = ht4_swiglu_val<kBf16Round>(g2, u2);
        float h3 = ht4_swiglu_val<kBf16Round>(g3, u3);

        if constexpr (OutRotF16) {
            // Round through BF16 (when OutT=BF16) then multiply by down_su and FWHT-128 -> FP16.
            h0 = ht4_as_stored<true>(h0);
            h1 = ht4_as_stored<true>(h1);
            h2 = ht4_as_stored<true>(h2);
            h3 = ht4_as_stored<true>(h3);
            if (down_su != nullptr) {
                const float *dsu_row = (ids != nullptr && down_su_per_expert) ? (down_su + (int64_t)id * I) : down_su;
                const float4 ds = *reinterpret_cast<const float4 *>(dsu_row + col0);
                h0 *= ds.x;
                h1 *= ds.y;
                h2 *= ds.z;
                h3 *= ds.w;
            }
            fwht128_wave(h0, h1, h2, h3, lane);
            h0 *= kInvSqrt128;
            h1 *= kInvSqrt128;
            h2 *= kInvSqrt128;
            h3 *= kInvSqrt128;
            uint2 out;
            out.x = (uint32_t)fwht_f32_to_f16(h0) | ((uint32_t)fwht_f32_to_f16(h1) << 16);
            out.y = (uint32_t)fwht_f32_to_f16(h2) | ((uint32_t)fwht_f32_to_f16(h3) << 16);
            *reinterpret_cast<uint2 *>(h + slot * I + col0) = out;
        } else {
            fwht_store4(h + slot * I + col0, h0, h1, h2, h3);
        }
    }
}

template <typename OutT, bool SvPerExpert>
__global__ void __launch_bounds__(kFwhtThreads, 4)
    fwht128_out_combine_kernel(const float *__restrict__ y_rot, const float *__restrict__ sv,
                               const int32_t *__restrict__ ids, const float *__restrict__ coef, OutT *__restrict__ y,
                               int64_t M, int64_t A, int64_t E, int64_t N, uint32_t *__restrict__ err) {
    const int64_t blk = (int64_t)blockIdx.x * kFwhtWaves + (int64_t)(threadIdx.x >> 5);
    if (blk * kFwhtBlockElems >= N) return;
    const int lane = (int)(threadIdx.x & 31);
    const int64_t col0 = blk * kFwhtBlockElems + (int64_t)lane * 4;

    for (int64_t m = (int64_t)blockIdx.y; m < M; m += (int64_t)gridDim.y) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        bool ok = true;
        for (int64_t a = 0; a < A; ++a) {
            const int64_t slot = m * A + a;
            const int32_t id = ids[slot];
            if (id < 0 || id >= E) {
                if (blk == 0 && lane == 0) ht4_record_bad_expert(err, id, slot);
                ok = false;
                break;
            }
            const float c = coef[slot];
            const float4 raw = *reinterpret_cast<const float4 *>(y_rot + slot * N + col0);
            if constexpr (SvPerExpert) {
                float v0 = raw.x, v1 = raw.y, v2 = raw.z, v3 = raw.w;
                fwht128_wave(v0, v1, v2, v3, lane);
                v0 *= kInvSqrt128;
                v1 *= kInvSqrt128;
                v2 *= kInvSqrt128;
                v3 *= kInvSqrt128;
                if (sv != nullptr) {
                    const float4 s = *reinterpret_cast<const float4 *>(sv + (int64_t)id * N + col0);
                    v0 *= s.x;
                    v1 *= s.y;
                    v2 *= s.z;
                    v3 *= s.w;
                }
                acc0 = fmaf(c, v0, acc0);
                acc1 = fmaf(c, v1, acc1);
                acc2 = fmaf(c, v2, acc2);
                acc3 = fmaf(c, v3, acc3);
            } else {
                // Linearity of FWHT-128: sum weighted rotated vectors FIRST, run FWHT + sv ONCE!
                acc0 = fmaf(c, raw.x, acc0);
                acc1 = fmaf(c, raw.y, acc1);
                acc2 = fmaf(c, raw.z, acc2);
                acc3 = fmaf(c, raw.w, acc3);
            }
        }
        if (!ok) {
            const float qnan = __int_as_float(0x7fc00000);
            fwht_store4(y + m * N + col0, qnan, qnan, qnan, qnan);
            continue;
        }
        if constexpr (!SvPerExpert) {
            fwht128_wave(acc0, acc1, acc2, acc3, lane);
            acc0 *= kInvSqrt128;
            acc1 *= kInvSqrt128;
            acc2 *= kInvSqrt128;
            acc3 *= kInvSqrt128;
            if (sv != nullptr) {
                const float4 s = *reinterpret_cast<const float4 *>(sv + col0);
                acc0 *= s.x;
                acc1 *= s.y;
                acc2 *= s.z;
                acc3 *= s.w;
            }
        }
        fwht_store4(y + m * N + col0, acc0, acc1, acc2, acc3);
    }
}

}  // namespace

void fwht128_in_f16(const void *x, const float *su, uint16_t *x_rot_f16, int64_t M, int64_t K, Act act,
                    hipStream_t stream) {
    STRIX_CHECK(K > 0 && (K % 128) == 0, "fwht128_in_f16: K must be positive and a multiple of 128");
    STRIX_CHECK(act == Act::BF16 || act == Act::F32, "fwht128_in_f16: unsupported act ", (int)act);
    if (M <= 0) return;
    ht4_check_aligned16("fwht128_in_f16", "x", x);
    ht4_check_aligned16("fwht128_in_f16", "x_rot_f16", x_rot_f16);
    if (su != nullptr) ht4_check_aligned16("fwht128_in_f16", "su", su);
    const int64_t es = act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("fwht128_in_f16", "x_rot_f16", x_rot_f16, M * K * 2, "x", x, M * K * es);

    const int64_t blocks = K / kFwhtBlockElems;
    const dim3 grid((unsigned int)((blocks + kFwhtWaves - 1) / kFwhtWaves),
                    (unsigned int)(M < kMaxGridY ? M : kMaxGridY));
    const dim3 block(kFwhtThreads);
    if (act == Act::BF16) {
        hipLaunchKernelGGL(fwht128_in_f16_kernel<uint16_t>, grid, block, 0, stream,
                           static_cast<const uint16_t *>(x), su, x_rot_f16, M, K);
    } else {
        hipLaunchKernelGGL(fwht128_in_f16_kernel<float>, grid, block, 0, stream, static_cast<const float *>(x), su,
                           x_rot_f16, M, K);
    }
    STRIX_HIP_CHECK_LAUNCH("fwht128_in_f16 ", act_name(act), " M=", M, " K=", K);
}

void fwht128_in_f16_experts(const void *in, const float *su, int64_t E, const int32_t *ids, uint16_t *x_rot_f16,
                            int64_t M, int64_t A, int64_t K, bool su_per_expert, bool in_stride_by_slot, Act act,
                            uint32_t *err, hipStream_t stream) {
    STRIX_CHECK(E > 0 && A > 0 && K > 0 && (K % 128) == 0,
                "fwht128_in_f16_experts: invalid dimensions E=", E, " A=", A, " K=", K);
    STRIX_CHECK(act == Act::BF16 || act == Act::F32, "fwht128_in_f16_experts: unsupported act ", (int)act);
    if (M <= 0) return;
    STRIX_CHECK(ids != nullptr, "fwht128_in_f16_experts: null ids");
    ht4_check_aligned16("fwht128_in_f16_experts", "in", in);
    ht4_check_aligned16("fwht128_in_f16_experts", "x_rot_f16", x_rot_f16);
    if (su != nullptr) ht4_check_aligned16("fwht128_in_f16_experts", "su", su);

    const int64_t S = M * A;
    const int64_t blocks = K / kFwhtBlockElems;
    const dim3 grid((unsigned int)((blocks + kFwhtWaves - 1) / kFwhtWaves),
                    (unsigned int)(S < kMaxGridY ? S : kMaxGridY));
    const dim3 block(kFwhtThreads);
    if (act == Act::BF16) {
        hipLaunchKernelGGL(fwht128_in_f16_experts_kernel<uint16_t>, grid, block, 0, stream,
                           static_cast<const uint16_t *>(in), su, ids, E, A, x_rot_f16, S, K, su_per_expert,
                           in_stride_by_slot, err);
    } else {
        hipLaunchKernelGGL(fwht128_in_f16_experts_kernel<float>, grid, block, 0, stream, static_cast<const float *>(in),
                           su, ids, E, A, x_rot_f16, S, K, su_per_expert, in_stride_by_slot, err);
    }
    STRIX_HIP_CHECK_LAUNCH("fwht128_in_f16_experts ", act_name(act), " M=", M, " A=", A, " K=", K);
}

void fwht128_out(const float *y_rot, const float *sv, void *y, int64_t M, int64_t N, Act out_act, hipStream_t stream) {
    STRIX_CHECK(N > 0 && (N % 128) == 0, "fwht128_out: N must be positive and a multiple of 128");
    STRIX_CHECK(out_act == Act::BF16 || out_act == Act::F32, "fwht128_out: unsupported out_act ", (int)out_act);
    if (M <= 0) return;
    ht4_check_aligned16("fwht128_out", "y_rot", y_rot);
    ht4_check_aligned16("fwht128_out", "y", y);
    if (sv != nullptr) ht4_check_aligned16("fwht128_out", "sv", sv);
    const int64_t es = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("fwht128_out", "y", y, M * N * es, "y_rot", y_rot, M * N * 4);

    const int64_t blocks = N / kFwhtBlockElems;
    const dim3 grid((unsigned int)((blocks + kFwhtWaves - 1) / kFwhtWaves),
                    (unsigned int)(M < kMaxGridY ? M : kMaxGridY));
    const dim3 block(kFwhtThreads);
    if (out_act == Act::BF16) {
        hipLaunchKernelGGL(fwht128_out_kernel<uint16_t>, grid, block, 0, stream, y_rot, sv,
                           static_cast<uint16_t *>(y), M, N);
    } else {
        hipLaunchKernelGGL(fwht128_out_kernel<float>, grid, block, 0, stream, y_rot, sv, static_cast<float *>(y), M,
                           N);
    }
    STRIX_HIP_CHECK_LAUNCH("fwht128_out ", act_name(out_act), " M=", M, " N=", N);
}

void fwht128_out_swiglu(const float *y_rot, const float *sv, void *h, int64_t S, int64_t I, Act out_act,
                        hipStream_t stream, const int32_t *ids, int64_t E, uint32_t *err, const float *down_su,
                        bool down_su_per_expert, bool force_down_rot_f16) {
    STRIX_CHECK(I > 0 && (I % 128) == 0, "fwht128_out_swiglu: I must be positive and a multiple of 128");
    STRIX_CHECK(out_act == Act::BF16 || out_act == Act::F32, "fwht128_out_swiglu: unsupported out_act ",
                (int)out_act);
    if (S <= 0) return;
    ht4_check_aligned16("fwht128_out_swiglu", "y_rot", y_rot);
    ht4_check_aligned16("fwht128_out_swiglu", "h", h);
    if (sv != nullptr) ht4_check_aligned16("fwht128_out_swiglu", "sv", sv);
    if (down_su != nullptr) ht4_check_aligned16("fwht128_out_swiglu", "down_su", down_su);
    if (ids != nullptr) STRIX_CHECK(E > 0, "fwht128_out_swiglu: E must be > 0 when ids != nullptr");

    const bool out_rot = force_down_rot_f16 || (down_su != nullptr);
    STRIX_CHECK(!out_rot || out_act == Act::BF16, "fwht128_out_swiglu: out_rot F16 output requires BF16 out_act");
    const int64_t es = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("fwht128_out_swiglu", "h", h, S * I * es, "y_rot", y_rot, S * 2 * I * 4);

    const int64_t blocks = I / kFwhtBlockElems;
    const dim3 grid((unsigned int)((blocks + kFwhtWaves - 1) / kFwhtWaves),
                    (unsigned int)(S < kMaxGridY ? S : kMaxGridY));
    const dim3 block(kFwhtThreads);
    if (out_act == Act::BF16) {
        if (out_rot) {
            hipLaunchKernelGGL((fwht128_out_swiglu_kernel<uint16_t, true>), grid, block, 0, stream, y_rot, sv,
                               static_cast<uint16_t *>(h), S, I, ids, E, err, down_su, down_su_per_expert);
        } else {
            hipLaunchKernelGGL((fwht128_out_swiglu_kernel<uint16_t, false>), grid, block, 0, stream, y_rot, sv,
                               static_cast<uint16_t *>(h), S, I, ids, E, err, nullptr, false);
        }
    } else {
        hipLaunchKernelGGL((fwht128_out_swiglu_kernel<float, false>), grid, block, 0, stream, y_rot, sv,
                           static_cast<float *>(h), S, I, ids, E, err, nullptr, false);
    }
    STRIX_HIP_CHECK_LAUNCH("fwht128_out_swiglu ", act_name(out_act), out_rot ? " +rot_f16" : "", " S=", S, " I=", I);
}

void fwht128_out_combine(const float *y_rot, const float *sv, const int32_t *ids, const float *coef, void *y, int64_t M,
                         int64_t A, int64_t E, int64_t N, bool sv_per_expert, Act out_act, uint32_t *err,
                         hipStream_t stream) {
    STRIX_CHECK(E > 0 && A > 0 && N > 0 && (N % 128) == 0, "fwht128_out_combine: invalid dimensions");
    STRIX_CHECK(out_act == Act::BF16 || out_act == Act::F32, "fwht128_out_combine: unsupported out_act ",
                (int)out_act);
    if (M <= 0) return;
    STRIX_CHECK(ids != nullptr && coef != nullptr, "fwht128_out_combine: null ids/coef");
    ht4_check_aligned16("fwht128_out_combine", "y_rot", y_rot);
    ht4_check_aligned16("fwht128_out_combine", "y", y);
    if (sv != nullptr) ht4_check_aligned16("fwht128_out_combine", "sv", sv);
    const int64_t es = out_act == Act::BF16 ? 2 : 4;
    ht4_check_no_overlap("fwht128_out_combine", "y", y, M * N * es, "y_rot", y_rot, M * A * N * 4);

    const int64_t blocks = N / kFwhtBlockElems;
    const dim3 grid((unsigned int)((blocks + kFwhtWaves - 1) / kFwhtWaves),
                    (unsigned int)(M < kMaxGridY ? M : kMaxGridY));
    const dim3 block(kFwhtThreads);
    auto launch = [&](auto *yt) {
        using T = std::remove_pointer_t<decltype(yt)>;
        if (sv_per_expert) {
            hipLaunchKernelGGL((fwht128_out_combine_kernel<T, true>), grid, block, 0, stream, y_rot, sv, ids, coef,
                               yt, M, A, E, N, err);
        } else {
            hipLaunchKernelGGL((fwht128_out_combine_kernel<T, false>), grid, block, 0, stream, y_rot, sv, ids, coef,
                               yt, M, A, E, N, err);
        }
    };
    if (out_act == Act::BF16) launch(static_cast<uint16_t *>(y));
    else launch(static_cast<float *>(y));
    STRIX_HIP_CHECK_LAUNCH("fwht128_out_combine ", act_name(out_act), sv_per_expert ? " sv_exp" : " sv_shared",
                           " M=", M, " A=", A, " N=", N);
}

}  // namespace strix::kernels
