#pragma once

// Internal helpers shared by HT4 linear and MoE kernels (included by .hip files only).

#include "common/check.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/types.hpp"

#include <cstdint>

namespace strix::kernels {

inline void ht4_check_aligned16(const char *fn, const char *what, const void *p) {
    STRIX_CHECK(p != nullptr, fn, ": null ", what);
    STRIX_CHECK(reinterpret_cast<uintptr_t>(p) % 16 == 0, fn, ": ", what, " (", p, ") is not 16-byte aligned");
}

inline void ht4_check_no_overlap(const char *fn, const char *a_name, const void *a, int64_t a_bytes,
                                 const char *b_name, const void *b, int64_t b_bytes) {
    if (a == nullptr || b == nullptr || a_bytes <= 0 || b_bytes <= 0) return;
    const auto pa = reinterpret_cast<uintptr_t>(a);
    const auto pb = reinterpret_cast<uintptr_t>(b);
    STRIX_CHECK(pa + (uintptr_t)a_bytes <= pb || pb + (uintptr_t)b_bytes <= pa, fn, ": ", a_name, " [", a, ", +",
                a_bytes, " B) overlaps ", b_name, " [", b, ", +", b_bytes, " B)");
}

inline void ht4_check_acts(const char *fn, Act act, Act out_act) {
    STRIX_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported input act ", (int)act);
    STRIX_CHECK(out_act == act || (act == Act::BF16 && out_act == Act::F32), fn, ": unsupported out_act ",
                (int)out_act, " for input act ", act_name(act));
}

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)

typedef _Float16 ht4_f16x2 __attribute__((ext_vector_type(2)));

template <bool UseU24>
__device__ __forceinline__ uint32_t ht4_hash_u16(uint32_t state16_masked) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (UseU24) {
        // Full-rate 24-bit muls speed up VALU-bound decode kernels; WMMA kernels prefer 1-issue v_mul_lo_u32.
        uint32_t lo, hi, h;
        asm("v_mul_u32_u24 %0, %3, 0xd12d\n\t"
            "v_mul_u32_u24 %1, %3, 0x83dc\n\t"
            "v_lshl_add_u32 %2, %1, 16, %0"
            : "=&v"(lo), "=v"(hi), "=v"(h)
            : "v"(state16_masked));
        return h;
    }
#endif
    return state16_masked * 0x83dcd12du;
}

template <bool UseU24 = true>
__device__ __forceinline__ float ht4_codebook_f32_u16(uint32_t state16_masked) {
    const uint32_t h = ht4_hash_u16<UseU24>(state16_masked);
    const uint32_t s = __builtin_amdgcn_sad_u8(h, 0u, 0u);
    // 1774 / 262144 = 887 / 131072 (exact IEEE FP32); 905216 / 262144 = 442 / 128 = 3.453125 (exact IEEE FP32)
    return fmaf((float)s, 0.00676727294921875f, -3.453125f);
}

__device__ __forceinline__ uint16_t ht4_codebook_f16_bits_u16(uint32_t state16_masked) {
    const _Float16 hf = (_Float16)ht4_codebook_f32_u16<true>(state16_masked);
    uint16_t bits;
    __builtin_memcpy(&bits, &hf, sizeof(bits));
    return bits;
}

template <bool UseU24>
__device__ __forceinline__ uint32_t ht4_pack_f16x2_u32(uint32_t s_lo, uint32_t s_hi) {
    const ht4_f16x2 v = {(_Float16)ht4_codebook_f32_u16<UseU24>(s_lo), (_Float16)ht4_codebook_f32_u16<UseU24>(s_hi)};
    return __builtin_bit_cast(uint32_t, v);
}

template <bool UseU24 = true>
__device__ __forceinline__ void ht4_decode_u32_to_f16x2_4(uint32_t prev, uint32_t cur, uint32_t &p01, uint32_t &p23,
                                                          uint32_t &p45, uint32_t &p67) {
    const uint32_t s0 = __builtin_amdgcn_alignbit(prev, cur, 28) & 0xFFFFu;
    const uint32_t s1 = __builtin_amdgcn_alignbit(prev, cur, 24) & 0xFFFFu;
    const uint32_t s2 = __builtin_amdgcn_alignbit(prev, cur, 20) & 0xFFFFu;
    const uint32_t s3 = cur >> 16;
    const uint32_t s4 = __builtin_amdgcn_ubfe(cur, 12, 16);
    const uint32_t s5 = __builtin_amdgcn_ubfe(cur, 8, 16);
    const uint32_t s6 = __builtin_amdgcn_ubfe(cur, 4, 16);
    const uint32_t s7 = cur & 0xFFFFu;

    p01 = ht4_pack_f16x2_u32<UseU24>(s0, s1);
    p23 = ht4_pack_f16x2_u32<UseU24>(s2, s3);
    p45 = ht4_pack_f16x2_u32<UseU24>(s4, s5);
    p67 = ht4_pack_f16x2_u32<UseU24>(s6, s7);
}

__device__ __forceinline__ float ht4_fdot2_u32(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(ht4_f16x2, a), __builtin_bit_cast(ht4_f16x2, b), acc, false);
}

__device__ __forceinline__ float ht4_silu_f32(float v) { return v / (1.0f + expf(-v)); }

template <bool Bf16Round>
__device__ __forceinline__ float ht4_as_stored(float v) {
    if constexpr (Bf16Round) return fwht_bf16_to_f32(fwht_f32_to_bf16(v));
    return v;
}

template <bool Bf16Round>
__device__ __forceinline__ float ht4_swiglu_val(float vg, float vu) {
    const float g = ht4_as_stored<Bf16Round>(vg);
    const float u = ht4_as_stored<Bf16Round>(vu);
    return ht4_as_stored<Bf16Round>(ht4_silu_f32(g)) * u;
}

__device__ __forceinline__ void ht4_record_bad_expert(uint32_t *err, int32_t id, int64_t slot) {
    if (err != nullptr && atomicCAS(&err[0], 0u, 1u) == 0u) {
        err[1] = (uint32_t)id;
        err[2] = (uint32_t)slot;
    }
}

#endif

}  // namespace strix::kernels
