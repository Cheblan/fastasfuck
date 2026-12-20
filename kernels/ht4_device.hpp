#pragma once

// Internal helpers shared by HT4 linear and MoE kernels (included by .hip files only).

#include "common/check.hpp"
#include "kernels/fwht_device.hpp"
#include "kernels/types.hpp"

#include <cstdint>

namespace faf::kernels {

inline void ht4_check_aligned16(const char *fn, const char *what, const void *p) {
    FAF_CHECK(p != nullptr, fn, ": null ", what);
    FAF_CHECK(reinterpret_cast<uintptr_t>(p) % 16 == 0, fn, ": ", what, " (", p, ") is not 16-byte aligned");
}

inline void ht4_check_no_overlap(const char *fn, const char *a_name, const void *a, int64_t a_bytes,
                                 const char *b_name, const void *b, int64_t b_bytes) {
    if (a == nullptr || b == nullptr || a_bytes <= 0 || b_bytes <= 0) return;
    const auto pa = reinterpret_cast<uintptr_t>(a);
    const auto pb = reinterpret_cast<uintptr_t>(b);
    FAF_CHECK(pa + (uintptr_t)a_bytes <= pb || pb + (uintptr_t)b_bytes <= pa, fn, ": ", a_name, " [", a, ", +",
                a_bytes, " B) overlaps ", b_name, " [", b, ", +", b_bytes, " B)");
}

inline void ht4_check_acts(const char *fn, Act act, Act out_act) {
    FAF_CHECK(act == Act::F32 || act == Act::BF16, fn, ": unsupported input act ", (int)act);
    FAF_CHECK(out_act == act || (act == Act::BF16 && out_act == Act::F32), fn, ": unsupported out_act ",
                (int)out_act, " for input act ", act_name(act));
}

#if defined(__HIP_DEVICE_COMPILE__)
#define HT4_CUMODE __attribute__((target("cumode")))
#else
#define HT4_CUMODE
#endif

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)

typedef _Float16 ht4_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int ht4_uniform_i32(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

template <typename T>
__device__ __forceinline__ const T *ht4_uniform_ptr(const T *p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t u = reinterpret_cast<uintptr_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t)u);
    const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t)(u >> 32));
    return reinterpret_cast<const T *>((uint64_t)lo | ((uint64_t)hi << 32));
#else
    return p;
#endif
}

__device__ __forceinline__ uint32_t ht4_saddr_off(uint32_t byte_off) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(byte_off));
#endif
    return byte_off;
}

__device__ __forceinline__ uint32_t ht4_load_u32_saddr(const uint32_t *uniform_base, uint32_t lane_byte_off) {
    const auto *p = reinterpret_cast<const uint8_t *>(uniform_base);
    return *reinterpret_cast<const uint32_t *>(p + (uint64_t)lane_byte_off);
}

__device__ __forceinline__ uint4 ht4_load_u4_saddr(const uint16_t *uniform_base, uint32_t lane_byte_off) {
    const auto *p = reinterpret_cast<const uint8_t *>(uniform_base);
    return *reinterpret_cast<const uint4 *>(p + (uint64_t)lane_byte_off);
}

template <bool HI>
__device__ __forceinline__ uint32_t ht4_hash_u16_pk(uint32_t src) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t r, p;
    const uint32_t c_hi = 0x83dc0000u;
    const uint32_t c_lo = 0xd12du;
    if constexpr (HI) {
        asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r) : "v"(src), "s"(c_hi));
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(p) : "v"(src), "s"(c_lo), "v"(r));
    } else {
        asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(src), "s"(c_hi));
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(src), "s"(c_lo), "v"(r));
    }
    return p;
#else
    const uint32_t s = HI ? (src >> 16) : (src & 0xFFFFu);
    return s * 0x83dcd12du;
#endif
}

template <bool UsePk16, bool HI = false>
__device__ __forceinline__ uint32_t ht4_hash_u16(uint32_t src) {
    if constexpr (UsePk16) {
        return ht4_hash_u16_pk<HI>(src);
    } else {
        const uint32_t s = HI ? (src >> 16) : (src & 0xFFFFu);
        return s * 0x83dcd12du;
    }
}

template <bool UsePk16 = true>
__device__ __forceinline__ float ht4_codebook_f32_u16(uint32_t state16_masked) {
    const uint32_t h = ht4_hash_u16<UsePk16, false>(state16_masked);
    const uint32_t s = __builtin_amdgcn_sad_u8(h, 0u, 0u);
    // 1774 / 262144 = 887 / 131072 (exact IEEE FP32); 905216 / 262144 = 442 / 128 = 3.453125 (exact IEEE FP32)
    return fmaf((float)s, 0.00676727294921875f, -3.453125f);
}

template <bool UsePk16, bool HiLo = false, bool HiHi = false>
__device__ __forceinline__ uint32_t ht4_pack_f16x2_u32(uint32_t src_lo, uint32_t src_hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t h_lo = ht4_hash_u16<UsePk16, HiLo>(src_lo);
    const uint32_t h_hi = ht4_hash_u16<UsePk16, HiHi>(src_hi);
    // 0x6400 + s is exact FP16 (1024 + s) for s in 0..1020 (max 0x67FC, no carry into hi16).
    // Keep 0x64006400u in SGPR ("s") so VOP3 encodes 8-byte instruction without 32-bit inline literal.
    uint32_t pk;
    if constexpr (UsePk16) {
        const uint32_t c_magic = 0x64006400u;
        asm("v_sad_u8 %0, %1, 0, %2" : "=v"(pk) : "v"(h_lo), "s"(c_magic));
        asm("v_sad_hi_u8 %0, %1, 0, %2" : "=v"(pk) : "v"(h_hi), "v"(pk));
    } else {
        const uint32_t f_lo = __builtin_amdgcn_sad_u8(h_lo, 0u, 0x6400u);
        const uint32_t f_hi = __builtin_amdgcn_sad_u8(h_hi, 0u, 0x6400u);
        pk = (f_hi << 16) | f_lo;
    }
    const ht4_f16x2 v = __builtin_bit_cast(ht4_f16x2, pk);
    const ht4_f16x2 a = {(_Float16)0.00676727294921875f, (_Float16)0.00676727294921875f};
    const ht4_f16x2 b = {(_Float16)-10.3828125f, (_Float16)-10.3828125f};
    const ht4_f16x2 res = __builtin_elementwise_fma(v, a, b);
    return __builtin_bit_cast(uint32_t, res);
#else
    const ht4_f16x2 v = {
        (_Float16)ht4_codebook_f32_u16<UsePk16>(HiLo ? (src_lo >> 16) : (src_lo & 0xFFFFu)),
        (_Float16)ht4_codebook_f32_u16<UsePk16>(HiHi ? (src_hi >> 16) : (src_hi & 0xFFFFu)),
    };
    return __builtin_bit_cast(uint32_t, v);
#endif
}

__device__ __forceinline__ uint16_t ht4_codebook_f16_bits_u16(uint32_t state16_masked) {
    return (uint16_t)(ht4_pack_f16x2_u32<true, false, false>(state16_masked, 0u) & 0xFFFFu);
}

template <bool UsePk16 = true>
__device__ __forceinline__ void ht4_decode_u32_to_f16x2_4(uint32_t prev, uint32_t cur, uint32_t &p01, uint32_t &p23,
                                                          uint32_t &p45, uint32_t &p67) {
    if constexpr (UsePk16) {
        const uint32_t s0 = __builtin_amdgcn_alignbit(prev, cur, 28);
        const uint32_t s1 = __builtin_amdgcn_alignbit(prev, cur, 24);
        const uint32_t s2 = __builtin_amdgcn_alignbit(prev, cur, 20);
        const uint32_t s4 = cur >> 12;
        const uint32_t s5 = cur >> 8;
        const uint32_t s6 = cur >> 4;

        p01 = ht4_pack_f16x2_u32<true, false, false>(s0, s1);
        p23 = ht4_pack_f16x2_u32<true, false, true>(s2, cur);
        p45 = ht4_pack_f16x2_u32<true, false, false>(s4, s5);
        p67 = ht4_pack_f16x2_u32<true, false, false>(s6, cur);
    } else {
        const uint32_t pc = __builtin_amdgcn_alignbit(prev, cur, 16);
        const uint32_t s0 = __builtin_amdgcn_ubfe(pc, 12, 16);
        const uint32_t s1 = __builtin_amdgcn_ubfe(pc, 8, 16);
        const uint32_t s2 = __builtin_amdgcn_ubfe(pc, 4, 16);
        const uint32_t s3 = cur >> 16;
        const uint32_t s4 = __builtin_amdgcn_ubfe(cur, 12, 16);
        const uint32_t s5 = __builtin_amdgcn_ubfe(cur, 8, 16);
        const uint32_t s6 = __builtin_amdgcn_ubfe(cur, 4, 16);
        const uint32_t s7 = cur & 0xFFFFu;

        p01 = ht4_pack_f16x2_u32<false, false, false>(s0, s1);
        p23 = ht4_pack_f16x2_u32<false, false, false>(s2, s3);
        p45 = ht4_pack_f16x2_u32<false, false, false>(s4, s5);
        p67 = ht4_pack_f16x2_u32<false, false, false>(s6, s7);
    }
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

}  // namespace faf::kernels
