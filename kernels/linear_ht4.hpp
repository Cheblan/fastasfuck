#pragma once

// QTIP / HT4 (16x16 tail-biting 4-bit Hadamard trellis) dense linear layer:
//   y[M, N] = sv[:] * H_128( H_128(x[M, :] * su[:]) * dequant(W)^T )
//
// Tile layout (matches Quat3rnion/bf16-to-hgn & QTIP BlockLDLQ):
//   q: [N / 16, K / 16, 128] bytes = [N / 16, K / 16, 32] uint32_t (16-byte aligned).
//   Each 16x16 weight tile is split into left 16x8 (words 0..15, rows 0..15 cols 0..7)
//   and right 16x8 (words 16..31, rows 0..15 cols 8..15).
//   Within each uint32_t word w, 8 4-bit trellis codes c[0..7] are packed MSB-first:
//     word = (c0<<28) | (c1<<24) | (c2<<20) | (c3<<16) | (c4<<12) | (c5<<8) | (c6<<4) | c7.
//   Tail-biting 16-bit state wraps across all 256 nibbles of the tile (word 31 -> word 0).
//   Lookup-free codebook: h = (state16 & 0xFFFFu) * 0x83dcd12du; s = sum_bytes(h);
//     w_f16 = f16((1774 * s - 905216) / 262144.0f).

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

struct Ht4DeviceView {
    const uint8_t *q = nullptr;  // [N/16, K/16, 128] bytes, 16-byte aligned
    const float *su = nullptr;   // [K] FP32 input Rademacher signs (or nullptr for 1.0), 16-byte aligned
    const float *sv = nullptr;   // [N] FP32 output Rademacher * row_rms signs (or nullptr for 1.0), 16-byte aligned
    int64_t N = 0;               // multiple of 128
    int64_t K = 0;               // multiple of 128
};

// Host helper: pack 256 4-bit trellis codes (row-major [16, 16]) into 128 bytes.
// `codes_rc[r * 16 + c]` holds the 4-bit code (0..15) for tile row r (0..15), col c (0..15).
inline void pack_ht4_tile_u32(const uint8_t *codes_rc, uint32_t *out_words32) {
    for (int half = 0; half < 2; ++half) {
        const int c0 = half * 8;
        for (int r = 0; r < 16; ++r) {
            uint32_t w = 0;
            for (int j = 0; j < 8; ++j) {
                w = (w << 4) | (uint32_t)(codes_rc[r * 16 + c0 + j] & 0xFu);
            }
            out_words32[half * 16 + r] = w;
        }
    }
}

// Host helper: exact lookup-free HT4 codebook value as IEEE FP16 bits.
inline uint16_t ht4_codebook_f16_bits_host(uint32_t state16) {
    uint32_t h = (state16 & 0xFFFFu) * 0x83dcd12du;
    uint32_t s = (h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + ((h >> 24) & 0xFFu);
    float f = (float)(1774 * (int)s - 905216) * (1.0f / 262144.0f);
    _Float16 hf = (_Float16)f;
    uint16_t bits = 0;
    __builtin_memcpy(&bits, &hf, sizeof(bits));
    return bits;
}

// Caller-owned staging for linear_ht4: the rotated x plane (>= M*K uint16) and the decode-path FP32
// accumulator (>= M*N float, only read for M <= 16). Grow-only; ensure_* reallocates when it outgrows.
struct Ht4Scratch {
    uint16_t *x_f16 = nullptr;
    float *y_f32 = nullptr;
    int64_t x_cap = 0, y_cap = 0;
    void ensure_x(int64_t n);  // hipMalloc a bigger plane when n > x_cap (the old one is freed)
    void ensure_y(int64_t n);
    Ht4Scratch() = default;
    Ht4Scratch(const Ht4Scratch &) = delete;
    Ht4Scratch &operator=(const Ht4Scratch &) = delete;
    ~Ht4Scratch() { free_all(); }
    void free_all();
};

// Raw rotated linear: y_rot[M, N] (FP32) = x_rot_f16[M, K] (FP16) * dequant(W)^T.
// Auto-dispatches 0-ULP split-invariant decode (M <= 16) or WMMA prefill (M > 16).
void linear_ht4_raw(const uint16_t *x_rot_f16, const Ht4DeviceView &w, float *y_rot, int64_t M, hipStream_t stream);

// Explicit decode and WMMA entry points (exposed for micro-benchmarking & verification).
void linear_ht4_raw_decode(const uint16_t *x_rot_f16, const Ht4DeviceView &w, float *y_rot, int64_t M,
                           hipStream_t stream);
void linear_ht4_raw_wmma(const uint16_t *x_rot_f16, const Ht4DeviceView &w, float *y_rot, int64_t M,
                         hipStream_t stream);

// Full end-to-end HT4 linear:
//   x [M, K] (16-byte aligned) -> y [M, N] (16-byte aligned), not overlapping x or scratches.
//   scratch_x_f16 >= M * K uint16_t; scratch_y_f32 >= M * N float (unused for M > 16; may be nullptr if M > 16).
void linear_ht4(const void *x, const Ht4DeviceView &w, void *y, uint16_t *scratch_x_f16, float *scratch_y_f32,
                int64_t M, Act act, hipStream_t stream);
void linear_ht4(const void *x, const Ht4DeviceView &w, void *y, uint16_t *scratch_x_f16, float *scratch_y_f32,
                int64_t M, Act act, Act out_act, hipStream_t stream);

// Pre-rotated input linear: consumes `x_rot_f16` (already H_128(x * su) in FP16) directly without running
// fwht128_in_f16 again - lets multiple projections on the same rotated input (or fused SwiGLU outputs) share 1 FWHT.
void linear_ht4_from_rot(const uint16_t *x_rot_f16, const Ht4DeviceView &w, void *y, float *scratch_y_f32, int64_t M,
                         Act out_act, hipStream_t stream);

// Fused gate_up + SwiGLU (+ optional input FWHT-128 for the downstream down projection):
//   w.N = 2 * I (gate rows [0, I) then up rows [I, 2I)), I % 128 == 0.
//   h [M, I] = silu(gate) * up (when down_su == nullptr && !force_down_rot_f16), or
//   h [M, I] = f16(H_128((silu(gate) * up) * down_su)) (when down_su != nullptr || force_down_rot_f16).
// `_from_rot` skips the initial fwht128_in_f16 on `x`.
void linear_ht4_swiglu(const void *x, const Ht4DeviceView &w_gate_up, void *h, uint16_t *scratch_x_f16,
                       float *scratch_y_f32, int64_t M, Act act, Act out_act, hipStream_t stream,
                       const float *down_su = nullptr, bool force_down_rot_f16 = false);
void linear_ht4_swiglu_from_rot(const uint16_t *x_rot_f16, const Ht4DeviceView &w_gate_up, void *h,
                                float *scratch_y_f32, int64_t M, Act out_act, hipStream_t stream,
                                const float *down_su = nullptr, bool force_down_rot_f16 = false);

// Fused prefill (M > 16) HT4 linear + clamped_relu2 + downstream FWHT-128 -> F16 rotation:
//   h_rot_f16 [M, N] = f16(H_128(clamped_relu2(x @ w^T) * down_su)).
void linear_ht4_clamped_relu2_rot_from_rot(const uint16_t *x_rot_f16, const Ht4DeviceView &w, const float *down_su,
                                           void *h_rot_f16, int64_t M, float clamp_scale, Act act, hipStream_t stream);

// Verification helper: write all 65536 ht4_codebook_f16_bits values on device.
void ht4_dump_codebook_f16(uint16_t *out65536, hipStream_t stream);

}  // namespace faf::kernels
