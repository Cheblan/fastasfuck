#pragma once

// MoE experts for QTIP / HT4 (16x16 tail-biting 4-bit Hadamard trellis) weights:
// Both per-slot decode / MTP verify (`linear_ht4_experts_*`) and grouped multi-token prefill
// (`linear_ht4_experts_*_grouped`, sharing `moe_group_routes` / `RouteLayout` from kernels/moe_grouped.hpp).
//
// Supported QTIP/HT4 fusions:
//   1. Shared input rotation (`!w.su_per_expert`): runs fwht128_in_f16 ONCE on x[M, K] (10x less FWHT work & scratch).
//   2. Fused gather + SwiGLU (+ optional downstream `down_su` FWHT-128 -> F16 bits):
//      gate_up -> FWHT-128 * sv -> silu(gate) * up -> optional (h * down_su -> FWHT-128 -> F16).
//   3. Post-sum output FWHT in combine (`!w.sv_per_expert`): sums `sum_a coef[m, a] * y_rot[m, a, :]` FIRST
//      and runs FWHT-128 * sv ONLY ONCE per token m (eliminating 90% of output FWHTs in MoE down),
//      plus optional `MoeSharedAdd` folded into the grouped combine reduce.

#include "kernels/moe_grouped.hpp"
#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>

namespace strix::kernels {

struct Ht4ExpertsView {
    const uint8_t *q = nullptr;   // [E, N/16, K/16, 128] bytes, 16-byte aligned
    const float *su = nullptr;    // [K] if !su_per_expert, [E, K] if su_per_expert, or nullptr
    const float *sv = nullptr;    // [N] if !sv_per_expert, [E, N] if sv_per_expert, or nullptr
    int64_t E = 0;                // number of stacked experts (> 0)
    int64_t N = 0;                // per-expert output rows (multiple of 128; 2*I for gate_up)
    int64_t K = 0;                // per-expert input cols (multiple of 128)
    bool su_per_expert = false;   // false: shared su[K]; true: per-expert su[e, K]
    bool sv_per_expert = true;    // false: shared sv[N] (enables 1 FWHT_out per token); true: per-expert sv[e, N]
};

// ============================================================================
// Per-slot MoE experts (decode / MTP verify: small M; M <= 8 primary path)
// ============================================================================

// Gather: y[m, a, :] = sv * H_128( H_128(x[m, :] * su) * W[ids[m, a]]^T ).
// scratch_x_f16: >= (w.su_per_expert ? M*A*K : M*K) uint16_t.
// scratch_y_f32: >= M*A*N float.
void linear_ht4_experts_gather(const void *x, const Ht4ExpertsView &w, const int32_t *ids, int64_t M, int64_t A,
                               void *y, uint16_t *scratch_x_f16, float *scratch_y_f32, Act act, uint32_t *err,
                               hipStream_t stream);

// Gather + SwiGLU (+ optional downstream down_su FWHT-128 -> F16):
//   w.N = 2 * I (`I % 128 == 0`, gate [0..I) then up [I..2I)); h is [M, A, I].
//   When `down_su != nullptr || force_down_rot_f16`: fuses `h * down_su -> FWHT-128 -> F16` directly into `h`.
//   scratch_x_f16: >= (w.su_per_expert ? M*A*K : M*K) uint16_t. scratch_y_f32: >= M*A*2*I float.
void linear_ht4_experts_gather_swiglu(const void *x, const Ht4ExpertsView &w, const int32_t *ids, int64_t M, int64_t A,
                                      void *h, uint16_t *scratch_x_f16, float *scratch_y_f32, Act act, uint32_t *err,
                                      hipStream_t stream, const float *down_su = nullptr,
                                      bool down_su_per_expert = false, bool force_down_rot_f16 = false);

// Combine: y[m, :] = sum_a coef[m, a] * (h[m, a, :] * W[ids[m, a]]^T).
//   When `h_is_rot_f16`: `h` is already F16 H_128(h_raw * su) (`scratch_x_f16` unused, may be nullptr).
//   Else `scratch_x_f16 >= M*A*K uint16_t`.
//   scratch_y_f32: >= M*A*N float.
void linear_ht4_experts_combine(const void *h, const Ht4ExpertsView &w, const int32_t *ids, const float *coef, int64_t M,
                                int64_t A, void *y, uint16_t *scratch_x_f16, float *scratch_y_f32, Act act,
                                uint32_t *err, hipStream_t stream, bool h_is_rot_f16 = false);

// ============================================================================
// Grouped MoE experts (multi-token prefill: reuses `moe_group_routes` ws)
// ============================================================================

// Grouped gather: x[M, K] -> y[M, A, N]. Uses `xtile` (128-slot tiles) with fused FWHT-128 * sv in WMMA epilogue.
// scratch_x_f16: >= (w.su_per_expert ? M*A*K : M*K) uint16_t.
void linear_ht4_experts_gather_grouped(const void *x, const Ht4ExpertsView &w, const void *ws, size_t ws_bytes,
                                       int64_t M, int64_t A, void *y, uint16_t *scratch_x_f16, Act act,
                                       hipStream_t stream);

// Grouped gather + SwiGLU (+ optional downstream `down_su` FWHT-128 -> F16 bits):
// Uses `wtile` (64-slot tiles) sharing staged `xs` once for [gate | up]. Writes `h` [M, A, I] directly in epilogue.
// scratch_x_f16: >= (w.su_per_expert ? M*A*K : M*K) uint16_t.
void linear_ht4_experts_gather_grouped_swiglu(const void *x, const Ht4ExpertsView &w, const void *ws, size_t ws_bytes,
                                              int64_t M, int64_t A, void *h, uint16_t *scratch_x_f16, Act act,
                                              hipStream_t stream, const float *down_su = nullptr,
                                              bool down_su_per_expert = false, bool force_down_rot_f16 = false);

// Grouped combine: h[M, A, K] -> partial[M, A, N] -> y[M, N].
//   `h_is_rot_f16`: `h` holds F16 rotated inputs from `gather_grouped_swiglu` (`scratch_x_f16` unused).
//   `partial`: >= M * A * N floats.
//   `shared`: optional `MoeSharedAdd` (`y += sigmoid(gate_logit) * s`) folded into final reduce kernel.
void linear_ht4_experts_combine_grouped(const void *h, const Ht4ExpertsView &w, const int32_t *ids, const float *coef,
                                        const void *ws, size_t ws_bytes, float *partial, int64_t M, int64_t A, void *y,
                                        uint16_t *scratch_x_f16, Act act, hipStream_t stream,
                                        const MoeSharedAdd *shared = nullptr, bool h_is_rot_f16 = false);

}  // namespace strix::kernels
