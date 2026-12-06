#pragma once

// Block-128 Fast Walsh-Hadamard Transform (FWHT-128) and fused QTIP epilogue transforms.
// Normalized orthogonal transform: H_128 / sqrt(128) (so H * H = I).
// Register + Wave32 shuffle only (0 bytes LDS, 0 register spills).

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace strix::kernels {

// Input rotation + FP16 conversion:
//   x_rot_f16[m, :] = f16( (1/sqrt(128)) * H_128 * (x[m, :] * su[:]) )
// Requires: K % 128 == 0; x [M, K] in Act::BF16 or Act::F32 (16-byte aligned); su [K] FP32 (or nullptr for 1.0);
// x_rot_f16 [M, K] IEEE FP16 bits (16-byte aligned).
void fwht128_in_f16(const void *x, const float *su, uint16_t *x_rot_f16, int64_t M, int64_t K, Act act,
                    hipStream_t stream);

// Slot-indexed input rotation for per-expert MoE inputs (`S = M * A` slots):
//   x_rot_f16[slot, :] = f16( (1/sqrt(128)) * H_128 * (in[in_row(slot), :] * su[ids[slot], :]) )
// When `in_stride_by_slot == false` (gather from x[M, K]), reads `x[slot / A, :]`.
// When `in_stride_by_slot == true` (combine from h[M, A, K]), reads `h[slot, :]`.
// Invalid expert ids (< 0 or >= E) record `err` and emit NaNs (no out-of-bounds read).
void fwht128_in_f16_experts(const void *in, const float *su, int64_t E, const int32_t *ids, uint16_t *x_rot_f16,
                            int64_t M, int64_t A, int64_t K, bool su_per_expert, bool in_stride_by_slot, Act act,
                            uint32_t *err, hipStream_t stream);

// Output inverse rotation + scale + activation conversion:
//   y[m, :] = sv[:] * ( (1/sqrt(128)) * H_128 * y_rot[m, :] )
// Requires: N % 128 == 0; y_rot [M, N] FP32; sv [N] FP32 (or nullptr for 1.0);
// y [M, N] in Act::BF16 or Act::F32 (16-byte aligned).
void fwht128_out(const float *y_rot, const float *sv, void *y, int64_t M, int64_t N, Act out_act, hipStream_t stream);

// Fused output inverse FWHT-128 + sv + SwiGLU (+ optional input FWHT-128 for next HT4 linear):
//   gu = sv * H_128(y_rot), shape [S, 2*I]; h = silu(gate) * up, shape [S, I].
// When `ids == nullptr`: dense mode (sv [2*I], down_su [I]).
// When `ids != nullptr`: MoE mode (sv [E, 2*I], down_su [E, I] or [I]); invalid ids propagate err/NaN.
// When `down_su != nullptr` (or `force_down_rot_f16`): applies `h * down_su` -> FWHT-128 -> IEEE FP16 into `h`.
void fwht128_out_swiglu(const float *y_rot, const float *sv, void *h, int64_t S, int64_t I, Act out_act,
                        hipStream_t stream, const int32_t *ids = nullptr, int64_t E = 0, uint32_t *err = nullptr,
                        const float *down_su = nullptr, bool down_su_per_expert = false,
                        bool force_down_rot_f16 = false);

// Fused MoE combine epilogue (`y_rot` [M, A, N] FP32 -> `y` [M, N] in `out_act`):
//   y[m, :] = sum_a coef[m, a] * sv[e(m,a), :] * H_128(y_rot[m, a, :])
// When `sv_per_expert == false` (`sv` [N] shared), pulls H_128 + sv outside the A-sum (runs 1 FWHT per token
// instead of A FWHTs!). Invalid ids (< 0 or >= E) record `err` and make token m's row NaN.
void fwht128_out_combine(const float *y_rot, const float *sv, const int32_t *ids, const float *coef, void *y, int64_t M,
                         int64_t A, int64_t E, int64_t N, bool sv_per_expert, Act out_act, uint32_t *err,
                         hipStream_t stream);

}  // namespace strix::kernels
