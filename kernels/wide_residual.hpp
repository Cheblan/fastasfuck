#pragma once

// Wide Residual stream mixing & update HIP kernels (3-stream residual backbone for mistral5).

#include "kernels/types.hpp"

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

// Mix S residual streams with sigmoid(read_logit) and apply RMSNorm:
//   mix[t, d] = sum_s round_act(sigmoid(read_logit[s])) * streams[t, s, d]
//   out[t, d] = (mix[t, d] * rsqrt(mean_d(mix^2) + eps)) * norm_w[d]
// Optional second read (read_logit2, norm_w2, out2) computes a second norm from the same stream read.
void wide_residual_read_rmsnorm(const void *streams, const float *read_logit, const float *norm_w, void *out,
                                int64_t T, int64_t S, int64_t D, float eps, Act act, hipStream_t stream,
                                const float *read_logit2 = nullptr, const float *norm_w2 = nullptr,
                                void *out2 = nullptr);

// Fused wide_residual_read_rmsnorm + optional act output + fwht128_in_f16 (when out_act != nullptr writes both).
// Optional second read (read_logit2, norm_w2, out_act2) computes a second norm from the same stream read.
void wide_residual_read_rmsnorm_fwht128_in_f16(const void *streams, const float *read_logit, const float *norm_w,
                                               const float *su, void *out_act, uint16_t *out_rot_f16, int64_t T,
                                               int64_t S, int64_t D, float eps, Act act, hipStream_t stream,
                                               const float *read_logit2 = nullptr, const float *norm_w2 = nullptr,
                                               void *out_act2 = nullptr);

// Update S residual streams in place:
//   u = update + (extra_update ? extra_update : 0)
//   streams[t, s, d] = (1 - max_forget * sigmoid(-retention_logit[s])) * streams[t, s, d]
//                    + (2 * sigmoid(write_logit[s])) * u[t, d]
void wide_residual_write(void *streams, const void *update, const void *extra_update, const float *write_logit,
                         const float *retention_logit, float max_forget, int64_t T, int64_t S, int64_t D, Act act,
                         hipStream_t stream, const float *ablit_r = nullptr, float ablit_w = 0.0f,
                         bool ablit_pos_only = true, int ablit_rank = 1);

// Fused fwht128_out(y_rot, sv) + wide_residual_write (+ optional extra_update + optional ablit_project).
void fwht128_out_wide_residual_write(void *streams, const float *y_rot, const float *sv, const void *extra_update,
                                     const float *write_logit, const float *retention_logit, float max_forget,
                                     int64_t T, int64_t S, int64_t D, Act act, hipStream_t stream,
                                     const float *ablit_r = nullptr, float ablit_w = 0.0f,
                                     bool ablit_pos_only = true, int ablit_rank = 1);

}  // namespace faf::kernels
