#pragma once

// A dense projection's weight in whichever format the layout gave it (the converter's per-class
// --layout): Q4 (formats/q4), Q5 / Q6 (formats/q5, q6) or Q8 (formats/q8), row-major, resident on the device. linear_qw dispatches to
// the matching kernel - the per-tensor format is read from the .faf file at load, never guessed.

#include "common/check.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/linear_q5.hpp"
#include "kernels/linear_q6.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/moe_grouped.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q5_device.hpp"
#include "runtime/q6_device.hpp"
#include "runtime/q8_device.hpp"

#include <cstdint>

namespace strix {

struct QWeightView {
    int bits = 0;  // 4, 5, 6, 8 or 10 (HT4); 0 = not loaded
    Q4DeviceView q4;
    Q8DeviceView q8;
    Q6DeviceView q6;
    Q5DeviceView q5;
    kernels::Ht4DeviceView ht4;
    int64_t N() const { return bits == 8 ? q8.N : bits == 6 ? q6.N : bits == 5 ? q5.N : bits == 10 ? ht4.N : q4.N; }
    int64_t K() const { return bits == 8 ? q8.K : bits == 6 ? q6.K : bits == 5 ? q5.K : bits == 10 ? ht4.K : q4.K; }
};

inline QWeightView qweight(const Q4DeviceView &v) { return {4, v, {}, {}, {}, {}}; }
inline QWeightView qweight(const Q8DeviceView &v) { return {8, {}, v, {}, {}, {}}; }
inline QWeightView qweight(const Q6DeviceView &v) { return {6, {}, {}, v, {}, {}}; }
inline QWeightView qweight(const Q5DeviceView &v) { return {5, {}, {}, {}, v, {}}; }
inline QWeightView qweight(const kernels::Ht4DeviceView &v) { return {10, {}, {}, {}, {}, v}; }

// Returns a non-owning zero-copy slice of w's rows [row0, row0 + num_rows).
inline QWeightView slice_rows(const QWeightView &w, int64_t row0, int64_t num_rows) {
    STRIX_CHECK(row0 >= 0 && num_rows >= 0 && row0 + num_rows <= w.N(),
                "slice_rows: invalid range [", row0, ", +", num_rows, ") for N=", w.N());
    switch (w.bits) {
        case 4: {
            const int64_t K = w.q4.K, G = w.q4.G;
            const int64_t q_byte_offset = row0 * (K / 2);
            const int64_t sm_offset = row0 * (K / G);
            STRIX_CHECK(reinterpret_cast<uintptr_t>(w.q4.q + q_byte_offset) % 16 == 0,
                        "slice_rows: Q4 q slice not 16-byte aligned");
            return qweight(Q4DeviceView{w.q4.q + q_byte_offset, w.q4.scale + sm_offset, w.q4.minv + sm_offset, num_rows, K, G});
        }
        case 8: {
            const int64_t K = w.q8.K, G = w.q8.G;
            const int64_t q_byte_offset = row0 * K;
            const int64_t sm_offset = row0 * (K / G);
            STRIX_CHECK(reinterpret_cast<uintptr_t>(w.q8.q + q_byte_offset) % 16 == 0,
                        "slice_rows: Q8 q slice not 16-byte aligned");
            return qweight(Q8DeviceView{w.q8.q + q_byte_offset, w.q8.scale + sm_offset, w.q8.minv + sm_offset, num_rows, K, G});
        }
        case 5: {
            const int64_t K = w.q5.K, G = w.q5.G;
            const int64_t q_byte_offset = row0 * (5 * K / 8);
            const int64_t sm_offset = row0 * (K / G);
            STRIX_CHECK(reinterpret_cast<uintptr_t>(w.q5.q + q_byte_offset) % 16 == 0,
                        "slice_rows: Q5 q slice not 16-byte aligned");
            return qweight(Q5DeviceView{w.q5.q + q_byte_offset, w.q5.scale + sm_offset, w.q5.minv + sm_offset, num_rows, K, G});
        }
        case 6: {
            const int64_t K = w.q6.K, G = w.q6.G;
            const int64_t q_byte_offset = row0 * (3 * K / 4);
            const int64_t sm_offset = row0 * (K / G);
            STRIX_CHECK(reinterpret_cast<uintptr_t>(w.q6.q + q_byte_offset) % 16 == 0,
                        "slice_rows: Q6 q slice not 16-byte aligned");
            return qweight(Q6DeviceView{w.q6.q + q_byte_offset, w.q6.scale + sm_offset, w.q6.minv + sm_offset, num_rows, K, G});
        }
        case 10: {
            // HT4 tiles are 16 rows tall: the slice must start on a tile row. su is shared over the whole
            // matrix (unchanged); q is [N/16, K/16, 128] so rows cost K/2 bytes; sv follows the rows.
            const int64_t K = w.ht4.K;
            STRIX_CHECK(row0 % 16 == 0 && num_rows % 16 == 0, "slice_rows: HT4 slice [", row0, ", +", num_rows,
                        ") is not on 16-row tile boundaries");
            const int64_t q_byte_offset = row0 * (K / 2);
            STRIX_CHECK(reinterpret_cast<uintptr_t>(w.ht4.q + q_byte_offset) % 16 == 0,
                        "slice_rows: HT4 q slice not 16-byte aligned");
            return qweight(kernels::Ht4DeviceView{w.ht4.q + q_byte_offset, w.ht4.su, w.ht4.sv + row0, num_rows, K});
        }
        default:
            STRIX_FAIL("slice_rows: unsupported weight bits ", w.bits);
    }
}

// The same for a chunk-major weight (hc_mix_up's W_up).
struct QChunkMajorView {
    int bits = 0;  // 4 or 8; 0 = not loaded
    Q4ChunkMajorView q4;
    Q8ChunkMajorView q8;
};
inline QChunkMajorView qweight(const Q4ChunkMajorView &v) { return {4, v, {}}; }
inline QChunkMajorView qweight(const Q8ChunkMajorView &v) { return {8, {}, v}; }

namespace kernels {

// y[M, N] = x[M, K] * dequant(W)^T with W's own kernel (linear_q4 / q5 / q6 / q8; their requirements apply).
inline void linear_qw(const void *x, const QWeightView &w, void *y, int64_t M, Act act, Act out_act, hipStream_t stream) {
    switch (w.bits) {
        case 4: linear_q4(x, w.q4, y, M, act, out_act, stream); return;
        case 5: linear_q5(x, w.q5, y, M, act, out_act, stream); return;
        case 6: linear_q6(x, w.q6, y, M, act, out_act, stream); return;
        case 8: linear_q8(x, w.q8, y, M, act, out_act, stream); return;
        default: STRIX_FAIL("linear_qw: weight has ", w.bits, " bits (not loaded?), expected 4, 5, 6 or 8");
    }
}
inline void linear_qw(const void *x, const QWeightView &w, void *y, int64_t M, Act act, hipStream_t stream) {
    linear_qw(x, w, y, M, act, act, stream);
}
// The same, with HT4 staging: an HT4 weight runs linear_ht4 (its own decode/WMMA split) on sc, which grows
// to M*K / M*N as needed; every other format ignores sc and takes the dispatch above.
inline void linear_qw(const void *x, const QWeightView &w, void *y, kernels::Ht4Scratch &sc, int64_t M, Act act,
                      Act out_act, hipStream_t stream) {
    if (w.bits != 10) return linear_qw(x, w, y, M, act, out_act, stream);
    sc.ensure_x(M * w.ht4.K);
    if (M <= 16) sc.ensure_y(M * w.ht4.N);
    kernels::linear_ht4(x, w.ht4, y, sc.x_f16, sc.y_f32, M, act, out_act, stream);
}
// The same on the matrix units (kernels/linear_wmma: BF16 inputs, a lower-precision path behind a switch).
inline void linear_qw_wmma(const void *x, const QWeightView &w, void *y, int64_t M, Act act, Act out_act,
                           hipStream_t stream) {
    switch (w.bits) {
        case 4: linear_q4_wmma(x, w.q4, y, M, act, out_act, stream); return;
        case 5: linear_q5_wmma(x, w.q5, y, M, act, out_act, stream); return;
        case 6: linear_q6_wmma(x, w.q6, y, M, act, out_act, stream); return;
        case 8: linear_q8_wmma(x, w.q8, y, M, act, out_act, stream); return;
        default: STRIX_FAIL("linear_qw_wmma: weight has ", w.bits, " bits (not loaded?), expected 4, 5, 6 or 8");
    }
}

// MoE experts stacked [E*N, K] in Q4 or Q5 (the expert kernels' formats; kernels/linear_q4.hpp, moe_grouped.hpp).
inline void linear_qw_experts_gather(const void *x, const QWeightView &w, int64_t E, const int32_t *ids, int64_t M,
                                     int64_t A, void *y, Act act, uint32_t *err, hipStream_t stream) {
    switch (w.bits) {
        case 4: linear_q4_experts_gather(x, w.q4, E, ids, M, A, y, act, err, stream); return;
        case 5: linear_q5_experts_gather(x, w.q5, E, ids, M, A, y, act, err, stream); return;
        default: STRIX_FAIL("linear_qw_experts_gather: experts have ", w.bits, " bits, expected 4 or 5");
    }
}
// The gather with the SwiGLU in its epilogue: w's expert rows [gate | up], h [M, A, N/2] (bit-identical to the
// gather then kernels::swiglu).
inline void linear_qw_experts_gather_swiglu(const void *x, const QWeightView &w, int64_t E, const int32_t *ids,
                                            int64_t M, int64_t A, void *h, Act act, uint32_t *err,
                                            hipStream_t stream) {
    switch (w.bits) {
        case 4: linear_q4_experts_gather_swiglu(x, w.q4, E, ids, M, A, h, act, err, stream); return;
        case 5: linear_q5_experts_gather_swiglu(x, w.q5, E, ids, M, A, h, act, err, stream); return;
        default: STRIX_FAIL("linear_qw_experts_gather_swiglu: experts have ", w.bits, " bits, expected 4 or 5");
    }
}
inline void linear_qw_experts_combine(const void *h, const QWeightView &w, int64_t E, const int32_t *ids,
                                      const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err,
                                      hipStream_t stream) {
    switch (w.bits) {
        case 4: linear_q4_experts_combine(h, w.q4, E, ids, coef, M, A, y, act, err, stream); return;
        case 5: linear_q5_experts_combine(h, w.q5, E, ids, coef, M, A, y, act, err, stream); return;
        default: STRIX_FAIL("linear_qw_experts_combine: experts have ", w.bits, " bits, expected 4 or 5");
    }
}
inline void linear_qw_experts_gather_grouped(const void *x, const QWeightView &w, int64_t E, const void *ws,
                                             size_t ws_bytes, int64_t M, int64_t A, void *y, Act act, MoeMath math,
                                             hipStream_t stream) {
    switch (w.bits) {
        case 4: linear_q4_experts_gather_grouped(x, w.q4, E, ws, ws_bytes, M, A, y, act, math, stream); return;
        case 5: linear_q5_experts_gather_grouped(x, w.q5, E, ws, ws_bytes, M, A, y, act, math, stream); return;
        default: STRIX_FAIL("linear_qw_experts_gather_grouped: experts have ", w.bits, " bits, expected 4 or 5");
    }
}
inline void linear_qw_experts_combine_grouped(const void *h, const QWeightView &w, int64_t E, const int32_t *ids,
                                              const float *coef, const void *ws, size_t ws_bytes, float *partial,
                                              int64_t M, int64_t A, void *y, Act act, MoeMath math,
                                              hipStream_t stream, const MoeSharedAdd *shared = nullptr,
                                              bool h_f16 = false) {
    switch (w.bits) {
        case 4:
            linear_q4_experts_combine_grouped(h, w.q4, E, ids, coef, ws, ws_bytes, partial, M, A, y, act, math, stream,
                                              shared, h_f16);
            return;
        case 5:
            STRIX_CHECK(!h_f16, "linear_qw_experts_combine_grouped: F16 h needs Q4 experts, got Q5");
            linear_q5_experts_combine_grouped(h, w.q5, E, ids, coef, ws, ws_bytes, partial, M, A, y, act, math, stream,
                                              shared);
            return;
        default: STRIX_FAIL("linear_qw_experts_combine_grouped: experts have ", w.bits, " bits, expected 4 or 5");
    }
}

}  // namespace kernels

}  // namespace strix
