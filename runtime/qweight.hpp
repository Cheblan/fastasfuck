#pragma once

// A dense projection's weight in whichever format the layout gave it (the converter's per-class
// --layout): Q4 (formats/q4), Q5 / Q6 (formats/q5, q6) or Q8 (formats/q8), row-major, resident on the device. linear_qw dispatches to
// the matching kernel - the per-tensor format is read from the .faf file at load, never guessed.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/log.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/linear_q5.hpp"
#include "kernels/linear_q6.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/panel16.hpp"
#include "runtime/mxfp4_device.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q5_device.hpp"
#include "runtime/q6_device.hpp"
#include "runtime/q8_device.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace faf {

struct QWeightView {
    int bits = 0;  // 4, 5, 6, 8, 10 (HT4), or 11 (MXFP4); 0 = not loaded
    Q4DeviceView q4;
    Q8DeviceView q8;
    Q6DeviceView q6;
    Q5DeviceView q5;
    kernels::Ht4DeviceView ht4;
    Mxfp4DeviceView mxfp4;
    int64_t N() const {
        return bits == 8 ? q8.N : bits == 6 ? q6.N : bits == 5 ? q5.N : bits == 10 ? ht4.N : bits == 11 ? mxfp4.N : q4.N;
    }
    int64_t K() const {
        return bits == 8 ? q8.K : bits == 6 ? q6.K : bits == 5 ? q5.K : bits == 10 ? ht4.K : bits == 11 ? mxfp4.K : q4.K;
    }
};

inline QWeightView qweight(const Q4DeviceView &v) { return {4, v, {}, {}, {}, {}, {}}; }
inline QWeightView qweight(const Q8DeviceView &v) { return {8, {}, v, {}, {}, {}, {}}; }
inline QWeightView qweight(const Q6DeviceView &v) { return {6, {}, {}, v, {}, {}, {}}; }
inline QWeightView qweight(const Q5DeviceView &v) { return {5, {}, {}, {}, v, {}, {}}; }
inline QWeightView qweight(const kernels::Ht4DeviceView &v) { return {10, {}, {}, {}, {}, v, {}}; }
inline QWeightView qweight(const Mxfp4DeviceView &v) { return {11, {}, {}, {}, {}, {}, v}; }

// Returns a non-owning zero-copy slice of w's rows [row0, row0 + num_rows).
inline QWeightView slice_rows(const QWeightView &w, int64_t row0, int64_t num_rows) {
    FAF_CHECK(row0 >= 0 && num_rows >= 0 && row0 + num_rows <= w.N(),
                "slice_rows: invalid range [", row0, ", +", num_rows, ") for N=", w.N());
    switch (w.bits) {
        case 4: {
            if (w.q4.layout == WeightLayout::Panel16) {
                FAF_CHECK(row0 % 16 == 0 && num_rows % 16 == 0, "slice_rows: Q4 Panel16 requires 16-row alignment");
            }
            const int64_t K = w.q4.K, G = w.q4.G;
            const int64_t q_byte_offset = row0 * (K / 2);
            const int64_t sm_offset = row0 * (K / G);
            FAF_CHECK(reinterpret_cast<uintptr_t>(w.q4.q + q_byte_offset) % 16 == 0,
                        "slice_rows: Q4 q slice not 16-byte aligned");
            return qweight(Q4DeviceView{w.q4.q + q_byte_offset, w.q4.scale + sm_offset, w.q4.minv + sm_offset, num_rows,
                                        K, G, w.q4.layout});
        }
        case 8: {
            if (w.q8.layout == WeightLayout::Panel16) {
                FAF_CHECK(row0 % 16 == 0 && num_rows % 16 == 0, "slice_rows: Q8 Panel16 requires 16-row alignment");
            }
            const int64_t K = w.q8.K, G = w.q8.G;
            const int64_t q_byte_offset = row0 * K;
            const int64_t sm_offset = row0 * (K / G);
            FAF_CHECK(reinterpret_cast<uintptr_t>(w.q8.q + q_byte_offset) % 16 == 0,
                        "slice_rows: Q8 q slice not 16-byte aligned");
            return qweight(Q8DeviceView{w.q8.q + q_byte_offset, w.q8.scale + sm_offset, w.q8.minv + sm_offset, num_rows,
                                        K, G, w.q8.layout});
        }
        case 5: {
            if (w.q5.layout == WeightLayout::Panel16) {
                FAF_CHECK(row0 % 16 == 0 && num_rows % 16 == 0, "slice_rows: Q5 Panel16 requires 16-row alignment");
            }
            const int64_t K = w.q5.K, G = w.q5.G;
            const int64_t q_byte_offset = row0 * (5 * K / 8);
            const int64_t sm_offset = row0 * (K / G);
            FAF_CHECK(reinterpret_cast<uintptr_t>(w.q5.q + q_byte_offset) % 16 == 0,
                        "slice_rows: Q5 q slice not 16-byte aligned");
            return qweight(Q5DeviceView{w.q5.q + q_byte_offset, w.q5.scale + sm_offset, w.q5.minv + sm_offset, num_rows,
                                        K, G, w.q5.layout});
        }
        case 6: {
            if (w.q6.layout == WeightLayout::Panel16) {
                FAF_CHECK(row0 % 16 == 0 && num_rows % 16 == 0, "slice_rows: Q6 Panel16 requires 16-row alignment");
            }
            const int64_t K = w.q6.K, G = w.q6.G;
            const int64_t q_byte_offset = row0 * (3 * K / 4);
            const int64_t sm_offset = row0 * (K / G);
            FAF_CHECK(reinterpret_cast<uintptr_t>(w.q6.q + q_byte_offset) % 16 == 0,
                        "slice_rows: Q6 q slice not 16-byte aligned");
            return qweight(Q6DeviceView{w.q6.q + q_byte_offset, w.q6.scale + sm_offset, w.q6.minv + sm_offset, num_rows,
                                        K, G, w.q6.layout});
        }
        case 10: {
            // HT4 tiles are 16 rows tall: the slice must start on a tile row. su is shared over the whole
            // matrix (unchanged); q is [N/16, K/16, 128] so rows cost K/2 bytes; sv follows the rows.
            const int64_t K = w.ht4.K;
            FAF_CHECK(row0 % 16 == 0 && num_rows % 16 == 0, "slice_rows: HT4 slice [", row0, ", +", num_rows,
                        ") is not on 16-row tile boundaries");
            const int64_t q_byte_offset = row0 * (K / 2);
            FAF_CHECK(reinterpret_cast<uintptr_t>(w.ht4.q + q_byte_offset) % 16 == 0,
                        "slice_rows: HT4 q slice not 16-byte aligned");
            return qweight(kernels::Ht4DeviceView{w.ht4.q + q_byte_offset, w.ht4.su, w.ht4.sv + row0, num_rows, K});
        }
        default:
            FAF_FAIL("slice_rows: unsupported weight bits ", w.bits);
    }
}

inline void repack_to_panel16(const std::vector<QWeightView *> &tensors, const char *tag) {
    size_t max_q_bytes = 0, max_sm_bytes = 0;
    std::vector<QWeightView *> eligible;
    eligible.reserve(tensors.size());
    for (QWeightView *qw : tensors) {
        if (!qw || (qw->bits != 4 && qw->bits != 5 && qw->bits != 6 && qw->bits != 8)) continue;
        const int64_t N = qw->N(), K = qw->K();
        const int64_t G = qw->bits == 4 ? qw->q4.G : qw->bits == 5 ? qw->q5.G : qw->bits == 6 ? qw->q6.G : qw->q8.G;
        if (N < 16 || N % 16 != 0 || K < 64 || K % 64 != 0 || K % G != 0) continue;
        const size_t qb = qw->bits == 4   ? (size_t)N * (K / 2)
                          : qw->bits == 5 ? (size_t)N * (5 * K / 8)
                          : qw->bits == 6 ? (size_t)N * (3 * K / 4)
                                          : (size_t)N * K;
        const size_t smb = (size_t)N * (K / G) * sizeof(uint16_t);
        max_q_bytes = std::max(max_q_bytes, qb);
        max_sm_bytes = std::max(max_sm_bytes, smb);
        eligible.push_back(qw);
    }
    if (eligible.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    DeviceBuffer<uint8_t> tmp_q(max_q_bytes, "panel16_tmp_q");
    DeviceBuffer<uint16_t> tmp_s(max_sm_bytes / sizeof(uint16_t), "panel16_tmp_s");
    DeviceBuffer<uint16_t> tmp_m(max_sm_bytes / sizeof(uint16_t), "panel16_tmp_m");
    size_t total_bytes = 0;
    for (QWeightView *qw : eligible) {
        const int64_t N = qw->N(), K = qw->K();
        const uint8_t *q = nullptr;
        const uint16_t *s = nullptr, *m = nullptr;
        int64_t G = 0;
        size_t qb = 0;
        if (qw->bits == 4) {
            q = qw->q4.q, s = qw->q4.scale, m = qw->q4.minv, G = qw->q4.G, qb = (size_t)N * (K / 2);
            kernels::repack_q4_to_panel16(q, s, m, tmp_q.get(), tmp_s.get(), tmp_m.get(), N, K, G, nullptr);
            qw->q4.layout = WeightLayout::Panel16;
        } else if (qw->bits == 5) {
            q = qw->q5.q, s = qw->q5.scale, m = qw->q5.minv, G = qw->q5.G, qb = (size_t)N * (5 * K / 8);
            kernels::repack_q5_to_panel16(q, s, m, tmp_q.get(), tmp_s.get(), tmp_m.get(), N, K, G, nullptr);
            qw->q5.layout = WeightLayout::Panel16;
        } else if (qw->bits == 6) {
            q = qw->q6.q, s = qw->q6.scale, m = qw->q6.minv, G = qw->q6.G, qb = (size_t)N * (3 * K / 4);
            kernels::repack_q6_to_panel16(q, s, m, tmp_q.get(), tmp_s.get(), tmp_m.get(), N, K, G, nullptr);
            qw->q6.layout = WeightLayout::Panel16;
        } else {
            q = qw->q8.q, s = qw->q8.scale, m = qw->q8.minv, G = qw->q8.G, qb = (size_t)N * K;
            kernels::repack_q8_to_panel16(q, s, m, tmp_q.get(), tmp_s.get(), tmp_m.get(), N, K, G, nullptr);
            qw->q8.layout = WeightLayout::Panel16;
        }
        const size_t smb = (size_t)N * (K / G) * sizeof(uint16_t);
        FAF_HIP_CHECK(hipMemcpyAsync(const_cast<uint8_t *>(q), tmp_q.get(), qb, hipMemcpyDeviceToDevice, nullptr),
                        "panel16 repack q copy");
        FAF_HIP_CHECK(hipMemcpyAsync(const_cast<uint16_t *>(s), tmp_s.get(), smb, hipMemcpyDeviceToDevice, nullptr),
                        "panel16 repack scale copy");
        FAF_HIP_CHECK(hipMemcpyAsync(const_cast<uint16_t *>(m), tmp_m.get(), smb, hipMemcpyDeviceToDevice, nullptr),
                        "panel16 repack minv copy");
        total_bytes += qb + 2 * smb;
    }
    FAF_HIP_CHECK(hipStreamSynchronize(nullptr), "panel16 repack sync");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    slog(LogLevel::Debug, "startup: [%s] repacked %zu tensors (%.2f GiB) to Panel16 in %.1f ms", tag, eligible.size(),
         (double)total_bytes / (1024.0 * 1024.0 * 1024.0), ms);
}

// Expert w2 [E * K_out, I] to pair tiles, in place, through a buffer of 1/16 of its codes (or all of its scales).
// A tensor that the pair kernels don't cover, by shape or by one of its scales, stays row-major.
inline void repack_to_pair_tiles(const std::vector<Mxfp4DeviceView *> &tensors, int64_t K_out, const char *tag) {
    const auto t0 = std::chrono::steady_clock::now();
    DeviceBuffer<uint8_t> tmp;
    DeviceBuffer<uint32_t> bad(1, "pair_tiles_bad");
    size_t done = 0, total_bytes = 0;
    for (Mxfp4DeviceView *w : tensors) {
        if (w->K != 4096 || w->G != 32 || K_out % 256 != 0) continue;
        const int64_t sc_cols = w->K / 32, q_cols = w->K / 2, step = (w->N / 16 + 255) / 256 * 256;
        const size_t need = (size_t)std::max(w->N * sc_cols, step * q_cols);
        if (tmp.size() < need) tmp = DeviceBuffer<uint8_t>(need, "pair_tiles_tmp");
        auto copy_back = [&](const uint8_t *dst, int64_t bytes) {
            FAF_HIP_CHECK(hipMemcpyAsync(const_cast<uint8_t *>(dst), tmp.get(), (size_t)bytes, hipMemcpyDeviceToDevice,
                                         nullptr),
                            "pair tiles copy");
            total_bytes += (size_t)bytes;
        };
        FAF_HIP_CHECK(hipMemsetAsync(bad.get(), 0, sizeof(uint32_t), nullptr), "pair tiles flag");
        kernels::mxfp4_to_pair_tiles(w->scale, tmp.get(), w->N, sc_cols, bad.get(), nullptr);
        if (bad.to_host()[0] != 0) continue;
        copy_back(w->scale, w->N * sc_cols);
        for (int64_t row = 0; row < w->N; row += step) {
            const int64_t rows = std::min(step, w->N - row);
            kernels::mxfp4_to_pair_tiles(w->q + row * q_cols, tmp.get(), rows, q_cols, nullptr, nullptr);
            copy_back(w->q + row * q_cols, rows * q_cols);
        }
        w->layout = WeightLayout::PairTile256;
        ++done;
    }
    FAF_HIP_CHECK(hipStreamSynchronize(nullptr), "pair tiles sync");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    slog(LogLevel::Info, "startup: [%s] expert w2 in pair tiles: %zu of %zu tensors (%.2f GiB) in %.1f ms", tag, done,
         tensors.size(), (double)total_bytes / (1024.0 * 1024.0 * 1024.0), ms);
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
        default: FAF_FAIL("linear_qw: weight has ", w.bits, " bits (not loaded?), expected 4, 5, 6 or 8");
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
    if (M <= 32) sc.ensure_y(M * w.ht4.N);
    kernels::linear_ht4(x, w.ht4, y, sc.x_f16, M <= 32 ? sc.y_f32 : nullptr, M, act, out_act, stream);
}
// The same on the matrix units (kernels/linear_wmma: BF16 inputs, a lower-precision path behind a switch).
inline void linear_qw_wmma(const void *x, const QWeightView &w, void *y, int64_t M, Act act, Act out_act,
                           hipStream_t stream) {
    switch (w.bits) {
        case 4: linear_q4_wmma(x, w.q4, y, M, act, out_act, stream); return;
        case 5: linear_q5_wmma(x, w.q5, y, M, act, out_act, stream); return;
        case 6: linear_q6_wmma(x, w.q6, y, M, act, out_act, stream); return;
        case 8: linear_q8_wmma(x, w.q8, y, M, act, out_act, stream); return;
        default: FAF_FAIL("linear_qw_wmma: weight has ", w.bits, " bits (not loaded?), expected 4, 5, 6 or 8");
    }
}
inline void linear_qw_wmma_packed(const void *x, uint16_t *x_packed, const QWeightView &w, void *y, int64_t M, Act act,
                                  Act out_act, hipStream_t stream) {
    const int64_t N = w.N();
    const int64_t K = w.K();
    const int64_t G = (w.bits == 4) ? w.q4.G : (w.bits == 5 ? w.q5.G : (w.bits == 6 ? w.q6.G : w.q8.G));
    // pack_x costs O(M*K) while packed_rm GEMM gain scales as O(M*N*K).
    // Only dispatch packed_rm for Q5/Q6 G=32 where old falls back to BMT=64 and N >= 4096 amortizes pack_x.
    // Q4 (including wide gdn_in N=16480 on qwen4exp) is faster on linear_qw_wmma (especially on non-aligned M tails).
    const bool prefer_packed = x_packed != nullptr && M >= 128 &&
                               (w.bits == 5 || w.bits == 6) && G == 32 && N >= 4096;
    if (!prefer_packed) {
        linear_qw_wmma(x, w, y, M, act, out_act, stream);
        return;
    }
    kernels::linear_pack_x_f16(x, x_packed, M, K, act, stream);
    switch (w.bits) {
        case 4: linear_q4_wmma_packed(x_packed, w.q4, y, M, out_act, stream); return;
        case 5: linear_q5_wmma_packed(x_packed, w.q5, y, M, out_act, stream); return;
        case 6: linear_q6_wmma_packed(x_packed, w.q6, y, M, out_act, stream); return;
        case 8: linear_q8_wmma_packed(x_packed, w.q8, y, M, out_act, stream); return;
        default: FAF_FAIL("linear_qw_wmma_packed: weight has ", w.bits, " bits, expected 4, 5, 6 or 8");
    }
}

// MoE experts stacked [E*N, K] in Q4, Q5 or Q8 (the expert kernels' formats; kernels/linear_q4.hpp, linear_q8.hpp,
// moe_grouped.hpp).
// The gather with the SwiGLU in its epilogue: w's expert rows [gate | up], h [M, A, N/2] (bit-identical to the
// gather then kernels::swiglu).
inline void linear_qw_experts_gather_swiglu(const void *x, const QWeightView &w, int64_t E, const int32_t *ids,
                                            int64_t M, int64_t A, void *h, Act act, uint32_t *err,
                                            hipStream_t stream) {
    switch (w.bits) {
        case 4: linear_q4_experts_gather_swiglu(x, w.q4, E, ids, M, A, h, act, err, stream); return;
        case 5: linear_q5_experts_gather_swiglu(x, w.q5, E, ids, M, A, h, act, err, stream); return;
        case 8: linear_q8_experts_gather_swiglu(x, w.q8, E, ids, M, A, h, act, err, stream); return;
        default: FAF_FAIL("linear_qw_experts_gather_swiglu: experts have ", w.bits, " bits, expected 4, 5 or 8");
    }
}
inline void linear_qw_experts_gather_swiglu_dedup(const void *x, const QWeightView &w, int64_t E, const void *ws,
                                                  size_t ws_bytes, int64_t M, int64_t A, void *h, Act act,
                                                  uint32_t *err, hipStream_t stream) {
    switch (w.bits) {
        case 4: linear_q4_experts_gather_swiglu_dedup(x, w.q4, E, ws, ws_bytes, M, A, h, act, err, stream); return;
        case 5: linear_q5_experts_gather_swiglu_dedup(x, w.q5, E, ws, ws_bytes, M, A, h, act, err, stream); return;
        default: FAF_FAIL("linear_qw_experts_gather_swiglu_dedup: experts have ", w.bits, " bits, expected 4 or 5");
    }
}
inline void linear_qw_experts_combine(const void *h, const QWeightView &w, int64_t E, const int32_t *ids,
                                      const float *coef, int64_t M, int64_t A, void *y, Act act, uint32_t *err,
                                      hipStream_t stream) {
    switch (w.bits) {
        case 4: linear_q4_experts_combine(h, w.q4, E, ids, coef, M, A, y, act, err, stream); return;
        case 5: linear_q5_experts_combine(h, w.q5, E, ids, coef, M, A, y, act, err, stream); return;
        case 8: linear_q8_experts_combine(h, w.q8, E, ids, coef, M, A, y, act, err, stream); return;
        default: FAF_FAIL("linear_qw_experts_combine: experts have ", w.bits, " bits, expected 4, 5 or 8");
    }
}
inline void linear_qw_experts_gather_grouped(const void *x, const QWeightView &w, int64_t E, const void *ws,
                                             size_t ws_bytes, int64_t M, int64_t A, void *y, Act act, MoeMath math,
                                             hipStream_t stream) {
    switch (w.bits) {
        case 4: linear_q4_experts_gather_grouped(x, w.q4, E, ws, ws_bytes, M, A, y, act, math, stream); return;
        case 5: linear_q5_experts_gather_grouped(x, w.q5, E, ws, ws_bytes, M, A, y, act, math, stream); return;
        case 8: linear_q8_experts_gather_grouped(x, w.q8, E, ws, ws_bytes, M, A, y, act, math, stream); return;
        default: FAF_FAIL("linear_qw_experts_gather_grouped: experts have ", w.bits, " bits, expected 4, 5 or 8");
    }
}
inline void linear_qw_experts_gather_grouped_swiglu(const void *x, const QWeightView &w, int64_t E, const void *ws,
                                                    size_t ws_bytes, int64_t M, int64_t A, void *h, Act act,
                                                    MoeMath math, hipStream_t stream, bool h_f16 = false,
                                                    bool linear_h = false) {
    switch (w.bits) {
        case 4:
            linear_q4_experts_gather_grouped_swiglu(x, w.q4, E, ws, ws_bytes, M, A, h, act, math, stream, h_f16,
                                                    linear_h);
            return;
        case 5:
            linear_q5_experts_gather_grouped_swiglu(x, w.q5, E, ws, ws_bytes, M, A, h, act, math, stream, h_f16,
                                                    linear_h);
            return;
        case 8:
            linear_q8_experts_gather_grouped_swiglu(x, w.q8, E, ws, ws_bytes, M, A, h, act, math, stream, h_f16,
                                                    linear_h);
            return;
        default:
            FAF_FAIL("linear_qw_experts_gather_grouped_swiglu: experts have ", w.bits, " bits, expected 4, 5 or 8");
    }
}
inline void linear_qw_experts_combine_grouped(const void *h, const QWeightView &w, int64_t E, const int32_t *ids,
                                              const float *coef, const void *ws, size_t ws_bytes, float *partial,
                                              int64_t M, int64_t A, void *y, Act act, MoeMath math,
                                              hipStream_t stream, const MoeSharedAdd *shared = nullptr,
                                              bool h_f16 = false, bool linear_h = false) {
    switch (w.bits) {
        case 4:
            linear_q4_experts_combine_grouped(h, w.q4, E, ids, coef, ws, ws_bytes, partial, M, A, y, act, math, stream,
                                              shared, h_f16, linear_h);
            return;
        case 5:
            linear_q5_experts_combine_grouped(h, w.q5, E, ids, coef, ws, ws_bytes, partial, M, A, y, act, math, stream,
                                              shared, h_f16, linear_h);
            return;
        case 8:
            linear_q8_experts_combine_grouped(h, w.q8, E, ids, coef, ws, ws_bytes, partial, M, A, y, act, math, stream,
                                              shared, h_f16, linear_h);
            return;
        default: FAF_FAIL("linear_qw_experts_combine_grouped: experts have ", w.bits, " bits, expected 4, 5 or 8");
    }
}

}  // namespace kernels

}  // namespace faf
