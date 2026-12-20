#pragma once

#include "common/bf16.hpp"
#include "common/check.hpp"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace faf::qfmt {

inline bool group_size_supported(int64_t G) { return G == 32 || G == 64 || G == 128; }

template <typename W>
void check_weight(const W &q, const char *tag, const char *what, int64_t row_bytes, int64_t k_align = 1,
                  const char *k_align_msg = nullptr) {
    FAF_CHECK(q.N >= 1 && q.K >= 1, what, ": ", tag, " shape [", q.N, ", ", q.K, "] must be positive");
    FAF_CHECK(group_size_supported(q.G), what, ": ", tag, " group size ", q.G, " unsupported (32, 64 or 128)");
    FAF_CHECK(q.K % q.G == 0, what, ": ", tag, " K = ", q.K, " is not a multiple of group size ", q.G);
    if (k_align > 1) FAF_CHECK(q.K % k_align == 0, what, ": ", tag, " K = ", q.K, k_align_msg);
    const size_t n_groups = (size_t)(q.N * (q.K / q.G));
    FAF_CHECK(q.q.size() == (size_t)(q.N * row_bytes), what, ": ", tag, " code array has ", q.q.size(),
                " bytes, expected ", q.N * row_bytes);
    FAF_CHECK(q.scale.size() == n_groups && q.minv.size() == n_groups, what, ": ", tag,
                " scale/min arrays have ", q.scale.size(), "/", q.minv.size(), " entries, expected N*K/G = ", n_groups);
}

template <typename W, typename CheckFn>
void append_rows(W &dst, const W &src, const char *tag, const char *what, CheckFn &&check_fn) {
    check_fn(src, what);
    if (dst.N == 0 && dst.q.empty() && dst.scale.empty() && dst.minv.empty()) {
        dst = src;
        return;
    }
    check_fn(dst, what);
    FAF_CHECK(dst.K == src.K && dst.G == src.G, what, ": appending rows of K = ", src.K, ", G = ", src.G,
                " to a ", tag, " weight with K = ", dst.K, ", G = ", dst.G, " (both must match)");
    dst.q.insert(dst.q.end(), src.q.begin(), src.q.end());
    dst.scale.insert(dst.scale.end(), src.scale.begin(), src.scale.end());
    dst.minv.insert(dst.minv.end(), src.minv.begin(), src.minv.end());
    dst.N += src.N;
}

template <typename W, int MaxCode, typename PackFn>
W quantize_weight(const float *w, int64_t N, int64_t K, int64_t G, int64_t row_bytes, const char *fn_name,
                  int64_t k_align, const char *k_align_msg, PackFn &&pack) {
    FAF_CHECK(w != nullptr, fn_name, ": input is null");
    FAF_CHECK(N >= 1 && K >= 1, fn_name, ": shape [", N, ", ", K, "] must be positive");
    FAF_CHECK(group_size_supported(G), fn_name, ": group size ", G, " unsupported (32, 64 or 128)");
    FAF_CHECK(K % G == 0, fn_name, ": K = ", K, " is not a multiple of group size ", G);
    if (k_align > 1) FAF_CHECK(K % k_align == 0, fn_name, ": K = ", K, k_align_msg);
    FAF_CHECK(std::fegetround() == FE_TONEAREST, fn_name, ": FP rounding mode isn't round-to-nearest-even");

    W out;
    out.N = N, out.K = K, out.G = G;
    out.q.assign((size_t)(N * row_bytes), 0);
    out.scale.resize((size_t)(N * (K / G)));
    out.minv.resize((size_t)(N * (K / G)));
    for (int64_t n = 0; n < N; ++n) {
        uint8_t *row = out.q.data() + n * row_bytes;
        for (int64_t g = 0; g < K / G; ++g) {
            const float *grp = w + n * K + g * G;
            float lo = grp[0], hi = grp[0];
            for (int64_t i = 0; i < G; ++i) {
                FAF_CHECK(std::isfinite(grp[i]), fn_name, ": non-finite weight ", grp[i], " at [", n, ", ",
                            g * G + i, "]");
                lo = std::fmin(lo, grp[i]);
                hi = std::fmax(hi, grp[i]);
            }
            const uint16_t s_bits = f32_to_bf16_bits((hi - lo) / (float)MaxCode);
            const uint16_t m_bits = f32_to_bf16_bits(lo);
            const float s = bf16_bits_to_f32(s_bits), m = bf16_bits_to_f32(m_bits);
            const size_t gi = (size_t)(n * (K / G) + g);
            out.scale[gi] = s_bits;
            out.minv[gi] = m_bits;
            for (int64_t i = 0; i < G; ++i) {
                int code = 0;
                if (s > 0.0f) {
                    const float r = std::nearbyint((grp[i] - m) / s);
                    code = (int)std::fmin(std::fmax(r, 0.0f), (float)MaxCode);
                }
                pack(row, K, g * G + i, code);
            }
        }
    }
    return out;
}

template <typename W, typename CheckFn, typename CodeFn>
std::vector<float> dequantize_weight(const W &q, const char *fn_name, int64_t row_bytes, CheckFn &&check_fn,
                                     CodeFn &&get_code) {
#pragma clang fp contract(off)
    check_fn(q, fn_name);
    std::vector<float> w((size_t)(q.N * q.K));
    for (int64_t n = 0; n < q.N; ++n) {
        const uint8_t *row = q.q.data() + n * row_bytes;
        for (int64_t k = 0; k < q.K; ++k) {
            const size_t gi = (size_t)(n * (q.K / q.G) + k / q.G);
            w[(size_t)(n * q.K + k)] =
                (float)get_code(row, q.K, k) * bf16_bits_to_f32(q.scale[gi]) + bf16_bits_to_f32(q.minv[gi]);
        }
    }
    return w;
}

template <typename CM, typename W, int64_t ChunkBytes, typename CheckFn>
CM to_chunk_major_weight(const W &w, const char *tag, const char *what, int64_t row_bytes, CheckFn &&check_fn) {
    check_fn(w, what);
    FAF_CHECK(w.K % 32 == 0, what, ": chunk-major ", tag, " needs K % 32 == 0 (32-code chunks), got K = ", w.K);
    CM c;
    c.N = w.N, c.K = w.K, c.G = w.G;
    const int64_t chunks = w.K / 32, groups = w.K / w.G;
    c.q.resize(w.q.size());
    c.scale.resize(w.scale.size());
    c.minv.resize(w.minv.size());
    for (int64_t n = 0; n < w.N; ++n) {
        for (int64_t k = 0; k < chunks; ++k)
            std::memcpy(&c.q[(size_t)((k * w.N + n) * ChunkBytes)],
                        &w.q[(size_t)(n * row_bytes + k * ChunkBytes)], (size_t)ChunkBytes);
        for (int64_t g = 0; g < groups; ++g) {
            c.scale[(size_t)(g * w.N + n)] = w.scale[(size_t)(n * groups + g)];
            c.minv[(size_t)(g * w.N + n)] = w.minv[(size_t)(n * groups + g)];
        }
    }
    return c;
}

}  // namespace faf::qfmt
