// Micro-benchmark & exhaustive correctness verification for QTIP/HT4 kernels
// (fwht, linear_ht4, linear_ht4_swiglu, moe_ht4 decode + grouped)
// vs existing Q6 and Q4 linear & MoE kernels.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "formats/q4.hpp"
#include "formats/q6.hpp"
#include "kernels/fwht.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/linear_q6.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/moe_ht4.hpp"
#include "kernels/swiglu.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q6_device.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

template <typename T>
struct GpuBuf {
    T *ptr = nullptr;
    size_t count = 0;
    explicit GpuBuf(size_t n) : count(n) {
        if (n > 0) FAF_HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
    }
    ~GpuBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    GpuBuf(const GpuBuf &) = delete;
    GpuBuf &operator=(const GpuBuf &) = delete;
    void upload(const T *src, size_t n) {
        FAF_HIP_CHECK(hipMemcpy(ptr, src, n * sizeof(T), hipMemcpyHostToDevice));
    }
    void download(T *dst, size_t n) const {
        FAF_HIP_CHECK(hipMemcpy(dst, ptr, n * sizeof(T), hipMemcpyDeviceToHost));
    }
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline float f16_bits_to_f32(uint16_t b) {
    _Float16 h;
    std::memcpy(&h, &b, sizeof(h));
    return (float)h;
}

inline uint16_t f32_to_f16_bits(float f) {
    _Float16 h = (_Float16)f;
    uint16_t b;
    std::memcpy(&b, &h, sizeof(b));
    return b;
}

void fwht128_cpu_f64(double *v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

void dequant_ht4_matrix_f64(const std::vector<uint8_t> &q, int64_t N, int64_t K, std::vector<double> &W_out) {
    W_out.assign((size_t)(N * K), 0.0);
    const auto *q_u32 = reinterpret_cast<const uint32_t *>(q.data());
    const int64_t n_tiles = N / 16;
    const int64_t k_tiles = K / 16;
    for (int64_t nt = 0; nt < n_tiles; ++nt) {
        for (int64_t kt = 0; kt < k_tiles; ++kt) {
            const uint32_t *w = q_u32 + (nt * k_tiles + kt) * 32;
            uint32_t st = w[31] & 0xFFFFu;
            for (int idx = 0; idx < 32; ++idx) {
                const uint32_t word = w[idx];
                const int half = idx / 16;
                const int r = idx % 16;
                const int c0 = half * 8;
                for (int j = 0; j < 8; ++j) {
                    const uint32_t code = (word >> (28 - 4 * j)) & 0xFu;
                    st = ((st << 4) | code) & 0xFFFFu;
                    const uint16_t f16b = ht4_codebook_f16_bits_host(st);
                    W_out[(size_t)((nt * 16 + r) * K + (kt * 16 + c0 + j))] = (double)f16_bits_to_f32(f16b);
                }
            }
        }
    }
}

bool verify_codebook(hipStream_t stream) {
    GpuBuf<uint16_t> d_cb(65536);
    ht4_dump_codebook_f16(d_cb.ptr, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<uint16_t> h_cb(65536);
    d_cb.download(h_cb.data(), 65536);
    int mismatches = 0;
    for (uint32_t s = 0; s < 65536; ++s) {
        uint16_t expected = ht4_codebook_f16_bits_host(s);
        if (h_cb[s] != expected) {
            if (mismatches < 5) {
                std::printf("  codebook mismatch state=0x%04x gpu=0x%04x cpu=0x%04x\n", s, h_cb[s], expected);
            }
            ++mismatches;
        }
    }
    std::printf("[VERIFY] ht4_codebook_f16 (65536 states): %s (%d mismatches)\n",
                mismatches == 0 ? "PASS" : "FAIL", mismatches);
    return mismatches == 0;
}

bool verify_fwht(hipStream_t stream) {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    bool ok = true;

    for (int64_t M : {1, 5, 17}) {
        for (int64_t K : {128, 2560}) {
            std::vector<uint16_t> h_x_bf16((size_t)(M * K));
            std::vector<float> h_x_f32((size_t)(M * K));
            std::vector<float> h_su((size_t)K);
            for (int64_t k = 0; k < K; ++k) h_su[(size_t)k] = (rng() & 1) ? 1.0f : -1.0f;
            for (int64_t i = 0; i < M * K; ++i) {
                float v = dist(rng);
                h_x_bf16[(size_t)i] = f32_to_bf16(v);
                h_x_f32[(size_t)i] = bf16_to_f32(h_x_bf16[(size_t)i]);
            }

            GpuBuf<uint16_t> d_x_bf16((size_t)(M * K));
            GpuBuf<float> d_su((size_t)K);
            GpuBuf<uint16_t> d_x_rot((size_t)(M * K));
            GpuBuf<float> d_y_rot((size_t)(M * K));
            GpuBuf<float> d_y_out((size_t)(M * K));

            d_x_bf16.upload(h_x_bf16.data(), (size_t)(M * K));
            d_su.upload(h_su.data(), (size_t)K);

            fwht128_in_f16(d_x_bf16.ptr, d_su.ptr, d_x_rot.ptr, M, K, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream));

            std::vector<uint16_t> h_x_rot((size_t)(M * K));
            d_x_rot.download(h_x_rot.data(), (size_t)(M * K));

            double max_err_in = 0.0;
            std::vector<float> h_y_rot_f32((size_t)(M * K));
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t b = 0; b < K / 128; ++b) {
                    double blk[128];
                    for (int i = 0; i < 128; ++i) {
                        blk[i] = (double)h_x_f32[(size_t)(m * K + b * 128 + i)] * (double)h_su[(size_t)(b * 128 + i)];
                    }
                    fwht128_cpu_f64(blk);
                    for (int i = 0; i < 128; ++i) {
                        double g = (double)f16_bits_to_f32(h_x_rot[(size_t)(m * K + b * 128 + i)]);
                        double e = std::abs(g - blk[i]);
                        if (e > max_err_in) max_err_in = e;
                        h_y_rot_f32[(size_t)(m * K + b * 128 + i)] = (float)g;
                    }
                }
            }

            // Roundtrip: fwht128_out on x_rot (with sv=su) should recover x!
            d_y_rot.upload(h_y_rot_f32.data(), (size_t)(M * K));
            fwht128_out(d_y_rot.ptr, d_su.ptr, d_y_out.ptr, M, K, Act::F32, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> h_y_out((size_t)(M * K));
            d_y_out.download(h_y_out.data(), (size_t)(M * K));

            double max_rt_err = 0.0;
            for (int64_t i = 0; i < M * K; ++i) {
                double e = std::abs((double)h_y_out[(size_t)i] - (double)h_x_f32[(size_t)i]);
                if (e > max_rt_err) max_rt_err = e;
            }

            bool pass = (max_err_in < 0.015) && (max_rt_err < 0.015);
            if (!pass) ok = false;
            std::printf("[VERIFY] fwht128 M=%-2lld K=%-4lld: max_in_err=%.5f max_roundtrip_err=%.5f -> %s\n",
                        (long long)M, (long long)K, max_err_in, max_rt_err, pass ? "PASS" : "FAIL");
        }
    }
    return ok;
}

bool verify_linear_ht4(hipStream_t stream) {
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    bool ok = true;

    const int64_t N = 256;
    const int64_t K = 512;
    std::vector<uint8_t> h_q((size_t)((N / 16) * (K / 16) * 128));
    for (auto &b : h_q) b = (uint8_t)(rng() & 0xFFu);

    std::vector<float> h_su((size_t)K), h_sv((size_t)N);
    for (int64_t k = 0; k < K; ++k) h_su[(size_t)k] = (rng() & 1) ? 1.0f : -1.0f;
    for (int64_t n = 0; n < N; ++n) h_sv[(size_t)n] = ((rng() & 1) ? 1.0f : -1.0f) * 0.25f;

    std::vector<double> W_f64;
    dequant_ht4_matrix_f64(h_q, N, K, W_f64);

    GpuBuf<uint8_t> d_q(h_q.size());
    GpuBuf<float> d_su((size_t)K), d_sv((size_t)N);
    d_q.upload(h_q.data(), h_q.size());
    d_su.upload(h_su.data(), (size_t)K);
    d_sv.upload(h_sv.data(), (size_t)N);

    Ht4DeviceView w{d_q.ptr, d_su.ptr, d_sv.ptr, N, K};

    auto check_raw = [&](int64_t M, bool use_wmma) {
        std::vector<uint16_t> h_x_f16((size_t)(M * K));
        for (int64_t i = 0; i < M * K; ++i) h_x_f16[(size_t)i] = f32_to_f16_bits(dist(rng));

        GpuBuf<uint16_t> d_x((size_t)(M * K));
        GpuBuf<float> d_y((size_t)(M * N));
        d_x.upload(h_x_f16.data(), (size_t)(M * K));

        if (use_wmma) {
            linear_ht4_raw_wmma(d_x.ptr, w, d_y.ptr, M, stream);
        } else {
            linear_ht4_raw_decode(d_x.ptr, w, d_y.ptr, M, stream);
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<float> h_y((size_t)(M * N));
        d_y.download(h_y.data(), (size_t)(M * N));

        double max_abs = 0.0, max_ref = 0.0;
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    ref += (double)f16_bits_to_f32(h_x_f16[(size_t)(m * K + k)]) * W_f64[(size_t)(n * K + k)];
                }
                double e = std::abs((double)h_y[(size_t)(m * N + n)] - ref);
                if (e > max_abs) max_abs = e;
                if (std::abs(ref) > max_ref) max_ref = std::abs(ref);
            }
        }
        double rel = max_abs / std::max(max_ref, 1e-6);
        bool pass = rel < 2e-3;
        if (!pass) ok = false;
        std::printf("[VERIFY] linear_ht4_raw_%-6s M=%-3lld (N=%lld,K=%lld): max_abs=%.5f rel=%.6f -> %s\n",
                    use_wmma ? "wmma" : "decode", (long long)M, (long long)N, (long long)K, max_abs, rel,
                    pass ? "PASS" : "FAIL");
    };

    for (int64_t M : {1, 2, 3, 4, 5, 6, 7, 8}) check_raw(M, false);
    for (int64_t M : {1, 8, 16, 32, 64, 128, 512}) check_raw(M, true);

    // End-to-end linear_ht4 (BF16 -> BF16) covering decode (M=1), smallm_wmma (M=5,16), fused64 (M=64), fused128 (M=256)
    for (int64_t M : {1, 5, 16, 64, 256}) {
        std::vector<uint16_t> h_x_bf16((size_t)(M * K));
        for (int64_t i = 0; i < M * K; ++i) h_x_bf16[(size_t)i] = f32_to_bf16(dist(rng));

        GpuBuf<uint16_t> d_x((size_t)(M * K));
        GpuBuf<uint16_t> d_y((size_t)(M * N));
        GpuBuf<uint16_t> d_sx((size_t)(M * K));
        GpuBuf<float> d_sy((size_t)(M * N));
        d_x.upload(h_x_bf16.data(), (size_t)(M * K));

        linear_ht4(d_x.ptr, w, d_y.ptr, d_sx.ptr, d_sy.ptr, M, Act::BF16, Act::BF16, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<uint16_t> h_y((size_t)(M * N));
        d_y.download(h_y.data(), (size_t)(M * N));

        double max_abs = 0.0, max_ref = 0.0;
        for (int64_t m = 0; m < M; ++m) {
            std::vector<double> x_rot((size_t)K);
            for (int64_t b = 0; b < K / 128; ++b) {
                double blk[128];
                for (int i = 0; i < 128; ++i) {
                    blk[i] = (double)bf16_to_f32(h_x_bf16[(size_t)(m * K + b * 128 + i)]) *
                             (double)h_su[(size_t)(b * 128 + i)];
                }
                fwht128_cpu_f64(blk);
                for (int i = 0; i < 128; ++i) x_rot[(size_t)(b * 128 + i)] = blk[i];
            }
            std::vector<double> y_rot((size_t)N, 0.0);
            for (int64_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) acc += x_rot[(size_t)k] * W_f64[(size_t)(n * K + k)];
                y_rot[(size_t)n] = acc;
            }
            for (int64_t b = 0; b < N / 128; ++b) {
                double blk[128];
                for (int i = 0; i < 128; ++i) blk[i] = y_rot[(size_t)(b * 128 + i)];
                fwht128_cpu_f64(blk);
                for (int i = 0; i < 128; ++i) {
                    double ref = blk[i] * (double)h_sv[(size_t)(b * 128 + i)];
                    double got = (double)bf16_to_f32(h_y[(size_t)(m * N + b * 128 + i)]);
                    double e = std::abs(got - ref);
                    if (e > max_abs) max_abs = e;
                    if (std::abs(ref) > max_ref) max_ref = std::abs(ref);
                }
            }
        }
        double rel = max_abs / std::max(max_ref, 1e-6);
        bool pass = rel < 2e-2;  // BF16 output rounding + FP16 input rounding
        if (!pass) ok = false;
        std::printf("[VERIFY] linear_ht4_full   M=%-3lld (N=%lld,K=%lld): max_abs=%.5f rel=%.6f -> %s\n",
                    (long long)M, (long long)N, (long long)K, max_abs, rel, pass ? "PASS" : "FAIL");
    }

    // 0-ULP split invariance: every row m of M in 1..16 must match M=1 bit-for-bit (AR == MTP/suffix verify law).
    {
        constexpr int64_t kMaxSplitM = 16;
        std::vector<uint16_t> h_x_bf16((size_t)(kMaxSplitM * K));
        for (auto &v : h_x_bf16) v = f32_to_bf16(dist(rng));
        GpuBuf<uint16_t> d_x((size_t)(kMaxSplitM * K)), d_y1((size_t)(kMaxSplitM * N)), d_ym((size_t)(kMaxSplitM * N));
        GpuBuf<uint16_t> d_sx((size_t)(kMaxSplitM * K));
        GpuBuf<float> d_sy((size_t)(kMaxSplitM * N));
        d_x.upload(h_x_bf16.data(), h_x_bf16.size());
        for (int64_t m = 0; m < kMaxSplitM; ++m) {
            linear_ht4(d_x.ptr + m * K, w, d_y1.ptr + m * N, d_sx.ptr, d_sy.ptr, 1, Act::BF16, Act::BF16, stream);
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<uint16_t> ref_y1((size_t)(kMaxSplitM * N));
        d_y1.download(ref_y1.data(), ref_y1.size());

        int64_t bad_bits = 0;
        for (int64_t M : {2, 5, 8, 9, 11, 13, 16}) {
            linear_ht4(d_x.ptr, w, d_ym.ptr, d_sx.ptr, d_sy.ptr, M, Act::BF16, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<uint16_t> got((size_t)(M * N));
            d_ym.download(got.data(), got.size());
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i] != ref_y1[i]) ++bad_bits;
            }
        }
        if (bad_bits != 0) ok = false;
        std::printf("[VERIFY] linear_ht4 0-ULP split invariance (M=1 vs M=2..16): %lld mismatches -> %s\n",
                    (long long)bad_bits, bad_bits == 0 ? "PASS" : "FAIL");
    }

    return ok;
}

double silu_f64(double x) { return x / (1.0 + std::exp(-x)); }

std::vector<double> ht4_cpu_forward_token(const double *x_f64, const std::vector<double> &W_f64, const float *su,
                                          const float *sv, int64_t N, int64_t K) {
    std::vector<double> x_rot((size_t)K);
    for (int64_t b = 0; b < K / 128; ++b) {
        double blk[128];
        for (int i = 0; i < 128; ++i) blk[i] = x_f64[b * 128 + i] * (su ? (double)su[b * 128 + i] : 1.0);
        fwht128_cpu_f64(blk);
        for (int i = 0; i < 128; ++i) x_rot[(size_t)(b * 128 + i)] = blk[i];
    }
    std::vector<double> y_rot((size_t)N, 0.0);
    for (int64_t n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) acc += x_rot[(size_t)k] * W_f64[(size_t)(n * K + k)];
        y_rot[(size_t)n] = acc;
    }
    std::vector<double> y((size_t)N);
    for (int64_t b = 0; b < N / 128; ++b) {
        double blk[128];
        for (int i = 0; i < 128; ++i) blk[i] = y_rot[(size_t)(b * 128 + i)];
        fwht128_cpu_f64(blk);
        for (int i = 0; i < 128; ++i) y[(size_t)(b * 128 + i)] = blk[i] * (sv ? (double)sv[b * 128 + i] : 1.0);
    }
    return y;
}

bool verify_swiglu_fused(hipStream_t stream) {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    bool ok = true;

    const int64_t I = 256, N_gu = 2 * I, K = 512, N_dn = 256;
    std::vector<uint8_t> h_q_gu((size_t)((N_gu / 16) * (K / 16) * 128));
    std::vector<uint8_t> h_q_dn((size_t)((N_dn / 16) * (I / 16) * 128));
    for (auto &b : h_q_gu) b = (uint8_t)(rng() & 0xFFu);
    for (auto &b : h_q_dn) b = (uint8_t)(rng() & 0xFFu);

    std::vector<float> h_su_gu((size_t)K), h_sv_gu((size_t)N_gu), h_su_dn((size_t)I), h_sv_dn((size_t)N_dn);
    for (int64_t k = 0; k < K; ++k) h_su_gu[(size_t)k] = (rng() & 1) ? 1.0f : -1.0f;
    for (int64_t n = 0; n < N_gu; ++n) h_sv_gu[(size_t)n] = ((rng() & 1) ? 1.0f : -1.0f) * 0.25f;
    for (int64_t i = 0; i < I; ++i) h_su_dn[(size_t)i] = (rng() & 1) ? 1.0f : -1.0f;
    for (int64_t n = 0; n < N_dn; ++n) h_sv_dn[(size_t)n] = ((rng() & 1) ? 1.0f : -1.0f) * 0.25f;

    std::vector<double> W_gu, W_dn;
    dequant_ht4_matrix_f64(h_q_gu, N_gu, K, W_gu);
    dequant_ht4_matrix_f64(h_q_dn, N_dn, I, W_dn);

    GpuBuf<uint8_t> d_q_gu(h_q_gu.size()), d_q_dn(h_q_dn.size());
    GpuBuf<float> d_su_gu((size_t)K), d_sv_gu((size_t)N_gu), d_su_dn((size_t)I), d_sv_dn((size_t)N_dn);
    d_q_gu.upload(h_q_gu.data(), h_q_gu.size());
    d_q_dn.upload(h_q_dn.data(), h_q_dn.size());
    d_su_gu.upload(h_su_gu.data(), (size_t)K);
    d_sv_gu.upload(h_sv_gu.data(), (size_t)N_gu);
    d_su_dn.upload(h_su_dn.data(), (size_t)I);
    d_sv_dn.upload(h_sv_dn.data(), (size_t)N_dn);

    Ht4DeviceView w_gu{d_q_gu.ptr, d_su_gu.ptr, d_sv_gu.ptr, N_gu, K};
    Ht4DeviceView w_dn{d_q_dn.ptr, d_su_dn.ptr, d_sv_dn.ptr, N_dn, I};

    for (int64_t M : {1, 5, 16, 64, 150}) {
        std::vector<uint16_t> h_x((size_t)(M * K));
        for (auto &v : h_x) v = f32_to_bf16(dist(rng));

        GpuBuf<uint16_t> d_x((size_t)(M * K)), d_h_direct((size_t)(M * I)), d_h_rot((size_t)(M * I));
        GpuBuf<uint16_t> d_y_direct((size_t)(M * N_dn)), d_y_fused((size_t)(M * N_dn));
        GpuBuf<uint16_t> d_sx((size_t)(M * K));
        GpuBuf<float> d_sy((size_t)(M * std::max(N_gu, N_dn)));
        d_x.upload(h_x.data(), (size_t)(M * K));

        // 1) Fused gate_up + SwiGLU (unrotated h) vs separate linear_ht4_swiglu -> BF16
        linear_ht4_swiglu(d_x.ptr, w_gu, d_h_direct.ptr, d_sx.ptr, d_sy.ptr, M, Act::BF16, Act::BF16, stream);
        // 2) Chained fused MLP: linear_ht4_swiglu(..., down_su) -> linear_ht4_from_rot(h_rot, w_dn, y)
        linear_ht4_swiglu(d_x.ptr, w_gu, d_h_rot.ptr, d_sx.ptr, d_sy.ptr, M, Act::BF16, Act::BF16, stream,
                          w_dn.su, true);
        linear_ht4_from_rot(d_h_rot.ptr, w_dn, d_y_fused.ptr, d_sy.ptr, M, Act::BF16, stream);
        // Unfused reference on GPU:
        linear_ht4(d_h_direct.ptr, w_dn, d_y_direct.ptr, d_sx.ptr, d_sy.ptr, M, Act::BF16, Act::BF16, stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream));

        std::vector<uint16_t> got_h((size_t)(M * I)), got_yf((size_t)(M * N_dn)), got_yd((size_t)(M * N_dn));
        d_h_direct.download(got_h.data(), (size_t)(M * I));
        d_y_fused.download(got_yf.data(), (size_t)(M * N_dn));
        d_y_direct.download(got_yd.data(), (size_t)(M * N_dn));

        double max_h_err = 0.0, max_h_ref = 0.0, max_y_diff = 0.0, max_y_ref = 0.0;
        for (int64_t m = 0; m < M; ++m) {
            std::vector<double> xm((size_t)K), hm((size_t)I);
            for (int64_t k = 0; k < K; ++k) xm[(size_t)k] = (double)bf16_to_f32(h_x[(size_t)(m * K + k)]);
            auto gu = ht4_cpu_forward_token(xm.data(), W_gu, h_su_gu.data(), h_sv_gu.data(), N_gu, K);
            for (int64_t i = 0; i < I; ++i) {
                double ref_h = silu_f64(gu[(size_t)i]) * gu[(size_t)(I + i)];
                hm[(size_t)i] = ref_h;
                double e = std::abs((double)bf16_to_f32(got_h[(size_t)(m * I + i)]) - ref_h);
                if (e > max_h_err) max_h_err = e;
                if (std::abs(ref_h) > max_h_ref) max_h_ref = std::abs(ref_h);
            }
            auto ym = ht4_cpu_forward_token(hm.data(), W_dn, h_su_dn.data(), h_sv_dn.data(), N_dn, I);
            for (int64_t n = 0; n < N_dn; ++n) {
                double vf = (double)bf16_to_f32(got_yf[(size_t)(m * N_dn + n)]);
                double vd = (double)bf16_to_f32(got_yd[(size_t)(m * N_dn + n)]);
                double diff_chain = std::abs(vf - vd);
                double diff_cpu = std::abs(vf - ym[(size_t)n]);
                if (diff_chain > max_y_diff) max_y_diff = diff_chain;
                if (diff_cpu > max_y_diff) max_y_diff = diff_cpu;
                if (std::abs(ym[(size_t)n]) > max_y_ref) max_y_ref = std::abs(ym[(size_t)n]);
            }
        }
        double rel_h = max_h_err / std::max(max_h_ref, 1e-6);
        double rel_y = max_y_diff / std::max(max_y_ref, 1e-6);
        bool pass = (rel_h < 2e-2) && (rel_y < 3e-2);
        if (!pass) ok = false;
        std::printf("[VERIFY] linear_ht4_swiglu_chain M=%-3lld: rel_h=%.6f rel_y=%.6f -> %s\n", (long long)M, rel_h,
                    rel_y, pass ? "PASS" : "FAIL");
    }

    // 0-ULP split invariance for fused SwiGLU chain across M = 1..16.
    {
        constexpr int64_t kMaxSplitM = 16;
        std::vector<uint16_t> h_x((size_t)(kMaxSplitM * K));
        for (auto &v : h_x) v = f32_to_bf16(dist(rng));
        GpuBuf<uint16_t> d_x((size_t)(kMaxSplitM * K)), d_h((size_t)(kMaxSplitM * I));
        GpuBuf<uint16_t> d_y1((size_t)(kMaxSplitM * N_dn)), d_ym((size_t)(kMaxSplitM * N_dn));
        GpuBuf<uint16_t> d_sx((size_t)(kMaxSplitM * K));
        GpuBuf<float> d_sy((size_t)(kMaxSplitM * std::max(N_gu, N_dn)));
        d_x.upload(h_x.data(), h_x.size());
        for (int64_t m = 0; m < kMaxSplitM; ++m) {
            linear_ht4_swiglu(d_x.ptr + m * K, w_gu, d_h.ptr, d_sx.ptr, d_sy.ptr, 1, Act::BF16, Act::BF16, stream,
                              w_dn.su, true);
            linear_ht4_from_rot(d_h.ptr, w_dn, d_y1.ptr + m * N_dn, d_sy.ptr, 1, Act::BF16, stream);
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<uint16_t> ref_y1((size_t)(kMaxSplitM * N_dn));
        d_y1.download(ref_y1.data(), ref_y1.size());

        int64_t bad_bits = 0;
        for (int64_t M : {2, 5, 8, 9, 11, 13, 16}) {
            linear_ht4_swiglu(d_x.ptr, w_gu, d_h.ptr, d_sx.ptr, d_sy.ptr, M, Act::BF16, Act::BF16, stream, w_dn.su,
                              true);
            linear_ht4_from_rot(d_h.ptr, w_dn, d_ym.ptr, d_sy.ptr, M, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<uint16_t> got((size_t)(M * N_dn));
            d_ym.download(got.data(), got.size());
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i] != ref_y1[i]) ++bad_bits;
            }
        }
        if (bad_bits != 0) ok = false;
        std::printf("[VERIFY] linear_ht4_swiglu 0-ULP split invariance (M=1 vs M=2..16): %lld mismatches -> %s\n",
                    (long long)bad_bits, bad_bits == 0 ? "PASS" : "FAIL");
    }
    return ok;
}

bool verify_moe_ht4(hipStream_t stream) {
    std::mt19937 rng(999);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    bool ok = true;

    const int64_t E = 16, A = 4, K = 256, I = 128, N_gu = 2 * I, N_dn = 256;
    const size_t tile_bytes_gu = (size_t)((N_gu / 16) * (K / 16) * 128);
    const size_t tile_bytes_dn = (size_t)((N_dn / 16) * (I / 16) * 128);
    std::vector<uint8_t> h_q_gu((size_t)E * tile_bytes_gu), h_q_dn((size_t)E * tile_bytes_dn);
    for (auto &b : h_q_gu) b = (uint8_t)(rng() & 0xFFu);
    for (auto &b : h_q_dn) b = (uint8_t)(rng() & 0xFFu);

    std::vector<float> h_su_gu_sh((size_t)K), h_sv_gu((size_t)(E * N_gu));
    std::vector<float> h_su_dn_exp((size_t)(E * I)), h_sv_dn_sh((size_t)N_dn), h_sv_dn_exp((size_t)(E * N_dn));
    for (int64_t k = 0; k < K; ++k) h_su_gu_sh[(size_t)k] = (rng() & 1) ? 1.0f : -1.0f;
    for (int64_t e = 0; e < E; ++e) {
        for (int64_t n = 0; n < N_gu; ++n) h_sv_gu[(size_t)(e * N_gu + n)] = ((rng() & 1) ? 1.0f : -1.0f) * 0.25f;
        for (int64_t i = 0; i < I; ++i) h_su_dn_exp[(size_t)(e * I + i)] = (rng() & 1) ? 1.0f : -1.0f;
        for (int64_t n = 0; n < N_dn; ++n) h_sv_dn_exp[(size_t)(e * N_dn + n)] = ((rng() & 1) ? 1.0f : -1.0f) * 0.25f;
    }
    for (int64_t n = 0; n < N_dn; ++n) h_sv_dn_sh[(size_t)n] = ((rng() & 1) ? 1.0f : -1.0f) * 0.25f;

    std::vector<std::vector<double>> W_gu((size_t)E), W_dn((size_t)E);
    for (int64_t e = 0; e < E; ++e) {
        std::vector<uint8_t> sub_gu(h_q_gu.begin() + e * tile_bytes_gu, h_q_gu.begin() + (e + 1) * tile_bytes_gu);
        std::vector<uint8_t> sub_dn(h_q_dn.begin() + e * tile_bytes_dn, h_q_dn.begin() + (e + 1) * tile_bytes_dn);
        dequant_ht4_matrix_f64(sub_gu, N_gu, K, W_gu[(size_t)e]);
        dequant_ht4_matrix_f64(sub_dn, N_dn, I, W_dn[(size_t)e]);
    }

    GpuBuf<uint8_t> d_q_gu(h_q_gu.size()), d_q_dn(h_q_dn.size());
    GpuBuf<float> d_su_gu_sh((size_t)K), d_sv_gu((size_t)(E * N_gu));
    GpuBuf<float> d_su_dn_exp((size_t)(E * I)), d_sv_dn_sh((size_t)N_dn), d_sv_dn_exp((size_t)(E * N_dn));
    d_q_gu.upload(h_q_gu.data(), h_q_gu.size());
    d_q_dn.upload(h_q_dn.data(), h_q_dn.size());
    d_su_gu_sh.upload(h_su_gu_sh.data(), (size_t)K);
    d_sv_gu.upload(h_sv_gu.data(), (size_t)(E * N_gu));
    d_su_dn_exp.upload(h_su_dn_exp.data(), (size_t)(E * I));
    d_sv_dn_sh.upload(h_sv_dn_sh.data(), (size_t)N_dn);
    d_sv_dn_exp.upload(h_sv_dn_exp.data(), (size_t)(E * N_dn));

    Ht4ExpertsView w_gu{d_q_gu.ptr, d_su_gu_sh.ptr, d_sv_gu.ptr, E, N_gu, K, false, true};
    Ht4ExpertsView w_dn_sh{d_q_dn.ptr, d_su_dn_exp.ptr, d_sv_dn_sh.ptr, E, N_dn, I, true, false};
    Ht4ExpertsView w_dn_exp{d_q_dn.ptr, d_su_dn_exp.ptr, d_sv_dn_exp.ptr, E, N_dn, I, true, true};

    for (int64_t M : {1, 5, 8, 16, 64, 150}) {
        const int64_t S = M * A;
        std::vector<uint16_t> h_x((size_t)(M * K)), h_shared((size_t)(M * N_dn));
        for (auto &v : h_x) v = f32_to_bf16(dist(rng));
        for (auto &v : h_shared) v = f32_to_bf16(dist(rng));
        std::vector<int32_t> h_ids((size_t)S);
        std::vector<float> h_coef((size_t)S), h_glogit((size_t)M);
        for (int64_t m = 0; m < M; ++m) {
            h_glogit[(size_t)m] = dist(rng);
            for (int64_t a = 0; a < A; ++a) {
                h_ids[(size_t)(m * A + a)] = (int32_t)((rng()) % (uint32_t)E);
                h_coef[(size_t)(m * A + a)] = 0.25f * (float)(a + 1);
            }
        }

        GpuBuf<uint16_t> d_x((size_t)(M * K)), d_shared((size_t)(M * N_dn));
        GpuBuf<int32_t> d_ids((size_t)S);
        GpuBuf<float> d_coef((size_t)S), d_glogit((size_t)M);
        GpuBuf<uint32_t> d_err(3);
        FAF_HIP_CHECK(hipMemset(d_err.ptr, 0, 3 * sizeof(uint32_t)));
        d_x.upload(h_x.data(), (size_t)(M * K));
        d_shared.upload(h_shared.data(), (size_t)(M * N_dn));
        d_ids.upload(h_ids.data(), (size_t)S);
        d_coef.upload(h_coef.data(), (size_t)S);
        d_glogit.upload(h_glogit.data(), (size_t)M);

        GpuBuf<uint16_t> d_h((size_t)(S * I)), d_hrot((size_t)(S * I));
        GpuBuf<uint16_t> d_y_sh((size_t)(M * N_dn)), d_y_exp((size_t)(M * N_dn));
        GpuBuf<uint16_t> d_sx((size_t)(S * K));
        GpuBuf<float> d_sy((size_t)(S * std::max(N_gu, N_dn)));

        const bool grouped = (M > 8);
        size_t ws_bytes = grouped ? moe_route_workspace_bytes(M, A, E) : 0;
        GpuBuf<uint8_t> d_ws(ws_bytes);
        MoeSharedAdd sh_add{d_shared.ptr, d_glogit.ptr, 1, 0, d_err.ptr};

        if (!grouped) {
            // Fused gather+SwiGLU -> h_rot -> combine(h_is_rot_f16=true) for BOTH sv_shared & sv_exp
            linear_ht4_experts_gather_swiglu(d_x.ptr, w_gu, d_ids.ptr, M, A, d_hrot.ptr, d_sx.ptr, d_sy.ptr, Act::BF16,
                                             d_err.ptr, stream, w_dn_sh.su, w_dn_sh.su_per_expert, true);
            linear_ht4_experts_combine(d_hrot.ptr, w_dn_sh, d_ids.ptr, d_coef.ptr, M, A, d_y_sh.ptr, nullptr, d_sy.ptr,
                                       Act::BF16, d_err.ptr, stream, true);
            linear_ht4_experts_combine(d_hrot.ptr, w_dn_exp, d_ids.ptr, d_coef.ptr, M, A, d_y_exp.ptr, nullptr,
                                       d_sy.ptr, Act::BF16, d_err.ptr, stream, true);
        } else {
            moe_group_routes(d_ids.ptr, M, A, E, d_ws.ptr, ws_bytes, d_err.ptr, stream);
            linear_ht4_experts_gather_grouped_swiglu(d_x.ptr, w_gu, d_ws.ptr, ws_bytes, M, A, d_hrot.ptr, d_sx.ptr,
                                                     Act::BF16, stream, w_dn_sh.su, w_dn_sh.su_per_expert, true);
            linear_ht4_experts_combine_grouped(d_hrot.ptr, w_dn_sh, d_ids.ptr, d_coef.ptr, d_ws.ptr, ws_bytes,
                                               d_sy.ptr, M, A, d_y_sh.ptr, nullptr, Act::BF16, stream, &sh_add, true);
            linear_ht4_experts_combine_grouped(d_hrot.ptr, w_dn_exp, d_ids.ptr, d_coef.ptr, d_ws.ptr, ws_bytes,
                                               d_sy.ptr, M, A, d_y_exp.ptr, nullptr, Act::BF16, stream, nullptr, true);
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        uint32_t h_err[3] = {1, 1, 1};
        d_err.download(h_err, 3);

        std::vector<uint16_t> got_y_sh((size_t)(M * N_dn)), got_y_exp((size_t)(M * N_dn));
        d_y_sh.download(got_y_sh.data(), (size_t)(M * N_dn));
        d_y_exp.download(got_y_exp.data(), (size_t)(M * N_dn));

        double max_e_sh = 0.0, max_r_sh = 0.0, max_e_exp = 0.0, max_r_exp = 0.0;
        for (int64_t m = 0; m < M; ++m) {
            std::vector<double> xm((size_t)K);
            for (int64_t k = 0; k < K; ++k) xm[(size_t)k] = (double)bf16_to_f32(h_x[(size_t)(m * K + k)]);
            std::vector<double> acc_sh((size_t)N_dn, 0.0), acc_exp((size_t)N_dn, 0.0);
            for (int64_t a = 0; a < A; ++a) {
                const int64_t e = h_ids[(size_t)(m * A + a)];
                const double c = (double)h_coef[(size_t)(m * A + a)];
                auto gu = ht4_cpu_forward_token(xm.data(), W_gu[(size_t)e], h_su_gu_sh.data(),
                                                h_sv_gu.data() + e * N_gu, N_gu, K);
                std::vector<double> hm((size_t)I);
                for (int64_t i = 0; i < I; ++i) hm[(size_t)i] = silu_f64(gu[(size_t)i]) * gu[(size_t)(I + i)];
                auto y_sh_slot = ht4_cpu_forward_token(hm.data(), W_dn[(size_t)e], h_su_dn_exp.data() + e * I,
                                                       h_sv_dn_sh.data(), N_dn, I);
                auto y_exp_slot = ht4_cpu_forward_token(hm.data(), W_dn[(size_t)e], h_su_dn_exp.data() + e * I,
                                                        h_sv_dn_exp.data() + e * N_dn, N_dn, I);
                for (int64_t n = 0; n < N_dn; ++n) {
                    acc_sh[(size_t)n] += c * y_sh_slot[(size_t)n];
                    acc_exp[(size_t)n] += c * y_exp_slot[(size_t)n];
                }
            }
            if (grouped) {
                const double sg = 1.0 / (1.0 + std::exp(-(double)h_glogit[(size_t)m]));
                for (int64_t n = 0; n < N_dn; ++n) {
                    acc_sh[(size_t)n] += sg * (double)bf16_to_f32(h_shared[(size_t)(m * N_dn + n)]);
                }
            }
            for (int64_t n = 0; n < N_dn; ++n) {
                double e1 = std::abs((double)bf16_to_f32(got_y_sh[(size_t)(m * N_dn + n)]) - acc_sh[(size_t)n]);
                double e2 = std::abs((double)bf16_to_f32(got_y_exp[(size_t)(m * N_dn + n)]) - acc_exp[(size_t)n]);
                max_e_sh = std::max(max_e_sh, e1);
                max_r_sh = std::max(max_r_sh, std::abs(acc_sh[(size_t)n]));
                max_e_exp = std::max(max_e_exp, e2);
                max_r_exp = std::max(max_r_exp, std::abs(acc_exp[(size_t)n]));
            }
        }
        double r_sh = max_e_sh / std::max(max_r_sh, 1e-6);
        double r_exp = max_e_exp / std::max(max_r_exp, 1e-6);
        bool pass = (h_err[0] == 0) && (r_sh < 3e-2) && (r_exp < 3e-2);
        if (!pass) ok = false;
        std::printf("[VERIFY] moe_ht4_%-7s M=%-3lld: rel_sv_sh=%.6f rel_sv_exp=%.6f err=%u -> %s\n",
                    grouped ? "grouped" : "decode", (long long)M, r_sh, r_exp, h_err[0], pass ? "PASS" : "FAIL");
    }

    // 0-ULP split invariance for moe_ht4_decode across M = 1 vs M = 4, 8 (both sv_shared and sv_exp).
    {
        constexpr int64_t kMaxSplitM = 8;
        const int64_t S = kMaxSplitM * A;
        std::vector<uint16_t> h_x((size_t)(kMaxSplitM * K));
        for (auto &v : h_x) v = f32_to_bf16(dist(rng));
        std::vector<int32_t> h_ids((size_t)S);
        std::vector<float> h_coef((size_t)S);
        for (int64_t m = 0; m < kMaxSplitM; ++m) {
            for (int64_t a = 0; a < A; ++a) {
                h_ids[(size_t)(m * A + a)] = (int32_t)(rng() % (uint32_t)E);
                h_coef[(size_t)(m * A + a)] = 0.25f * (float)(a + 1);
            }
        }
        GpuBuf<uint16_t> d_x((size_t)(kMaxSplitM * K)), d_hrot((size_t)(S * I)), d_sx((size_t)(S * K));
        GpuBuf<uint16_t> d_y_sh1((size_t)(kMaxSplitM * N_dn)), d_y_exp1((size_t)(kMaxSplitM * N_dn));
        GpuBuf<uint16_t> d_y_shm((size_t)(kMaxSplitM * N_dn)), d_y_expm((size_t)(kMaxSplitM * N_dn));
        GpuBuf<int32_t> d_ids((size_t)S);
        GpuBuf<float> d_coef((size_t)S), d_sy((size_t)(S * std::max(N_gu, N_dn)));
        GpuBuf<uint32_t> d_err(3);
        FAF_HIP_CHECK(hipMemset(d_err.ptr, 0, 3 * sizeof(uint32_t)));
        d_x.upload(h_x.data(), h_x.size());
        d_ids.upload(h_ids.data(), h_ids.size());
        d_coef.upload(h_coef.data(), h_coef.size());

        for (int64_t m = 0; m < kMaxSplitM; ++m) {
            linear_ht4_experts_gather_swiglu(d_x.ptr + m * K, w_gu, d_ids.ptr + m * A, 1, A, d_hrot.ptr, d_sx.ptr,
                                             d_sy.ptr, Act::BF16, d_err.ptr, stream, w_dn_sh.su, w_dn_sh.su_per_expert,
                                             true);
            linear_ht4_experts_combine(d_hrot.ptr, w_dn_sh, d_ids.ptr + m * A, d_coef.ptr + m * A, 1, A,
                                       d_y_sh1.ptr + m * N_dn, nullptr, d_sy.ptr, Act::BF16, d_err.ptr, stream, true);
            linear_ht4_experts_combine(d_hrot.ptr, w_dn_exp, d_ids.ptr + m * A, d_coef.ptr + m * A, 1, A,
                                       d_y_exp1.ptr + m * N_dn, nullptr, d_sy.ptr, Act::BF16, d_err.ptr, stream, true);
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        uint32_t h_err[3] = {1, 1, 1};
        d_err.download(h_err, 3);
        if (h_err[0] != 0) ok = false;

        std::vector<uint16_t> ref_sh((size_t)(kMaxSplitM * N_dn)), ref_exp((size_t)(kMaxSplitM * N_dn));
        d_y_sh1.download(ref_sh.data(), ref_sh.size());
        d_y_exp1.download(ref_exp.data(), ref_exp.size());

        int64_t bad_bits = 0;
        for (int64_t M : {4, 8}) {
            linear_ht4_experts_gather_swiglu(d_x.ptr, w_gu, d_ids.ptr, M, A, d_hrot.ptr, d_sx.ptr, d_sy.ptr,
                                             Act::BF16, d_err.ptr, stream, w_dn_sh.su, w_dn_sh.su_per_expert, true);
            linear_ht4_experts_combine(d_hrot.ptr, w_dn_sh, d_ids.ptr, d_coef.ptr, M, A, d_y_shm.ptr, nullptr,
                                       d_sy.ptr, Act::BF16, d_err.ptr, stream, true);
            linear_ht4_experts_combine(d_hrot.ptr, w_dn_exp, d_ids.ptr, d_coef.ptr, M, A, d_y_expm.ptr, nullptr,
                                       d_sy.ptr, Act::BF16, d_err.ptr, stream, true);
            FAF_HIP_CHECK(hipStreamSynchronize(stream));
            d_err.download(h_err, 3);
            if (h_err[0] != 0) ok = false;

            std::vector<uint16_t> got_sh((size_t)(M * N_dn)), got_exp((size_t)(M * N_dn));
            d_y_shm.download(got_sh.data(), got_sh.size());
            d_y_expm.download(got_exp.data(), got_exp.size());
            for (size_t i = 0; i < got_sh.size(); ++i) {
                if (got_sh[i] != ref_sh[i]) ++bad_bits;
                if (got_exp[i] != ref_exp[i]) ++bad_bits;
            }
        }
        if (bad_bits != 0) ok = false;
        std::printf("[VERIFY] moe_ht4_decode 0-ULP split invariance (M=1 vs M=4,8): %lld mismatches -> %s\n",
                    (long long)bad_bits, bad_bits == 0 ? "PASS" : "FAIL");
    }

    // Invalid expert id bounds + NaN verification
    {
        std::vector<int32_t> bad_ids = {1, (int32_t)E, 2, 3};
        std::vector<float> coef(4, 0.25f);
        GpuBuf<int32_t> d_ids(4);
        GpuBuf<float> d_coef(4), d_sy(N_gu);
        GpuBuf<uint32_t> d_err(3);
        GpuBuf<uint16_t> d_x(K), d_sx(K), d_y(N_dn);
        FAF_HIP_CHECK(hipMemset(d_x.ptr, 0, K * sizeof(uint16_t)));
        FAF_HIP_CHECK(hipMemset(d_err.ptr, 0, 3 * sizeof(uint32_t)));
        d_ids.upload(bad_ids.data(), 4);
        d_coef.upload(coef.data(), 4);
        linear_ht4_experts_combine(d_x.ptr, w_dn_sh, d_ids.ptr, d_coef.ptr, 1, A, d_y.ptr, d_sx.ptr, d_sy.ptr,
                                   Act::BF16, d_err.ptr, stream, false);
        FAF_HIP_CHECK(hipStreamSynchronize(stream));
        uint32_t h_err[3] = {0, 0, 0};
        uint16_t y0 = 0;
        d_err.download(h_err, 3);
        d_y.download(&y0, 1);
        bool pass = (h_err[0] == 1 && (int32_t)h_err[1] == (int32_t)E && h_err[2] == 1 && (y0 & 0x7FFFu) > 0x7F80u);
        if (!pass) ok = false;
        std::printf("[VERIFY] moe_ht4_bad_id (id=%d, slot=1): err=(%u,%d,%u) y0=0x%04x -> %s\n", (int)E, h_err[0],
                    (int32_t)h_err[1], h_err[2], y0, pass ? "PASS" : "FAIL");
    }

    return ok;
}

Q4Device make_synthetic_q4(int64_t N, int64_t K, int64_t G, const std::string &name) {
    Q4Weight w;
    w.N = N;
    w.K = K;
    w.G = G;
    w.q.resize((size_t)(N * K / 2), 0x55);
    int64_t groups = N * (K / G);
    w.scale.resize((size_t)groups, 0x3c00);
    w.minv.resize((size_t)groups, 0x0000);
    return Q4Device::upload(w, name);
}

Q6Device make_synthetic_q6(int64_t N, int64_t K, int64_t G, const std::string &name) {
    Q6Weight w;
    w.N = N;
    w.K = K;
    w.G = G;
    int64_t rb = q6_row_bytes(K);
    w.q.resize((size_t)(N * rb), 0x33);
    int64_t groups = N * (K / G);
    w.scale.resize((size_t)groups, 0x3c00);
    w.minv.resize((size_t)groups, 0x0000);
    return Q6Device::upload(w, name);
}

struct Stat {
    double mean_us = 0.0;
    double std_us = 0.0;
};

template <typename Fn>
Stat time_kernel(Fn &&fn, void *mall_buf, size_t mall_bytes, hipStream_t stream) {
    // 8 untimed warmups so GPU SMU clocks stabilize at full steady-state frequency before timing.
    for (int w = 0; w < 8; ++w) {
        FAF_HIP_CHECK(hipMemsetAsync(mall_buf, (0xA5 + w) & 0xFF, mall_bytes, stream));
        fn();
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream));

    constexpr int kTrials = 5;
    double times[kTrials];
    hipEvent_t ev0, ev1;
    FAF_HIP_CHECK(hipEventCreate(&ev0));
    FAF_HIP_CHECK(hipEventCreate(&ev1));
    for (int t = 0; t < kTrials; ++t) {
        FAF_HIP_CHECK(hipMemsetAsync(mall_buf, t & 0xFF, mall_bytes, stream));
        FAF_HIP_CHECK(hipEventRecord(ev0, stream));
        fn();
        FAF_HIP_CHECK(hipEventRecord(ev1, stream));
        FAF_HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        FAF_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        times[t] = (double)ms * 1000.0;
    }
    FAF_HIP_CHECK(hipEventDestroy(ev0));
    FAF_HIP_CHECK(hipEventDestroy(ev1));

    double sum = 0.0;
    for (double v : times) sum += v;
    double mean = sum / kTrials;
    double var = 0.0;
    for (double v : times) var += (v - mean) * (v - mean);
    return {mean, std::sqrt(var / kTrials)};
}

void run_benchmarks(hipStream_t stream) {
    struct Shape {
        const char *name;
        int64_t N;
        int64_t K;
    };
    const Shape shapes[] = {
        {"gdn_out/qsa_o", 2560, 6144},
        {"qsa_qkv", 13312, 2560},
        {"gdn_in_qkvz", 16384, 2560},
        {"shared_gate", 1280, 2560},
        {"shared_down", 2560, 640},
    };
    const int64_t Ms[] = {1, 4, 5, 6, 8, 16, 512, 4096};

    constexpr int64_t kMaxM = 4096;
    constexpr int64_t kMaxK = 6144;
    constexpr int64_t kMaxN = 16384;
    constexpr size_t kMallBytes = 128ull * 1024 * 1024;

    GpuBuf<uint8_t> d_mall(kMallBytes);
    GpuBuf<uint16_t> d_x_bf16((size_t)(kMaxM * kMaxK));
    GpuBuf<uint16_t> d_x_f16((size_t)(kMaxM * kMaxK));
    GpuBuf<uint16_t> d_y_bf16((size_t)(kMaxM * kMaxN));
    GpuBuf<float> d_y_f32((size_t)(kMaxM * kMaxN));
    GpuBuf<float> d_su((size_t)kMaxK);
    GpuBuf<float> d_sv((size_t)kMaxN);
    FAF_HIP_CHECK(hipMemset(d_x_bf16.ptr, 0x3c, d_x_bf16.count * sizeof(uint16_t)));
    FAF_HIP_CHECK(hipMemset(d_x_f16.ptr, 0x3c, d_x_f16.count * sizeof(uint16_t)));
    {
        std::vector<float> ones_k((size_t)kMaxK, 1.0f), ones_n((size_t)kMaxN, 1.0f);
        d_su.upload(ones_k.data(), (size_t)kMaxK);
        d_sv.upload(ones_n.data(), (size_t)kMaxN);
    }

    std::printf("\n=== MICRO-BENCHMARK (128 MiB MALL flush, 8 warmups + n=5 trials, us) ===\n");
    for (const auto &sh : shapes) {
        auto q4 = make_synthetic_q4(sh.N, sh.K, 128, "bench_q4");
        auto q6 = make_synthetic_q6(sh.N, sh.K, 64, "bench_q6");
        GpuBuf<uint8_t> d_ht4_q((size_t)((sh.N / 16) * (sh.K / 16) * 128));
        FAF_HIP_CHECK(hipMemset(d_ht4_q.ptr, 0x5A, d_ht4_q.count));
        Ht4DeviceView ht4{d_ht4_q.ptr, d_su.ptr, d_sv.ptr, sh.N, sh.K};

        std::printf("\nShape %-14s (%lld x %lld) | Q6_MB=%.2f Q4_MB=%.2f HT4_MB=%.2f\n", sh.name, (long long)sh.N,
                    (long long)sh.K, (double)(q6_row_bytes(sh.K) * sh.N) / (1024.0 * 1024.0),
                    (double)(sh.N * sh.K / 2) / (1024.0 * 1024.0), (double)d_ht4_q.count / (1024.0 * 1024.0));
        std::printf("  %-5s | %-15s | %-15s | %-15s | %-15s | %-12s | %-8s\n", "M", "Q6 (us)", "Q4 (us)",
                    "HT4_raw (us)", "HT4_full (us)", "FWHT (us)", "HT4/Q6");
        std::printf("  ------+-----------------+-----------------+-----------------+-----------------+--------------+---------\n");

        for (int64_t M : Ms) {
            auto st_q6 = time_kernel(
                [&]() {
                    if (M <= 8) {
                        linear_q6(d_x_bf16.ptr, q6.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                    } else {
                        linear_q6_wmma(d_x_bf16.ptr, q6.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                    }
                },
                d_mall.ptr, kMallBytes, stream);

            auto st_q4 = time_kernel(
                [&]() {
                    if (M <= 8) {
                        linear_q4(d_x_bf16.ptr, q4.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                    } else {
                        linear_q4_wmma(d_x_bf16.ptr, q4.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                    }
                },
                d_mall.ptr, kMallBytes, stream);

            auto st_raw = time_kernel(
                [&]() { linear_ht4_raw(d_x_f16.ptr, ht4, d_y_f32.ptr, M, stream); }, d_mall.ptr, kMallBytes, stream);

            auto st_full = time_kernel(
                [&]() {
                    linear_ht4(d_x_bf16.ptr, ht4, d_y_bf16.ptr, d_x_f16.ptr, d_y_f32.ptr, M, Act::BF16, Act::BF16,
                               stream);
                },
                d_mall.ptr, kMallBytes, stream);

            auto st_fwht = time_kernel(
                [&]() {
                    fwht128_in_f16(d_x_bf16.ptr, d_su.ptr, d_x_f16.ptr, M, sh.K, Act::BF16, stream);
                    if (M <= 16) fwht128_out(d_y_f32.ptr, d_sv.ptr, d_y_bf16.ptr, M, sh.N, Act::BF16, stream);
                },
                d_mall.ptr, kMallBytes, stream);

            std::printf("  %-5lld | %7.1f +- %4.1f | %7.1f +- %4.1f | %7.1f +- %4.1f | %7.1f +- %4.1f | %6.1f+-%4.1f | %6.2fx\n",
                        (long long)M, st_q6.mean_us, st_q6.std_us, st_q4.mean_us, st_q4.std_us, st_raw.mean_us,
                        st_raw.std_us, st_full.mean_us, st_full.std_us, st_fwht.mean_us, st_fwht.std_us,
                        st_q6.mean_us / st_full.mean_us);
        }
    }

    // Fused Shared MLP: shared_gate_up (1280 x 2560) + SwiGLU + shared_down (2560 x 640)
    {
        const int64_t K = 2560, I = 640, N_gu = 2 * I, N_dn = 2560;
        auto q6_gu = make_synthetic_q6(N_gu, K, 64, "sh_q6_gu");
        auto q6_dn = make_synthetic_q6(N_dn, I, 64, "sh_q6_dn");
        auto q4_gu = make_synthetic_q4(N_gu, K, 128, "sh_q4_gu");
        auto q4_dn = make_synthetic_q4(N_dn, I, 128, "sh_q4_dn");
        GpuBuf<uint8_t> d_ht4_gu((size_t)((N_gu / 16) * (K / 16) * 128));
        GpuBuf<uint8_t> d_ht4_dn((size_t)((N_dn / 16) * (I / 16) * 128));
        FAF_HIP_CHECK(hipMemset(d_ht4_gu.ptr, 0x5A, d_ht4_gu.count));
        FAF_HIP_CHECK(hipMemset(d_ht4_dn.ptr, 0xA5, d_ht4_dn.count));
        Ht4DeviceView ht4_gu{d_ht4_gu.ptr, d_su.ptr, d_sv.ptr, N_gu, K};
        Ht4DeviceView ht4_dn{d_ht4_dn.ptr, d_su.ptr, d_sv.ptr, N_dn, I};

        GpuBuf<uint16_t> d_gu_out((size_t)(kMaxM * N_gu)), d_h_out((size_t)(kMaxM * I));
        std::printf("\n=== SHARED MLP FUSED (1280x2560 -> SwiGLU -> 2560x640, BF16) ===\n");
        std::printf("  %-5s | %-15s | %-15s | %-15s | %-8s | %-8s\n", "M", "Q6_seq (us)", "Q4_seq (us)",
                    "HT4_fused (us)", "HT4/Q6", "HT4/Q4");
        std::printf("  ------+-----------------+-----------------+-----------------+----------+----------\n");
        for (int64_t M : Ms) {
            auto st_q6 = time_kernel(
                [&]() {
                    if (M <= 8) linear_q6(d_x_bf16.ptr, q6_gu.view(), d_gu_out.ptr, M, Act::BF16, Act::BF16, stream);
                    else linear_q6_wmma(d_x_bf16.ptr, q6_gu.view(), d_gu_out.ptr, M, Act::BF16, Act::BF16, stream);
                    swiglu(d_gu_out.ptr, d_h_out.ptr, M, I, Act::BF16, stream);
                    if (M <= 8) linear_q6(d_h_out.ptr, q6_dn.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                    else linear_q6_wmma(d_h_out.ptr, q6_dn.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                },
                d_mall.ptr, kMallBytes, stream);

            auto st_q4 = time_kernel(
                [&]() {
                    if (M <= 8) linear_q4(d_x_bf16.ptr, q4_gu.view(), d_gu_out.ptr, M, Act::BF16, Act::BF16, stream);
                    else linear_q4_wmma(d_x_bf16.ptr, q4_gu.view(), d_gu_out.ptr, M, Act::BF16, Act::BF16, stream);
                    swiglu(d_gu_out.ptr, d_h_out.ptr, M, I, Act::BF16, stream);
                    if (M <= 8) linear_q4(d_h_out.ptr, q4_dn.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                    else linear_q4_wmma(d_h_out.ptr, q4_dn.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                },
                d_mall.ptr, kMallBytes, stream);

            auto st_ht4 = time_kernel(
                [&]() {
                    linear_ht4_swiglu(d_x_bf16.ptr, ht4_gu, d_h_out.ptr, d_x_f16.ptr, d_y_f32.ptr, M, Act::BF16,
                                      Act::BF16, stream, ht4_dn.su, true);
                    linear_ht4_from_rot(d_h_out.ptr, ht4_dn, d_y_bf16.ptr, d_y_f32.ptr, M, Act::BF16, stream);
                },
                d_mall.ptr, kMallBytes, stream);

            std::printf("  %-5lld | %7.1f +- %4.1f | %7.1f +- %4.1f | %7.1f +- %4.1f | %6.2fx  | %6.2fx\n",
                        (long long)M, st_q6.mean_us, st_q6.std_us, st_q4.mean_us, st_q4.std_us, st_ht4.mean_us,
                        st_ht4.std_us, st_q6.mean_us / st_ht4.mean_us, st_q4.mean_us / st_ht4.mean_us);
        }
    }

    // Real MoE Layer (E=512, A=10, d=2560, I=640): Q4 (WmmaF16 h_f16) vs HT4 Fused (shared su + h_rot + shared sv_dn)
    {
        const int64_t E = 512, A = 10, K = 2560, I = 640, N_gu = 2 * I, N_dn = 2560;
        const int64_t maxS = kMaxM * A;
        auto q4_gu = make_synthetic_q4(E * N_gu, K, 128, "moe_q4_gu");
        auto q4_dn = make_synthetic_q4(E * N_dn, I, 128, "moe_q4_dn");
        GpuBuf<uint8_t> d_ht4_gu((size_t)E * (N_gu / 16) * (K / 16) * 128);
        GpuBuf<uint8_t> d_ht4_dn((size_t)E * (N_dn / 16) * (I / 16) * 128);
        FAF_HIP_CHECK(hipMemset(d_ht4_gu.ptr, 0x5A, d_ht4_gu.count));
        FAF_HIP_CHECK(hipMemset(d_ht4_dn.ptr, 0xA5, d_ht4_dn.count));

        GpuBuf<float> d_sv_gu((size_t)(E * N_gu));
        GpuBuf<float> d_su_dn((size_t)(E * I));
        {
            std::vector<float> ones_sv((size_t)(E * N_gu), 1.0f), ones_su((size_t)(E * I), 1.0f);
            d_sv_gu.upload(ones_sv.data(), ones_sv.size());
            d_su_dn.upload(ones_su.data(), ones_su.size());
        }
        Ht4ExpertsView ht4_gu{d_ht4_gu.ptr, d_su.ptr, d_sv_gu.ptr, E, N_gu, K, false, true};
        Ht4ExpertsView ht4_dn{d_ht4_dn.ptr, d_su_dn.ptr, d_sv.ptr, E, N_dn, I, true, false};

        std::mt19937 rng(2026);
        std::vector<int32_t> h_ids((size_t)maxS);
        std::vector<float> h_coef((size_t)maxS, 0.1f);
        for (int64_t m = 0; m < kMaxM; ++m) {
            for (int64_t a = 0; a < A; ++a) {
                h_ids[(size_t)(m * A + a)] = (int32_t)((m * 37 + a * 51 + (int64_t)(rng() & 31)) % E);
            }
        }
        GpuBuf<int32_t> d_ids((size_t)maxS);
        GpuBuf<float> d_coef((size_t)maxS);
        GpuBuf<uint32_t> d_err(3);
        d_ids.upload(h_ids.data(), (size_t)maxS);
        d_coef.upload(h_coef.data(), (size_t)maxS);
        FAF_HIP_CHECK(hipMemset(d_err.ptr, 0, 3 * sizeof(uint32_t)));

        const size_t max_ws_bytes = moe_route_workspace_bytes(kMaxM, A, E);
        GpuBuf<uint8_t> d_ws(max_ws_bytes);
        GpuBuf<uint16_t> d_h((size_t)(maxS * I));
        GpuBuf<float> d_partial((size_t)(maxS * N_dn));

        std::printf("\n=== MOE LAYER FUSED (E=512, A=10, d=2560, I=640, BF16) ===\n");
        std::printf("  %-5s | %-15s | %-15s | %-9s\n", "M", "Q4_fused (us)", "HT4_fused (us)", "HT4/Q4");
        std::printf("  ------+-----------------+-----------------+----------\n");
        const int64_t MoeMs[] = {1, 4, 8, 16, 512, 4096};
        for (int64_t M : MoeMs) {
            const size_t ws_b = moe_route_workspace_bytes(M, A, E);
            auto st_q4 = time_kernel(
                [&]() {
                    if (M <= 8) {
                        linear_q4_experts_gather_swiglu(d_x_bf16.ptr, q4_gu.view(), E, d_ids.ptr, M, A, d_h.ptr,
                                                        Act::BF16, d_err.ptr, stream);
                        linear_q4_experts_combine(d_h.ptr, q4_dn.view(), E, d_ids.ptr, d_coef.ptr, M, A,
                                                  d_y_bf16.ptr, Act::BF16, d_err.ptr, stream);
                    } else {
                        moe_group_routes(d_ids.ptr, M, A, E, d_ws.ptr, ws_b, d_err.ptr, stream);
                        linear_q4_experts_gather_grouped_swiglu(d_x_bf16.ptr, q4_gu.view(), E, d_ws.ptr, ws_b, M, A,
                                                                d_h.ptr, Act::BF16, MoeMath::WmmaF16, stream, true);
                        linear_q4_experts_combine_grouped(d_h.ptr, q4_dn.view(), E, d_ids.ptr, d_coef.ptr, d_ws.ptr,
                                                          ws_b, d_partial.ptr, M, A, d_y_bf16.ptr, Act::BF16,
                                                          MoeMath::WmmaF16, stream, nullptr, true);
                    }
                },
                d_mall.ptr, kMallBytes, stream);

            auto st_ht4 = time_kernel(
                [&]() {
                    if (M <= 8) {
                        linear_ht4_experts_gather_swiglu(d_x_bf16.ptr, ht4_gu, d_ids.ptr, M, A, d_h.ptr, d_x_f16.ptr,
                                                         d_partial.ptr, Act::BF16, d_err.ptr, stream, ht4_dn.su,
                                                         ht4_dn.su_per_expert, true);
                        linear_ht4_experts_combine(d_h.ptr, ht4_dn, d_ids.ptr, d_coef.ptr, M, A, d_y_bf16.ptr, nullptr,
                                                   d_partial.ptr, Act::BF16, d_err.ptr, stream, true);
                    } else {
                        moe_group_routes(d_ids.ptr, M, A, E, d_ws.ptr, ws_b, d_err.ptr, stream);
                        linear_ht4_experts_gather_grouped_swiglu(d_x_bf16.ptr, ht4_gu, d_ws.ptr, ws_b, M, A, d_h.ptr,
                                                                 d_x_f16.ptr, Act::BF16, stream, ht4_dn.su,
                                                                 ht4_dn.su_per_expert, true);
                        linear_ht4_experts_combine_grouped(d_h.ptr, ht4_dn, d_ids.ptr, d_coef.ptr, d_ws.ptr, ws_b,
                                                           d_partial.ptr, M, A, d_y_bf16.ptr, nullptr, Act::BF16,
                                                           stream, nullptr, true);
                    }
                },
                d_mall.ptr, kMallBytes, stream);

            std::printf("  %-5lld | %7.1f +- %4.1f | %7.1f +- %4.1f | %6.2fx\n", (long long)M, st_q4.mean_us,
                        st_q4.std_us, st_ht4.mean_us, st_ht4.std_us, st_q4.mean_us / st_ht4.mean_us);
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    bool verify_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--verify-only") verify_only = true;
    }

    hipDeviceProp_t prop{};
    FAF_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s)\n", prop.name, prop.gcnArchName);

    hipStream_t stream{};
    FAF_HIP_CHECK(hipStreamCreate(&stream));

    bool ok = true;
    ok &= verify_codebook(stream);
    ok &= verify_fwht(stream);
    ok &= verify_linear_ht4(stream);
    ok &= verify_swiglu_fused(stream);
    ok &= verify_moe_ht4(stream);

    if (!ok) {
        std::printf("\nVERIFICATION FAILED!\n");
        (void)hipStreamDestroy(stream);
        return 1;
    }
    std::printf("\nALL VERIFICATIONS PASSED.\n");

    if (!verify_only) {
        run_benchmarks(stream);
    }

    FAF_HIP_CHECK(hipStreamDestroy(stream));
    return 0;
}
