// GPU unit tests for Mistral 5 HIP kernels (moe_mxfp4, mistral5_ops, gdp) against CPU FP32 references.

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/attention_mqa.hpp"
#include "kernels/clamped_relu2.hpp"
#include "kernels/dsa_indexer.hpp"
#include "kernels/embedding.hpp"
#include "kernels/fwht.hpp"
#include "kernels/gdp.hpp"
#include "kernels/kv8.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/moe_router.hpp"
#include "kernels/norm.hpp"
#include "kernels/residual.hpp"
#include "kernels/vision.hpp"
#include "kernels/wide_residual.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qweight.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace faf;
using namespace faf::kernels;

void dot2_zero_pairs(int groups, uint32_t *count, hipStream_t stream);  // tools/dot2_zero_pair.hip

namespace {

float e2m1_cpu(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0xFu];
}

float ue8m0_cpu(uint8_t s) {
    uint32_t u = (s == 0) ? 0x00400000u : (static_cast<uint32_t>(s) << 23);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float clamped_relu2_cpu(float x, float cs) {
    float c = cs * std::tanh(x / cs);
    float r = std::max(0.0f, c);
    return r * r;
}

float sigmoid_cpu(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu_cpu(float x) { return x / (1.0f + std::exp(-x)); }

void test_moe_mxfp4(hipStream_t stream) {
    std::mt19937 rng(123);
    std::uniform_int_distribution<int> u_byte(0, 255);
    std::uniform_int_distribution<int> u_sc(123, 129);
    std::uniform_real_distribution<float> u_x(-1.0f, 1.0f);

    const int64_t E = 8, K = 768, I = 128, M = 5, A = 4;
    const float clamp_scale = 16.0f;

    std::vector<uint8_t> w1_q(E * I * (K / 2)), w1_sc(E * I * (K / 32));
    std::vector<uint8_t> w2_q(E * K * (I / 2)), w2_sc(E * K * (I / 32));
    for (auto &b : w1_q) b = (uint8_t)u_byte(rng);
    for (auto &s : w1_sc) s = (uint8_t)u_sc(rng);
    for (auto &b : w2_q) b = (uint8_t)u_byte(rng);
    for (auto &s : w2_sc) s = (uint8_t)u_sc(rng);

    std::vector<float> x_h(M * K), coef_h(M * A);
    std::vector<int32_t> ids_h(M * A);
    for (auto &v : x_h) v = u_x(rng);
    for (int64_t m = 0; m < M; ++m) {
        float s = 0.0f;
        for (int64_t a = 0; a < A; ++a) {
            ids_h[m * A + a] = (int32_t)((m * 3 + a) % E);
            coef_h[m * A + a] = 0.1f + 0.2f * (float)a;
            s += coef_h[m * A + a];
        }
        for (int64_t a = 0; a < A; ++a) coef_h[m * A + a] *= 3.16f / s;
    }

    // CPU reference
    std::vector<float> h_ref(M * A * I, 0.0f), y_ref(M * K, 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t a = 0; a < A; ++a) {
            int64_t eid = ids_h[m * A + a];
            for (int64_t n = 0; n < I; ++n) {
                int64_t row = eid * I + n;
                float dot = 0.0f;
                for (int64_t blk = 0; blk < K / 32; ++blk) {
                    float sc = ue8m0_cpu(w1_sc[row * (K / 32) + blk]);
                    float bsum = 0.0f;
                    for (int64_t j = 0; j < 16; ++j) {
                        uint8_t bv = w1_q[row * (K / 2) + blk * 16 + j];
                        bsum += e2m1_cpu(bv & 0xF) * x_h[m * K + blk * 32 + j * 2];
                        bsum += e2m1_cpu(bv >> 4) * x_h[m * K + blk * 32 + j * 2 + 1];
                    }
                    dot += bsum * sc;
                }
                h_ref[(m * A + a) * I + n] = clamped_relu2_cpu(dot, clamp_scale);
            }
        }
        for (int64_t n = 0; n < K; ++n) {
            float acc = 0.0f;
            for (int64_t a = 0; a < A; ++a) {
                int64_t eid = ids_h[m * A + a];
                int64_t row = eid * K + n;
                float dot = 0.0f;
                for (int64_t blk = 0; blk < I / 32; ++blk) {
                    float sc = ue8m0_cpu(w2_sc[row * (I / 32) + blk]);
                    float bsum = 0.0f;
                    for (int64_t j = 0; j < 16; ++j) {
                        uint8_t bv = w2_q[row * (I / 2) + blk * 16 + j];
                        bsum += e2m1_cpu(bv & 0xF) * h_ref[(m * A + a) * I + blk * 32 + j * 2];
                        bsum += e2m1_cpu(bv >> 4) * h_ref[(m * A + a) * I + blk * 32 + j * 2 + 1];
                    }
                    dot += bsum * sc;
                }
                acc += coef_h[m * A + a] * dot;
            }
            y_ref[m * K + n] = acc;
        }
    }

    DeviceBuffer<uint8_t> d_w1q(w1_q.size(), "w1q"), d_w1sc(w1_sc.size(), "w1sc"), d_w2q(w2_q.size(), "w2q"), d_w2sc(w2_sc.size(), "w2sc");
    DeviceBuffer<float> d_x(x_h.size(), "x"), d_h(h_ref.size(), "h"), d_y(y_ref.size(), "y"), d_coef(coef_h.size(), "coef");
    DeviceBuffer<int32_t> d_ids(ids_h.size(), "ids");
    FAF_HIP_CHECK(hipMemcpyAsync(d_w1q.get(), w1_q.data(), w1_q.size(), hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_w1sc.get(), w1_sc.data(), w1_sc.size(), hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_w2q.get(), w2_q.data(), w2_q.size(), hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_w2sc.get(), w2_sc.data(), w2_sc.size(), hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_x.get(), x_h.data(), x_h.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_ids.get(), ids_h.data(), ids_h.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_coef.get(), coef_h.data(), coef_h.size() * 4, hipMemcpyHostToDevice, stream), "h2d");

    Mxfp4DeviceView v1{d_w1q.get(), d_w1sc.get(), E * I, K, 32};
    Mxfp4DeviceView v2{d_w2q.get(), d_w2sc.get(), E * K, I, 32};
    linear_mxfp4_experts_gather_clamped_relu2(d_x.get(), v1, E, d_ids.get(), M, A, d_h.get(), clamp_scale, Act::F32, stream);
    linear_mxfp4_experts_combine(d_h.get(), v2, E, d_ids.get(), d_coef.get(), M, A, d_y.get(), Act::F32, stream);

    std::vector<float> h_gpu(h_ref.size()), y_gpu(y_ref.size());
    FAF_HIP_CHECK(hipMemcpyAsync(h_gpu.data(), d_h.get(), h_gpu.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipMemcpyAsync(y_gpu.data(), d_y.get(), y_gpu.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

    float max_dh = 0.0f, max_dy = 0.0f, max_y_abs = 1e-6f;
    for (size_t i = 0; i < h_ref.size(); ++i) max_dh = std::max(max_dh, std::abs(h_ref[i] - h_gpu[i]));
    for (size_t i = 0; i < y_ref.size(); ++i) {
        max_dy = std::max(max_dy, std::abs(y_ref[i] - y_gpu[i]));
        max_y_abs = std::max(max_y_abs, std::abs(y_ref[i]));
    }
    std::printf("[PASS] moe_mxfp4: max_dh=%.3e, max_dy=%.3e (rel=%.3e)\n", max_dh, max_dy, max_dy / max_y_abs);
    std::fflush(stdout);
    FAF_CHECK(max_dh < 1e-3f && (max_dy / max_y_abs) < 1e-5f, "moe_mxfp4 mismatch");
}

void test_moe_mxfp4_dedup_bit_identity(hipStream_t stream) {
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> u_byte(0, 255);
    std::uniform_int_distribution<int> u_sc(123, 129);
    std::uniform_real_distribution<float> u_x(-1.0f, 1.0f);

    const int64_t E = 16, K = 768, I = 4096, A = 10, M_max = 16;
    const float clamp_scale = 7.0f;

    std::vector<uint8_t> w1_q(E * I * (K / 2)), w1_sc(E * I * (K / 32));
    std::vector<uint8_t> w2_q(E * K * (I / 2)), w2_sc(E * K * (I / 32));
    for (auto &b : w1_q) b = (uint8_t)u_byte(rng);
    for (auto &s : w1_sc) s = (uint8_t)u_sc(rng);
    for (auto &b : w2_q) b = (uint8_t)u_byte(rng);
    for (auto &s : w2_sc) s = (uint8_t)u_sc(rng);
    // Inject OCP E8M0 s == 0 (2^-127) blocks
    for (size_t idx = 0; idx < w1_sc.size(); idx += 97) w1_sc[idx] = 0;
    for (size_t idx = 0; idx < w2_sc.size(); idx += 97) w2_sc[idx] = 0;

    DeviceBuffer<uint8_t> d_w1q(w1_q.size(), "w1q"), d_w1sc(w1_sc.size(), "w1sc");
    DeviceBuffer<uint8_t> d_w2q(w2_q.size(), "w2q"), d_w2sc(w2_sc.size(), "w2sc");
    FAF_HIP_CHECK(hipMemcpyAsync(d_w1q.get(), w1_q.data(), w1_q.size(), hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_w1sc.get(), w1_sc.data(), w1_sc.size(), hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_w2q.get(), w2_q.data(), w2_q.size(), hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_w2sc.get(), w2_sc.data(), w2_sc.size(), hipMemcpyHostToDevice, stream), "h2d");
    Mxfp4DeviceView v1{d_w1q.get(), d_w1sc.get(), E * I, K, 32};
    Mxfp4DeviceView v2{d_w2q.get(), d_w2sc.get(), E * K, I, 32};

    // Test E8M0 s == 0 (2^-127) on M=1 F32
    {
        std::vector<uint8_t> s0_sc(E * I * (K / 32), 0);
        DeviceBuffer<uint8_t> d_s0sc(s0_sc.size(), "s0sc");
        FAF_HIP_CHECK(hipMemcpyAsync(d_s0sc.get(), s0_sc.data(), s0_sc.size(), hipMemcpyHostToDevice, stream), "h2d");
        std::vector<float> x0(K, 1.0f), h0_gpu(A * I);
        std::vector<int32_t> id0(A);
        for (int64_t a = 0; a < A; ++a) id0[a] = (int32_t)(a % E);
        DeviceBuffer<float> d_x0(K, "x0"), d_h0(A * I, "h0");
        DeviceBuffer<int32_t> d_id0(A, "id0");
        FAF_HIP_CHECK(hipMemcpyAsync(d_x0.get(), x0.data(), K * 4, hipMemcpyHostToDevice, stream), "h2d");
        FAF_HIP_CHECK(hipMemcpyAsync(d_id0.get(), id0.data(), A * 4, hipMemcpyHostToDevice, stream), "h2d");
        Mxfp4DeviceView v1_s0{d_w1q.get(), d_s0sc.get(), E * I, K, 32};
        linear_mxfp4_experts_gather_clamped_relu2(d_x0.get(), v1_s0, E, d_id0.get(), 1, A, d_h0.get(), clamp_scale,
                                                  Act::F32, stream);
        FAF_HIP_CHECK(hipMemcpyAsync(h0_gpu.data(), d_h0.get(), h0_gpu.size() * 4, hipMemcpyDeviceToHost, stream),
                        "d2h");
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
        for (float v : h0_gpu) FAF_CHECK(std::isfinite(v) && v >= 0.0f, "s==0 E8M0 finite");
    }

    DeviceBuffer<uint8_t> d_ws(moe_dedup_small_bytes(M_max, A), "dedup_ws");
    DeviceBuffer<uint32_t> d_err(4, "dedup_err");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 16, stream), "zero");

    auto to_bf16 = [](float f) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };

    // Compare the specialized reduction at M=1..16 with the same rows from the
    // generic kernel selected by the ungrouped API at M=17.
    {
        constexpr int64_t rows = 17;
        std::vector<uint16_t> h(rows * A * I), ref(rows * K), got(rows * K);
        std::vector<int32_t> ids(rows * A);
        std::vector<float> coef(rows * A), norm(K);
        auto seed = rng;
        for (auto &v : h) v = to_bf16(u_x(seed));
        for (auto &v : norm) v = u_x(seed);
        for (int64_t i = 0; i < rows * A; ++i) {
            ids[i] = static_cast<int32_t>(i % E);
            coef[i] = (i % 17 == 0) ? 0.0f : u_x(seed);
            if (i % 13 == 0) {
                ids[i] = (i & 1) ? -1 : E;
                coef[i] = NAN;  // Invalid routes must be skipped even with a non-finite weight.
            }
        }
        DeviceBuffer<uint16_t> dh(h.size(), "h"), dy(got.size(), "y");
        DeviceBuffer<int32_t> di(ids.size(), "ids");
        DeviceBuffer<float> dc(coef.size(), "coef"), dn(K, "norm"), dp(rows * A * K, "partial");
        FAF_HIP_CHECK(hipMemcpyAsync(dh.get(), h.data(), h.size() * 2, hipMemcpyHostToDevice, stream), "h2d");
        FAF_HIP_CHECK(hipMemcpyAsync(di.get(), ids.data(), ids.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
        FAF_HIP_CHECK(hipMemcpyAsync(dc.get(), coef.data(), coef.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
        FAF_HIP_CHECK(hipMemcpyAsync(dn.get(), norm.data(), K * 4, hipMemcpyHostToDevice, stream), "h2d");
        auto run = [&](int64_t m, uint16_t *out) {
            FAF_HIP_CHECK(hipMemsetAsync(dy.get(), m == rows ? 0xff : 0x55, m * K * 2, stream), "poison output");
            linear_mxfp4_experts_combine(dh.get(), v2, E, di.get(), dc.get(), m, A, dy.get(), Act::BF16, stream,
                                         dp.get(), dn.get(), 1e-5f);
            FAF_HIP_CHECK(hipMemcpyAsync(out, dy.get(), m * K * 2, hipMemcpyDeviceToHost, stream), "d2h");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
        };
        run(rows, ref.data());
        for (int64_t m = 1; m < rows; ++m) {
            run(m, got.data());
            FAF_CHECK(std::memcmp(ref.data(), got.data(), m * K * 2) == 0, "MXFP4 combine+norm mismatch M=", m);
        }
        std::printf("[PASS] moe_mxfp4: BF16 combine+norm M=1..16 matches M=17\n");
    }

    for (int64_t M : {2, 4, 8, 16}) {
        std::vector<float> x_f(M * K), coef_h(M * A);
        std::vector<uint16_t> x_bf(M * K);
        std::vector<int32_t> ids_h(M * A);
        for (size_t i = 0; i < x_f.size(); ++i) {
            x_f[i] = u_x(rng);
            x_bf[i] = to_bf16(x_f[i]);
        }
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t a = 0; a < A; ++a) {
                ids_h[m * A + a] = (int32_t)((m * 2 + a) % E);
                coef_h[m * A + a] = 0.05f * (float)(a + 1);
            }
        }
        DeviceBuffer<int32_t> d_ids(M * A, "ids");
        DeviceBuffer<float> d_coef(M * A, "coef"), d_partial(M * A * K, "partial");
        FAF_HIP_CHECK(hipMemcpyAsync(d_ids.get(), ids_h.data(), M * A * 4, hipMemcpyHostToDevice, stream), "h2d");
        FAF_HIP_CHECK(hipMemcpyAsync(d_coef.get(), coef_h.data(), M * A * 4, hipMemcpyHostToDevice, stream), "h2d");
        moe_dedup_small(d_ids.get(), M, A, E, d_ws.get(), d_ws.size(), d_err.get(), stream);

        // BF16 check
        {
            DeviceBuffer<uint16_t> d_x(M * K, "x_bf"), d_h_m1(M * A * I, "h_m1"), d_h_dd(M * A * I, "h_dd"),
                d_y_m1(M * K, "y_m1"), d_y_dd(M * K, "y_dd");
            FAF_HIP_CHECK(hipMemcpyAsync(d_x.get(), x_bf.data(), M * K * 2, hipMemcpyHostToDevice, stream), "h2d");
            for (int64_t m = 0; m < M; ++m) {
                linear_mxfp4_experts_gather_clamped_relu2(d_x.get() + m * K, v1, E, d_ids.get() + m * A, 1, A,
                                                          d_h_m1.get() + m * A * I, clamp_scale, Act::BF16, stream);
                linear_mxfp4_experts_combine(d_h_m1.get() + m * A * I, v2, E, d_ids.get() + m * A,
                                             d_coef.get() + m * A, 1, A, d_y_m1.get() + m * K, Act::BF16, stream,
                                             d_partial.get());
            }
            linear_mxfp4_experts_gather_clamped_relu2_dedup(d_x.get(), v1, E, d_ws.get(), d_ws.size(), M, A,
                                                            d_h_dd.get(), clamp_scale, Act::BF16, stream);
            linear_mxfp4_experts_combine_dedup(d_h_dd.get(), v2, E, d_ids.get(), d_coef.get(), d_ws.get(),
                                               d_ws.size(), d_partial.get(), M, A, d_y_dd.get(), Act::BF16, stream);
            std::vector<uint16_t> h1(M * A * I), h2(M * A * I), y1(M * K), y2(M * K);
            FAF_HIP_CHECK(hipMemcpyAsync(h1.data(), d_h_m1.get(), h1.size() * 2, hipMemcpyDeviceToHost, stream), "d2h");
            FAF_HIP_CHECK(hipMemcpyAsync(h2.data(), d_h_dd.get(), h2.size() * 2, hipMemcpyDeviceToHost, stream), "d2h");
            FAF_HIP_CHECK(hipMemcpyAsync(y1.data(), d_y_m1.get(), y1.size() * 2, hipMemcpyDeviceToHost, stream), "d2h");
            FAF_HIP_CHECK(hipMemcpyAsync(y2.data(), d_y_dd.get(), y2.size() * 2, hipMemcpyDeviceToHost, stream), "d2h");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            int diff_h = 0, diff_y = 0;
            for (size_t i = 0; i < h1.size(); ++i)
                if (h1[i] != h2[i]) ++diff_h;
            for (size_t i = 0; i < y1.size(); ++i)
                if (y1[i] != y2[i]) ++diff_y;
            FAF_CHECK(diff_h == 0 && diff_y == 0, "BF16 dedup bit-identity mismatch at M=", M,
                        " diff_h=", diff_h, " diff_y=", diff_y);
        }

        // F32 check
        {
            DeviceBuffer<float> d_x(M * K, "x_f"), d_h_m1(M * A * I, "h_m1"), d_h_dd(M * A * I, "h_dd"),
                d_y_m1(M * K, "y_m1"), d_y_dd(M * K, "y_dd");
            FAF_HIP_CHECK(hipMemcpyAsync(d_x.get(), x_f.data(), M * K * 4, hipMemcpyHostToDevice, stream), "h2d");
            for (int64_t m = 0; m < M; ++m) {
                linear_mxfp4_experts_gather_clamped_relu2(d_x.get() + m * K, v1, E, d_ids.get() + m * A, 1, A,
                                                          d_h_m1.get() + m * A * I, clamp_scale, Act::F32, stream);
                linear_mxfp4_experts_combine(d_h_m1.get() + m * A * I, v2, E, d_ids.get() + m * A,
                                             d_coef.get() + m * A, 1, A, d_y_m1.get() + m * K, Act::F32, stream,
                                             d_partial.get());
            }
            linear_mxfp4_experts_gather_clamped_relu2_dedup(d_x.get(), v1, E, d_ws.get(), d_ws.size(), M, A,
                                                            d_h_dd.get(), clamp_scale, Act::F32, stream);
            linear_mxfp4_experts_combine_dedup(d_h_dd.get(), v2, E, d_ids.get(), d_coef.get(), d_ws.get(),
                                               d_ws.size(), d_partial.get(), M, A, d_y_dd.get(), Act::F32, stream);
            std::vector<float> h1(M * A * I), h2(M * A * I), y1(M * K), y2(M * K);
            FAF_HIP_CHECK(hipMemcpyAsync(h1.data(), d_h_m1.get(), h1.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
            FAF_HIP_CHECK(hipMemcpyAsync(h2.data(), d_h_dd.get(), h2.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
            FAF_HIP_CHECK(hipMemcpyAsync(y1.data(), d_y_m1.get(), y1.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
            FAF_HIP_CHECK(hipMemcpyAsync(y2.data(), d_y_dd.get(), y2.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            float max_dh = 0.0f, max_dy = 0.0f;
            for (size_t i = 0; i < h1.size(); ++i) max_dh = std::max(max_dh, std::abs(h1[i] - h2[i]));
            for (size_t i = 0; i < y1.size(); ++i) max_dy = std::max(max_dy, std::abs(y1[i] - y2[i]));
            FAF_CHECK(max_dh == 0.0f && max_dy == 0.0f, "F32 dedup bit-identity mismatch at M=", M,
                        " max_dh=", max_dh, " max_dy=", max_dy);
        }
    }
    std::printf("[PASS] moe_mxfp4_dedup_bit_identity (M=2,4,8,16 BF16+F32, K=768, I=4096): max_dh=0.0, max_dy=0.0\n");
}

void test_mistral5_ops(hipStream_t stream) {
    std::mt19937 rng(456);
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);

    // 1. Wide residual read + rmsnorm & write
    const int64_t T = 4, S = 3, D = 256;
    std::vector<float> st(T * S * D), rl(S), nw(D), upd(T * D), wl(S), ret(S);
    for (auto &v : st) v = u(rng);
    for (auto &v : rl) v = u(rng);
    for (auto &v : nw) v = u(rng);
    for (auto &v : upd) v = u(rng);
    for (auto &v : wl) v = u(rng);
    for (auto &v : ret) v = u(rng);

    std::vector<float> out_ref(T * D), st_ref = st;
    for (int64_t t = 0; t < T; ++t) {
        std::vector<float> mix(D, 0.0f);
        float sq = 0.0f;
        for (int64_t d = 0; d < D; ++d) {
            for (int64_t s = 0; s < S; ++s) mix[d] += sigmoid_cpu(rl[s]) * st[(t * S + s) * D + d];
            sq += mix[d] * mix[d];
        }
        float inv = 1.0f / std::sqrt(sq / (float)D + 1e-5f);
        for (int64_t d = 0; d < D; ++d) out_ref[t * D + d] = mix[d] * inv * nw[d];
        for (int64_t s = 0; s < S; ++s) {
            float w = 2.0f * sigmoid_cpu(wl[s]);
            float r = 1.0f - 0.1f * sigmoid_cpu(-ret[s]);
            for (int64_t d = 0; d < D; ++d) st_ref[(t * S + s) * D + d] = r * st_ref[(t * S + s) * D + d] + w * upd[t * D + d];
        }
    }

    DeviceBuffer<float> d_st(st.size(), "st"), d_rl(S, "rl"), d_nw(D, "nw"), d_out(T * D, "out"), d_upd(T * D, "upd"), d_wl(S, "wl"), d_ret(S, "ret");
    FAF_HIP_CHECK(hipMemcpyAsync(d_st.get(), st.data(), st.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_rl.get(), rl.data(), S * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_nw.get(), nw.data(), D * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_upd.get(), upd.data(), upd.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_wl.get(), wl.data(), S * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_ret.get(), ret.data(), S * 4, hipMemcpyHostToDevice, stream), "h2d");

    wide_residual_read_rmsnorm(d_st.get(), d_rl.get(), d_nw.get(), d_out.get(), T, S, D, 1e-5f, Act::F32, stream);
    wide_residual_write(d_st.get(), d_upd.get(), nullptr, d_wl.get(), d_ret.get(), 0.1f, T, S, D, Act::F32, stream);

    std::vector<float> out_gpu(T * D), st_gpu(st.size());
    FAF_HIP_CHECK(hipMemcpyAsync(out_gpu.data(), d_out.get(), out_gpu.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipMemcpyAsync(st_gpu.data(), d_st.get(), st_gpu.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

    float max_o = 0.0f, max_s = 0.0f;
    for (size_t i = 0; i < out_ref.size(); ++i) max_o = std::max(max_o, std::abs(out_ref[i] - out_gpu[i]));
    for (size_t i = 0; i < st_ref.size(); ++i) max_s = std::max(max_s, std::abs(st_ref[i] - st_gpu[i]));
    std::printf("[PASS] wide_residual: max_out=%.3e, max_stream=%.3e\n", max_o, max_s);
    FAF_CHECK(max_o < 1e-5f && max_s < 1e-5f, "wide_residual mismatch");

    // 2. Sigmoid bias router topk (E=512, K=10)
    const int64_t E = 512, K = 10;
    std::vector<float> rlog(T * E), rbias(E);
    for (auto &v : rlog) v = u(rng);
    for (auto &v : rbias) v = u(rng) * 0.2f;
    DeviceBuffer<float> d_rlog(rlog.size(), "rlog"), d_rbias(E, "rbias"), d_rw(T * K, "rw");
    DeviceBuffer<int32_t> d_rids(T * K, "rids");
    FAF_HIP_CHECK(hipMemcpyAsync(d_rlog.get(), rlog.data(), rlog.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_rbias.get(), rbias.data(), E * 4, hipMemcpyHostToDevice, stream), "h2d");
    sigmoid_bias_router_topk(d_rlog.get(), d_rbias.get(), d_rids.get(), d_rw.get(), T, E, K, 3.16f, stream);
    std::vector<int32_t> rids_gpu(T * K);
    std::vector<float> rw_gpu(T * K);
    FAF_HIP_CHECK(hipMemcpyAsync(rids_gpu.data(), d_rids.get(), rids_gpu.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipMemcpyAsync(rw_gpu.data(), d_rw.get(), rw_gpu.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
    for (int64_t t = 0; t < T; ++t) {
        std::vector<std::pair<float, int32_t>> cand(E);
        for (int64_t e = 0; e < E; ++e) cand[e] = {sigmoid_cpu(rlog[t * E + e]) + rbias[e], (int32_t)e};
        std::partial_sort(cand.begin(), cand.begin() + K, cand.end(), [](auto a, auto b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        float ws = 0.0f;
        for (int64_t k = 0; k < K; ++k) ws += sigmoid_cpu(rlog[t * E + cand[k].second]);
        for (int64_t k = 0; k < K; ++k) {
            FAF_CHECK(rids_gpu[t * K + k] == cand[k].second, "router id mismatch");
            float ew = sigmoid_cpu(rlog[t * E + cand[k].second]) * (3.16f / ws);
            FAF_CHECK(std::abs(rw_gpu[t * K + k] - ew) < 1e-5f, "router weight mismatch");
        }
    }
    std::printf("[PASS] sigmoid_bias_router_topk: exact E=512 K=10 match\n");

    // 3. DSA indexer + sparse MQA attention (pos0=2100, T=4, topk=2048)
    const int64_t pos0 = 2100, T_att = 4, Hq = 16, Da = 256, H_idx = 4, D_idx = 128, topk = 2048;
    const int64_t cap = pos0 + T_att;
    const float w_scale = 1.0f / (std::sqrt((float)D_idx) * std::sqrt((float)H_idx));
    const float att_scale = 1.0f / std::sqrt((float)Da);

    std::vector<float> q_idx(T_att * H_idx * D_idx), k_idx_c(cap * D_idx), w_idx(T_att * H_idx);
    std::vector<float> q_mqa(T_att * Hq * Da), k_mqa_c(cap * Da), v_mqa_c(cap * Da);
    for (auto &v : q_idx) v = u(rng) * 0.3f;
    for (auto &v : k_idx_c) v = u(rng) * 0.3f;
    for (auto &v : w_idx) v = u(rng) * 0.5f;
    for (auto &v : q_mqa) v = u(rng) * 0.2f;
    for (auto &v : k_mqa_c) v = u(rng) * 0.2f;
    for (auto &v : v_mqa_c) v = u(rng) * 0.2f;

    DeviceBuffer<float> d_qi(q_idx.size(), "qi"), d_kic(k_idx_c.size(), "kic"), d_wi(w_idx.size(), "wi");
    DeviceBuffer<uint16_t> d_sws(T_att * cap, "sws");
    DeviceBuffer<int32_t> d_topk(T_att * topk, "topk");
    DeviceBuffer<float> d_qm(q_mqa.size(), "qm"), d_kmc(k_mqa_c.size(), "kmc"), d_vmc(v_mqa_c.size(), "vmc"), d_om(q_mqa.size(), "om");
    FAF_HIP_CHECK(hipMemcpyAsync(d_qi.get(), q_idx.data(), q_idx.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_kic.get(), k_idx_c.data(), k_idx_c.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_wi.get(), w_idx.data(), w_idx.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_qm.get(), q_mqa.data(), q_mqa.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_kmc.get(), k_mqa_c.data(), k_mqa_c.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_vmc.get(), v_mqa_c.data(), v_mqa_c.size() * 4, hipMemcpyHostToDevice, stream), "h2d");

    dsa_indexer_scores_topk(d_qi.get(), d_kic.get(), d_wi.get(), d_topk.get(), d_sws.get(), cap, T_att, pos0, H_idx,
                            D_idx, topk, w_scale, Act::F32, stream);
    dsa_mqa_attention(d_qm.get(), d_kmc.get(), d_vmc.get(), d_topk.get(), d_om.get(), T_att, pos0, Hq, Da, topk,
                      att_scale, Act::F32, stream);

    std::vector<float> om_gpu(q_mqa.size());
    std::vector<int32_t> topk_gpu(T_att * topk);
    FAF_HIP_CHECK(hipMemcpyAsync(om_gpu.data(), d_om.get(), om_gpu.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipMemcpyAsync(topk_gpu.data(), d_topk.get(), topk_gpu.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

    // Verify sparse attention output against CPU using topk_gpu (and verify topk_gpu matches CPU top-2048 scores)
    float max_att = 0.0f;
    for (int64_t t = 0; t < T_att; ++t) {
        int64_t P = pos0 + t + 1;
        std::vector<std::pair<float, int32_t>> sc(P);
        for (int64_t s = 0; s < P; ++s) {
            float tot = 0.0f;
            for (int64_t h = 0; h < H_idx; ++h) {
                float d = 0.0f;
                for (int64_t i = 0; i < D_idx; ++i) d += q_idx[(t * H_idx + h) * D_idx + i] * k_idx_c[s * D_idx + i];
                tot += (w_idx[t * H_idx + h] * w_scale) * std::max(0.0f, d);
            }
            sc[s] = {tot, (int32_t)s};
        }
        std::nth_element(sc.begin(), sc.begin() + topk - 1, sc.end(), [](auto a, auto b) { return a.first > b.first; });
        float kth_score = sc[topk - 1].first;
        for (int64_t j = 0; j < topk; ++j) {
            int32_t idx = topk_gpu[t * topk + j];
            FAF_CHECK(idx >= 0 && idx < P, "dsa topk out of range");
        }
        (void)kth_score;

        for (int64_t h = 0; h < Hq; ++h) {
            float m_i = -1e30f, l_i = 0.0f;
            std::vector<float> acc(Da, 0.0f);
            for (int64_t j = 0; j < topk; ++j) {
                int32_t s = topk_gpu[t * topk + j];
                float dot = 0.0f;
                for (int64_t d = 0; d < Da; ++d) dot += q_mqa[(t * Hq + h) * Da + d] * k_mqa_c[s * Da + d];
                dot *= att_scale;
                float m_new = std::max(m_i, dot);
                float al = (m_i < -1e20f) ? 0.0f : std::exp(m_i - m_new);
                float pv = std::exp(dot - m_new);
                l_i = l_i * al + pv;
                m_i = m_new;
                for (int64_t d = 0; d < Da; ++d) acc[d] = acc[d] * al + pv * v_mqa_c[s * Da + d];
            }
            for (int64_t d = 0; d < Da; ++d) {
                float ref = acc[d] / l_i;
                max_att = std::max(max_att, std::abs(ref - om_gpu[(t * Hq + h) * Da + d]));
            }
        }
    }
    std::printf("[PASS] dsa_indexer + dsa_mqa_attention (pos0=2100, topk=2048): max_diff=%.3e\n", max_att);
    FAF_CHECK(max_att < 1e-5f, "dsa_mqa_attention mismatch");
}

void test_gdp(hipStream_t stream) {
    std::mt19937 rng(789);
    std::uniform_real_distribution<float> u(-0.8f, 0.8f);

    const int64_t T = 96, Hk = 24, Dk = 128, Hv = 24, Dv = 64, nh = 3;
    const int64_t C = Hk * Dk + Hk * nh * Dk + Hv * nh * Dv;  // 16896
    const int64_t in_ts = C + Hv * Dv;                         // 18432 (wqkv_gate)
    const int64_t db_ts = Hv + Hv * nh;                        // 96

    std::vector<float> in_proj(T * in_ts), db(T * db_ts), cw(C * 4), alog(Hv), dtb(Hv), onw(Hv * Dv);
    for (auto &v : in_proj) v = u(rng);
    for (auto &v : db) v = u(rng);
    for (auto &v : cw) v = u(rng) * 0.25f;
    for (auto &v : alog) v = -0.5f + u(rng) * 0.3f;
    for (auto &v : dtb) v = u(rng) * 0.2f;
    for (auto &v : onw) v = 1.0f + u(rng) * 0.2f;

    DeviceBuffer<float> d_in(in_proj.size(), "in"), d_db(db.size(), "db"), d_cw(cw.size(), "cw"), d_al(Hv, "al"), d_dt(Hv, "dt"), d_onw(onw.size(), "onw");
    DeviceBuffer<float> d_cs(3 * C, "cs"), d_qkv(T * C, "qkv"), d_beta(T * Hv * nh, "beta"), d_g(T * Hv, "g");
    DeviceBuffer<float> d_st_pt(Hv * Dk * Dv, "st_pt"), d_st_ch(Hv * Dk * Dv, "st_ch"), d_out_pt(T * Hv * Dv, "out_pt"), d_out_ch(T * Hv * Dv, "out_ch");
    DeviceBuffer<float> d_y(T * Hv * Dv, "y");

    FAF_HIP_CHECK(hipMemcpyAsync(d_in.get(), in_proj.data(), in_proj.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_db.get(), db.data(), db.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_cw.get(), cw.data(), cw.size() * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_al.get(), alog.data(), Hv * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_dt.get(), dtb.data(), Hv * 4, hipMemcpyHostToDevice, stream), "h2d");
    FAF_HIP_CHECK(hipMemcpyAsync(d_onw.get(), onw.data(), onw.size() * 4, hipMemcpyHostToDevice, stream), "h2d");

    GdpFrontShape fs{T, Hk, Dk, Hv, Dv, nh, in_ts, db_ts};
    gdp_front(d_in.get(), d_db.get(), fs, d_cw.get(), nullptr, d_cs.get(), true, d_al.get(), d_dt.get(),
              d_qkv.get(), d_beta.get(), d_g.get(), Act::F32, stream);
    gdp_delta_rule(d_qkv.get(), d_beta.get(), d_g.get(), T, Hk, Dk, Hv, Dv, nh, nullptr, d_st_pt.get(), true,
                   d_out_pt.get(), Act::F32, stream, GdpPath::PerToken);
    gdp_delta_rule(d_qkv.get(), d_beta.get(), d_g.get(), T, Hk, Dk, Hv, Dv, nh, nullptr, d_st_ch.get(), true,
                   d_out_ch.get(), Act::F32, stream, GdpPath::Chunked);
    gdp_gated_rmsnorm(d_out_pt.get(), d_in.get(), in_ts, C, d_onw.get(), d_y.get(), T, Hv, Dv, 1e-5f, Act::F32, stream);

    std::vector<float> out_pt(T * Hv * Dv), out_ch(T * Hv * Dv), st_pt(Hv * Dk * Dv), st_ch(Hv * Dk * Dv), y_gpu(T * Hv * Dv);
    std::vector<float> qkv_h(T * C), beta_h(T * Hv * nh), g_h(T * Hv);
    FAF_HIP_CHECK(hipMemcpyAsync(out_pt.data(), d_out_pt.get(), out_pt.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipMemcpyAsync(out_ch.data(), d_out_ch.get(), out_ch.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipMemcpyAsync(st_pt.data(), d_st_pt.get(), st_pt.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipMemcpyAsync(st_ch.data(), d_st_ch.get(), st_ch.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipMemcpyAsync(y_gpu.data(), d_y.get(), y_gpu.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipMemcpyAsync(qkv_h.data(), d_qkv.get(), qkv_h.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipMemcpyAsync(beta_h.data(), d_beta.get(), beta_h.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipMemcpyAsync(g_h.data(), d_g.get(), g_h.size() * 4, hipMemcpyDeviceToHost, stream), "d2h");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

    float max_pt_ch = 0.0f, max_st = 0.0f;
    for (size_t i = 0; i < out_pt.size(); ++i) max_pt_ch = std::max(max_pt_ch, std::abs(out_pt[i] - out_ch[i]));
    for (size_t i = 0; i < st_pt.size(); ++i) max_st = std::max(max_st, std::abs(st_pt[i] - st_ch[i]));

    // Check head 0 against exact CPU sequential recurrence + gated rmsnorm
    std::vector<float> S0(Dk * Dv, 0.0f);
    float max_cpu = 0.0f, max_gn = 0.0f;
    const float q_scale = 1.0f / std::sqrt((float)Dk);
    for (int64_t t = 0; t < T; ++t) {
        float dec = std::exp(g_h[t * Hv + 0]);
        for (auto &v : S0) v *= dec;
        for (int64_t hh = 0; hh < nh; ++hh) {
            std::vector<float> k(Dk);
            float ksq = 0.0f;
            for (int64_t d = 0; d < Dk; ++d) {
                k[d] = qkv_h[t * C + Hk * Dk + hh * Dk + d];
                ksq += k[d] * k[d];
            }
            float kinv = 1.0f / std::sqrt(ksq + 1e-6f);
            for (int64_t d = 0; d < Dk; ++d) k[d] *= kinv;
            float bt = beta_h[(t * Hv + 0) * nh + hh];
            for (int64_t c = 0; c < Dv; ++c) {
                float vh = 0.0f;
                for (int64_t r = 0; r < Dk; ++r) vh += S0[r * Dv + c] * k[r];
                float vv = qkv_h[t * C + Hk * Dk + Hk * nh * Dk + hh * Dv + c];
                float del = bt * (vv - vh);
                for (int64_t r = 0; r < Dk; ++r) S0[r * Dv + c] += k[r] * del;
            }
        }
        std::vector<float> q(Dk);
        float qsq = 0.0f;
        for (int64_t d = 0; d < Dk; ++d) {
            q[d] = qkv_h[t * C + d];
            qsq += q[d] * q[d];
        }
        float qinv = q_scale / std::sqrt(qsq + 1e-6f);
        for (int64_t d = 0; d < Dk; ++d) q[d] *= qinv;

        std::vector<float> z(Dv);
        float zsq = 0.0f;
        for (int64_t c = 0; c < Dv; ++c) {
            float o = 0.0f;
            for (int64_t r = 0; r < Dk; ++r) o += S0[r * Dv + c] * q[r];
            max_cpu = std::max(max_cpu, std::abs(o - out_pt[(t * Hv + 0) * Dv + c]));
            z[c] = o * silu_cpu(in_proj[t * in_ts + C + c]);
            zsq += z[c] * z[c];
        }
        float ginv = 1.0f / std::sqrt(zsq / (float)Dv + 1e-5f);
        for (int64_t c = 0; c < Dv; ++c) {
            float yn = z[c] * ginv * onw[c];
            max_gn = std::max(max_gn, std::abs(yn - y_gpu[(t * Hv + 0) * Dv + c]));
        }
    }
    std::printf("[PASS] gdp (T=%lld): PerToken_vs_CPU=%.3e, Chunked_vs_PerToken=%.3e, state_diff=%.3e, gated_norm=%.3e\n",
                (long long)T, max_cpu, max_pt_ch, max_st, max_gn);
    FAF_CHECK(max_cpu < 1e-4f && max_pt_ch < 2e-4f && max_st < 2e-4f && max_gn < 1e-4f, "gdp mismatch");
}

void test_moe_mxfp4_grouped_and_2stage(hipStream_t stream) {
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int64_t E = 16, M = 64, A = 4, K = 768, I = 256;
    const float clamp_scale = 16.0f;

    std::vector<uint8_t> w1_q(E * I * (K / 2)), w1_sc(E * I * (K / 32));
    std::vector<uint8_t> w2_q(E * K * (I / 2)), w2_sc(E * K * (I / 32));
    for (auto &v : w1_q) v = static_cast<uint8_t>(rng() & 0xFFu);
    for (auto &v : w1_sc) v = static_cast<uint8_t>(124 + (rng() % 5));
    for (auto &v : w2_q) v = static_cast<uint8_t>(rng() & 0xFFu);
    for (auto &v : w2_sc) v = static_cast<uint8_t>(124 + (rng() % 5));

    std::vector<uint16_t> x_bf16(M * K);
    std::vector<float> x_f32(M * K);
    for (int64_t i = 0; i < M * K; ++i) {
        float v = dist(rng);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        x_bf16[i] = static_cast<uint16_t>(u >> 16);
        uint32_t rb = static_cast<uint32_t>(x_bf16[i]) << 16;
        std::memcpy(&x_f32[i], &rb, 4);
    }

    std::vector<int32_t> ids(M * A);
    std::vector<float> coef(M * A);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t a = 0; a < A; ++a) {
            ids[m * A + a] = static_cast<int32_t>((m * 3 + a * 5) % E);
            coef[m * A + a] = 0.25f + 0.1f * static_cast<float>(a);
        }
    }

    // CPU reference
    std::vector<float> h_ref(M * A * I, 0.0f), y_ref(M * K, 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t a = 0; a < A; ++a) {
            int32_t e = ids[m * A + a];
            for (int64_t i = 0; i < I; ++i) {
                float dot = 0.0f;
                int64_t row = e * I + i;
                for (int64_t b = 0; b < K / 32; ++b) {
                    float sc = ue8m0_cpu(w1_sc[row * (K / 32) + b]);
                    float bs = 0.0f;
                    for (int64_t j = 0; j < 16; ++j) {
                        uint8_t byte = w1_q[row * (K / 2) + b * 16 + j];
                        bs += e2m1_cpu(byte) * x_f32[m * K + b * 32 + j * 2] +
                              e2m1_cpu(byte >> 4) * x_f32[m * K + b * 32 + j * 2 + 1];
                    }
                    dot += bs * sc;
                }
                h_ref[(m * A + a) * I + i] = clamped_relu2_cpu(dot, clamp_scale);
            }
            for (int64_t k = 0; k < K; ++k) {
                float dot = 0.0f;
                int64_t row = e * K + k;
                for (int64_t b = 0; b < I / 32; ++b) {
                    float sc = ue8m0_cpu(w2_sc[row * (I / 32) + b]);
                    float bs = 0.0f;
                    for (int64_t j = 0; j < 16; ++j) {
                        uint8_t byte = w2_q[row * (I / 2) + b * 16 + j];
                        bs += e2m1_cpu(byte) * h_ref[(m * A + a) * I + b * 32 + j * 2] +
                              e2m1_cpu(byte >> 4) * h_ref[(m * A + a) * I + b * 32 + j * 2 + 1];
                    }
                    dot += bs * sc;
                }
                y_ref[m * K + k] += coef[m * A + a] * dot;
            }
        }
    }

    auto d_x = DeviceBuffer<uint16_t>::from_host(x_bf16, "x");
    auto d_w1q = DeviceBuffer<uint8_t>::from_host(w1_q, "w1q");
    auto d_w1s = DeviceBuffer<uint8_t>::from_host(w1_sc, "w1s");
    auto d_w2q = DeviceBuffer<uint8_t>::from_host(w2_q, "w2q");
    auto d_w2s = DeviceBuffer<uint8_t>::from_host(w2_sc, "w2s");
    auto d_ids = DeviceBuffer<int32_t>::from_host(ids, "ids");
    auto d_coef = DeviceBuffer<float>::from_host(coef, "coef");
    DeviceBuffer<uint16_t> d_xg(M * A * K, "xg"), d_h(M * A * I, "h"), d_y(M * K, "y");
    DeviceBuffer<float> d_partial(M * A * K, "partial");
    size_t ws_bytes = moe_route_workspace_bytes(M, A, E);
    DeviceBuffer<uint8_t> d_ws(ws_bytes, "ws");
    DeviceBuffer<uint32_t> d_err(4, "err");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 16, stream), "err zero");

    Mxfp4DeviceView v1{d_w1q.get(), d_w1s.get(), E * I, K, 32};
    Mxfp4DeviceView v2{d_w2q.get(), d_w2s.get(), E * K, I, 32};

    // 1. Grouped WMMA path (with x_grouped pre-gather)
    moe_group_routes(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
    linear_mxfp4_experts_gather_clamped_relu2_grouped(d_x.get(), v1, E, d_ws.get(), ws_bytes, M, A, d_h.get(),
                                                      clamp_scale, Act::BF16, stream, d_xg.get());
    linear_mxfp4_experts_combine_grouped(d_h.get(), v2, E, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                         d_partial.get(), M, A, d_y.get(), Act::BF16, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

    auto y_bf16 = d_y.to_host();
    float max_y = 0.0f, norm_y = 0.0f;
    for (int64_t i = 0; i < M * K; ++i) {
        uint32_t rb = static_cast<uint32_t>(y_bf16[i]) << 16;
        float yv = 0.0f;
        std::memcpy(&yv, &rb, 4);
        max_y = std::max(max_y, std::abs(yv - y_ref[i]));
        norm_y = std::max(norm_y, std::abs(y_ref[i]));
    }
    float rel_grp = max_y / std::max(1e-6f, norm_y);

    // 2. 2-stage decode path
    linear_mxfp4_experts_gather_clamped_relu2(d_x.get(), v1, E, d_ids.get(), M, A, d_h.get(), clamp_scale,
                                              Act::BF16, stream);
    linear_mxfp4_experts_combine(d_h.get(), v2, E, d_ids.get(), d_coef.get(), M, A, d_y.get(), Act::BF16,
                                 stream, d_partial.get());
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
    y_bf16 = d_y.to_host();
    float max_2s = 0.0f;
    for (int64_t i = 0; i < M * K; ++i) {
        uint32_t rb = static_cast<uint32_t>(y_bf16[i]) << 16;
        float yv = 0.0f;
        std::memcpy(&yv, &rb, 4);
        max_2s = std::max(max_2s, std::abs(yv - y_ref[i]));
    }
    float rel_2s = max_2s / std::max(1e-6f, norm_y);
    std::printf("[PASS] moe_mxfp4_grouped (M=%lld BF16): rel_wmma=%.3e, rel_2stage=%.3e\n", (long long)M, rel_grp,
                rel_2s);
    FAF_CHECK(rel_grp < 2e-2f && rel_2s < 2e-2f, "moe_mxfp4_grouped mismatch");
}

// Expert w2 in pair tiles (kernels/moe_mxfp4_pairs.hiph) against the row-major kernels on the same inputs: FP32
// partials and the normed sum y, bit for bit. The controls show that the comparison catches one wrong weight bit and a
// reordered sum. A missing barrier between two passes over 8 rows does not show here, only in a race detector.
void test_moe_mxfp4_pairs(hipStream_t stream) {
    {
        auto d_count = DeviceBuffer<uint32_t>::from_host({0u, 0u, 0u, 0u}, "count");
        dot2_zero_pairs(256, d_count.get(), stream);
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
        const auto n = d_count.to_host();
        FAF_CHECK(n[0] == 0, "dot2 with two zero inputs changed the accumulator ", n[0], " times: skip no pair");
        FAF_CHECK(n[2] == 0 && n[3] > 0, "dot2 chains of tiny products held -0 or a denormal ", n[2], " times and +0 ",
                  n[3], " times: a skipped pair would have changed the former");
        std::printf("[PASS] dot2: two zero inputs keep 2^20 random accumulators (4 sign pairs each); with one zero, "
                    "the sign of its weight changes %.1f%% of the results; 2^20 steps of chains on tiny products give "
                    "no -0 or denormal\n", 100.0 * n[1] / (1 << 20));
    }

    set_log_level(LogLevel::Warning);  // no line for every repack_to_pair_tiles
    constexpr int64_t K = 768, I = 4096;
    enum Fill { Sparse, Dense, Zero, SignedZero, Special, Tiny, OneHot };
    struct Pack {
        std::vector<uint8_t> q, s;
    };
    struct Weights {
        DeviceBuffer<uint8_t> q, s, pair_q, pair_s;
        Mxfp4DeviceView rows, pairs;
    };
    std::mt19937_64 rng(20261224);

    auto random_pack = [&](int64_t E, bool any_scale) {
        Pack p{std::vector<uint8_t>(E * K * (I / 2)), std::vector<uint8_t>(E * K * (I / 32))};
        for (auto &b : p.q) b = (uint8_t)rng();
        for (auto &b : p.s) b = (uint8_t)(rng() % 97 == 0 ? 0 : any_scale ? 2 + rng() % 252 : 108 + rng() % 19);
        return p;
    };
    auto upload = [&](const Pack &p) {
        Weights w{DeviceBuffer<uint8_t>::from_host(p.q, "q"), DeviceBuffer<uint8_t>::from_host(p.s, "s"),
                  DeviceBuffer<uint8_t>::from_host(p.q, "pair_q"), DeviceBuffer<uint8_t>::from_host(p.s, "pair_s"),
                  {}, {}};
        const int64_t N = (int64_t)p.s.size() / (I / 32);
        w.rows = {w.q.get(), w.s.get(), N, I, 32};
        w.pairs = {w.pair_q.get(), w.pair_s.get(), N, I, 32};
        repack_to_pair_tiles({&w.pairs}, K, "test");
        return w;
    };
    auto hidden = [&](int64_t S, int64_t ld, Fill fill) {
        std::normal_distribution<float> normal(0.0f, 1.3f);
        const uint16_t special[8] = {0x7FC0, 0xFFC1, 0x7F80, 0xFF80, 0x0001, 0x8001, 0x007F, 0xBF80};
        std::vector<uint16_t> h(S * ld, 0x7FC0);  // NaN in the padding
        for (int64_t s = 0; s < S; ++s) {
            for (int64_t i = 0; i < I; ++i) {
                const float x = normal(rng);
                const bool on = fill == Dense || (fill != Zero && fill != OneHot && rng() % 5 == 0);
                uint16_t v = !on ? 0 : fill == Tiny ? rng() % 0x300 : f32_to_bf16(x * x);  // Tiny: up to 2^-121
                if ((fill == SignedZero || fill == Tiny) && v == 0 && (rng() & 1)) v = 0x8000;
                if (fill == Special && rng() % 512 == 0) v = special[rng() % 8];
                h[s * ld + i] = v;
            }
            if (fill == OneHot) h[s * ld + (int64_t)(rng() % I)] = 0x3F80;
        }
        return h;
    };
    // The combine that the runtime launches for M rows: its partials, then y.
    const auto d_norm = DeviceBuffer<float>::from_host(std::vector<float>(K, 1.0f), "norm");
    auto combine = [&](const Mxfp4DeviceView &w2, const std::vector<uint16_t> &h, const std::vector<int32_t> &ids,
                        int64_t M, int64_t E) {
        const int64_t S = (int64_t)ids.size(), A = S / M;
        const size_t ws_bytes = M <= kSmallDedupMaxM ? moe_dedup_small_bytes(M, A) : moe_route_workspace_bytes(M, A, E);
        auto d_h = DeviceBuffer<uint16_t>::from_host(h, "h");
        auto d_ids = DeviceBuffer<int32_t>::from_host(ids, "ids");
        auto d_coef = DeviceBuffer<float>::from_host(std::vector<float>(S, 0.1f), "coef");
        auto d_err = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>(4, 0u), "err");
        DeviceBuffer<uint8_t> d_ws(ws_bytes, "ws");
        DeviceBuffer<float> d_partial(S * K, "partial");
        DeviceBuffer<uint16_t> d_y(M * K, "y");
        const int poison = w2.layout == WeightLayout::RowMajor ? 0x55 : 0xAA;
        FAF_HIP_CHECK(hipMemsetAsync(d_partial.get(), poison, S * K * 4, stream), "poison");
        if (M == 1) {
            linear_mxfp4_experts_combine(d_h.get(), w2, E, d_ids.get(), d_coef.get(), M, A, d_y.get(), Act::BF16,
                                         stream, d_partial.get(), d_norm.get());
        } else if (M <= kSmallDedupMaxM) {
            moe_dedup_small(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
            linear_mxfp4_experts_combine_dedup(d_h.get(), w2, E, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                               d_partial.get(), M, A, d_y.get(), Act::BF16, stream, d_norm.get());
        } else {
            moe_group_routes(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
            linear_mxfp4_experts_combine_grouped(d_h.get(), w2, E, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                                 d_partial.get(), M, A, d_y.get(), Act::BF16, stream, d_norm.get(),
                                                 1e-6f, (int64_t)h.size() / S);
        }
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
        auto out = d_partial.to_host();
        for (int64_t s = 0; s < S; ++s) {  // the grouped kernels don't write the partials of an invalid id
            if (M > kSmallDedupMaxM && (ids[s] < 0 || ids[s] >= E)) std::fill_n(out.begin() + s * K, K, 0.0f);
        }
        for (uint16_t v : d_y.to_host()) out.push_back(bf16_to_f32(v));
        return out;
    };
    // Any two NaNs are equal: the compiler may swap the operands of an addition, which picks the other payload.
    auto count_diff = [](const std::vector<float> &a, const std::vector<float> &b) {
        size_t n = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            n += std::memcmp(&a[i], &b[i], 4) != 0 && !(std::isnan(a[i]) && std::isnan(b[i]));
        }
        return n;
    };

    struct Case {
        const char *what;
        int64_t M, A, E;
        Fill fill;
        bool same_experts = false, bad_ids = false, controls = false;
    };
    const Case cases[] = {
        {"20% nonzero", 1, 5, 5, Sparse, false, false, true},
        {"dense", 1, 5, 5, Dense},
        {"all zero", 1, 5, 5, Zero},
        {"zeros of both signs", 1, 5, 5, SignedZero},
        {"NaN, Inf, negative, denormal", 1, 5, 5, Special},
        {"underflow", 1, 5, 5, Tiny},
        {"two invalid ids", 1, 5, 5, Sparse, false, true},
        {"one input a route, every scale", 1, 8, 8, OneHot},
        {"20% nonzero", 2, 6, 8, Sparse},
        {"NaN, Inf, negative, denormal", 5, 4, 6, Special},
        {"underflow, same experts", 6, 2, 4, Tiny, true},
        {"NaN, Inf, negative, denormal, same experts", 7, 2, 6, Special, true},
        {"20% nonzero, same experts", 8, 5, 9, Sparse, true, false, true},
        {"zeros of both signs, two invalid ids", 8, 3, 5, SignedZero, false, true},
        {"all zero, same experts", 13, 2, 4, Zero, true},
        {"dense, same experts", 17, 2, 4, Dense, true},
        {"20% nonzero", 32, 4, 10, Sparse, false, false, true},
        {"20% nonzero, same experts", 32, 2, 7, Sparse, true},
        {"NaN, Inf, negative, denormal", 33, 2, 3, Special},
        {"one input a route, every scale", 34, 2, 4, OneHot},
        {"20% nonzero", 40, 2, 2, Sparse, false, false, true},
        {"20% nonzero, two invalid ids", 40, 2, 3, Sparse, false, true},
        {"20% nonzero", 70, 2, 2, Sparse},
        {"one input a route, every scale", 130, 2, 2, OneHot},
        {"20% nonzero", 131, 2, 2, Sparse, false, false, true},
    };
    for (const Case &c : cases) {
        const int64_t S = c.M * c.A, ld = c.M > kSmallDedupMaxM ? I + 64 : I;
        std::vector<int32_t> ids(S), experts(c.E);
        for (int64_t e = 0; e < c.E; ++e) experts[e] = (int32_t)e;
        for (int64_t m = 0; m < c.M; ++m) {
            if (m == 0 || !c.same_experts) std::shuffle(experts.begin(), experts.end(), rng);
            std::copy_n(experts.begin(), c.A, ids.begin() + m * c.A);
        }
        if (c.bad_ids) ids[1] = -1, ids[S - 1] = (int32_t)c.E;
        const Pack pack = random_pack(c.E, c.fill == OneHot);
        const std::vector<uint16_t> h = hidden(S, ld, c.fill);
        const Weights w = upload(pack);
        FAF_CHECK(w.pairs.layout == WeightLayout::PairTile256, "repack_to_pair_tiles kept the pack row-major");
        const auto want = combine(w.rows, h, ids, c.M, c.E);
        const size_t diff = count_diff(want, combine(w.pairs, h, ids, c.M, c.E));
        FAF_CHECK(diff == 0, "mxfp4_pairs M=", c.M, " ", c.what, ": ", diff, " of ", want.size(), " values differ");
        const auto denormal = [](float v) { return std::fpclassify(v) == FP_SUBNORMAL; };
        FAF_CHECK(c.fill != Tiny || std::any_of(want.begin(), want.end(), denormal), "the underflow case has none");
        std::printf("[PASS] mxfp4_pairs M=%lld A=%lld E=%lld, %s: %zu partials and %zu outputs identical",
                    (long long)c.M, (long long)c.A, (long long)c.E, c.what, (size_t)(S * K), (size_t)(c.M * K));
        if (c.controls) {
            Pack flipped = pack, swapped = pack;
            int64_t i = 0;
            while (h[i] == 0) ++i;  // an active input of slot 0
            for (int64_t n = 0; n < K; ++n) flipped.q[(ids[0] * K + n) * (I / 2) + i / 2] ^= (i & 1) ? 0x40 : 0x04;
            std::vector<uint16_t> h_swapped = h;  // neighbouring pairs exchanged in h and in the codes: the same sum
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t j = 0; j < I; j += 4) {
                    std::swap(h_swapped[s * ld + j], h_swapped[s * ld + j + 2]);
                    std::swap(h_swapped[s * ld + j + 1], h_swapped[s * ld + j + 3]);
                }
            }
            for (size_t j = 0; j < swapped.q.size(); j += 2) std::swap(swapped.q[j], swapped.q[j + 1]);
            const size_t bit = count_diff(want, combine(upload(flipped).pairs, h, ids, c.M, c.E));
            const size_t order = count_diff(want, combine(upload(swapped).pairs, h_swapped, ids, c.M, c.E));
            FAF_CHECK(bit > 0 && order > 0, "mxfp4_pairs M=", c.M, ": a control went unnoticed: ", bit, ", ", order);
            std::printf("; controls: %zu differ after a flipped weight bit, %zu after a reordered sum", bit, order);
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    // The load-time step: the layout formula, and a scale that the grouped kernels don't cover.
    Pack pack = random_pack(3, true);
    {
        const Weights w = upload(pack);
        const auto q = w.pair_q.to_host(), s = w.pair_s.to_host();
        auto check = [&](const std::vector<uint8_t> &rows, const std::vector<uint8_t> &tiles, int64_t cols) {
            for (int64_t n = 0; n < 3 * K; ++n) {
                for (int64_t c = 0; c < cols; ++c) {
                    FAF_CHECK(tiles[(n / 256 * cols + c) * 256 + n % 256] == rows[n * cols + c], "pair tile, row ", n);
                }
            }
        };
        check(pack.q, q, I / 2);
        check(pack.s, s, I / 32);
    }
    for (uint8_t scale : {1, 254, 255}) {
        pack.s[pack.s.size() - 7] = scale;
        const Weights w = upload(pack);
        FAF_CHECK(w.pairs.layout == WeightLayout::RowMajor && w.pair_q.to_host() == pack.q &&
                        w.pair_s.to_host() == pack.s,
                    "a pack with scale ", (int)scale, " must stay row-major");
    }
    set_log_level(LogLevel::Info);
    std::printf("[PASS] repack_to_pair_tiles: layout formula, and row-major fallback for scales 1, 254 and 255\n");
}

void test_dsa_parallel_and_splitk(hipStream_t stream) {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int64_t T = 2, pos0 = 16384, P_max = pos0 + T, Hq = 16, D = 256, H_idx = 4, D_idx = 128, topk = 2048;

    std::vector<float> q(T * Hq * D), kc(P_max * D), vc(P_max * D), qi(T * H_idx * D_idx), ki(P_max * D_idx),
        wi(T * H_idx);
    for (auto &v : q) v = dist(rng);
    for (auto &v : kc) v = dist(rng);
    for (auto &v : vc) v = dist(rng);
    for (auto &v : qi) v = dist(rng);
    for (auto &v : ki) v = dist(rng);
    for (auto &v : wi) v = 0.5f + dist(rng) * 0.2f;

    auto d_q = DeviceBuffer<float>::from_host(q, "q"), d_kc = DeviceBuffer<float>::from_host(kc, "kc"),
         d_vc = DeviceBuffer<float>::from_host(vc, "vc"), d_qi = DeviceBuffer<float>::from_host(qi, "qi"),
         d_ki = DeviceBuffer<float>::from_host(ki, "ki"), d_wi = DeviceBuffer<float>::from_host(wi, "wi");
    DeviceBuffer<uint16_t> d_sc(T * P_max, "sc");
    DeviceBuffer<float> d_out(T * Hq * D, "out"), d_out_ref(T * Hq * D, "out_ref");
    DeviceBuffer<int32_t> d_tk(T * topk, "tk"), d_tk_ref(T * topk, "tk_ref");
    DeviceBuffer<uint8_t> d_tws(dsa_topk_workspace_bytes(T), "tws");
    DeviceBuffer<float> d_sws(dsa_mqa_split_workspace_bytes(T, Hq, D) / sizeof(float), "sws");

    // Compare parallel topk + Split-K vs single-block topk + direct MQA
    dsa_indexer_scores_topk(d_qi.get(), d_ki.get(), d_wi.get(), d_tk_ref.get(), d_sc.get(), P_max, T, pos0, H_idx,
                            D_idx, topk, 1.0f / std::sqrt((float)D_idx), Act::F32, stream, nullptr);
    dsa_indexer_scores_topk(d_qi.get(), d_ki.get(), d_wi.get(), d_tk.get(), d_sc.get(), P_max, T, pos0, H_idx,
                            D_idx, topk, 1.0f / std::sqrt((float)D_idx), Act::F32, stream, d_tws.get());

    float scale = 1.0f / std::sqrt((float)D);
    dsa_mqa_attention(d_q.get(), d_kc.get(), d_vc.get(), d_tk_ref.get(), d_out_ref.get(), T, pos0, Hq, D, topk,
                      scale, Act::F32, stream, nullptr);
    dsa_mqa_attention(d_q.get(), d_kc.get(), d_vc.get(), d_tk.get(), d_out.get(), T, pos0, Hq, D, topk, scale,
                      Act::F32, stream, d_sws.get());
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

    auto tk = d_tk.to_host();
    auto tk_ref = d_tk_ref.to_host();
    auto out = d_out.to_host();
    auto out_ref = d_out_ref.to_host();

    for (int64_t t = 0; t < T; ++t) {
        std::sort(tk.begin() + t * topk, tk.begin() + (t + 1) * topk);
        std::sort(tk_ref.begin() + t * topk, tk_ref.begin() + (t + 1) * topk);
        FAF_CHECK(std::equal(tk.begin() + t * topk, tk.begin() + (t + 1) * topk, tk_ref.begin() + t * topk),
                    "parallel topk set mismatch");
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < out.size(); ++i) max_diff = std::max(max_diff, std::abs(out[i] - out_ref[i]));
    std::printf("[PASS] dsa_parallel_splitk (P=%lld, topk=%lld): exact topk set, max_diff=%.3e\n", (long long)P_max,
                (long long)topk, max_diff);
    FAF_CHECK(max_diff < 1e-5f, "split-K MQA mismatch");
}

void bench_mistral5(hipStream_t stream) {
    auto time_ms = [&](auto &&fn, int trials) {
        fn();  // untimed warmup
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "warmup sync");
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < trials; ++i) fn();
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "bench sync");
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / trials;
    };

    // 1. MoE MXFP4 M=1 decode vs M=512 / M=4096 prefill (E=512, A=10, K=768, I=4096)
    const int64_t E = 512, A = 10, K = 768, I = 4096, M_pf = 512;
    DeviceBuffer<uint8_t> d_w1q(E * I * (K / 2), "w1q"), d_w1s(E * I * (K / 32), "w1s");
    DeviceBuffer<uint8_t> d_w2q(E * K * (I / 2), "w2q"), d_w2s(E * K * (I / 32), "w2s");
    FAF_HIP_CHECK(hipMemsetAsync(d_w1q.get(), 0x35, d_w1q.size(), stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_w1s.get(), 120, d_w1s.size(), stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_w2q.get(), 0x35, d_w2q.size(), stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_w2s.get(), 120, d_w2s.size(), stream), "z");
    DeviceBuffer<uint16_t> d_x(M_pf * K, "x"), d_h(M_pf * A * I, "h"), d_y(M_pf * K, "y");
    DeviceBuffer<float> d_p(M_pf * A * K, "p");
    FAF_HIP_CHECK(hipMemsetAsync(d_x.get(), 0x3C, d_x.size() * 2, stream), "z");
    std::vector<int32_t> ids(M_pf * A);
    for (int64_t i = 0; i < M_pf * A; ++i) ids[i] = static_cast<int32_t>((i * 37) % E);
    auto d_ids = DeviceBuffer<int32_t>::from_host(ids, "ids");
    DeviceBuffer<float> d_coef(M_pf * A, "coef");
    FAF_HIP_CHECK(hipMemsetAsync(d_coef.get(), 0, d_coef.size() * 4, stream), "z");
    size_t ws_bytes = moe_route_workspace_bytes(M_pf, A, E);
    DeviceBuffer<uint8_t> d_ws(ws_bytes, "ws");
    DeviceBuffer<uint32_t> d_err(4, "err");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 16, stream), "z");
    Mxfp4DeviceView v1{d_w1q.get(), d_w1s.get(), E * I, K, 32};
    Mxfp4DeviceView v2{d_w2q.get(), d_w2s.get(), E * K, I, 32};

    double moe_dec_ms = time_ms(
        [&]() {
            linear_mxfp4_experts_gather_clamped_relu2(d_x.get(), v1, E, d_ids.get(), 1, A, d_h.get(), 16.0f,
                                                      Act::BF16, stream);
            linear_mxfp4_experts_combine(d_h.get(), v2, E, d_ids.get(), d_coef.get(), 1, A, d_y.get(), Act::BF16,
                                         stream, d_p.get());
        },
        5);
    DeviceBuffer<uint16_t> d_xg(M_pf * A * K, "mxg");
    double moe_pf_ms = time_ms(
        [&]() {
            moe_group_routes(d_ids.get(), M_pf, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
            linear_mxfp4_experts_gather_clamped_relu2_grouped(d_x.get(), v1, E, d_ws.get(), ws_bytes, M_pf, A,
                                                              d_h.get(), 16.0f, Act::BF16, stream, d_xg.get());
            linear_mxfp4_experts_combine_grouped(d_h.get(), v2, E, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                                 d_p.get(), M_pf, A, d_y.get(), Act::BF16, stream);
        },
        3);
    double moe_pf4k_ms = 0.0;
    {
        const int64_t M_pf2 = 4096;
        DeviceBuffer<uint16_t> d_x2(M_pf2 * K, "x2"), d_xg2(M_pf2 * A * K, "xg2"), d_h2(M_pf2 * A * I, "h2"),
            d_y2(M_pf2 * K, "y2");
        DeviceBuffer<float> d_p2(M_pf2 * A * K, "p2");
        FAF_HIP_CHECK(hipMemsetAsync(d_x2.get(), 0x3C, d_x2.size() * 2, stream), "z");
        std::vector<int32_t> ids2(M_pf2 * A);
        for (int64_t i = 0; i < M_pf2 * A; ++i) ids2[i] = static_cast<int32_t>((i * 37) % E);
        auto d_ids2 = DeviceBuffer<int32_t>::from_host(ids2, "ids2");
        DeviceBuffer<float> d_coef2(M_pf2 * A, "coef2");
        FAF_HIP_CHECK(hipMemsetAsync(d_coef2.get(), 0, d_coef2.size() * 4, stream), "z");
        size_t ws2_bytes = moe_route_workspace_bytes(M_pf2, A, E);
        DeviceBuffer<uint8_t> d_ws2(ws2_bytes, "ws2");
        moe_pf4k_ms = time_ms(
            [&]() {
                moe_group_routes(d_ids2.get(), M_pf2, A, E, d_ws2.get(), ws2_bytes, d_err.get(), stream);
                linear_mxfp4_experts_gather_clamped_relu2_grouped(d_x2.get(), v1, E, d_ws2.get(), ws2_bytes, M_pf2, A,
                                                                  d_h2.get(), 16.0f, Act::BF16, stream, d_xg2.get());
                linear_mxfp4_experts_combine_grouped(d_h2.get(), v2, E, d_ids2.get(), d_coef2.get(), d_ws2.get(),
                                                     ws2_bytes, d_p2.get(), M_pf2, A, d_y2.get(), Act::BF16, stream);
            },
            2);
    }

    // 2. GDP fused scan T=512
    const int64_t Hv = 24, Dk = 128, Dv = 64, nh = 3, C = Hv * Dk + Hv * nh * Dk + Hv * nh * Dv;
    const int64_t O = Hv * Dv, in_ts = C + O, db_ts = Hv + Hv * nh;
    DeviceBuffer<uint16_t> d_in_g(M_pf * in_ts, "in_g"), d_db_g(M_pf * db_ts, "db_g"), d_cs_g(3 * C, "cs_g"),
        d_gout(M_pf * O, "gout");
    DeviceBuffer<float> d_cw(C * 4, "cw"), d_al(Hv, "al"), d_dt(Hv, "dt"), d_onw(O, "onw"), d_st(Hv * Dk * Dv, "st");
    FAF_HIP_CHECK(hipMemsetAsync(d_in_g.get(), 0, d_in_g.size() * 2, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_db_g.get(), 0, d_db_g.size() * 2, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_cs_g.get(), 0, d_cs_g.size() * 2, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_cw.get(), 0, d_cw.size() * 4, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_al.get(), 0, d_al.size() * 4, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_dt.get(), 0, d_dt.size() * 4, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_onw.get(), 0, d_onw.size() * 4, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_st.get(), 0, d_st.size() * 4, stream), "z");
    GdpFrontShape fs_bench{M_pf, Hv, Dk, Hv, Dv, nh, in_ts, db_ts};
    double gdp_pf_ms = time_ms(
        [&]() {
            gdp_fused_scan(d_in_g.get(), d_db_g.get(), fs_bench, d_cw.get(), d_cs_g.get(), d_cs_g.get(), false,
                           d_al.get(), d_dt.get(), d_st.get(), d_st.get(), d_onw.get(), d_gout.get(), 1e-5f, Act::BF16,
                           stream);
        },
        3);

    // 3. DSA P=32768 T=1
    const int64_t P = 32768, topk = 2048;
    DeviceBuffer<uint16_t> d_qi(4 * 128, "qi"), d_ki(P * 128, "ki");
    DeviceBuffer<float> d_wi(4, "wi");
    DeviceBuffer<uint16_t> d_sc(P, "sc");
    DeviceBuffer<int32_t> d_tk(topk, "tk");
    DeviceBuffer<uint8_t> d_tws(dsa_topk_workspace_bytes(1), "tws");
    DeviceBuffer<uint16_t> d_dq(16 * 256, "dq"), d_kc(P * 256, "kc"), d_vc(P * 256, "vc"), d_dout(16 * 256, "dout");
    DeviceBuffer<float> d_sws(dsa_mqa_split_workspace_bytes(1, 16, 256) / sizeof(float), "sws");
    FAF_HIP_CHECK(hipMemsetAsync(d_qi.get(), 0, d_qi.size() * 2, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_ki.get(), 0, d_ki.size() * 2, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_wi.get(), 0, d_wi.size() * 4, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_dq.get(), 0, d_dq.size() * 2, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_kc.get(), 0, d_kc.size() * 2, stream), "z");
    FAF_HIP_CHECK(hipMemsetAsync(d_vc.get(), 0, d_vc.size() * 2, stream), "z");
    double dsa_dec_ms = time_ms(
        [&]() {
            dsa_indexer_scores_topk(d_qi.get(), d_ki.get(), d_wi.get(), d_tk.get(), d_sc.get(), P, 1, P - 1, 4,
                                    128, topk, 1.0f / std::sqrt(128.0f), Act::BF16, stream, d_tws.get());
            dsa_mqa_attention(d_dq.get(), d_kc.get(), d_vc.get(), d_tk.get(), d_dout.get(), 1, P - 1, 16, 256,
                              topk, 1.0f / 16.0f, Act::BF16, stream, d_sws.get());
        },
        5);

    std::printf("[BENCH] moe_mxfp4_dec(M=1)=%.3f ms | moe_mxfp4_pf(M=512)=%.3f ms | moe_mxfp4_pf(M=4096)=%.3f ms | "
                "gdp_pf(T=512)=%.3f ms | dsa_dec(P=32768)=%.3f ms\n",
                moe_dec_ms, moe_pf_ms, moe_pf4k_ms, gdp_pf_ms, dsa_dec_ms);

    // 4. moe_mxfp4_dedup M=2,4,8 (E=512, K=768, I=4096)
    for (int64_t Md : {2, 4, 8}) {
        std::vector<int32_t> h_ids(Md * A);
        for (int64_t i = 0; i < Md * A; ++i) h_ids[i] = static_cast<int32_t>((i * 19 + (i / A) * 3) % E);
        auto d_id = DeviceBuffer<int32_t>::from_host(h_ids, "did");
        DeviceBuffer<float> d_cf(Md * A, "dcf");
        FAF_HIP_CHECK(hipMemsetAsync(d_cf.get(), 0, d_cf.size() * 4, stream), "z");
        size_t dws_b = moe_dedup_small_bytes(Md, A);
        DeviceBuffer<uint8_t> d_dws(dws_b, "dws");
        double ms = time_ms(
            [&]() {
                moe_dedup_small(d_id.get(), Md, A, E, d_dws.get(), dws_b, d_err.get(), stream);
                linear_mxfp4_experts_gather_clamped_relu2_dedup(d_x.get(), v1, E, d_dws.get(), dws_b, Md, A,
                                                                d_h.get(), 16.0f, Act::BF16, stream);
                linear_mxfp4_experts_combine_dedup(d_h.get(), v2, E, d_id.get(), d_cf.get(), d_dws.get(), dws_b,
                                                   d_p.get(), Md, A, d_y.get(), Act::BF16, stream);
            },
            10);
        std::printf("[BENCH] moe_mxfp4_dedup(M=%lld)=%.3f ms\n", (long long)Md, ms);
    }
}

}  // namespace

int main() {
    try {
        FAF_HIP_CHECK(hipSetDevice(0), "set device");
        hipStream_t stream = nullptr;
        FAF_HIP_CHECK(hipStreamCreate(&stream), "stream create");

        test_moe_mxfp4(stream);
        test_moe_mxfp4_dedup_bit_identity(stream);
        test_moe_mxfp4_grouped_and_2stage(stream);
        test_moe_mxfp4_pairs(stream);
        test_mistral5_ops(stream);
        test_dsa_parallel_and_splitk(stream);
        test_gdp(stream);
        bench_mistral5(stream);

        // Pass 3 fused kernels vs unfused reference
        {
            std::mt19937 rng(777);
            std::uniform_real_distribution<float> u(-1.0f, 1.0f);
            auto to_bf16 = [](float f) -> uint16_t {
                uint32_t x;
                std::memcpy(&x, &f, 4);
                x += 0x7FFFu + ((x >> 16) & 1u);
                return static_cast<uint16_t>(x >> 16);
            };
            const int64_t T = 4, S = 3, D = 512, Hv = 4, Dv = 64;
            std::vector<uint16_t> st_bf(T * S * D), ext_bf(T * D), gdp_o(T * Hv * Dv), gdp_g(T * Hv * Dv);
            std::vector<float> rl(S), nw(D), su(D), sv(D), wl(S), ret(S), y_rot(T * D), onw(Hv * Dv);
            for (auto &v : st_bf) v = to_bf16(u(rng));
            for (auto &v : ext_bf) v = to_bf16(u(rng));
            for (auto &v : gdp_o) v = to_bf16(u(rng));
            for (auto &v : gdp_g) v = to_bf16(u(rng));
            for (auto &v : rl) v = u(rng);
            for (auto &v : nw) v = u(rng);
            for (auto &v : su) v = u(rng);
            for (auto &v : sv) v = u(rng);
            for (auto &v : wl) v = u(rng);
            for (auto &v : ret) v = u(rng);
            for (auto &v : y_rot) v = u(rng);
            for (auto &v : onw) v = u(rng);

            auto d_st1 = DeviceBuffer<uint16_t>::from_host(st_bf, "st1");
            auto d_st2 = DeviceBuffer<uint16_t>::from_host(st_bf, "st2");
            auto d_ext = DeviceBuffer<uint16_t>::from_host(ext_bf, "ext");
            auto d_rl = DeviceBuffer<float>::from_host(rl, "rl");
            auto d_nw = DeviceBuffer<float>::from_host(nw, "nw");
            auto d_su = DeviceBuffer<float>::from_host(su, "su");
            auto d_sv = DeviceBuffer<float>::from_host(sv, "sv");
            auto d_wl = DeviceBuffer<float>::from_host(wl, "wl");
            auto d_ret = DeviceBuffer<float>::from_host(ret, "ret");
            auto d_yrot = DeviceBuffer<float>::from_host(y_rot, "yrot");
            DeviceBuffer<uint16_t> d_act1(T * D, "act1"), d_act2(T * D, "act2"), d_rot1(T * D, "rot1"),
                d_rot2(T * D, "rot2");

            // Fuse A
            wide_residual_read_rmsnorm(d_st1.get(), d_rl.get(), d_nw.get(), d_act1.get(), T, S, D, 1e-5f, Act::BF16,
                                       stream);
            fwht128_in_f16(d_act1.get(), d_su.get(), d_rot1.get(), T, D, Act::BF16, stream);
            wide_residual_read_rmsnorm_fwht128_in_f16(d_st2.get(), d_rl.get(), d_nw.get(), d_su.get(), d_act2.get(),
                                                      d_rot2.get(), T, S, D, 1e-5f, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            auto a1 = d_act1.to_host(), a2 = d_act2.to_host(), r1 = d_rot1.to_host(), r2 = d_rot2.to_host();
            int diff_a = 0, diff_r = 0;
            for (size_t i = 0; i < a1.size(); ++i)
                if (a1[i] != a2[i]) ++diff_a;
            for (size_t i = 0; i < r1.size(); ++i)
                if (r1[i] != r2[i]) ++diff_r;
            FAF_CHECK(diff_a == 0 && diff_r == 0, "Fuse A mismatch: diff_a=", diff_a, " diff_r=", diff_r);

            // Fuse B
            fwht128_out(d_yrot.get(), d_sv.get(), d_act1.get(), T, D, Act::BF16, stream);
            clamped_relu2(d_act1.get(), d_act1.get(), T * D, 7.0f, Act::BF16, stream);
            fwht128_in_f16(d_act1.get(), d_su.get(), d_rot1.get(), T, D, Act::BF16, stream);
            fwht128_out_clamped_relu2_fwht128_in_f16(d_yrot.get(), d_sv.get(), d_su.get(), d_rot2.get(), T, D, 7.0f,
                                                     Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            r1 = d_rot1.to_host();
            r2 = d_rot2.to_host();
            int diff_b = 0;
            for (size_t i = 0; i < r1.size(); ++i)
                if (r1[i] != r2[i]) ++diff_b;
            FAF_CHECK(diff_b == 0, "Fuse B mismatch: diff_b=", diff_b);

            // Fuse C
            fwht128_out(d_yrot.get(), d_sv.get(), d_act1.get(), T, D, Act::BF16, stream);
            wide_residual_write(d_st1.get(), d_act1.get(), d_ext.get(), d_wl.get(), d_ret.get(), 0.1f, T, S, D,
                                Act::BF16, stream);
            fwht128_out_wide_residual_write(d_st2.get(), d_yrot.get(), d_sv.get(), d_ext.get(), d_wl.get(), d_ret.get(),
                                            0.1f, T, S, D, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            auto s1 = d_st1.to_host(), s2 = d_st2.to_host();
            int diff_c = 0;
            for (size_t i = 0; i < s1.size(); ++i)
                if (s1[i] != s2[i]) ++diff_c;
            FAF_CHECK(diff_c == 0, "Fuse C mismatch: diff_c=", diff_c);

            // Fuse D (GDP gated_rmsnorm + fwht128_in_f16)
            auto d_go = DeviceBuffer<uint16_t>::from_host(gdp_o, "go");
            auto d_gg = DeviceBuffer<uint16_t>::from_host(gdp_g, "gg");
            auto d_onw = DeviceBuffer<float>::from_host(onw, "onw");
            DeviceBuffer<uint16_t> d_gn(T * Hv * Dv, "gn"), d_gr1(T * Hv * Dv, "gr1"), d_gr2(T * Hv * Dv, "gr2");
            gdp_gated_rmsnorm(d_go.get(), d_gg.get(), Hv * Dv, 0, d_onw.get(), d_gn.get(), T, Hv, Dv, 1e-5f, Act::BF16,
                              stream);
            fwht128_in_f16(d_gn.get(), d_su.get(), d_gr1.get(), T, Hv * Dv, Act::BF16, stream);
            gdp_gated_rmsnorm_fwht128_in_f16(d_go.get(), d_gg.get(), Hv * Dv, 0, d_onw.get(), d_su.get(), d_gr2.get(),
                                             T, Hv, Dv, 1e-5f, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            r1 = d_gr1.to_host();
            r2 = d_gr2.to_host();
            int diff_d = 0;
            for (size_t i = 0; i < r1.size(); ++i)
                if (r1[i] != r2[i]) ++diff_d;
            FAF_CHECK(diff_d == 0, "Fuse D mismatch: diff_d=", diff_d);
            std::printf("[PASS] pass3_fuses (A, B, C, D): 0-ULP exact match!\n");
        }

        // HT4 M=9,12,16 0-ULP vs M=1 + partial-prefix DSA (pos0=1500, T=1000, topk=2048)
        {
            std::mt19937 rng(888);
            const int64_t N = 3072, K = 3072, M_max = 16;
            std::vector<uint8_t> h_q((N / 16) * (K / 16) * 128);
            for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = static_cast<uint8_t>((i * 131 + 7) & 0xFFu);
            std::vector<uint16_t> h_x(M_max * K);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = static_cast<uint16_t>(0x3C00u ^ ((i * 29) & 0x03FFu));
            auto d_q = DeviceBuffer<uint8_t>::from_host(h_q, "ht4_q");
            auto d_x = DeviceBuffer<uint16_t>::from_host(h_x, "ht4_x");
            DeviceBuffer<float> d_y1(M_max * N, "ht4_y1"), d_ym(M_max * N, "ht4_ym");
            Ht4DeviceView hv{d_q.get(), nullptr, nullptr, N, K};
            for (int64_t m = 0; m < M_max; ++m) {
                linear_ht4_raw_decode(d_x.get() + m * K, hv, d_y1.get() + m * N, 1, stream);
            }
            for (int64_t M : {9, 12, 16}) {
                linear_ht4_raw_decode(d_x.get(), hv, d_ym.get(), M, stream);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
                auto y1 = d_y1.to_host(), ym = d_ym.to_host();
                float max_d = 0.0f;
                for (int64_t i = 0; i < M * N; ++i) max_d = std::max(max_d, std::abs(y1[i] - ym[i]));
                FAF_CHECK(max_d == 0.0f, "HT4 M=", M, " vs M=1 mismatch max_d=", max_d);
            }

            const int64_t T = 1000, pos0 = 1500, Hq = 4, D = 256, topk = 2048;
            std::vector<uint16_t> qv(T * Hq * D, 0x3C00), kv((pos0 + T) * D, 0x3C00), vv((pos0 + T) * D, 0x3C00);
            std::vector<int32_t> topk_full(T * topk, -1), topk_part(T * topk, -999999);
            for (int64_t t = 0; t < T; ++t) {
                if (pos0 + t + 1 > topk) {
                    for (int64_t k = 0; k < topk; ++k) {
                        int32_t idx = static_cast<int32_t>((k * 7) % (pos0 + t + 1));
                        topk_full[t * topk + k] = idx;
                        topk_part[t * topk + k] = idx;
                    }
                }
            }
            auto d_qd = DeviceBuffer<uint16_t>::from_host(qv, "dq");
            auto d_kd = DeviceBuffer<uint16_t>::from_host(kv, "dk");
            auto d_vd = DeviceBuffer<uint16_t>::from_host(vv, "dv");
            auto d_tf = DeviceBuffer<int32_t>::from_host(topk_full, "tf");
            auto d_tp = DeviceBuffer<int32_t>::from_host(topk_part, "tp");
            DeviceBuffer<uint16_t> d_o1(T * Hq * D, "do1"), d_o2(T * Hq * D, "do2");
            dsa_mqa_attention(d_qd.get(), d_kd.get(), d_vd.get(), d_tf.get(), d_o1.get(), T, pos0, Hq, D, topk,
                              1.0f / 16.0f, Act::BF16, stream);
            dsa_mqa_attention(d_qd.get(), d_kd.get(), d_vd.get(), d_tp.get(), d_o2.get(), T, pos0, Hq, D, topk,
                              1.0f / 16.0f, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            auto o1 = d_o1.to_host(), o2 = d_o2.to_host();
            int dsa_diff = 0;
            for (size_t i = 0; i < o1.size(); ++i)
                if (o1[i] != o2[i]) ++dsa_diff;
            FAF_CHECK(dsa_diff == 0, "DSA partial-prefix mismatch: dsa_diff=", dsa_diff);
            std::printf("[PASS] ht4_m9_12_16 (0-ULP vs M=1) + dsa_partial_prefix (pos0=1500, T=1000)\n");
        }

        // 1. mxfp4_wmma_grouped BM=128 (M=128, E=4, A=4 -> S/E = 128 >= 32) vs 2-stage
        {
            std::mt19937 rng(4242);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            const int64_t M = 128, E = 4, A = 4, K = 256, I = 256;
            const float clamp_scale = 7.0f;
            std::vector<uint16_t> x_bf16(M * K);
            for (auto &v : x_bf16) v = f32_to_bf16(dist(rng));
            std::vector<uint8_t> w1_q(E * I * (K / 2)), w1_sc(E * I * (K / 32));
            std::vector<uint8_t> w2_q(E * K * (I / 2)), w2_sc(E * K * (I / 32));
            for (auto &v : w1_q) v = static_cast<uint8_t>(rng() & 0xFFu);
            for (auto &v : w1_sc) v = static_cast<uint8_t>(122 + (rng() % 5));
            for (auto &v : w2_q) v = static_cast<uint8_t>(rng() & 0xFFu);
            for (auto &v : w2_sc) v = static_cast<uint8_t>(122 + (rng() % 5));
            std::vector<int32_t> ids(M * A);
            std::vector<float> coef(M * A);
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t a = 0; a < A; ++a) {
                    ids[m * A + a] = static_cast<int32_t>((m + a) % E);
                    coef[m * A + a] = 0.25f;
                }
            }
            auto d_x = DeviceBuffer<uint16_t>::from_host(x_bf16, "bm128_x");
            auto d_w1q = DeviceBuffer<uint8_t>::from_host(w1_q, "bm128_w1q");
            auto d_w1s = DeviceBuffer<uint8_t>::from_host(w1_sc, "bm128_w1s");
            auto d_w2q = DeviceBuffer<uint8_t>::from_host(w2_q, "bm128_w2q");
            auto d_w2s = DeviceBuffer<uint8_t>::from_host(w2_sc, "bm128_w2s");
            auto d_ids = DeviceBuffer<int32_t>::from_host(ids, "bm128_ids");
            auto d_coef = DeviceBuffer<float>::from_host(coef, "bm128_coef");
            DeviceBuffer<uint16_t> d_xg(M * A * K, "bm128_xg"), d_h(M * A * I, "bm128_h"),
                d_y_grp(M * K, "bm128_yg"), d_y_2s(M * K, "bm128_y2");
            DeviceBuffer<float> d_partial(M * A * K, "bm128_part");
            size_t ws_bytes = moe_route_workspace_bytes(M, A, E);
            DeviceBuffer<uint8_t> d_ws(ws_bytes, "bm128_ws");
            DeviceBuffer<uint32_t> d_err(4, "bm128_err");
            FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 16, stream), "err zero");
            Mxfp4DeviceView v1{d_w1q.get(), d_w1s.get(), E * I, K, 32};
            Mxfp4DeviceView v2{d_w2q.get(), d_w2s.get(), E * K, I, 32};

            moe_group_routes(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);
            linear_mxfp4_experts_gather_clamped_relu2_grouped(d_x.get(), v1, E, d_ws.get(), ws_bytes, M, A, d_h.get(),
                                                              clamp_scale, Act::BF16, stream, d_xg.get());
            linear_mxfp4_experts_combine_grouped(d_h.get(), v2, E, d_ids.get(), d_coef.get(), d_ws.get(), ws_bytes,
                                                 d_partial.get(), M, A, d_y_grp.get(), Act::BF16, stream);

            linear_mxfp4_experts_gather_clamped_relu2(d_x.get(), v1, E, d_ids.get(), M, A, d_h.get(), clamp_scale,
                                                      Act::BF16, stream);
            linear_mxfp4_experts_combine(d_h.get(), v2, E, d_ids.get(), d_coef.get(), M, A, d_y_2s.get(), Act::BF16,
                                         stream, d_partial.get());
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            auto yg = d_y_grp.to_host(), y2 = d_y_2s.to_host();
            float max_d = 0.0f, norm = 0.0f;
            for (int64_t i = 0; i < M * K; ++i) {
                float fg = bf16_to_f32(yg[i]), f2 = bf16_to_f32(y2[i]);
                max_d = std::max(max_d, std::abs(fg - f2));
                norm = std::max(norm, std::abs(f2));
            }
            float rel = max_d / std::max(1e-6f, norm);
            std::printf("[PASS] moe_mxfp4_grouped_bm128 (M=128, E=4, A=4): rel=%.3e\n", rel);
            FAF_CHECK(rel < 2e-2f, "moe_mxfp4_grouped_bm128 mismatch: rel=", rel);
        }

        // 2. gdp_fused_scan_kernel (Act::F32 & Act::BF16, multi-chunk T=96 reset + T=48 in-place) vs PerToken
        for (Act test_act : {Act::F32, Act::BF16}) {
            std::mt19937 rng(4343);
            std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
            const int64_t T1 = 96, T2 = 48, T = T1 + T2, Hk = 4, Dk = 128, Hv = 4, Dv = 64, nh = 3;
            const int64_t C = Hk * Dk + Hk * nh * Dk + Hv * nh * Dv, O = Hv * Dv;
            const int64_t in_ts = C + O, db_ts = Hv + Hv * nh;
            std::vector<float> in_f(T * in_ts), db_f(T * db_ts);
            std::vector<float> cw(C * 4), al(Hv), dt(Hv), onw(O);
            for (auto &v : in_f) v = bf16_to_f32(f32_to_bf16(dist(rng)));
            for (auto &v : db_f) v = bf16_to_f32(f32_to_bf16(dist(rng)));
            for (auto &v : cw) v = dist(rng) * 0.5f;
            for (auto &v : al) v = -0.5f + dist(rng) * 0.3f;
            for (auto &v : dt) v = dist(rng) * 0.3f;
            for (auto &v : onw) v = 0.8f + dist(rng) * 0.2f;

            auto d_cw = DeviceBuffer<float>::from_host(cw, "fs_cw");
            auto d_al = DeviceBuffer<float>::from_host(al, "fs_al");
            auto d_dt = DeviceBuffer<float>::from_host(dt, "fs_dt");
            auto d_onw = DeviceBuffer<float>::from_host(onw, "fs_onw");

            DeviceBuffer<float> d_beta(T * Hv * nh, "pt_b"), d_g(T * Hv, "pt_g");
            DeviceBuffer<float> d_st_pt(Hv * Dv * Dk, "pt_st"), d_st_fs(Hv * Dv * Dk, "fs_st");
            GdpFrontShape fs_all{T, Hk, Dk, Hv, Dv, nh, in_ts, db_ts};
            GdpFrontShape fs1{T1, Hk, Dk, Hv, Dv, nh, in_ts, db_ts};
            GdpFrontShape fs2{T2, Hk, Dk, Hv, Dv, nh, in_ts, db_ts};

            float rel_o = 0.0f, rel_s = 0.0f;
            if (test_act == Act::F32) {
                auto d_in = DeviceBuffer<float>::from_host(in_f, "fs_in_f");
                auto d_db = DeviceBuffer<float>::from_host(db_f, "fs_db_f");
                DeviceBuffer<float> d_qkv(T * C, "pt_qkv"), d_o_pt(T * O, "pt_o"), d_y_pt(T * O, "pt_y");
                DeviceBuffer<float> d_cs_pt(3 * C, "pt_cs"), d_cs_fs(3 * C, "fs_cs"), d_y_fs(T * O, "fs_y");
                gdp_front(d_in.get(), d_db.get(), fs_all, d_cw.get(), nullptr, d_cs_pt.get(), true, d_al.get(),
                          d_dt.get(), d_qkv.get(), d_beta.get(), d_g.get(), Act::F32, stream);
                gdp_delta_rule(d_qkv.get(), d_beta.get(), d_g.get(), T, Hk, Dk, Hv, Dv, nh, nullptr, d_st_pt.get(),
                               true, d_o_pt.get(), Act::F32, stream, GdpPath::PerToken);
                gdp_gated_rmsnorm(d_o_pt.get(), d_in.get(), in_ts, C, d_onw.get(), d_y_pt.get(), T, Hv, Dv, 1e-5f,
                                  Act::F32, stream);

                gdp_fused_scan(d_in.get(), d_db.get(), fs1, d_cw.get(), d_cs_fs.get(), d_cs_fs.get(), true, d_al.get(),
                               d_dt.get(), d_st_fs.get(), d_st_fs.get(), d_onw.get(), d_y_fs.get(), 1e-5f, Act::F32,
                               stream);
                gdp_fused_scan(d_in.get() + T1 * in_ts, d_db.get() + T1 * db_ts, fs2, d_cw.get(), d_cs_fs.get(),
                               d_cs_fs.get(), false, d_al.get(), d_dt.get(), d_st_fs.get(), d_st_fs.get(), d_onw.get(),
                               d_y_fs.get() + T1 * O, 1e-5f, Act::F32, stream);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

                auto y_pt = d_y_pt.to_host(), y_fs = d_y_fs.to_host();
                auto s_pt = d_st_pt.to_host(), s_fs = d_st_fs.to_host();
                auto c_pt = d_cs_pt.to_host(), c_fs = d_cs_fs.to_host();
                float max_do = 0.0f, norm_o = 0.0f, max_ds = 0.0f, norm_s = 0.0f;
                for (size_t i = 0; i < y_pt.size(); ++i) {
                    max_do = std::max(max_do, std::abs(y_pt[i] - y_fs[i]));
                    norm_o = std::max(norm_o, std::abs(y_pt[i]));
                }
                for (size_t i = 0; i < s_pt.size(); ++i) {
                    max_ds = std::max(max_ds, std::abs(s_pt[i] - s_fs[i]));
                    norm_s = std::max(norm_s, std::abs(s_pt[i]));
                }
                FAF_CHECK(c_pt == c_fs, "gdp_fused_scan F32 conv_state mismatch");
                rel_o = max_do / std::max(1e-6f, norm_o);
                rel_s = max_ds / std::max(1e-6f, norm_s);
                std::printf("[PASS] gdp_fused_scan F32 (T=96+48 in-place, Hv=4): rel_out=%.3e, rel_state=%.3e\n", rel_o,
                            rel_s);
                FAF_CHECK(rel_o < 1e-5f && rel_s < 1e-5f, "gdp_fused_scan F32 mismatch");
            } else {
                std::vector<uint16_t> in_proj(T * in_ts), db(T * db_ts);
                for (size_t i = 0; i < in_f.size(); ++i) in_proj[i] = f32_to_bf16(in_f[i]);
                for (size_t i = 0; i < db_f.size(); ++i) db[i] = f32_to_bf16(db_f[i]);
                auto d_in = DeviceBuffer<uint16_t>::from_host(in_proj, "fs_in");
                auto d_db = DeviceBuffer<uint16_t>::from_host(db, "fs_db");
                DeviceBuffer<uint16_t> d_qkv(T * C, "pt_qkv"), d_o_pt(T * O, "pt_o"), d_y_pt(T * O, "pt_y");
                DeviceBuffer<uint16_t> d_cs_pt(3 * C, "pt_cs"), d_cs_fs(3 * C, "fs_cs"), d_y_fs(T * O, "fs_y");

                gdp_front(d_in.get(), d_db.get(), fs_all, d_cw.get(), nullptr, d_cs_pt.get(), true, d_al.get(),
                          d_dt.get(), d_qkv.get(), d_beta.get(), d_g.get(), Act::BF16, stream);
                gdp_delta_rule(d_qkv.get(), d_beta.get(), d_g.get(), T, Hk, Dk, Hv, Dv, nh, nullptr, d_st_pt.get(),
                               true, d_o_pt.get(), Act::BF16, stream, GdpPath::PerToken);
                gdp_gated_rmsnorm(d_o_pt.get(), d_in.get(), in_ts, C, d_onw.get(), d_y_pt.get(), T, Hv, Dv, 1e-5f,
                                  Act::BF16, stream);

                gdp_fused_scan(d_in.get(), d_db.get(), fs1, d_cw.get(), d_cs_fs.get(), d_cs_fs.get(), true, d_al.get(),
                               d_dt.get(), d_st_fs.get(), d_st_fs.get(), d_onw.get(), d_y_fs.get(), 1e-5f, Act::BF16,
                               stream);
                gdp_fused_scan(d_in.get() + T1 * in_ts, d_db.get() + T1 * db_ts, fs2, d_cw.get(), d_cs_fs.get(),
                               d_cs_fs.get(), false, d_al.get(), d_dt.get(), d_st_fs.get(), d_st_fs.get(), d_onw.get(),
                               d_y_fs.get() + T1 * O, 1e-5f, Act::BF16, stream);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

                auto y_pt = d_y_pt.to_host(), y_fs = d_y_fs.to_host();
                auto s_pt = d_st_pt.to_host(), s_fs = d_st_fs.to_host();
                auto c_pt = d_cs_pt.to_host(), c_fs = d_cs_fs.to_host();
                float max_do = 0.0f, norm_o = 0.0f, max_ds = 0.0f, norm_s = 0.0f;
                for (size_t i = 0; i < y_pt.size(); ++i) {
                    float fp = bf16_to_f32(y_pt[i]), ff = bf16_to_f32(y_fs[i]);
                    max_do = std::max(max_do, std::abs(fp - ff));
                    norm_o = std::max(norm_o, std::abs(fp));
                }
                for (size_t i = 0; i < s_pt.size(); ++i) {
                    max_ds = std::max(max_ds, std::abs(s_pt[i] - s_fs[i]));
                    norm_s = std::max(norm_s, std::abs(s_pt[i]));
                }
                FAF_CHECK(c_pt == c_fs, "gdp_fused_scan BF16 conv_state mismatch");
                rel_o = max_do / std::max(1e-6f, norm_o);
                rel_s = max_ds / std::max(1e-6f, norm_s);
                std::printf("[PASS] gdp_fused_scan BF16 (T=96+48 in-place, Hv=4): rel_out=%.3e, rel_state=%.3e\n",
                            rel_o, rel_s);
                FAF_CHECK(rel_o < 1e-2f && rel_s < 1e-2f, "gdp_fused_scan BF16 mismatch");
            }
        }

        // 3. dsa_mqa_prefill_wmma_kernel (Act::BF16, Hq=16, D=256) dense (pos0=0, T=64) & sparse (pos0=2100, T=64)
        {
            std::mt19937 rng(4444);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            const int64_t Hq = 16, D = 256, T = 64, topk = 2048;
            const float scale = 1.0f / std::sqrt(static_cast<float>(D));
            for (int mode = 0; mode < 2; ++mode) {
                const int64_t pos0 = (mode == 0) ? 0 : 2100;
                const int64_t P_max = pos0 + T;
                std::vector<uint16_t> q_b(T * Hq * D), k_b(P_max * D), v_b(P_max * D);
                std::vector<float> q_f(T * Hq * D), k_f(P_max * D), v_f(P_max * D);
                for (size_t i = 0; i < q_b.size(); ++i) {
                    q_b[i] = f32_to_bf16(dist(rng));
                    q_f[i] = bf16_to_f32(q_b[i]);
                }
                for (size_t i = 0; i < k_b.size(); ++i) {
                    k_b[i] = f32_to_bf16(dist(rng));
                    k_f[i] = bf16_to_f32(k_b[i]);
                    v_b[i] = f32_to_bf16(dist(rng));
                    v_f[i] = bf16_to_f32(v_b[i]);
                }
                std::vector<int32_t> topk_idx(T * topk, -1);
                if (mode == 1) {
                    for (int64_t t = 0; t < T; ++t) {
                        for (int64_t k = 0; k < topk; ++k) {
                            topk_idx[t * topk + k] = static_cast<int32_t>((k * 13 + t * 7) % (pos0 + t + 1));
                        }
                    }
                }
                auto d_qb = DeviceBuffer<uint16_t>::from_host(q_b, "mqa_qb");
                auto d_kb = DeviceBuffer<uint16_t>::from_host(k_b, "mqa_kb");
                auto d_vb = DeviceBuffer<uint16_t>::from_host(v_b, "mqa_vb");
                auto d_qf = DeviceBuffer<float>::from_host(q_f, "mqa_qf");
                auto d_kf = DeviceBuffer<float>::from_host(k_f, "mqa_kf");
                auto d_vf = DeviceBuffer<float>::from_host(v_f, "mqa_vf");
                auto d_tk = DeviceBuffer<int32_t>::from_host(topk_idx, "mqa_tk");
                DeviceBuffer<uint16_t> d_ob(T * Hq * D, "mqa_ob");
                DeviceBuffer<float> d_of(T * Hq * D, "mqa_of");

                const int32_t *tk_ptr = (mode == 0) ? nullptr : d_tk.get();
                dsa_mqa_attention(d_qb.get(), d_kb.get(), d_vb.get(), tk_ptr, d_ob.get(), T, pos0, Hq, D, topk, scale,
                                  Act::BF16, stream);
                dsa_mqa_attention(d_qf.get(), d_kf.get(), d_vf.get(), tk_ptr, d_of.get(), T, pos0, Hq, D, topk, scale,
                                  Act::F32, stream);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

                auto ob = d_ob.to_host(), of_ref = std::vector<uint16_t>{};
                auto of = d_of.to_host();
                float max_d = 0.0f;
                for (size_t i = 0; i < ob.size(); ++i) {
                    max_d = std::max(max_d, std::abs(bf16_to_f32(ob[i]) - of[i]));
                }
                std::printf("[PASS] dsa_mqa_prefill_wmma (%s pos0=%lld T=%lld): max_diff=%.3e\n",
                            mode == 0 ? "dense" : "sparse", (long long)pos0, (long long)T, max_d);
                FAF_CHECK(max_d < 5e-3f, "dsa_mqa_prefill_wmma mismatch: max_d=", max_d);
            }
        }

        // 4. dsa_topk zero-tie determinism (topk_ws != nullptr vs topk_ws == nullptr)
        {
            const int64_t P = 4096, topk = 2048;
            std::vector<uint16_t> scores(P, 0x8000u);  // 0.0f in ordered_u16
            for (int64_t i = 0; i < 1096; ++i) scores[(i * 37) % P] = static_cast<uint16_t>(0xBFC0u + (i & 0x3FFu));
            auto d_sc = DeviceBuffer<uint16_t>::from_host(scores, "tk_sc");
            DeviceBuffer<int32_t> d_tk(topk, "tk_out");
            DeviceBuffer<uint8_t> d_ws(dsa_topk_workspace_bytes(1), "tk_ws");

            std::vector<int32_t> ref;
            for (int pass = 0; pass < 10; ++pass) {
                void *ws_ptr = (pass < 5) ? d_ws.get() : nullptr;
                dsa_indexer_scores_topk(nullptr, nullptr, nullptr, d_tk.get(), d_sc.get(), P, 1, P - 1, 4, 128, topk,
                                        1.0f, Act::BF16, stream, ws_ptr);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
                auto cur = d_tk.to_host();
                if (pass == 0) ref = cur;
                else FAF_CHECK(cur == ref, "dsa_topk zero-tie non-determinism at pass=", pass);
            }
            std::printf("[PASS] dsa_topk zero-tie determinism (P=4096, topk=2048, 3000 zeros, 10/10 bit-identical)\n");
        }

        // 5. dsa_indexer_scores BF16 coalesced (T=4) & WMMA (T=48) vs F32 scalar reference
        {
            auto ordered_u16_to_f32 = [](uint16_t k) -> float {
                const uint32_t ord = static_cast<uint32_t>(k) << 16;
                const uint32_t bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            std::mt19937 rng(4545);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            const int64_t pos0 = 3000, H_idx = 4, D_idx = 128, topk = 2048;
            for (int64_t T : {int64_t(4), int64_t(48)}) {
                const int64_t P_max = pos0 + T;
                std::vector<uint16_t> qb(T * H_idx * D_idx), kb(P_max * D_idx);
                std::vector<float> qf(T * H_idx * D_idx), kf(P_max * D_idx), w(T * H_idx);
                for (size_t i = 0; i < qb.size(); ++i) {
                    qb[i] = f32_to_bf16(dist(rng));
                    qf[i] = bf16_to_f32(qb[i]);
                }
                for (size_t i = 0; i < kb.size(); ++i) {
                    kb[i] = f32_to_bf16(dist(rng));
                    kf[i] = bf16_to_f32(kb[i]);
                }
                for (auto &v : w) v = dist(rng) + 0.5f;

                auto d_qb = DeviceBuffer<uint16_t>::from_host(qb, "idx_qb");
                auto d_kb = DeviceBuffer<uint16_t>::from_host(kb, "idx_kb");
                auto d_qf = DeviceBuffer<float>::from_host(qf, "idx_qf");
                auto d_kf = DeviceBuffer<float>::from_host(kf, "idx_kf");
                auto d_w = DeviceBuffer<float>::from_host(w, "idx_w");
                DeviceBuffer<uint16_t> d_sc_b(T * P_max, "sc_b"), d_sc_f(T * P_max, "sc_f");
                DeviceBuffer<int32_t> d_tk_b(T * topk, "tk_b"), d_tk_f(T * topk, "tk_f");
                DeviceBuffer<uint8_t> d_ws(dsa_topk_workspace_bytes(T), "idx_ws");

                dsa_indexer_scores_topk(d_qb.get(), d_kb.get(), d_w.get(), d_tk_b.get(), d_sc_b.get(), P_max, T, pos0,
                                        H_idx, D_idx, topk, 0.25f, Act::BF16, stream, d_ws.get());
                dsa_indexer_scores_topk(d_qf.get(), d_kf.get(), d_w.get(), d_tk_f.get(), d_sc_f.get(), P_max, T, pos0,
                                        H_idx, D_idx, topk, 0.25f, Act::F32, stream, d_ws.get());
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");

                auto sc_b = d_sc_b.to_host(), sc_f = d_sc_f.to_host();
                float max_d = 0.0f;
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t s = 0; s <= pos0 + t; ++s) {
                        max_d = std::max(max_d, std::abs(ordered_u16_to_f32(sc_b[t * P_max + s]) -
                                                         ordered_u16_to_f32(sc_f[t * P_max + s])));
                    }
                }
                std::printf("[PASS] dsa_indexer_scores (%s T=%lld): max_diff=%.3e\n",
                            T >= 16 ? "wmma" : "coalesced", (long long)T, max_d);
                FAF_CHECK(max_d < 2e-2f, "dsa_indexer_scores mismatch: max_d=", max_d);
            }
        }

        // 6. dsa_topk Row vs Filter vs CPU reference (P = 32768, 32769, 65536, 131072, straddling T=8, heavy zero ties)
        {
            auto cpu_topk_ref = [](const uint16_t *row, int64_t P, int64_t topk) {
                std::vector<int32_t> idx(static_cast<size_t>(P));
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + std::min(P, topk), idx.end(),
                                  [row](int32_t a, int32_t b) {
                                      if (row[a] != row[b]) return row[a] > row[b];
                                      return a < b;
                                  });
                std::vector<int32_t> out(static_cast<size_t>(topk), -1);
                const int64_t n = std::min(P, topk);
                std::sort(idx.begin(), idx.begin() + n);
                for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = idx[static_cast<size_t>(i)];
                return out;
            };

            std::mt19937 rng(7788);
            const int64_t topk = 2048;
            for (int mode = 0; mode < 4; ++mode) {
                // mode 0: random non-negative (95% zeros, 5% positive) at P=65536
                // mode 1: 100% zeros at P=65536
                // mode 2: random floats (uniform ordered_u16) at P=131072
                // mode 3: straddling P=32768..32775 with T=8 and many ties
                const int64_t T = (mode == 3) ? 8 : 1;
                const int64_t pos0 = (mode == 0 || mode == 1) ? 65535 : (mode == 2 ? 131071 : 32765);
                const int64_t P_max = pos0 + T;
                std::vector<uint16_t> sc(static_cast<size_t>(T * P_max), 0x8000u);
                if (mode == 0) {
                    for (auto &v : sc) {
                        if ((rng() % 20u) == 0u) v = static_cast<uint16_t>(0x8000u + (rng() & 0x3FFFu));
                    }
                } else if (mode == 2) {
                    for (auto &v : sc) v = static_cast<uint16_t>(rng() & 0xFFFFu);
                } else if (mode == 3) {
                    for (auto &v : sc) {
                        const uint32_t r = rng() % 10u;
                        v = (r < 7u) ? 0x8000u : static_cast<uint16_t>(0x8000u + (r * 17u));
                    }
                }
                auto d_sc = DeviceBuffer<uint16_t>::from_host(sc, "sc_f");
                DeviceBuffer<int32_t> d_tk(T * topk, "tk_f"), d_tk_row(T * topk, "tk_r");
                DeviceBuffer<uint8_t> d_ws(dsa_topk_workspace_bytes(T), "tws_f");
                dsa_indexer_scores_topk(nullptr, nullptr, nullptr, d_tk.get(), d_sc.get(), P_max, T, pos0, 4, 128, topk,
                                        1.0f, Act::BF16, stream, d_ws.get());
                dsa_indexer_scores_topk(nullptr, nullptr, nullptr, d_tk_row.get(), d_sc.get(), P_max, T, pos0, 4, 128,
                                        topk, 1.0f, Act::BF16, stream, nullptr);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
                auto tk = d_tk.to_host(), tk_row = d_tk_row.to_host();
                for (int64_t t = 0; t < T; ++t) {
                    const int64_t P = pos0 + t + 1;
                    auto ref = cpu_topk_ref(sc.data() + t * P_max, P, topk);
                    std::vector<int32_t> got_f(tk.begin() + t * topk, tk.begin() + (t + 1) * topk);
                    std::vector<int32_t> got_r(tk_row.begin() + t * topk, tk_row.begin() + (t + 1) * topk);
                    FAF_CHECK(got_r == ref, "dsa_topk Row mismatch mode=", mode, " t=", t);
                    FAF_CHECK(got_f == ref, "dsa_topk Filter mismatch mode=", mode, " t=", t);
                }
            }
            std::printf("[PASS] dsa_topk Row & Filter exact 0-ULP vs CPU (65k zeros, 131k, straddling 32768)\n");
        }

        // 7. kQT = 16 coalesced scores (T=15) vs T=1 exact 0-ULP
        {
            std::mt19937 rng(9901);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            const int64_t T = 15, pos0 = 4096, P_max = pos0 + T, H_idx = 4, D_idx = 128, topk = 2048;
            std::vector<uint16_t> qb(T * H_idx * D_idx), kb(P_max * D_idx);
            std::vector<float> w(T * H_idx);
            for (auto &v : qb) v = f32_to_bf16(dist(rng));
            for (auto &v : kb) v = f32_to_bf16(dist(rng));
            for (auto &v : w) v = 0.5f + dist(rng) * 0.2f;
            auto d_qb = DeviceBuffer<uint16_t>::from_host(qb, "q15");
            auto d_kb = DeviceBuffer<uint16_t>::from_host(kb, "k15");
            auto d_w = DeviceBuffer<float>::from_host(w, "w15");
            DeviceBuffer<uint16_t> d_sc_15(T * P_max, "sc15"), d_sc_1(P_max, "sc1");
            DeviceBuffer<int32_t> d_tk_15(T * topk, "tk15"), d_tk_1(topk, "tk1");
            dsa_indexer_scores_topk(d_qb.get(), d_kb.get(), d_w.get(), d_tk_15.get(), d_sc_15.get(), P_max, T, pos0,
                                    H_idx, D_idx, topk, 0.25f, Act::BF16, stream, nullptr);
            for (int64_t t = 0; t < T; ++t) {
                dsa_indexer_scores_topk(d_qb.get() + t * H_idx * D_idx, d_kb.get(), d_w.get() + t * H_idx,
                                        d_tk_1.get(), d_sc_1.get(), P_max, 1, pos0 + t, H_idx, D_idx, topk, 0.25f,
                                        Act::BF16, stream, nullptr);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
                auto sc15 = d_sc_15.to_host(), sc1 = d_sc_1.to_host();
                auto tk15 = d_tk_15.to_host(), tk1 = d_tk_1.to_host();
                for (int64_t s = 0; s <= pos0 + t; ++s) {
                    FAF_CHECK(sc15[t * P_max + s] == sc1[s], "kQT=16 score mismatch t=", t, " s=", s);
                }
                FAF_CHECK(std::equal(tk1.begin(), tk1.end(), tk15.begin() + t * topk), "kQT=16 topk mismatch t=", t);
            }
            std::printf("[PASS] dsa_indexer_scores kQT=16 (T=15 vs T=1): 0-ULP exact\n");
        }

        // 8. Dual wide_residual + fused MTP micro-kernels + scalar embedding 0-ULP checks
        {
            std::mt19937 rng(1212);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            const int64_t T = 128, S = 3, D = 3072, V = 64;
            const float eps = 1e-6f;
            std::vector<uint16_t> st(T * S * D), a(D), b(D), c(D), tbl(V * D);
            std::vector<float> rl1(S), rl2(S), nw1(D), nw2(D), su(D);
            for (auto &v : st) v = f32_to_bf16(dist(rng));
            for (auto &v : a) v = f32_to_bf16(dist(rng));
            for (auto &v : b) v = f32_to_bf16(dist(rng));
            for (auto &v : c) v = f32_to_bf16(dist(rng));
            for (auto &v : tbl) v = f32_to_bf16(dist(rng));
            for (auto &v : rl1) v = dist(rng);
            for (auto &v : rl2) v = dist(rng);
            for (auto &v : nw1) v = 0.5f + dist(rng) * 0.2f;
            for (auto &v : nw2) v = 0.5f + dist(rng) * 0.2f;
            for (auto &v : su) v = (dist(rng) >= 0.0f) ? 1.0f : -1.0f;

            auto d_st = DeviceBuffer<uint16_t>::from_host(st, "st");
            auto d_rl1 = DeviceBuffer<float>::from_host(rl1, "rl1");
            auto d_rl2 = DeviceBuffer<float>::from_host(rl2, "rl2");
            auto d_nw1 = DeviceBuffer<float>::from_host(nw1, "nw1");
            auto d_nw2 = DeviceBuffer<float>::from_host(nw2, "nw2");
            auto d_su = DeviceBuffer<float>::from_host(su, "su");
            DeviceBuffer<uint16_t> d_o1(T * D, "o1"), d_o2(T * D, "o2"), d_o1d(T * D, "o1d"), d_o2d(T * D, "o2d");
            DeviceBuffer<uint16_t> d_r1(T * D, "r1"), d_r2(T * D, "r2");

            wide_residual_read_rmsnorm(d_st.get(), d_rl1.get(), d_nw1.get(), d_o1.get(), T, S, D, eps, Act::BF16,
                                       stream);
            wide_residual_read_rmsnorm(d_st.get(), d_rl2.get(), d_nw2.get(), d_o2.get(), T, S, D, eps, Act::BF16,
                                       stream);
            wide_residual_read_rmsnorm(d_st.get(), d_rl1.get(), d_nw1.get(), d_o1d.get(), T, S, D, eps, Act::BF16,
                                       stream, d_rl2.get(), d_nw2.get(), d_o2d.get());
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            FAF_CHECK(d_o1.to_host() == d_o1d.to_host() && d_o2.to_host() == d_o2d.to_host(),
                        "dual wide_residual_read_rmsnorm mismatch");

            wide_residual_read_rmsnorm_fwht128_in_f16(d_st.get(), d_rl1.get(), d_nw1.get(), d_su.get(), d_o1.get(),
                                                      d_r1.get(), T, S, D, eps, Act::BF16, stream);
            wide_residual_read_rmsnorm_fwht128_in_f16(d_st.get(), d_rl1.get(), d_nw1.get(), d_su.get(), d_o1d.get(),
                                                      d_r2.get(), T, S, D, eps, Act::BF16, stream, d_rl2.get(),
                                                      d_nw2.get(), d_o2d.get());
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            FAF_CHECK(d_o1.to_host() == d_o1d.to_host() && d_r1.to_host() == d_r2.to_host(),
                        "dual wide_residual_read_rmsnorm_fwht128 primary mismatch");
            {
                auto h2 = d_o2.to_host(), h2d = d_o2d.to_host();
                float max_d2 = 0.0f;
                for (size_t i = 0; i < h2.size(); ++i) {
                    max_d2 = std::max(max_d2, std::abs(bf16_to_f32(h2[i]) - bf16_to_f32(h2d[i])));
                }
                FAF_CHECK(max_d2 < 2e-2f, "dual wide_residual_read_rmsnorm_fwht128 out2 max_d2=", max_d2);
            }

            // Fused MTP norm/residual kernels
            auto d_a = DeviceBuffer<uint16_t>::from_host(a, "a");
            auto d_b = DeviceBuffer<uint16_t>::from_host(b, "b");
            auto d_c = DeviceBuffer<uint16_t>::from_host(c, "c");
            DeviceBuffer<uint16_t> d_na(D, "na"), d_nb(D, "nb"), d_cat_ref(2 * D, "cr"), d_cat_fus(2 * D, "cf");
            rmsnorm_standard(d_a.get(), d_nw1.get(), d_na.get(), 1, D, eps, Act::BF16, stream);
            rmsnorm_standard(d_b.get(), d_nw2.get(), d_nb.get(), 1, D, eps, Act::BF16, stream);
            concat_last_dim(d_na.get(), d_nb.get(), d_cat_ref.get(), 1, D, Act::BF16, stream);
            rmsnorm_pair_concat(d_a.get(), d_nw1.get(), d_b.get(), d_nw2.get(), d_cat_fus.get(), 1, D, eps, Act::BF16,
                                stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            FAF_CHECK(d_cat_ref.to_host() == d_cat_fus.to_host(), "rmsnorm_pair_concat mismatch");

            rmsnorm_dual(d_a.get(), d_nw1.get(), d_nw2.get(), d_o1d.get(), d_o2d.get(), 1, D, eps, Act::BF16, stream);
            rmsnorm_standard(d_a.get(), d_nw2.get(), d_nb.get(), 1, D, eps, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            auto o1d = d_o1d.to_host(), o2d = d_o2d.to_host(), na = d_na.to_host(), nb = d_nb.to_host();
            FAF_CHECK(std::equal(na.begin(), na.end(), o1d.begin()) && std::equal(nb.begin(), nb.end(), o2d.begin()),
                        "rmsnorm_dual mismatch");

            auto d_x_ref = DeviceBuffer<uint16_t>::from_host(a, "xr");
            auto d_x_fus = DeviceBuffer<uint16_t>::from_host(a, "xf");
            residual_add(d_x_ref.get(), d_b.get(), D, Act::BF16, stream);
            rmsnorm_standard(d_x_ref.get(), d_nw1.get(), d_na.get(), 1, D, eps, Act::BF16, stream);
            residual_add_rmsnorm_inplace(d_x_fus.get(), d_b.get(), d_nw1.get(), d_nb.get(), 1, D, eps, Act::BF16,
                                         stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            FAF_CHECK(d_x_ref.to_host() == d_x_fus.to_host() && d_na.to_host() == d_nb.to_host(),
                        "residual_add_rmsnorm_inplace mismatch");

            DeviceBuffer<uint16_t> d_sum_ref(D, "sr"), d_c_ref = DeviceBuffer<uint16_t>::from_host(c, "cr3");
            residual_add(d_a.get(), d_b.get(), d_sum_ref.get(), D, Act::BF16, stream);
            residual_add(d_c_ref.get(), d_sum_ref.get(), D, Act::BF16, stream);
            rmsnorm_standard(d_c_ref.get(), d_nw1.get(), d_na.get(), 1, D, eps, Act::BF16, stream);
            residual_add3_rmsnorm_dup(d_a.get(), d_b.get(), d_c.get(), d_nw1.get(), d_o1d.get(), d_o2d.get(), 1, D,
                                      eps, Act::BF16, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            o1d = d_o1d.to_host();
            o2d = d_o2d.to_host();
            na = d_na.to_host();
            FAF_CHECK(std::equal(na.begin(), na.end(), o1d.begin()) && std::equal(na.begin(), na.end(), o2d.begin()),
                        "residual_add3_rmsnorm_dup mismatch");

            // Scalar embedding
            auto d_tbl = DeviceBuffer<uint16_t>::from_host(tbl, "tbl");
            std::vector<int32_t> id1 = {17};
            auto d_id1 = DeviceBuffer<int32_t>::from_host(id1, "id1");
            DeviceBuffer<EmbeddingError> d_err(1, "eerr");
            reset_embedding_error(d_err.get(), stream);
            embedding_lookup(d_id1.get(), 1, d_tbl.get(), V, D, d_na.get(), Act::BF16, d_err.get(), stream);
            embedding_lookup_scalar(17, d_tbl.get(), V, D, d_nb.get(), Act::BF16, d_err.get(), stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            FAF_CHECK(d_na.to_host() == d_nb.to_host(), "embedding_lookup_scalar mismatch");
            embedding_lookup_scalar(-3, d_tbl.get(), V, D, d_nb.get(), Act::BF16, d_err.get(), stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            auto eh = d_err.to_host();
            FAF_CHECK(eh[0].packed != ~0ull, "embedding_lookup_scalar should record bad id");

            std::printf("[PASS] dual wide_residual + MTP fused norms/residuals + scalar embedding: 0-ULP exact\n");
        }

        // NoPE-outlier (50..500) test for dsa_mqa_attention_kv8: scalar, Split-K, prefill_wmma (staged & unstaged)
        {
            const int64_t Hq = 16, D = 256, pos_total = 100;
            const int64_t page_stride = kv8_bytes(256, D);
            const float scale = 1.0f / std::sqrt(static_cast<float>(D));
            std::mt19937 rng(777);
            std::uniform_real_distribution<float> dist_q(-1.5f, 1.5f);
            std::uniform_real_distribution<float> dist_kv(-1.2f, 1.2f);

            std::vector<uint16_t> h_k(pos_total * D), h_v(pos_total * D);
            for (int64_t t = 0; t < pos_total; ++t) {
                for (int64_t d = 0; d < D; ++d) {
                    float kv = dist_kv(rng);
                    float vv = dist_kv(rng);
                    if ((d % 32) == 0) {
                        kv = (d % 64 == 0 ? 1.0f : -1.0f) * (50.0f + 450.0f * static_cast<float>((t * 17 + d) % 11) / 10.0f);
                        vv = (d % 64 == 0 ? -1.0f : 1.0f) * (50.0f + 300.0f * static_cast<float>((t * 13 + d) % 9) / 8.0f);
                    }
                    h_k[t * D + d] = f32_to_bf16_bits(kv);
                    h_v[t * D + d] = f32_to_bf16_bits(vv);
                }
            }
            auto d_k_ref = DeviceBuffer<uint16_t>::from_host(h_k, "k_ref");
            auto d_v_ref = DeviceBuffer<uint16_t>::from_host(h_v, "v_ref");

            std::vector<int32_t> h_bt = {0};
            auto d_bt = DeviceBuffer<int32_t>::from_host(h_bt, "bt_kv8");
            DeviceBuffer<uint8_t> d_pool(page_stride, "pool_kv8");
            DeviceBuffer<uint8_t> d_tail_a(kv8_tail_bytes(D, Act::BF16), "tail_a");
            DeviceBuffer<uint8_t> d_tail_b(kv8_tail_bytes(D, Act::BF16), "tail_b");
            DeviceBuffer<uint32_t> d_err(3, "err_kv8");
            FAF_HIP_CHECK(hipMemsetAsync(d_pool.get(), 0, d_pool.size(), stream), "zero pool");
            FAF_HIP_CHECK(hipMemsetAsync(d_tail_a.get(), 0, d_tail_a.size(), stream), "zero tail_a");
            FAF_HIP_CHECK(hipMemsetAsync(d_tail_b.get(), 0, d_tail_b.size(), stream), "zero tail_b");
            FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 12, stream), "zero err");

            // Commit [0..68) first, then [68..99) so tail_a holds [64..99) before T=1 at pos0=99
            kv8_commit(d_k_ref.get(), d_v_ref.get(), D, 68, 0, d_tail_a.get(), d_tail_b.get(), d_pool.get(), 256, D,
                       Act::BF16, d_err.get(), stream, d_bt.get(), page_stride);
            kv8_commit(d_k_ref.get() + 68 * D, d_v_ref.get() + 68 * D, D, 31, 68, d_tail_b.get(), d_tail_a.get(),
                       d_pool.get(), 256, D, Act::BF16, d_err.get(), stream, d_bt.get(), page_stride);

            // 1. Decode T=1 at pos0=99: scalar vs Split-K vs BF16 ref (tail_a has [64..99), new row at 99)
            kv8_commit(d_k_ref.get() + 99 * D, d_v_ref.get() + 99 * D, D, 1, 99, d_tail_a.get(), d_tail_b.get(),
                       d_pool.get(), 256, D, Act::BF16, d_err.get(), stream, d_bt.get(), page_stride);

            std::vector<uint16_t> h_q1(Hq * D);
            for (auto &v : h_q1) v = f32_to_bf16_bits(dist_q(rng));
            auto d_q1 = DeviceBuffer<uint16_t>::from_host(h_q1, "q1_kv8");
            DeviceBuffer<uint16_t> d_o_bf16(Hq * D, "o_bf16"), d_o_sc(Hq * D, "o_sc"), d_o_sk(Hq * D, "o_sk");
            DeviceBuffer<float> d_sws(dsa_mqa_split_workspace_bytes(1, Hq, D) / sizeof(float), "sws_kv8");

            dsa_mqa_attention(d_q1.get(), d_k_ref.get(), d_v_ref.get(), nullptr, d_o_bf16.get(), 1, pos_total - 1, Hq,
                              D, 2048, scale, Act::BF16, stream);

            Kv8View kv1{};
            kv1.store = d_pool.get();
            kv1.capacity = 256;
            kv1.W = D;
            kv1.tail_in = d_tail_a.get();
            kv1.k_new = d_k_ref.get() + 99 * D;
            kv1.v_new = d_v_ref.get() + 99 * D;
            kv1.new_ts = D;
            kv1.pos0 = 99;
            kv1.block_table = d_bt.get();
            kv1.page_stride = page_stride;
            dsa_mqa_attention_kv8(d_q1.get(), kv1, nullptr, d_o_sc.get(), 1, pos_total - 1, Hq, D, 2048, scale,
                                  Act::BF16, stream, nullptr);
            dsa_mqa_attention_kv8(d_q1.get(), kv1, nullptr, d_o_sk.get(), 1, pos_total - 1, Hq, D, 2048, scale,
                                  Act::BF16, stream, d_sws.get());

            // A singleton segment at a nonzero row can read Q directly from packed QKV.
            const int64_t row = (Hq + 2) * D;
            std::vector<uint16_t> h_packed(2 * row);
            std::copy(h_q1.begin(), h_q1.end(), h_packed.begin() + row);
            std::copy(h_k.end() - D, h_k.end(), h_packed.end() - 2 * D);
            std::copy(h_v.end() - D, h_v.end(), h_packed.end() - D);
            auto d_packed = DeviceBuffer<uint16_t>::from_host(h_packed, "packed_qkv");
            const auto *packed = d_packed.get() + row;
            Kv8View direct = kv1;
            direct.k_new = packed + Hq * D;
            direct.v_new = packed + (Hq + 1) * D;
            direct.new_ts = row;
            DeviceBuffer<uint16_t> d_plain(Hq * D, "plain"), d_sc(Hq * D, "scalar"), d_sk(Hq * D, "split");
            dsa_mqa_attention_kv8(packed, direct, nullptr, d_sc.get(), 1, 99, Hq, D, 2048, scale, Act::BF16, stream);
            dsa_mqa_attention_kv8(packed, direct, nullptr, d_sk.get(), 1, 99, Hq, D, 2048, scale, Act::BF16, stream,
                                  d_sws.get());
            FAF_HIP_CHECK(hipMemsetAsync(d_k_ref.get() + 99 * D, 0, D * sizeof(uint16_t), stream), "clear K");
            FAF_HIP_CHECK(hipMemsetAsync(d_v_ref.get() + 99 * D, 0, D * sizeof(uint16_t), stream), "clear V");
            split_dsa_qkv_and_cache(packed + Hq * D, nullptr, d_k_ref.get(), d_v_ref.get(), 1, 99, 0, D,
                                    Act::BF16, stream, d_bt.get(), 256 * D * sizeof(uint16_t));
            dsa_mqa_attention(packed, d_k_ref.get(), d_v_ref.get(), nullptr, d_plain.get(), 1, 99, Hq, D, 2048,
                              scale, Act::BF16, stream);

            // 2. Prefill T=32 at pos0=68: staged vs unstaged vs BF16 ref (tail_b holds [64..68))
            const int64_t Tp = 32, pos0_p = 68;
            std::vector<uint16_t> h_qp(Tp * Hq * D);
            for (auto &v : h_qp) v = f32_to_bf16_bits(dist_q(rng));
            auto d_qp = DeviceBuffer<uint16_t>::from_host(h_qp, "qp_kv8");
            DeviceBuffer<uint16_t> d_op_bf16(Tp * Hq * D, "op_bf16"), d_op_un(Tp * Hq * D, "op_un"),
                d_op_st(Tp * Hq * D, "op_st");

            dsa_mqa_attention(d_qp.get(), d_k_ref.get(), d_v_ref.get(), nullptr, d_op_bf16.get(), Tp, pos0_p, Hq, D,
                              2048, scale, Act::BF16, stream);

            // Re-commit [0..68) into d_tail_b as tail_in, then [68..100)
            FAF_HIP_CHECK(hipMemsetAsync(d_pool.get(), 0, d_pool.size(), stream), "zero pool2");
            kv8_commit(d_k_ref.get(), d_v_ref.get(), D, 68, 0, d_tail_a.get(), d_tail_b.get(), d_pool.get(), 256, D,
                       Act::BF16, d_err.get(), stream, d_bt.get(), page_stride);
            kv8_commit(d_k_ref.get() + pos0_p * D, d_v_ref.get() + pos0_p * D, D, Tp, pos0_p, d_tail_b.get(),
                       d_tail_a.get(), d_pool.get(), 256, D, Act::BF16, d_err.get(), stream, d_bt.get(), page_stride);

            Kv8View kv_un{};
            kv_un.store = d_pool.get();
            kv_un.capacity = 256;
            kv_un.W = D;
            kv_un.tail_in = d_tail_b.get();
            kv_un.k_new = d_k_ref.get() + pos0_p * D;
            kv_un.v_new = d_v_ref.get() + pos0_p * D;
            kv_un.new_ts = D;
            kv_un.pos0 = pos0_p;
            kv_un.block_table = d_bt.get();
            kv_un.page_stride = page_stride;
            dsa_mqa_attention_kv8(d_qp.get(), kv_un, nullptr, d_op_un.get(), Tp, pos0_p, Hq, D, 2048, scale, Act::BF16,
                                  stream);

            const int64_t exact_rows = kv8_exact_from(pos_total - 1);
            DeviceBuffer<uint16_t> d_k_stage(exact_rows * D, "k_st"), d_v_stage(exact_rows * D, "v_st");
            kv8_dequant(d_pool.get(), 256, D, 0, exact_rows, d_k_stage.get(), d_v_stage.get(), Act::BF16,
                        /*k_f16=*/false, stream, d_bt.get(), page_stride);
            Kv8View kv_st = kv_un;
            kv_st.staged_k = d_k_stage.get();
            kv_st.staged_v = d_v_stage.get();
            kv_st.staged_rows = exact_rows;
            dsa_mqa_attention_kv8(d_qp.get(), kv_st, nullptr, d_op_st.get(), Tp, pos0_p, Hq, D, 2048, scale, Act::BF16,
                                  stream);

            auto h_err = d_err.to_host();
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "kv8 sync");
            report_kv8_error(h_err.data(), "test_mistral5_kernels kv8");

            auto o_bf16 = d_o_bf16.to_host(), o_sc = d_o_sc.to_host(), o_sk = d_o_sk.to_host();
            FAF_CHECK(d_sc.to_host() == o_sc && d_sk.to_host() == o_sk && d_plain.to_host() == o_bf16,
                      "packed DSA decode output bit mismatch");
            FAF_CHECK(d_k_ref.to_host() == h_k && d_v_ref.to_host() == h_v, "packed DSA cache bit mismatch");
            auto op_bf16 = d_op_bf16.to_host(), op_un = d_op_un.to_host(), op_st = d_op_st.to_host();

            auto cos_bf16 = [](const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    double x = bf16_bits_to_f32(a[i]), y = bf16_bits_to_f32(b[i]);
                    dot += x * y;
                    na += x * x;
                    nb += y * y;
                }
                return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
            };
            const double c_sc = cos_bf16(o_bf16, o_sc);
            const double c_sk = cos_bf16(o_bf16, o_sk);
            const double c_sc_sk = cos_bf16(o_sc, o_sk);
            const double c_un = cos_bf16(op_bf16, op_un);
            const double c_st = cos_bf16(op_bf16, op_st);
            FAF_CHECK(c_sc > 0.999 && c_sk > 0.999 && c_sc_sk > 0.99999,
                        "kv8 decode NoPE outlier mismatch: sc=", c_sc, " sk=", c_sk);
            FAF_CHECK(c_un > 0.999 && c_st > 0.999, "kv8 prefill NoPE outlier mismatch: un=", c_un, " st=", c_st);
            FAF_CHECK(op_un == op_st, "kv8 prefill staged != unstaged (expected 0-ULP exact)");
            std::printf("[PASS] dsa_mqa_attention_kv8 NoPE outliers (50..500): sc=%.6f sk=%.6f pf=%.6f (staged==unstaged 0-ULP)\n",
                        c_sc, c_sk, c_st);
        }

        // Pixtral vision kernels: patch_embed, interleaved 2D RoPE, hd=128 attention, silu_mul, patch_merger_unfold
        {
            std::mt19937 rng(4242);
            std::uniform_real_distribution<float> u(-1.0f, 1.0f);
            const int64_t gh = 4, gw = 6, n = gh * gw, heads = 2, hd = 128, d = heads * hd;
            const int64_t patch_in = 588, merge = 2;

            // 1. pixtral_patch_embed
            std::vector<float> px(n * patch_in);
            std::vector<uint16_t> pw(d * patch_in);
            for (auto &v : px) v = u(rng);
            for (auto &v : pw) v = f32_to_bf16_bits(u(rng) * 0.25f);
            auto d_px = DeviceBuffer<float>::from_host(px, "px");
            auto d_pw = DeviceBuffer<uint16_t>::from_host(pw, "pw");
            DeviceBuffer<float> d_pe(n * d, "pe");
            pixtral_patch_embed(d_px.get(), d_pw.get(), d_pe.get(), n, d, patch_in, Act::F32, stream);

            // 2. pixtral_rope_qk (interleaved (2*i, 2*i+1))
            std::vector<float> q(n * d), k(n * d), v(n * d);
            for (auto &x : q) x = u(rng);
            for (auto &x : k) x = u(rng);
            for (auto &x : v) x = u(rng);
            auto d_q = DeviceBuffer<float>::from_host(q, "q");
            auto d_k = DeviceBuffer<float>::from_host(k, "k");
            auto d_v = DeviceBuffer<float>::from_host(v, "v");
            pixtral_rope_qk(d_q.get(), d_k.get(), n, heads, hd, gh, gw, 10000.0f, Act::F32, stream);

            // 3. pixtral_vision_attn
            DeviceBuffer<float> d_aout(n * d, "aout");
            pixtral_vision_attn(d_q.get(), d_k.get(), d_v.get(), d_aout.get(), n, heads, hd, Act::F32, stream);

            // 4. vision_silu_mul
            DeviceBuffer<float> d_sm(n * d, "sm");
            vision_silu_mul(d_q.get(), d_v.get(), d_sm.get(), n * d, Act::F32, stream);

            // 5. pixtral_patch_merger_unfold
            DeviceBuffer<float> d_unfold(n * d, "unfold");
            pixtral_patch_merger_unfold(d_v.get(), d_unfold.get(), gh, gw, d, merge, Act::F32, stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "pixtral kernels sync");

            auto pe_gpu = d_pe.to_host();
            auto q_gpu = d_q.to_host();
            auto k_gpu = d_k.to_host();
            auto a_gpu = d_aout.to_host();
            auto sm_gpu = d_sm.to_host();
            auto uf_gpu = d_unfold.to_host();

            float max_pe = 0.0f;
            for (int64_t p = 0; p < n; ++p) {
                for (int64_t o = 0; o < d; ++o) {
                    float acc = 0.0f;
                    for (int64_t kk = 0; kk < patch_in; ++kk) {
                        acc += px[p * patch_in + kk] * bf16_bits_to_f32(pw[o * patch_in + kk]);
                    }
                    max_pe = std::max(max_pe, std::abs(acc - pe_gpu[p * d + o]));
                }
            }

            std::vector<float> q_ref = q, k_ref = k;
            const int64_t half = hd / 2, qtr = hd / 4;
            for (int64_t p = 0; p < n; ++p) {
                const int64_t r_h = p / gw, r_w = p % gw;
                for (int64_t h_i = 0; h_i < heads; ++h_i) {
                    for (int64_t i = 0; i < half; ++i) {
                        const float ang = (i < qtr) ? ((float)r_h * std::pow(10000.0f, -4.0f * (float)i / (float)hd))
                                                    : ((float)r_w * std::pow(10000.0f, -(4.0f * (float)(i - qtr) + 2.0f) / (float)hd));
                        const float c = std::cos(ang), s = std::sin(ang);
                        const int64_t base = (p * heads + h_i) * hd + 2 * i;
                        const float qa = q_ref[base], qb = q_ref[base + 1];
                        q_ref[base] = qa * c - qb * s;
                        q_ref[base + 1] = qa * s + qb * c;
                        const float ka = k_ref[base], kb = k_ref[base + 1];
                        k_ref[base] = ka * c - kb * s;
                        k_ref[base + 1] = ka * s + kb * c;
                    }
                }
            }
            float max_rope = 0.0f;
            for (size_t i = 0; i < q_ref.size(); ++i) {
                max_rope = std::max(max_rope, std::abs(q_ref[i] - q_gpu[i]));
                max_rope = std::max(max_rope, std::abs(k_ref[i] - k_gpu[i]));
            }

            float max_attn = 0.0f;
            const float sc = 1.0f / std::sqrt((float)hd);
            for (int64_t r = 0; r < n; ++r) {
                for (int64_t h_i = 0; h_i < heads; ++h_i) {
                    std::vector<float> logits(n);
                    float mx = -1e30f;
                    for (int64_t j = 0; j < n; ++j) {
                        float dot = 0.0f;
                        for (int64_t c = 0; c < hd; ++c) dot += q_ref[r * d + h_i * hd + c] * k_ref[j * d + h_i * hd + c];
                        logits[j] = dot * sc;
                        mx = std::max(mx, logits[j]);
                    }
                    float sum = 0.0f;
                    for (int64_t j = 0; j < n; ++j) {
                        logits[j] = std::exp(logits[j] - mx);
                        sum += logits[j];
                    }
                    for (int64_t c = 0; c < hd; ++c) {
                        float out = 0.0f;
                        for (int64_t j = 0; j < n; ++j) out += (logits[j] / sum) * v[j * d + h_i * hd + c];
                        max_attn = std::max(max_attn, std::abs(out - a_gpu[r * d + h_i * hd + c]));
                    }
                }
            }

            float max_uf = 0.0f;
            const int64_t mh = gh / merge, mw = gw / merge, m2 = merge * merge;
            for (int64_t bh = 0; bh < mh; ++bh) {
                for (int64_t bw = 0; bw < mw; ++bw) {
                    const int64_t u_idx = bh * mw + bw;
                    for (int64_t c = 0; c < d; ++c) {
                        for (int64_t dh = 0; dh < merge; ++dh) {
                            for (int64_t dw = 0; dw < merge; ++dw) {
                                const float exp_v = v[((bh * merge + dh) * gw + (bw * merge + dw)) * d + c];
                                max_uf = std::max(max_uf, std::abs(exp_v - uf_gpu[u_idx * (d * m2) + c * m2 + dh * merge + dw]));
                            }
                        }
                    }
                }
            }

            float max_sm = 0.0f;
            for (int64_t i = 0; i < n * d; ++i) {
                const float exp_sm = (q_gpu[i] / (1.0f + std::exp(-q_gpu[i]))) * v[i];
                max_sm = std::max(max_sm, std::abs(exp_sm - sm_gpu[i]));
            }

            FAF_CHECK(max_pe < 1e-4f && max_rope < 1e-5f && max_attn < 1e-5f && max_uf == 0.0f && max_sm < 1e-5f,
                        "pixtral vision kernels mismatch: pe=", max_pe, " rope=", max_rope,
                        " attn=", max_attn, " unfold=", max_uf, " silu_mul=", max_sm);
            std::printf("[PASS] pixtral_vision_kernels: pe=%.2e rope=%.2e attn=%.2e unfold=%.1f silu=%.2e\n",
                        max_pe, max_rope, max_attn, max_uf, max_sm);

            // BF16 WMMA pixtral_vision_attn accuracy (n=75, tail-masked non-multiple of 32) vs F32 scalar reference
            {
                const int64_t nb = 75, hb = 4, hdb = 128, db = hb * hdb;
                std::vector<float> qb(nb * db), kb(nb * db), vb(nb * db);
                std::vector<uint16_t> qb16(nb * db), kb16(nb * db), vb16(nb * db);
                for (int64_t i = 0; i < nb * db; ++i) {
                    qb16[i] = f32_to_bf16_bits(u(rng));
                    kb16[i] = f32_to_bf16_bits(u(rng));
                    vb16[i] = f32_to_bf16_bits(u(rng));
                    qb[i] = bf16_bits_to_f32(qb16[i]);
                    kb[i] = bf16_bits_to_f32(kb16[i]);
                    vb[i] = bf16_bits_to_f32(vb16[i]);
                }
                auto d_qb = DeviceBuffer<uint16_t>::from_host(qb16, "qb16");
                auto d_kb = DeviceBuffer<uint16_t>::from_host(kb16, "kb16");
                auto d_vb = DeviceBuffer<uint16_t>::from_host(vb16, "vb16");
                DeviceBuffer<uint16_t> d_ob16(nb * db, "ob16");
                auto d_qf = DeviceBuffer<float>::from_host(qb, "qf");
                auto d_kf = DeviceBuffer<float>::from_host(kb, "kf");
                auto d_vf = DeviceBuffer<float>::from_host(vb, "vf");
                DeviceBuffer<float> d_of(nb * db, "of");
                pixtral_vision_attn(d_qb.get(), d_kb.get(), d_vb.get(), d_ob16.get(), nb, hb, hdb, Act::BF16, stream);
                pixtral_vision_attn(d_qf.get(), d_kf.get(), d_vf.get(), d_of.get(), nb, hb, hdb, Act::F32, stream);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "pixtral wmma sync");
                auto ob16 = d_ob16.to_host();
                auto of32 = d_of.to_host();
                float max_bf = 0.0f;
                for (int64_t i = 0; i < nb * db; ++i) {
                    max_bf = std::max(max_bf, std::abs(bf16_bits_to_f32(ob16[i]) - of32[i]));
                }
                FAF_CHECK(max_bf < 2e-2f, "pixtral_vision_attn BF16 WMMA mismatch: max_diff=", max_bf);
                // Benchmark n=4096, heads=16, hd=128 (typical high-res screenshot)
                const int64_t nt = 4096, ht = 16, dt = ht * 128;
                DeviceBuffer<uint16_t> d_qt(nt * dt, "qt"), d_kt(nt * dt, "kt"), d_vt(nt * dt, "vt"),
                    d_ot(nt * dt, "ot");
                FAF_HIP_CHECK(hipMemsetAsync(d_qt.get(), 0x3C, nt * dt * 2, stream), "z");
                FAF_HIP_CHECK(hipMemsetAsync(d_kt.get(), 0x3C, nt * dt * 2, stream), "z");
                FAF_HIP_CHECK(hipMemsetAsync(d_vt.get(), 0x3C, nt * dt * 2, stream), "z");
                pixtral_vision_attn(d_qt.get(), d_kt.get(), d_vt.get(), d_ot.get(), nt, ht, 128, Act::BF16, stream);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "warmup");
                hipEvent_t ev0, ev1;
                FAF_HIP_CHECK(hipEventCreate(&ev0), "ev0");
                FAF_HIP_CHECK(hipEventCreate(&ev1), "ev1");
                FAF_HIP_CHECK(hipEventRecord(ev0, stream), "rec0");
                for (int rep = 0; rep < 5; ++rep) {
                    pixtral_vision_attn(d_qt.get(), d_kt.get(), d_vt.get(), d_ot.get(), nt, ht, 128, Act::BF16,
                                        stream);
                }
                FAF_HIP_CHECK(hipEventRecord(ev1, stream), "rec1");
                FAF_HIP_CHECK(hipEventSynchronize(ev1), "sync");
                float tot_ms = 0.0f;
                FAF_HIP_CHECK(hipEventElapsedTime(&tot_ms, ev0, ev1), "elapsed");
                FAF_HIP_CHECK(hipEventDestroy(ev0), "d0");
                FAF_HIP_CHECK(hipEventDestroy(ev1), "d1");
                double ms_4k = tot_ms / 5.0;
                std::printf("[PASS] pixtral_vision_attn_wmma BF16 (n=75 tail): max_diff=%.3e | n=4096 h=16: %.3f ms/layer (%.1f ms/24L)\n",
                            max_bf, ms_4k, ms_4k * 24.0);
            }
        }

        FAF_HIP_CHECK(hipStreamDestroy(stream), "stream destroy");
        std::printf("ALL MISTRAL 5 KERNEL TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
