// Regression test for Hybrid MoE (E >= 512, M >= 4096) across all MoeMath variants
// and unaligned x in hc_inject_inv_kernel.
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "formats/q4.hpp"
#include "kernels/hc_wmma.hpp"
#include "kernels/moe_grouped.hpp"
#include "runtime/qweight.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

void check_moe_math(const char *label, MoeMath math, const void *d_x, const Q4DeviceView &w, int64_t E,
                    const void *d_ws, size_t ws_bytes, int64_t M, int64_t A, int64_t N,
                    const std::vector<float> &ref, hipStream_t stream) {
    DeviceBuffer<uint16_t> d_y((size_t)(M * A * N), "y");
    FAF_HIP_CHECK(hipMemsetAsync(d_y.get(), 0, d_y.size() * 2, stream), "zero y");
    linear_q4_experts_gather_grouped(d_x, w, E, d_ws, ws_bytes, M, A, d_y.get(), Act::BF16, math, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
    std::vector<uint16_t> hy(d_y.size());
    FAF_HIP_CHECK(hipMemcpy(hy.data(), d_y.get(), hy.size() * 2, hipMemcpyDeviceToHost), "d2h");

    double max_abs = 0.0;
    int64_t zero_rows = 0, bad_slots = 0;
    for (int64_t s = 0; s < M * A; ++s) {
        double row_abs = 0.0, row_sum = 0.0;
        for (int64_t n = 0; n < N; ++n) {
            float g = bf16_to_f32(hy[(size_t)(s * N + n)]);
            float r = ref[(size_t)(s * N + n)];
            row_sum += std::abs((double)g);
            double d = std::abs((double)g - (double)r);
            row_abs = std::max(row_abs, d);
            max_abs = std::max(max_abs, d);
        }
        if (row_sum == 0.0) ++zero_rows;
        if (row_abs > 0.2) ++bad_slots;
    }
    std::printf("  [PASS?] %-16s max_abs=%.4f zero_rows=%lld/%lld bad_slots=%lld\n",
                label, max_abs, (long long)zero_rows, (long long)(M * A), (long long)bad_slots);
    FAF_CHECK(zero_rows == 0, label, ": zero_rows=", zero_rows);
    FAF_CHECK(bad_slots == 0, label, ": bad_slots=", bad_slots);
}

void test_hybrid_moe(hipStream_t stream) {
    constexpr int64_t E = 512, N = 256, K = 256, G = 64, M = 4096, A = 10;
    constexpr int64_t S = M * A;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<int32_t> h_ids((size_t)S);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t a = 0; a < A; ++a) {
            int32_t e = (a < 2) ? (int32_t)((m * 2 + a) % 20)
                      : (a < 4) ? (int32_t)(20 + ((m * 2 + a) % 80))
                                : (int32_t)(100 + ((m * 6 + a) % 412));
            h_ids[(size_t)(m * A + a)] = e;
        }
    }

    std::vector<float> h_w((size_t)(E * N * K));
    for (float &v : h_w) v = dist(rng);
    auto qw = quantize_q4(h_w.data(), E * N, K, G);
    DeviceBuffer<uint8_t> d_q = DeviceBuffer<uint8_t>::from_host(qw.q, "q");
    DeviceBuffer<uint16_t> d_s = DeviceBuffer<uint16_t>::from_host(qw.scale, "s");
    DeviceBuffer<uint16_t> d_m = DeviceBuffer<uint16_t>::from_host(qw.minv, "m");
    Q4DeviceView wview{d_q.get(), d_s.get(), d_m.get(), E * N, K, G, WeightLayout::RowMajor};

    std::vector<uint16_t> h_x((size_t)(M * K));
    for (uint16_t &v : h_x) v = f32_to_bf16(dist(rng) + 0.25f);
    DeviceBuffer<uint16_t> d_x = DeviceBuffer<uint16_t>::from_host(h_x, "x");
    DeviceBuffer<int32_t> d_ids = DeviceBuffer<int32_t>::from_host(h_ids, "ids");

    size_t ws_bytes = moe_route_workspace_bytes(M, A, E);
    DeviceBuffer<uint8_t> d_ws(ws_bytes, "ws");
    DeviceBuffer<uint32_t> d_err(4, "err");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 16, stream), "zero err");

    moe_group_routes(d_ids.get(), M, A, E, d_ws.get(), ws_bytes, d_err.get(), stream);

    DeviceBuffer<uint16_t> d_ref((size_t)(S * N), "ref");
    FAF_HIP_CHECK(hipMemsetAsync(d_ref.get(), 0, d_ref.size() * 2, stream), "zero ref");
    linear_q4_experts_gather_grouped(d_x.get(), wview, E, d_ws.get(), ws_bytes, M, A, d_ref.get(), Act::BF16,
                                     MoeMath::F32, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync ref");
    std::vector<uint16_t> href_bf16(d_ref.size());
    FAF_HIP_CHECK(hipMemcpy(href_bf16.data(), d_ref.get(), href_bf16.size() * 2, hipMemcpyDeviceToHost), "d2h ref");
    std::vector<float> href(href_bf16.size());
    for (size_t i = 0; i < href.size(); ++i) href[i] = bf16_to_f32(href_bf16[i]);

    check_moe_math("WmmaF16Wide256", MoeMath::WmmaF16Wide256, d_x.get(), wview, E, d_ws.get(), ws_bytes, M, A, N, href, stream);
    check_moe_math("WmmaF16Narrow",  MoeMath::WmmaF16Narrow,  d_x.get(), wview, E, d_ws.get(), ws_bytes, M, A, N, href, stream);
    check_moe_math("WmmaBf16",       MoeMath::WmmaBf16,       d_x.get(), wview, E, d_ws.get(), ws_bytes, M, A, N, href, stream);
}

void test_hc_inject_inv_unaligned(hipStream_t stream) {
    constexpr int64_t M = 4, H = 4, d = 2048;
    DeviceBuffer<uint16_t> x_buf((size_t)(M * H * d + 1), "x_unaligned");
    DeviceBuffer<uint16_t> y_buf((size_t)(M * d), "y_aligned");
    DeviceBuffer<float> w_buf((size_t)(M * H), "w_in");
    DeviceBuffer<float> inv_buf((size_t)(M * H), "inv");

    std::vector<uint16_t> hx((size_t)(M * H * d + 1), f32_to_bf16(0.5f));
    std::vector<uint16_t> hy((size_t)(M * d), f32_to_bf16(0.25f));
    std::vector<float> hw((size_t)(M * H), 1.0f);
    FAF_HIP_CHECK(hipMemcpy(x_buf.get(), hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "x h2d");
    FAF_HIP_CHECK(hipMemcpy(y_buf.get(), hy.data(), hy.size() * 2, hipMemcpyHostToDevice), "y h2d");
    FAF_HIP_CHECK(hipMemcpy(w_buf.get(), hw.data(), hw.size() * 4, hipMemcpyHostToDevice), "w h2d");

    hc_inject_inv(x_buf.get() + 1, w_buf.get(), y_buf.get(), M, H, d, 1e-6f, inv_buf.get(), Act::BF16, stream);
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "hc_inject_inv unaligned x");

    std::vector<uint16_t> hx_out((size_t)(M * H * d + 1));
    std::vector<float> h_inv((size_t)(M * H));
    FAF_HIP_CHECK(hipMemcpy(hx_out.data(), x_buf.get(), hx_out.size() * 2, hipMemcpyDeviceToHost), "x d2h");
    FAF_HIP_CHECK(hipMemcpy(h_inv.data(), inv_buf.get(), h_inv.size() * 4, hipMemcpyDeviceToHost), "inv d2h");
    for (int64_t i = 0; i < M * H * d; ++i) {
        float got = bf16_to_f32(hx_out[(size_t)(i + 1)]);
        FAF_CHECK(std::abs(got - 0.75f) < 1e-2f, "hc_inject_inv x mismatch at ", i, ": ", got);
    }
    const float want_inv = 1.0f / std::sqrt(0.75f * 0.75f + 1e-6f);
    for (int64_t i = 0; i < M * H; ++i) {
        FAF_CHECK(std::abs(h_inv[(size_t)i] - want_inv) < 1e-3f, "hc_inject_inv inv mismatch at ", i, ": ", h_inv[(size_t)i]);
    }
    std::printf("  [PASS] hc_inject_inv_unaligned_x\n");
}

}  // namespace

int main() {
    std::printf("Running hybrid MoE & HC alignment tests...\n");
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
    test_hybrid_moe(stream);
    test_hc_inject_inv_unaligned(stream);
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy");
    std::printf("All hybrid MoE & HC alignment tests passed!\n");
    return 0;
}
