// Hardware latency micro-benchmark for Qwen4-35B-A3B Pareto search on gfx1151.
// Measures Panel16 Q4g32/Q4g64/Q5g64/Q6g64/Q8g64 and native HT4 across all 6 dense shapes
// plus MoE exp_gu / exp_down (Q4g32, Q4g64, Q5g64) at M in {1, 4, 8, 4096}.
// Outputs JSON to stdout.

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "formats/q4.hpp"
#include "formats/q5.hpp"
#include "formats/q6.hpp"
#include "formats/q8.hpp"
#include "kernels/linear_ht4.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/linear_q5.hpp"
#include "kernels/linear_q6.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/panel16.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q5_device.hpp"
#include "runtime/q6_device.hpp"
#include "runtime/q8_device.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strix;
using namespace strix::kernels;

namespace {

template <typename T>
struct GpuBuf {
    T *ptr = nullptr;
    size_t count = 0;
    explicit GpuBuf(size_t n) : count(n) {
        if (n > 0) STRIX_HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
    }
    ~GpuBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    GpuBuf(const GpuBuf &) = delete;
    GpuBuf &operator=(const GpuBuf &) = delete;
    void upload(const T *src, size_t n) {
        STRIX_HIP_CHECK(hipMemcpy(ptr, src, n * sizeof(T), hipMemcpyHostToDevice));
    }
};

struct Stat {
    double mean_us = 0.0;
    double std_us = 0.0;
};

template <typename Fn>
Stat time_kernel(Fn &&fn, void *mall_buf, size_t mall_bytes, hipStream_t stream) {
    for (int w = 0; w < 8; ++w) {
        STRIX_HIP_CHECK(hipMemsetAsync(mall_buf, (0xA5 + w) & 0xFF, mall_bytes, stream));
        fn();
    }
    STRIX_HIP_CHECK(hipStreamSynchronize(stream));

    constexpr int kTrials = 5;
    double times[kTrials];
    hipEvent_t ev0, ev1;
    STRIX_HIP_CHECK(hipEventCreate(&ev0));
    STRIX_HIP_CHECK(hipEventCreate(&ev1));
    for (int t = 0; t < kTrials; ++t) {
        STRIX_HIP_CHECK(hipMemsetAsync(mall_buf, t & 0xFF, mall_bytes, stream));
        STRIX_HIP_CHECK(hipEventRecord(ev0, stream));
        fn();
        STRIX_HIP_CHECK(hipEventRecord(ev1, stream));
        STRIX_HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        STRIX_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        times[t] = (double)ms * 1000.0;
    }
    STRIX_HIP_CHECK(hipEventDestroy(ev0));
    STRIX_HIP_CHECK(hipEventDestroy(ev1));

    double sum = 0.0;
    for (double v : times) sum += v;
    double mean = sum / kTrials;
    double var = 0.0;
    for (double v : times) var += (v - mean) * (v - mean);
    return {mean, std::sqrt(var / kTrials)};
}

struct P16Q4 {
    GpuBuf<uint8_t> q;
    GpuBuf<uint16_t> s, m;
    int64_t N, K, G;
    P16Q4(int64_t N_, int64_t K_, int64_t G_, hipStream_t stream)
        : q((size_t)(N_ * K_ / 2)), s((size_t)(N_ * (K_ / G_))), m((size_t)(N_ * (K_ / G_))), N(N_), K(K_), G(G_) {
        Q4Weight w;
        w.N = N; w.K = K; w.G = G;
        w.q.assign(q.count, 0x55);
        w.scale.assign(s.count, 0x3c00);
        w.minv.assign(m.count, 0x0000);
        auto dev = Q4Device::upload(w, "p16_q4");
        repack_q4_to_panel16(dev.q.get(), dev.scale.get(), dev.minv.get(), q.ptr, s.ptr, m.ptr, N, K, G, stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    }
    Q4DeviceView view() const { return {q.ptr, s.ptr, m.ptr, N, K, G, WeightLayout::Panel16}; }
};

struct P16Q5 {
    GpuBuf<uint8_t> q;
    GpuBuf<uint16_t> s, m;
    int64_t N, K, G;
    P16Q5(int64_t N_, int64_t K_, int64_t G_, hipStream_t stream)
        : q((size_t)(N_ * q5_row_bytes(K_))), s((size_t)(N_ * (K_ / G_))), m((size_t)(N_ * (K_ / G_))), N(N_), K(K_), G(G_) {
        Q5Weight w;
        w.N = N; w.K = K; w.G = G;
        w.q.assign(q.count, 0x55);
        w.scale.assign(s.count, 0x3c00);
        w.minv.assign(m.count, 0x0000);
        auto dev = Q5Device::upload(w, "p16_q5");
        repack_q5_to_panel16(dev.q.get(), dev.scale.get(), dev.minv.get(), q.ptr, s.ptr, m.ptr, N, K, G, stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    }
    Q5DeviceView view() const { return {q.ptr, s.ptr, m.ptr, N, K, G, WeightLayout::Panel16}; }
};

struct P16Q6 {
    GpuBuf<uint8_t> q;
    GpuBuf<uint16_t> s, m;
    int64_t N, K, G;
    P16Q6(int64_t N_, int64_t K_, int64_t G_, hipStream_t stream)
        : q((size_t)(N_ * q6_row_bytes(K_))), s((size_t)(N_ * (K_ / G_))), m((size_t)(N_ * (K_ / G_))), N(N_), K(K_), G(G_) {
        Q6Weight w;
        w.N = N; w.K = K; w.G = G;
        w.q.assign(q.count, 0x33);
        w.scale.assign(s.count, 0x3c00);
        w.minv.assign(m.count, 0x0000);
        auto dev = Q6Device::upload(w, "p16_q6");
        repack_q6_to_panel16(dev.q.get(), dev.scale.get(), dev.minv.get(), q.ptr, s.ptr, m.ptr, N, K, G, stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    }
    Q6DeviceView view() const { return {q.ptr, s.ptr, m.ptr, N, K, G, WeightLayout::Panel16}; }
};

struct P16Q8 {
    GpuBuf<uint8_t> q;
    GpuBuf<uint16_t> s, m;
    int64_t N, K, G;
    P16Q8(int64_t N_, int64_t K_, int64_t G_, hipStream_t stream)
        : q((size_t)(N_ * K_)), s((size_t)(N_ * (K_ / G_))), m((size_t)(N_ * (K_ / G_))), N(N_), K(K_), G(G_) {
        Q8Weight w;
        w.N = N; w.K = K; w.G = G;
        w.q.assign(q.count, 0x55);
        w.scale.assign(s.count, 0x3c00);
        w.minv.assign(m.count, 0x0000);
        auto dev = Q8Device::upload(w, "p16_q8");
        repack_q8_to_panel16(dev.q.get(), dev.scale.get(), dev.minv.get(), q.ptr, s.ptr, m.ptr, N, K, G, stream);
        STRIX_HIP_CHECK(hipStreamSynchronize(stream));
    }
    Q8DeviceView view() const { return {q.ptr, s.ptr, m.ptr, N, K, G, WeightLayout::Panel16}; }
};

}  // namespace

int main() {
    hipStream_t stream;
    STRIX_HIP_CHECK(hipStreamCreate(&stream));

    constexpr int64_t kMaxM = 4096;
    constexpr int64_t kMaxK = 4096;
    constexpr int64_t kMaxN = 12416;
    constexpr size_t kMallBytes = 128ull * 1024 * 1024;
    const int64_t Ms[] = {1, 4, 8, 4096};

    GpuBuf<uint8_t> d_mall(kMallBytes);
    GpuBuf<uint16_t> d_x_bf16((size_t)(kMaxM * kMaxK));
    GpuBuf<uint16_t> d_x_f16((size_t)(kMaxM * kMaxK));
    GpuBuf<uint16_t> d_y_bf16((size_t)(kMaxM * kMaxN));
    GpuBuf<float> d_y_f32((size_t)(kMaxM * kMaxN));
    GpuBuf<float> d_su((size_t)kMaxK);
    GpuBuf<float> d_sv((size_t)kMaxN);
    STRIX_HIP_CHECK(hipMemset(d_x_bf16.ptr, 0x3c, d_x_bf16.count * sizeof(uint16_t)));
    STRIX_HIP_CHECK(hipMemset(d_x_f16.ptr, 0x3c, d_x_f16.count * sizeof(uint16_t)));
    {
        std::vector<float> ones_k((size_t)kMaxK, 1.0f), ones_n((size_t)kMaxN, 1.0f);
        d_su.upload(ones_k.data(), (size_t)kMaxK);
        d_sv.upload(ones_n.data(), (size_t)kMaxN);
    }

    struct DenseShape {
        const char *name;
        int64_t N, K, ht4_N, layers;
    };
    const DenseShape dense_shapes[] = {
        {"gdn_in",   12352, 2048, 12416, 30},
        {"gdn_out",   2048, 4096,  2048, 30},
        {"attn_qkv",  9856, 2048,  9856, 10},
        {"attn_o",    2048, 4096,  2048, 10},
        {"sh_gu",     1024, 2048,  1024, 40},
        {"sh_down",   2048,  512,  2048, 40},
    };

    std::printf("{\n  \"dense\": {\n");
    for (size_t si = 0; si < sizeof(dense_shapes) / sizeof(dense_shapes[0]); ++si) {
        const auto &sh = dense_shapes[si];
        P16Q4 q4_32(sh.N, sh.K, 32, stream);
        P16Q4 q4_64(sh.N, sh.K, 64, stream);
        P16Q5 q5_64(sh.N, sh.K, 64, stream);
        P16Q6 q6_64(sh.N, sh.K, 64, stream);
        P16Q8 q8_64(sh.N, sh.K, 64, stream);
        GpuBuf<uint8_t> d_ht4_q((size_t)((sh.ht4_N / 16) * (sh.K / 16) * 128));
        STRIX_HIP_CHECK(hipMemset(d_ht4_q.ptr, 0x5A, d_ht4_q.count));
        Ht4DeviceView ht4{d_ht4_q.ptr, d_su.ptr, d_sv.ptr, sh.ht4_N, sh.K};

        std::printf("    \"%s\": {\"N\": %lld, \"K\": %lld, \"layers\": %lld, \"lat_us\": {\n",
                    sh.name, (long long)sh.N, (long long)sh.K, (long long)sh.layers);
        for (size_t mi = 0; mi < 4; ++mi) {
            const int64_t M = Ms[mi];
            auto run_q4 = [&](const Q4DeviceView &v) {
                return time_kernel([&]() {
                    if (M <= 8) linear_q4(d_x_bf16.ptr, v, d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                    else linear_q4_wmma(d_x_bf16.ptr, v, d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                }, d_mall.ptr, kMallBytes, stream);
            };
            auto st_q4_32 = run_q4(q4_32.view());
            auto st_q4_64 = run_q4(q4_64.view());
            auto st_q5_64 = time_kernel([&]() {
                if (M <= 8) linear_q5(d_x_bf16.ptr, q5_64.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                else linear_q5_wmma(d_x_bf16.ptr, q5_64.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
            }, d_mall.ptr, kMallBytes, stream);
            auto st_q6_64 = time_kernel([&]() {
                if (M <= 8) linear_q6(d_x_bf16.ptr, q6_64.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                else linear_q6_wmma(d_x_bf16.ptr, q6_64.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
            }, d_mall.ptr, kMallBytes, stream);
            auto st_q8_64 = time_kernel([&]() {
                if (M <= 8) linear_q8(d_x_bf16.ptr, q8_64.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
                else linear_q8_wmma(d_x_bf16.ptr, q8_64.view(), d_y_bf16.ptr, M, Act::BF16, Act::BF16, stream);
            }, d_mall.ptr, kMallBytes, stream);
            auto st_ht4 = time_kernel([&]() {
                linear_ht4(d_x_bf16.ptr, ht4, d_y_bf16.ptr, d_x_f16.ptr, d_y_f32.ptr, M, Act::BF16, Act::BF16, stream);
            }, d_mall.ptr, kMallBytes, stream);

            std::printf("      \"%lld\": {\"ht4\": %.2f, \"q4g32\": %.2f, \"q4g64\": %.2f, \"q5g64\": %.2f, \"q6g64\": %.2f, \"q8g64\": %.2f}%s\n",
                        (long long)M, st_ht4.mean_us, st_q4_32.mean_us, st_q4_64.mean_us,
                        st_q5_64.mean_us, st_q6_64.mean_us, st_q8_64.mean_us,
                        mi + 1 < 4 ? "," : "");
        }
        std::printf("    }}%s\n", si + 1 < sizeof(dense_shapes) / sizeof(dense_shapes[0]) ? "," : "");
    }
    std::printf("  },\n  \"moe\": {\n");

    // MoE experts: E=256, A=8, D=2048, I=512, 40 layers
    constexpr int64_t E = 256, A = 8, D = 2048, I = 512;
    const int64_t maxS = kMaxM * A;
    std::mt19937 rng(2026);
    std::vector<int32_t> h_ids((size_t)maxS);
    std::vector<float> h_coef((size_t)maxS, 0.125f);
    for (int64_t m = 0; m < kMaxM; ++m)
        for (int64_t a = 0; a < A; ++a)
            h_ids[(size_t)(m * A + a)] = (int32_t)((m * 37 + a * 31 + (int64_t)(rng() & 15)) % E);
    GpuBuf<int32_t> d_ids((size_t)maxS);
    GpuBuf<float> d_coef((size_t)maxS);
    GpuBuf<uint32_t> d_err(3);
    d_ids.upload(h_ids.data(), (size_t)maxS);
    d_coef.upload(h_coef.data(), (size_t)maxS);
    STRIX_HIP_CHECK(hipMemset(d_err.ptr, 0, 3 * sizeof(uint32_t)));

    const size_t max_ws_bytes = moe_route_workspace_bytes(kMaxM, A, E);
    GpuBuf<uint8_t> d_ws(max_ws_bytes);
    GpuBuf<uint16_t> d_h((size_t)(maxS * I));
    GpuBuf<float> d_partial((size_t)(maxS * D));

    P16Q4 gu_q4_32(E * 2 * I, D, 32, stream), gu_q4_64(E * 2 * I, D, 64, stream);
    P16Q5 gu_q5_64(E * 2 * I, D, 64, stream);
    P16Q4 dn_q4_32(E * D, I, 32, stream), dn_q4_64(E * D, I, 64, stream);
    P16Q5 dn_q5_64(E * D, I, 64, stream);

    std::printf("    \"exp_gu\": {\"layers\": 40, \"lat_us\": {\n");
    for (size_t mi = 0; mi < 4; ++mi) {
        const int64_t M = Ms[mi];
        const size_t ws_b = moe_route_workspace_bytes(M, A, E);
        if (M > 8) moe_group_routes(d_ids.ptr, M, A, E, d_ws.ptr, ws_b, d_err.ptr, stream);
        auto run_gu_q4 = [&](const Q4DeviceView &v) {
            return time_kernel([&]() {
                if (M <= 8) linear_q4_experts_gather_swiglu(d_x_bf16.ptr, v, E, d_ids.ptr, M, A, d_h.ptr, Act::BF16, d_err.ptr, stream);
                else linear_q4_experts_gather_grouped_swiglu(d_x_bf16.ptr, v, E, d_ws.ptr, ws_b, M, A, d_h.ptr, Act::BF16, MoeMath::WmmaF16, stream, true);
            }, d_mall.ptr, kMallBytes, stream);
        };
        auto st_q4_32 = run_gu_q4(gu_q4_32.view());
        auto st_q4_64 = run_gu_q4(gu_q4_64.view());
        auto st_q5_64 = time_kernel([&]() {
            if (M <= 8) linear_q5_experts_gather_swiglu(d_x_bf16.ptr, gu_q5_64.view(), E, d_ids.ptr, M, A, d_h.ptr, Act::BF16, d_err.ptr, stream);
            else linear_q5_experts_gather_grouped_swiglu(d_x_bf16.ptr, gu_q5_64.view(), E, d_ws.ptr, ws_b, M, A, d_h.ptr, Act::BF16, MoeMath::WmmaF16, stream, true);
        }, d_mall.ptr, kMallBytes, stream);
        std::printf("      \"%lld\": {\"q4g32\": %.2f, \"q4g64\": %.2f, \"q5g64\": %.2f}%s\n",
                    (long long)M, st_q4_32.mean_us, st_q4_64.mean_us, st_q5_64.mean_us, mi + 1 < 4 ? "," : "");
    }
    std::printf("    }},\n    \"exp_down\": {\"layers\": 40, \"lat_us\": {\n");
    for (size_t mi = 0; mi < 4; ++mi) {
        const int64_t M = Ms[mi];
        const size_t ws_b = moe_route_workspace_bytes(M, A, E);
        if (M > 8) moe_group_routes(d_ids.ptr, M, A, E, d_ws.ptr, ws_b, d_err.ptr, stream);
        auto run_dn_q4 = [&](const Q4DeviceView &v) {
            return time_kernel([&]() {
                if (M <= 8) linear_q4_experts_combine(d_h.ptr, v, E, d_ids.ptr, d_coef.ptr, M, A, d_y_bf16.ptr, Act::BF16, d_err.ptr, stream);
                else linear_q4_experts_combine_grouped(d_h.ptr, v, E, d_ids.ptr, d_coef.ptr, d_ws.ptr, ws_b, d_partial.ptr, M, A, d_y_bf16.ptr, Act::BF16, MoeMath::WmmaF16, stream, nullptr, true);
            }, d_mall.ptr, kMallBytes, stream);
        };
        auto st_q4_32 = run_dn_q4(dn_q4_32.view());
        auto st_q4_64 = run_dn_q4(dn_q4_64.view());
        auto st_q5_64 = time_kernel([&]() {
            if (M <= 8) linear_q5_experts_combine(d_h.ptr, dn_q5_64.view(), E, d_ids.ptr, d_coef.ptr, M, A, d_y_bf16.ptr, Act::BF16, d_err.ptr, stream);
            else linear_q5_experts_combine_grouped(d_h.ptr, dn_q5_64.view(), E, d_ids.ptr, d_coef.ptr, d_ws.ptr, ws_b, d_partial.ptr, M, A, d_y_bf16.ptr, Act::BF16, MoeMath::WmmaF16, stream, nullptr, true);
        }, d_mall.ptr, kMallBytes, stream);
        std::printf("      \"%lld\": {\"q4g32\": %.2f, \"q4g64\": %.2f, \"q5g64\": %.2f}%s\n",
                    (long long)M, st_q4_32.mean_us, st_q4_64.mean_us, st_q5_64.mean_us, mi + 1 < 4 ? "," : "");
    }
    std::printf("    }\n  }\n}\n");

    STRIX_HIP_CHECK(hipStreamDestroy(stream));
    return 0;
}
