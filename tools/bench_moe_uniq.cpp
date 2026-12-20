// MoE expert path at the served shape, with the routing uniqueness held fixed: ungrouped (gather_swiglu +
// combine, the AR / T <= 5 path) against grouped narrow (moe_route + grouped_wmma_f16 + combine_reduce, what the
// engine picks from kGroupedMinTokens = 6 up). bench_threshold_gemv_vs_wmma's section 6 drives this through
// moe_router on random logits, so its unique-expert count falls out of the draw (29 at T = 8) and cannot be swept.
//
// Shape: Qwen 3.8-Flash-Next experts, q4 G128 - gate_up [512 x 1280 x 2560], down [512 x 2560 x 640].
// Every timed launch is preceded by a 128 MB write so the MALL (32 MB) holds none of the previous iteration.
//
// Run: bench_moe_uniq

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "formats/q4.hpp"
#include "kernels/linear.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/moe_grouped.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/q4_device.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using faf::DeviceBuffer;
using faf::Q4Device;
namespace kernels = faf::kernels;

namespace {

constexpr int64_t kE = 512, kTopK = 10, kD = 2560, kInter = 640, kG = 128;

Q4Device synthetic_q4(int64_t N, int64_t K, int64_t G, uint8_t code, const std::string &name) {
    faf::Q4Weight w;
    w.N = N, w.K = K, w.G = G;
    w.q.resize((size_t)(N * K / 2), code);
    w.scale.resize((size_t)(N * (K / G)), 0x3c00);  // BF16 1.0
    w.minv.resize((size_t)(N * (K / G)), 0x0000);
    return Q4Device::upload(w, name);
}

// T * top_k route slots over exactly `uniq` distinct experts (all of them used, the rest repeated evenly).
std::vector<int32_t> routes(int64_t T, int uniq, std::mt19937 &rng) {
    std::vector<int32_t> pool((size_t)kE);
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize((size_t)uniq);
    const int64_t slots = T * kTopK;
    std::vector<int32_t> ids((size_t)slots);
    for (int64_t s = 0; s < slots; ++s) ids[(size_t)s] = pool[(size_t)(s % uniq)];
    std::shuffle(ids.begin(), ids.end(), rng);
    return ids;
}

int unique_of(const std::vector<int32_t> &ids) {
    std::vector<bool> seen((size_t)kE, false);
    int n = 0;
    for (int32_t id : ids)
        if (!seen[(size_t)id]) seen[(size_t)id] = true, ++n;
    return n;
}

}  // namespace

int main(int argc, char **argv) {
    bool prefill_mode = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--prefill") == 0) prefill_mode = true;

    std::printf("MoE expert path, q4 G128, E=%lld top_k=%lld d=%lld inter=%lld; cold MALL before every launch\n",
                (long long)kE, (long long)kTopK, (long long)kD, (long long)kInter);
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    hipEvent_t start, stop;
    FAF_HIP_CHECK(hipEventCreate(&start), "start");
    FAF_HIP_CHECK(hipEventCreate(&stop), "stop");

    DeviceBuffer<uint8_t> mall_flush(128 * 1024 * 1024, "mall_flush");
    const Q4Device w_gu = synthetic_q4(kE * 2 * kInter, kD, kG, 0x55, "experts.gate_up");
    const Q4Device w_dn = synthetic_q4(kE * kD, kInter, kG, 0x33, "experts.down");

    auto time_fn = [&](auto fn, int iters = 15) -> float {
        fn();
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "warmup");
        float total = 0.0f;
        for (int i = 0; i < iters; ++i) {
            FAF_HIP_CHECK(hipMemsetAsync(mall_flush.get(), 0x5a + (uint8_t)i, mall_flush.size(), stream), "flush");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "flush sync");
            FAF_HIP_CHECK(hipEventRecord(start, stream), "start");
            fn();
            FAF_HIP_CHECK(hipEventRecord(stop, stream), "stop");
            FAF_HIP_CHECK(hipEventSynchronize(stop), "sync");
            float ms = 0.0f;
            FAF_HIP_CHECK(hipEventElapsedTime(&ms, start, stop), "time");
            total += ms;
        }
        return total / (float)iters;
    };

    if (prefill_mode) {
        std::printf("\n[PREFILL] uniform routing (E=%lld, A=%lld), cold MALL before every launch\n",
                    (long long)kE, (long long)kTopK);
        std::printf("%-6s %-10s %-10s %-10s %-10s\n", "M", "math", "gu_ms", "dn_ms", "tot_ms");
        std::mt19937 rng(12345);
        for (int64_t M : {(int64_t)512, (int64_t)1024, (int64_t)4096, (int64_t)8192}) {
            std::vector<int32_t> ids((size_t)(M * kTopK));
            std::uniform_int_distribution<int32_t> dist(0, (int32_t)kE - 1);
            for (auto &id : ids) id = dist(rng);
            const std::vector<float> coef((size_t)(M * kTopK), 1.0f / (float)kTopK);
            auto d_ids = DeviceBuffer<int32_t>::from_host(ids, "route_ids");
            auto d_coef = DeviceBuffer<float>::from_host(coef, "route_coef");
            DeviceBuffer<uint16_t> d_x((size_t)(M * kD), "x");
            std::vector<uint16_t> x_host((size_t)(M * kD), 0x3c00);
            FAF_HIP_CHECK(hipMemcpyAsync(d_x.get(), x_host.data(), x_host.size() * 2, hipMemcpyHostToDevice, stream),
                            "x");
            DeviceBuffer<uint16_t> h_swi((size_t)(M * kTopK * kInter), "h_swi");
            DeviceBuffer<float> partial((size_t)(M * kTopK * kD), "partial");
            DeviceBuffer<uint16_t> y((size_t)(M * kD), "y");
            DeviceBuffer<uint32_t> err(3, "err");
            const size_t ws_bytes = kernels::moe_route_workspace_bytes(M, kTopK, kE);
            DeviceBuffer<uint8_t> ws(ws_bytes, "group_ws");
            kernels::moe_group_routes(d_ids.get(), M, kTopK, kE, ws.get(), ws_bytes, err.get(), stream);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "route");

            const int iters = (M >= 4096) ? 10 : 15;
            auto run_one = [&](const char *label, kernels::MoeMath m) {
                const float ms_gu = time_fn([&] {
                    kernels::linear_q4_experts_gather_grouped_swiglu(d_x.get(), w_gu.view(), kE, ws.get(), ws_bytes, M,
                                                                     kTopK, h_swi.get(), kernels::Act::BF16, m, stream,
                                                                     true, true);
                }, iters);
                const float ms_dn = time_fn([&] {
                    kernels::linear_q4_experts_combine_grouped(h_swi.get(), w_dn.view(), kE, d_ids.get(), d_coef.get(),
                                                               ws.get(), ws_bytes, partial.get(), M, kTopK, y.get(),
                                                               kernels::Act::BF16, m, stream, nullptr, true, true);
                }, iters);
                std::printf("%-6lld %-10s %-10.3f %-10.3f %-10.3f\n", (long long)M, label, ms_gu, ms_dn, ms_gu + ms_dn);
            };
            run_one("auto", kernels::MoeMath::WmmaF16);
            if (M >= 4096) run_one("narrow", kernels::MoeMath::WmmaF16Narrow);
        }
        FAF_HIP_CHECK(hipEventDestroy(start), "destroy");
        FAF_HIP_CHECK(hipEventDestroy(stop), "destroy");
        FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy");
        return 0;
    }

    std::printf("%-3s %-3s %-11s %-11s %-9s %s\n", "T", "U", "ungrouped", "grouped", "delta", "winner");
    std::mt19937 rng(4242);
    for (int64_t T : {(int64_t)6, (int64_t)7, (int64_t)8, (int64_t)9, (int64_t)10}) {
        for (int uniq : {29, 30, 40, 50, 60, 70}) {
            const std::vector<int32_t> ids = routes(T, uniq, rng);
            const std::vector<float> coef((size_t)(T * kTopK), 1.0f / (float)kTopK);
            auto d_ids = DeviceBuffer<int32_t>::from_host(ids, "route_ids");
            auto d_coef = DeviceBuffer<float>::from_host(coef, "route_coef");
            DeviceBuffer<uint16_t> d_x((size_t)(T * kD), "x");
            std::vector<uint16_t> x_host((size_t)(T * kD), 0x3c00);  // BF16 1.0
            FAF_HIP_CHECK(hipMemcpyAsync(d_x.get(), x_host.data(), x_host.size() * 2, hipMemcpyHostToDevice, stream),
                            "x");
            DeviceBuffer<uint16_t> h_swi((size_t)(T * kTopK * kInter), "h_swi");
            DeviceBuffer<float> partial((size_t)(T * kTopK * kD), "partial");
            DeviceBuffer<uint16_t> y((size_t)(T * kD), "y");
            DeviceBuffer<uint32_t> err(3, "err");
            const size_t ws_bytes = kernels::moe_route_workspace_bytes(T, kTopK, kE);
            DeviceBuffer<uint8_t> ws(ws_bytes, "group_ws");

            const float ms_un = time_fn([&] {
                kernels::linear_q4_experts_gather_swiglu(d_x.get(), w_gu.view(), kE, d_ids.get(), T, kTopK,
                                                         h_swi.get(), kernels::Act::BF16, err.get(), stream);
                kernels::linear_q4_experts_combine(h_swi.get(), w_dn.view(), kE, d_ids.get(), d_coef.get(), T, kTopK,
                                                   y.get(), kernels::Act::BF16, err.get(), stream);
            });
            const float ms_gr = time_fn([&] {
                kernels::moe_group_routes(d_ids.get(), T, kTopK, kE, ws.get(), ws_bytes, err.get(), stream);
                kernels::linear_q4_experts_gather_grouped_swiglu(d_x.get(), w_gu.view(), kE, ws.get(), ws_bytes, T,
                                                                 kTopK, h_swi.get(), kernels::Act::BF16,
                                                                 kernels::MoeMath::WmmaF16Narrow, stream);
                kernels::linear_q4_experts_combine_grouped(h_swi.get(), w_dn.view(), kE, d_ids.get(), d_coef.get(),
                                                           ws.get(), ws_bytes, partial.get(), T, kTopK, y.get(),
                                                           kernels::Act::BF16, kernels::MoeMath::WmmaF16Narrow,
                                                           stream);
            });
            std::printf("%-3lld %-3d %-11.3f %-11.3f %+-9.3f %s\n", (long long)T, unique_of(ids), ms_un, ms_gr,
                        ms_gr - ms_un, ms_un < ms_gr ? "ungrouped" : "grouped");
        }
    }
    FAF_HIP_CHECK(hipEventDestroy(start), "destroy");
    FAF_HIP_CHECK(hipEventDestroy(stop), "destroy");
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy");
    return 0;
}
