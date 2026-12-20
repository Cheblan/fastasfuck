// Dense GEMV at the served verify shapes, sweeping the row count M: is MR = 8 (linear_q4/q6's exact unroll, 176
// VGPR vs 112 at MR = 4) slower per launch than MR = 4 at the same weight volume, or does the engine's Stream 0
// drop (215 -> 150 GB/s at T = 8 in the rocprof trace) come from sharing the GPU with the other kernels?
//
// Shapes are the three that carry Stream 0's dense GEMV in a verify round (Qwen 3.8-Flash-Next, 48 layers):
//   linear_attn.in_proj   q4 [16480 x 2560] G128      (gdn_in)
//   o_proj + gdn out      q6 [ 2560 x 6144] G64       (gdn_out, attn_o)
//   self_attn.qkv         q6 [13952 x 2560] G64       (attn_qkv)
//
// The weight copies rotate so each timed launch reads a buffer the previous ones did not touch (MALL is 32 MB).
// Every row of every M is checked bitwise against that row's own single-row launch (M = 1 on row r).
//
// What this bench settled (gfx1151, cold cache, M = 8, gdn_in q4 - 154.9 us baseline, 149 GB/s):
//   * MR = 8 is not a regression relative to MR = 4 in cost per token: 19.4 vs 26.7 us/row; a launch at M = 8 moves
//     the same weights as M = 4, so 'GB/s per launch' must fall when the rows double. That metric misled a first
//     read of the rocprof trace (215 -> 150 GB/s across T = 4 -> 8).
//   * It is not occupancy-bound either. Four restructures were measured and all lose:
//       - stage 2 rows of x at a time (VGPR 193 -> 92):  130 GB/s
//       - stage 4 rows at a time:                        126 GB/s
//       - cooperative LDS stage of x + xsum per K step:  177.9 us, VGPR 51-67
//       - cooperative LDS stage of the whole K (one barrier, conflict-free [j][row][chunk] order): 353.3 us
//     With 51 VGPR the kernel could run four blocks per CU and is still slower, so the redundant x reads (675 MB of
//     L1/L2 traffic at M = 8) and the duplicate xsum dot2s are hidden behind the weight stream - they are free -
//     while the LDS traffic and the barrier that sharing them needs are not. The gap to the Roofline at M = 8 is the
//     16 serial dot2 chains per row that bit-identity requires, not the register staging.
//
// Run: bench_linear_m

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "formats/q4.hpp"
#include "formats/q6.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/linear_q6.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/q4_device.hpp"
#include "runtime/q6_device.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using faf::DeviceBuffer;
using faf::Q4Device;
using faf::Q6Device;
namespace kernels = faf::kernels;

namespace {

constexpr int kM = 12;  // rows the activations buffer holds

template <typename T>
std::vector<T> read_back(const T *dev, size_t n, hipStream_t stream) {
    std::vector<T> host(n);
    FAF_HIP_CHECK(hipMemcpyAsync(host.data(), dev, n * sizeof(T), hipMemcpyDeviceToHost, stream), "read back");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "read back sync");
    return host;
}

double ms_of(hipEvent_t a, hipEvent_t b, int reps) {
    float ms = 0.0f;
    FAF_HIP_CHECK(hipEventElapsedTime(&ms, a, b), "elapsed");
    return (double)ms / (double)reps;
}

struct Shape {
    const char *name;
    int bits;
    int64_t N, K, G;
};

}  // namespace

int main() {
    const Shape shapes[] = {{"gdn_in   q4", 4, 16480, 2560, 128},
                            {"o_proj   q6", 6, 2560, 6144, 64},
                            {"qkv      q6", 6, 13952, 2560, 64}};
    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream create");
    std::mt19937_64 rng(11);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    for (const Shape &s : shapes) {
        std::vector<float> w((size_t)(s.N * s.K));
        for (float &v : w) v = 0.02f * gauss(rng);
        std::vector<uint16_t> x_host((size_t)(kM * s.K));
        for (uint16_t &v : x_host) v = faf::f32_to_bf16_bits(0.5f * gauss(rng));
        auto d_x = DeviceBuffer<uint16_t>::from_host(x_host, "bench x");
        DeviceBuffer<uint16_t> d_y((size_t)(kM * s.N), "bench y");

        const size_t wbytes = s.bits == 4 ? (size_t)(s.N * s.K / 2 + s.N * s.K / s.G * 4)
                                          : (size_t)(s.N * s.K * 3 / 4 + s.N * s.K / s.G * 4);
        const int copies = (int)std::max<int64_t>(4, (int64_t)(96e6 / (double)wbytes));
        std::printf("\n%s  N=%lld K=%lld G=%lld  %.1f MB/copy, %d copies\n", s.name, (long long)s.N, (long long)s.K,
                    (long long)s.G, (double)wbytes / 1e6, copies);
        std::printf("  %-4s %-11s %-9s %-9s %-6s %-13s\n", "M", "us/launch", "GB/s", "MB/launch", "us/row",
                    "row0 vs M=1");

        std::vector<Q4Device> d4;
        std::vector<Q6Device> d6;
        if (s.bits == 4) {
            const faf::Q4Weight q = faf::quantize_q4(w.data(), s.N, s.K, s.G);
            for (int i = 0; i < copies; ++i) d4.push_back(Q4Device::upload(q, "w4 " + std::to_string(i)));
        } else {
            const faf::Q6Weight q = faf::quantize_q6(w.data(), s.N, s.K, s.G);
            for (int i = 0; i < copies; ++i) d6.push_back(Q6Device::upload(q, "w6 " + std::to_string(i)));
        }

        // Per-row references: row r must be identical whatever M is, so build it with a single-row launch on x's
        // row r and compare every M against that.
        std::vector<std::vector<float>> ref_rows((size_t)kM);
        for (int64_t r = 0; r < kM; ++r) {
            if (s.bits == 4) kernels::linear_q4(d_x.get() + r * s.K, d4[0].view(), d_y.get(), 1,
                                                kernels::Act::BF16, stream);
            else kernels::linear_q6(d_x.get() + r * s.K, d6[0].view(), d_y.get(), 1, kernels::Act::BF16, stream);
            const std::vector<uint16_t> yr = read_back(d_y.get(), (size_t)s.N, stream);
            ref_rows[(size_t)r].resize((size_t)s.N);
            for (int64_t j = 0; j < s.N; ++j) ref_rows[(size_t)r][(size_t)j] = faf::bf16_bits_to_f32(yr[(size_t)j]);
        }
        for (const int64_t M : {(int64_t)1, (int64_t)2, (int64_t)3, (int64_t)4, (int64_t)5, (int64_t)6, (int64_t)7, (int64_t)8, (int64_t)9, (int64_t)10, (int64_t)11, (int64_t)12}) {
            const int reps = 40;
            auto run = [&](int copy) {
                if (s.bits == 4) kernels::linear_q4(d_x.get(), d4[(size_t)copy].view(), d_y.get(), M,
                                                    kernels::Act::BF16, stream);
                else kernels::linear_q6(d_x.get(), d6[(size_t)copy].view(), d_y.get(), M, kernels::Act::BF16, stream);
            };
            run(0);
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "warmup");
            hipEvent_t e0, e1;
            FAF_HIP_CHECK(hipEventCreate(&e0), "event");
            FAF_HIP_CHECK(hipEventCreate(&e1), "event");
            FAF_HIP_CHECK(hipEventRecord(e0, stream), "record");
            for (int r = 0; r < reps; ++r) run(r % copies);
            FAF_HIP_CHECK(hipEventRecord(e1, stream), "record");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
            const double ms = ms_of(e0, e1, reps);
            FAF_HIP_CHECK(hipEventDestroy(e0), "destroy");
            FAF_HIP_CHECK(hipEventDestroy(e1), "destroy");

            const std::vector<uint16_t> y = read_back(d_y.get(), (size_t)(M * s.N), stream);
            // Every row of this launch against that row's own single-row launch.
            bool same = true;
            {
                std::vector<float> got((size_t)s.N);
                for (int64_t r = 0; r < M && same; ++r) {
                    for (int64_t j = 0; j < s.N; ++j) got[(size_t)j] = faf::bf16_bits_to_f32(y[(size_t)(r * s.N + j)]);
                    same = std::memcmp(got.data(), ref_rows[(size_t)r].data(), got.size() * 4) == 0;
                    if (!same) std::printf("      row %lld of M=%lld differs\n", (long long)r, (long long)M);
                }
            }
            // GB/s: one pass over the weight plus the activations it reads and the rows it writes.
            const double mb = (double)wbytes / 1e6 + (double)(M * s.K + M * s.N) * 2 / 1e6;
            std::printf("  %-4lld %-11.2f %-9.1f %-9.1f %-6.2f %-13s\n", (long long)M, ms * 1000.0, mb / ms, mb,
                        ms * 1000.0 / (double)M, same ? "bit-exact" : "DIFFERS");
        }
    }
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy");
    return 0;
}
