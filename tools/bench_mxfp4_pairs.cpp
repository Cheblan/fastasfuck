// Mistral 5 Nano's expert w2 combine (512 experts of 768 x 4096, 10 a row): the row-major pack against pair tiles
// (FAF_MXFP4_PAIRS=1), by rows M and by the share of input pairs with a nonzero value.
//
// Each launch takes other experts than the one before, so that the weights come from DRAM, as in a forward, where
// every layer has its own. Routes are 10 distinct experts a row out of a pool of 256, which gives about the number of
// distinct experts of real text (66 at M = 8, 114 at M = 16, 181 at M = 32). Rows are independent, while on real text
// neighbours share many active pairs, so the pair tiles read less there. Real activations have 44% active pairs on
// average (MoE layers 5, 7 and 9, long chat inputs): those lines and the grouped ones decide, against the limit next to
// them. "same" is the worst case, every row with the same 10 experts: the pair kernel reads w2 once per 8 rows.
//
// Run: bench_mxfp4_pairs [largest M = 8192] [experts = 512] [rounds = 7]

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/linear_q4.hpp"
#include "kernels/moe_grouped.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qweight.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

constexpr int64_t K = 768, I = 4096, A = 10;

struct Times {
    double med = 0.0, lo = 0.0, hi = 0.0;  // us a launch, over the rounds
};

Times summary(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return {v[v.size() / 2], v.front(), v.back()};
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const int64_t max_m = argc > 1 ? std::atoll(argv[1]) : 8192, E = argc > 2 ? std::atoll(argv[2]) : 512;
        const int rounds = argc > 3 ? std::atoi(argv[3]) : 7;
        FAF_CHECK(E >= 2 * A && rounds >= 1, "bench_mxfp4_pairs: needs at least 20 experts and 1 round");
        hipStream_t stream = nullptr;
        FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
        std::mt19937_64 rng(1);

        // Two packs of the same codes, 2 x 0.8 GiB at 512 experts. Timing doesn't depend on the values.
        const int64_t N = E * K;
        std::vector<uint8_t> codes(K * (I / 2));
        for (auto &b : codes) b = (uint8_t)rng();
        DeviceBuffer<uint8_t> q0(N * (I / 2), "q0"), s0(N * (I / 32), "s0");
        DeviceBuffer<uint8_t> q1(N * (I / 2), "q1"), s1(N * (I / 32), "s1");
        for (auto *q : {&q0, &q1}) {
            for (int64_t e = 0; e < E; ++e) {
                FAF_HIP_CHECK(hipMemcpy(q->get() + e * (int64_t)codes.size(), codes.data(), codes.size(),
                                        hipMemcpyHostToDevice),
                                "codes");
            }
        }
        for (auto *s : {&s0, &s1}) FAF_HIP_CHECK(hipMemsetAsync(s->get(), 120, s->size(), stream), "scales");
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
        Mxfp4DeviceView rows{q0.get(), s0.get(), N, I, 32}, pairs{q1.get(), s1.get(), N, I, 32};
        repack_to_pair_tiles({&pairs}, K, "bench");  // logs the time of 1 of the model's 29 tensors
        FAF_CHECK(pairs.layout == WeightLayout::PairTile256, "repack_to_pair_tiles kept the pack row-major");

        auto d_norm = DeviceBuffer<float>::from_host(std::vector<float>(K, 1.0f), "norm");
        auto d_err = DeviceBuffer<uint32_t>::from_host(std::vector<uint32_t>(4, 0u), "err");
        std::printf("w2 combine with RMSNorm, us a launch: median (min-max) of %d rounds, old and new interleaved\n",
                    rounds);
        std::printf("%6s %9s %9s | %26s | %26s | %6s\n", "M", "pairs", "experts", "row-major", "pair tiles", "ratio");

        // One line of the table. limit: the largest acceptable ratio, 0 = none.
        auto run = [&](int64_t M, double density, double limit, bool same = false) {
            const bool grouped = M > kSmallDedupMaxM;
            const double on = 1.0 - std::sqrt(1.0 - density);  // the share of single inputs, which are independent
            const int64_t S = M * A, ld = grouped ? I + 64 : I;
            const int sets = grouped ? 2 : 16;

            DeviceBuffer<uint16_t> d_h(S * ld, "h"), d_y(M * K, "y");
            if (grouped) {  // the grouped kernels read every input
                FAF_HIP_CHECK(hipMemsetAsync(d_h.get(), 0x3C, S * ld * 2, stream), "h");
            } else {
                std::vector<uint16_t> h(S * ld);
                std::uniform_real_distribution<double> u(0.0, 1.0);
                for (auto &v : h) v = u(rng) < on ? (uint16_t)(0x3C00 + rng() % 0x480) : 0;
                d_h.upload(h);
            }
            DeviceBuffer<float> d_partial(S * K, "partial");
            auto d_coef = DeviceBuffer<float>::from_host(std::vector<float>(S, 0.1f), "coef");
            const size_t ws_bytes = grouped ? moe_route_workspace_bytes(M, A, E) : moe_dedup_small_bytes(M, A);
            std::vector<DeviceBuffer<int32_t>> d_ids;
            std::vector<DeviceBuffer<uint8_t>> d_ws;
            double distinct = 0.0;
            std::vector<int32_t> all(E), ids(S);
            std::iota(all.begin(), all.end(), 0);
            for (int k = 0; k < sets; ++k) {
                std::shuffle(all.begin(), all.end(), rng);
                std::vector<int32_t> pool(all.begin(), all.begin() + (grouped ? E : std::max(A, E / 2)));
                std::vector<bool> seen(E, false);
                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t a = 0; a < A && !(same && m > 0); ++a) {
                        std::swap(pool[a], pool[a + (int64_t)(rng() % (pool.size() - a))]);
                    }
                    for (int64_t a = 0; a < A; ++a) {
                        ids[m * A + a] = pool[a];
                        if (!seen[pool[a]]) seen[pool[a]] = true, distinct += 1.0 / sets;
                    }
                }
                d_ids.push_back(DeviceBuffer<int32_t>::from_host(ids, "ids"));
                d_ws.emplace_back(ws_bytes, "ws");
                if (grouped) {
                    moe_group_routes(d_ids[k].get(), M, A, E, d_ws[k].get(), ws_bytes, d_err.get(), stream);
                } else if (M > 1) {
                    moe_dedup_small(d_ids[k].get(), M, A, E, d_ws[k].get(), ws_bytes, d_err.get(), stream);
                }
            }

            auto time_us = [&](const Mxfp4DeviceView &w2) {
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
                const auto t0 = std::chrono::steady_clock::now();
                for (int k = 0; k < sets; ++k) {
                    if (M == 1) {
                        linear_mxfp4_experts_combine(d_h.get(), w2, E, d_ids[k].get(), d_coef.get(), M, A, d_y.get(),
                                                     Act::BF16, stream, d_partial.get(), d_norm.get(), 1e-5f);
                    } else if (!grouped) {
                        linear_mxfp4_experts_combine_dedup(d_h.get(), w2, E, d_ids[k].get(), d_coef.get(),
                                                           d_ws[k].get(), ws_bytes, d_partial.get(), M, A, d_y.get(),
                                                           Act::BF16, stream, d_norm.get(), 1e-5f);
                    } else {
                        linear_mxfp4_experts_combine_grouped(d_h.get(), w2, E, d_ids[k].get(), d_coef.get(),
                                                             d_ws[k].get(), ws_bytes, d_partial.get(), M, A, d_y.get(),
                                                             Act::BF16, stream, d_norm.get(), 1e-5f, ld);
                    }
                }
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / sets;
            };
            std::vector<double> t_old, t_new;
            (void)time_us(rows), (void)time_us(pairs);  // warmup
            for (int r = 0; r < rounds; ++r) {
                const bool new_first = r & 1;
                if (new_first) t_new.push_back(time_us(pairs));
                t_old.push_back(time_us(rows));
                if (!new_first) t_new.push_back(time_us(pairs));
            }
            const Times o = summary(t_old), n = summary(t_new);
            const double ratio = n.med / o.med;
            std::printf("%6lld %3.0f%% %4s %9.0f | %8.1f (%7.1f-%7.1f) | %8.1f (%7.1f-%7.1f) | %6.2f", (long long)M,
                        100.0 * density, same ? "same" : "", distinct, o.med, o.lo, o.hi, n.med, n.lo, n.hi, ratio);
            if (limit > 0.0) std::printf("  limit %.2f: %s", limit, ratio <= limit ? "go" : "STOP");
            std::printf("\n");
            std::fflush(stdout);
        };

        for (int64_t M : {1, 2, 4, 8, 16, 24, 32}) {
            if (M > max_m) break;
            for (double density : {0.0, 0.20, 0.33}) run(M, density, 0.0);
            run(M, 0.44, M == 1 ? 0.76 : M == 8 ? 0.75 : 1.0);
            for (double density : {0.50, 1.0}) run(M, density, 0.0);
            if (M > 1) run(M, 0.44, 0.0, true);
        }
        for (int64_t M : {64, 512, 2048, 8192}) {
            if (M <= max_m) run(M, 1.0, 1.03);  // 3% for noise
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_mxfp4_pairs: %s\n", e.what());
        return 1;
    }
}
