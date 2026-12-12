// CPU only. Build against either revision with the same compiler and flags:
// g++ -std=c++20 -O3 -march=native -flto -DNDEBUG -I. tools/bench_logprob.cpp serve/sampler.cpp -o bench_logprob
// One untimed pass, then five trials. Single-thread process CPU time excludes descheduling on shared hosts.
#include "serve/sampler.hpp"

#include <cstdio>
#include <ctime>
#include <random>
#include <utility>

int main() {
    constexpr int n = 248077, stride = 248320, rows = 32;
    std::mt19937 rng(42);
    std::normal_distribution<float> normal(0, 3);
    std::vector<float> data(rows * stride);
    for (float &v : data) v = normal(rng);
    const auto logits = strix::LogitRows::from_full(std::move(data), stride);

    std::puts("history,top_logprobs,trial,cpu_us_per_row,checksum");
    for (int history : {0, 128, 4096}) {
        strix::SamplingParams p;
        p.temperature = 0;
        if (history) {
            p.repetition_penalty = 1.1;
            p.presence_penalty = 0.5;
            p.frequency_penalty = 0.25;
        }
        strix::Sampler sampler(p, n);
        for (int i = 0; i < history; ++i) sampler.observe((i * 7919) % n);
        // -1 measures greedy sample alone. 0 and 5 include the server's follow-up logprob call.
        for (int k : {-1, 0, 5}) {
            const int calls = k < 0 ? 32 * rows : rows;
            for (int trial = 0; trial <= 5; ++trial) {
                double checksum = 0;
                const auto start = std::clock();
                for (int i = 0; i < calls; ++i) {
                    const int r = i % rows;
                    const auto id = sampler.sample(logits, r);
                    checksum += id;
                    if (k < 0) continue;
                    const auto lp = sampler.compute_logprob(logits, r, id, k);
                    checksum += lp.logprob;
                    for (const auto &e : lp.top) checksum += (double)e.id + e.logprob;
                }
                const auto elapsed = std::clock() - start;
                if (trial) std::printf("%d,%d,%d,%.3f,%.12f\n", history, k, trial,
                                       1e6 * elapsed / CLOCKS_PER_SEC / calls, checksum);
            }
        }
    }
}
