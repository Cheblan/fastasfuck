#include "common/check.hpp"
#include "formats/ngram_table.hpp"
#include "runtime/ngram_table.hpp"
#include "serve/memory_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace strix;

namespace {

uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

void test_plan_memory() {
    constexpr uint64_t GiB = 1ull << 30;
    auto st = [](int64_t n) -> uint64_t { return (uint64_t)n * 26214u; };  // ~6.4 GiB at 262k

    // 1. Default off: row cache preserved.
    {
        MemoryPlanInput in;
        in.mem_available = 40 * GiB;
        in.gpu_bytes = 66 * GiB;
        in.prompt_cache = true;
        in.ram_margin = 8 * GiB;
        in.capacity = 262144;
        in.state_bytes = st;
        in.row_cache_rows = 16777216;
        in.row_cache_row_bytes = 191;
        in.row_cache_min_rows = 1 << 18;
        in.ngram_in_ram = false;
        const MemoryPlan p = plan_memory(in);
        STRIX_CHECK(!p.refuse, "off: expected fit, got: ", p.refusal);
        STRIX_CHECK(p.row_cache_rows == 16777216, "off: expected row cache unchanged");
    }

    // 2. ngram-in-ram = on, fits (e.g. Qwen4 19.4 GiB table with enough headroom): row-LRU forced to 0.
    {
        MemoryPlanInput in;
        in.mem_available = 60 * GiB;
        in.gpu_bytes = 25 * GiB;
        in.prompt_cache = true;
        in.ram_margin = 8 * GiB;
        in.capacity = 262144;
        in.state_bytes = st;
        in.row_cache_rows = 16777216;
        in.row_cache_row_bytes = 191;
        in.row_cache_min_rows = 1 << 18;
        in.ngram_in_ram = true;
        in.ngram_table_bytes = (uint64_t)(19.37 * (double)GiB);
        in.ngram_table_preallocated = false;
        const MemoryPlan p = plan_memory(in);
        STRIX_CHECK(!p.refuse, "on (fit): expected fit, got: ", p.refusal);
        STRIX_CHECK(p.row_cache_rows == 0, "on (fit): expected row_cache_rows == 0, got ", p.row_cache_rows);
    }

    // 3. ngram-in-ram = on, Qwen3.8 48.3 GiB table + 66.3 GiB weights on 128 GiB UMA -> fail-fast (adapt=false).
    {
        MemoryPlanInput in;
        in.adapt = false;
        in.mem_available = 55 * GiB;  // ~128 - 66.3 - OS
        in.gpu_bytes = (uint64_t)(66.3 * (double)GiB);
        in.prompt_cache = true;
        in.ram_margin = 8 * GiB;
        in.capacity = 262144;
        in.state_bytes = st;
        in.row_cache_rows = 16777216;
        in.row_cache_row_bytes = 191;
        in.row_cache_min_rows = 1 << 18;
        in.ngram_in_ram = true;
        in.ngram_table_bytes = (uint64_t)(48.3 * (double)GiB);
        in.ngram_table_preallocated = false;
        const MemoryPlan p = plan_memory(in);
        STRIX_CHECK(p.refuse, "on (overflow, fail): expected refuse");
        STRIX_CHECK(p.refusal.find("ngram-in-ram = off") != std::string::npos,
                    "on (overflow, fail): expected ngram-in-ram = off hint, got: ", p.refusal);
        STRIX_CHECK(p.refusal.find("slot-capacity") != std::string::npos,
                    "on (overflow, fail): expected capacity options hint, got: ", p.refusal);
    }

    // 4. ngram-in-ram = on, overflow with adapt=true -> still refuses (resident table is mandatory).
    {
        MemoryPlanInput in;
        in.adapt = true;
        in.mem_available = 50 * GiB;
        in.gpu_bytes = (uint64_t)(66.3 * (double)GiB);
        in.prompt_cache = false;
        in.capacity = 262144;
        in.state_bytes = st;
        in.ngram_in_ram = true;
        in.ngram_table_bytes = (uint64_t)(48.3 * (double)GiB);
        in.ngram_table_preallocated = false;
        const MemoryPlan p = plan_memory(in);
        STRIX_CHECK(p.refuse, "on (overflow, adapt): expected refuse");
        STRIX_CHECK(p.refusal.find("ngram-in-ram = off") != std::string::npos,
                    "on (overflow, adapt): expected ngram-in-ram = off hint, got: ", p.refusal);
    }

    // 5. ngram_table_preallocated = true: MemAvailable already dropped, no double count.
    {
        MemoryPlanInput in;
        in.adapt = false;
        in.mem_available = 20 * GiB;
        in.gpu_bytes = 25 * GiB;
        in.prompt_cache = true;
        in.ram_margin = 8 * GiB;
        in.capacity = 262144;
        in.state_bytes = st;
        in.ngram_in_ram = true;
        in.ngram_table_bytes = (uint64_t)(19.37 * (double)GiB);
        in.ngram_table_preallocated = true;
        const MemoryPlan p = plan_memory(in);
        STRIX_CHECK(!p.refuse, "on (preallocated): expected fit without double-counting, got: ", p.refusal);
        STRIX_CHECK(p.row_cache_rows == 0, "on (preallocated): expected row_cache_rows == 0");
    }

    std::cout << "PASS: plan_memory (off / on fit / on fail-fast / adapt refuse / preallocated)" << std::endl;
}

void test_resident_gather_bit_exact() {
    namespace fs = std::filesystem;
    const std::string path =
        "/tmp/faf_test_ngram_in_ram_" + std::to_string((long long)::getpid()) + ".table";
    if (fs::exists(path)) fs::remove(path);

    // Build a > 2 MiB synthetic Q8Row table so THP alignment spans multiple 2 MiB pages.
    constexpr int64_t kRowDim = 160;
    constexpr int64_t kRows = 20000;  // 20000 * 162 B = 3.24 MiB -> aligned 4 MiB
    NgramTableInfo info;
    info.rows = kRows;
    info.row_dim = kRowDim;
    info.dtype = NgramDtype::Q8Row;
    info.params.table_rows = kRows;
    info.params.eos = 0;
    info.params.multipliers = {1, 3, 7};
    for (size_t h = 0; h < 16; ++h) {
        info.params.vocab[h] = kRows;
        info.params.offset[h] = 0;
    }
    info.source_fingerprint = "test_fp";
    info.converter_git = "test";

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.04f, 0.04f);
    std::vector<uint16_t> bf16((size_t)kRows * kRowDim);
    for (uint16_t &v : bf16) v = f32_to_bf16_rne(dist(rng));

    {
        NgramTableWriter w(path, info);
        w.write_rows(bf16.data(), kRows);
        w.finish();
    }

    {
        NgramTableRows off_src(path, 0, /*in_ram=*/false);
        NgramTableRows on_src(path, 16384, /*in_ram=*/true);
        STRIX_CHECK(on_src.in_ram(), "expected in_ram() == true");
        STRIX_CHECK(on_src.cache_rows() == 0, "expected cache_rows() == 0 when in_ram = true");
        STRIX_CHECK(on_src.resident_bytes() == (4ull << 20), "expected 4 MiB aligned resident bytes, got ",
                    on_src.resident_bytes());

        // prefetch must be a no-op in RAM mode
        std::vector<int64_t> pre_ids = {0, 1, 2, 100, 19999};
        on_src.prefetch(pre_ids.data(), (int64_t)pre_ids.size());
        STRIX_CHECK(on_src.stats().prefetched == 0, "expected prefetch no-op");

        // Compare small batch (serial path) and large batch (parallel path >= 256) with duplicates & reverse order
        std::uniform_int_distribution<int64_t> id_dist(0, kRows - 1);
        for (int64_t n : {1, 7, 64, 255, 256, 4096}) {
            std::vector<int64_t> ids((size_t)n);
            for (int64_t i = 0; i < n; ++i) {
                ids[(size_t)i] = (i % 5 == 0 && i > 0) ? ids[(size_t)(i - 1)] : id_dist(rng);
            }
            std::vector<uint16_t> out_off((size_t)n * kRowDim), out_on((size_t)n * kRowDim);
            off_src.gather(ids.data(), n, out_off.data());
            on_src.gather(ids.data(), n, out_on.data());
            STRIX_CHECK(std::memcmp(out_off.data(), out_on.data(), (size_t)n * kRowDim * sizeof(uint16_t)) == 0,
                        "bit mismatch between off and on for n = ", n);
        }

        // Verify boundary rows
        std::vector<int64_t> edge_ids = {0, kRows - 1, 0, kRows - 1};
        std::vector<uint16_t> out_off(4 * kRowDim), out_on(4 * kRowDim);
        off_src.gather(edge_ids.data(), 4, out_off.data());
        on_src.gather(edge_ids.data(), 4, out_on.data());
        STRIX_CHECK(std::memcmp(out_off.data(), out_on.data(), out_off.size() * sizeof(uint16_t)) == 0,
                    "bit mismatch on boundary rows");

        const auto st = on_src.stats();
        STRIX_CHECK(st.reads == 0, "in_ram: expected 0 file reads during gather, got ", st.reads);
        STRIX_CHECK(st.hits == st.requested, "in_ram: expected all requested rows served as hits");
    }

    fs::remove(path);
    std::cout << "PASS: NgramTableRows resident gather bit-exact (off == on)" << std::endl;
}

}  // namespace

int main() {
    test_plan_memory();
    test_resident_gather_bit_exact();
    std::cout << "ALL ngram-in-ram tests PASSED!" << std::endl;
    return 0;
}
