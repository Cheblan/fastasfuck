#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/attention_mqa.hpp"
#include "kernels/kv8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strix;
using namespace strix::kernels;

template <typename T>
struct DevBuf {
    T *p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        STRIX_HIP_CHECK(hipMalloc(&p, count * sizeof(T)), "hipMalloc");
    }
    ~DevBuf() {
        if (p) (void)hipFree(p);
    }
};

static inline uint16_t f32_to_bf16(float x) {
    uint32_t b;
    __builtin_memcpy(&b, &x, 4);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return static_cast<uint16_t>(b >> 16);
}

static double bench_ms(hipEvent_t e0, hipEvent_t e1, int iters, auto fn) {
    fn();
    STRIX_HIP_CHECK(hipDeviceSynchronize(), "warmup");
    STRIX_HIP_CHECK(hipEventRecord(e0, nullptr), "e0");
    for (int i = 0; i < iters; ++i) fn();
    STRIX_HIP_CHECK(hipEventRecord(e1, nullptr), "e1");
    STRIX_HIP_CHECK(hipEventSynchronize(e1), "sync");
    float ms = 0.0f;
    STRIX_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1), "elapsed");
    return static_cast<double>(ms) / iters;
}

int main(int argc, char **argv) {
    const bool dump_only = (argc >= 2 && std::string(argv[1]) == "--dump");
    const char *dump_path = (argc >= 3) ? argv[2] : nullptr;

    constexpr int64_t Hq = 16;
    constexpr int64_t D = 256;
    constexpr int64_t topk = 2048;
    constexpr float scale = 1.0f / 16.0f;

    const int64_t T = (argc >= 4) ? std::atoll(argv[3]) : (dump_only ? 128 : 16384);
    const int64_t pos0 = (argc >= 5) ? std::atoll(argv[4]) : (dump_only ? 4096 : 16384);
    const int64_t total_kv = pos0 + T;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_int_distribution<int32_t> idist(0, static_cast<int32_t>(std::max<int64_t>(0, pos0 - 1)));

    std::vector<uint16_t> h_q(static_cast<size_t>(T * Hq * D));
    std::vector<uint16_t> h_k(static_cast<size_t>(total_kv * D));
    std::vector<uint16_t> h_v(static_cast<size_t>(total_kv * D));
    std::vector<int32_t> h_topk(static_cast<size_t>(T * topk));
    for (auto &x : h_q) x = f32_to_bf16(dist(rng));
    for (auto &x : h_k) x = f32_to_bf16(dist(rng));
    for (auto &x : h_v) x = f32_to_bf16(dist(rng));
    for (int64_t t = 0; t < T; ++t) {
        // Realistic sorted-ish sparse indices in [0, pos0 + t]
        for (int64_t j = 0; j < topk; ++j) {
            h_topk[static_cast<size_t>(t * topk + j)] = idist(rng);
        }
    }

    DevBuf<uint16_t> d_q(h_q.size());
    DevBuf<uint16_t> d_sk(h_k.size());
    DevBuf<uint16_t> d_sv(h_v.size());
    DevBuf<int32_t> d_topk(h_topk.size());
    DevBuf<uint16_t> d_out(h_q.size());
    // Exact tail buffer (for pos >= g0): dummy zeroed pages since g0 = exact_from(pos)
    constexpr int64_t kExactMax = 64;
    DevBuf<uint16_t> d_kex(static_cast<size_t>(kExactMax * D));
    DevBuf<uint16_t> d_vex(static_cast<size_t>(kExactMax * D));

    STRIX_HIP_CHECK(hipMemcpy(d_q.p, h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice), "q");
    STRIX_HIP_CHECK(hipMemcpy(d_sk.p, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice), "sk");
    STRIX_HIP_CHECK(hipMemcpy(d_sv.p, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice), "sv");
    STRIX_HIP_CHECK(hipMemcpy(d_topk.p, h_topk.data(), h_topk.size() * 4, hipMemcpyHostToDevice), "topk");
    STRIX_HIP_CHECK(hipMemcpy(d_kex.p, h_k.data() + (total_kv - kExactMax) * D, kExactMax * D * 2, hipMemcpyHostToDevice), "kex");
    STRIX_HIP_CHECK(hipMemcpy(d_vex.p, h_v.data() + (total_kv - kExactMax) * D, kExactMax * D * 2, hipMemcpyHostToDevice), "vex");

    Kv8View kv{};
    kv.W = D;
    kv.staged_k = d_sk.p;
    kv.staged_v = d_sv.p;
    kv.staged_rows = total_kv;
    kv.k_new = d_sk.p + pos0 * D;
    kv.v_new = d_sv.p + pos0 * D;
    kv.new_ts = D;
    kv.pos0 = pos0;
    kv.capacity = total_kv;

    const bool use_exact = (std::getenv("FAF_DSA_EXACT") != nullptr);
    const AttnPrecision prec = use_exact ? AttnPrecision::Exact : AttnPrecision::Fast;
    if (dump_only && dump_path) {
        dsa_mqa_attention_kv8(d_q.p, kv, d_topk.p, d_out.p, T, pos0, Hq, D, topk, scale, Act::BF16, nullptr, nullptr, prec);
        STRIX_HIP_CHECK(hipDeviceSynchronize(), "sync");
        std::vector<uint16_t> h_out(h_q.size());
        STRIX_HIP_CHECK(hipMemcpy(h_out.data(), d_out.p, h_out.size() * 2, hipMemcpyDeviceToHost), "out");
        FILE *f = std::fopen(dump_path, "wb");
        if (!f) { std::perror("fopen"); return 1; }
        std::fwrite(h_out.data(), 2, h_out.size(), f);
        std::fclose(f);
        std::printf("dumped %zu bf16 to %s\n", h_out.size(), dump_path);
        return 0;
    }

    hipEvent_t e0, e1;
    STRIX_HIP_CHECK(hipEventCreate(&e0), "e0");
    STRIX_HIP_CHECK(hipEventCreate(&e1), "e1");
    const double ms = bench_ms(e0, e1, 5, [&] {
        dsa_mqa_attention_kv8(d_q.p, kv, d_topk.p, d_out.p, T, pos0, Hq, D, topk, scale, Act::BF16, nullptr, nullptr, prec);
    });
    const double flops = static_cast<double>(T) * 4.0 * Hq * D * topk;
    const double tf = flops / (ms * 1e9);
    std::printf("DSA MQA (T=%lld, pos0=%lld, topk=%lld): %.3f ms/layer (x8 = %.1f ms) | %.2f TFLOPS\n",
                (long long)T, (long long)pos0, (long long)topk, ms, ms * 8.0, tf);
    return 0;
}
