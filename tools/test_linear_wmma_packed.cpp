#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/hip_runtime.hpp"
#include "formats/q4.hpp"
#include "formats/q5.hpp"
#include "formats/q6.hpp"
#include "formats/q8.hpp"
#include "kernels/linear_wmma.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strix;
using namespace strix::kernels;

namespace {

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

template <typename T>
struct DevMem {
    T *p = nullptr;
    explicit DevMem(size_t n) {
        if (n) STRIX_HIP_CHECK(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
    }
    ~DevMem() {
        if (p) (void)hipFree(p);
    }
    DevMem(const DevMem &) = delete;
    DevMem &operator=(const DevMem &) = delete;
};

template <int BITS>
struct WeightPack {
    std::vector<uint8_t> q;
    std::vector<uint16_t> scale, minv;
};

template <int BITS>
WeightPack<BITS> make_weights(int64_t N, int64_t K, int64_t G, bool p16) {
    WeightPack<BITS> wp;
    const int64_t groups = K / G;
    const int64_t N_pad = p16 ? ((N + 15) & ~int64_t(15)) : N;
    if (p16) {
        const int64_t tiles_n = N_pad / 16;
        const int64_t tile_bytes = (BITS == 5) ? 320 : (BITS == 6 ? 384 : 256);
        const int64_t k_tiles = (BITS == 8) ? (K / 16) : (K / 32);
        wp.q.resize((size_t)(tiles_n * k_tiles * tile_bytes));
    } else {
        const int64_t row_bytes = (BITS == 5) ? (K / 2 + K / 8) : (BITS == 6 ? (K / 2 + K / 4) : (K * BITS / 8));
        wp.q.resize((size_t)(N * row_bytes));
    }
    for (size_t i = 0; i < wp.q.size(); ++i) wp.q[i] = (uint8_t)((i * 73 + 19) & 0xFF);
    wp.scale.resize((size_t)(N_pad * groups));
    wp.minv.resize((size_t)(N_pad * groups));
    for (size_t i = 0; i < wp.scale.size(); ++i) {
        wp.scale[i] = f32_to_bf16_bits(0.015625f * (1.0f + (float)(i % 7) * 0.25f));
        wp.minv[i] = f32_to_bf16_bits(-0.375f + (float)(i % 5) * 0.125f);
    }
    return wp;
}

template <int BITS>
void run_case(int64_t M, int64_t N, int64_t K, int64_t G, bool p16, Act in_act, Act out_act) {
    auto wp = make_weights<BITS>(N, K, G, p16);
    const WeightLayout layout = p16 ? WeightLayout::Panel16 : WeightLayout::RowMajor;

    std::vector<uint16_t> x_bf16((size_t)(M * K));
    std::vector<float> x_f32((size_t)(M * K));
    for (int64_t i = 0; i < M * K; ++i) {
        float v = ((float)((i * 29 + 7) % 41) - 20.0f) * 0.0625f;
        x_bf16[(size_t)i] = f32_to_bf16_bits(v);
        x_f32[(size_t)i] = v;
    }

    DevMem<uint8_t> d_q(wp.q.size());
    DevMem<uint16_t> d_s(wp.scale.size()), d_m(wp.minv.size());
    STRIX_HIP_CHECK(hipMemcpy(d_q.p, wp.q.data(), wp.q.size(), hipMemcpyHostToDevice), "q h2d");
    STRIX_HIP_CHECK(hipMemcpy(d_s.p, wp.scale.data(), wp.scale.size() * 2, hipMemcpyHostToDevice), "s h2d");
    STRIX_HIP_CHECK(hipMemcpy(d_m.p, wp.minv.data(), wp.minv.size() * 2, hipMemcpyHostToDevice), "m h2d");

    const size_t x_bytes = (size_t)(M * K) * (in_act == Act::F32 ? 4 : 2);
    const size_t y_bytes = (size_t)(M * N) * (out_act == Act::F32 ? 4 : 2);
    const int64_t R_pad = (M + 15) & ~int64_t(15);

    DevMem<uint8_t> d_x(x_bytes), d_y_ref(y_bytes), d_y_new(y_bytes);
    DevMem<uint16_t> d_xp((size_t)(R_pad * K));
    STRIX_HIP_CHECK(hipMemcpy(d_x.p, in_act == Act::F32 ? (const void *)x_f32.data() : (const void *)x_bf16.data(),
                              x_bytes, hipMemcpyHostToDevice),
                    "x h2d");
    STRIX_HIP_CHECK(hipMemset(d_y_ref.p, 0xAA, y_bytes), "memset ref");
    STRIX_HIP_CHECK(hipMemset(d_y_new.p, 0x55, y_bytes), "memset new");

    if constexpr (BITS == 4) {
        Q4DeviceView v{d_q.p, d_s.p, d_m.p, N, K, G, layout};
        linear_q4_wmma(d_x.p, v, d_y_ref.p, M, in_act, out_act, nullptr);
        linear_pack_x_f16(d_x.p, d_xp.p, M, K, in_act, nullptr);
        linear_q4_wmma_packed(d_xp.p, v, d_y_new.p, M, out_act, nullptr);
    } else if constexpr (BITS == 5) {
        Q5DeviceView v{d_q.p, d_s.p, d_m.p, N, K, G, layout};
        linear_q5_wmma(d_x.p, v, d_y_ref.p, M, in_act, out_act, nullptr);
        linear_pack_x_f16(d_x.p, d_xp.p, M, K, in_act, nullptr);
        linear_q5_wmma_packed(d_xp.p, v, d_y_new.p, M, out_act, nullptr);
    } else if constexpr (BITS == 6) {
        Q6DeviceView v{d_q.p, d_s.p, d_m.p, N, K, G, layout};
        linear_q6_wmma(d_x.p, v, d_y_ref.p, M, in_act, out_act, nullptr);
        linear_pack_x_f16(d_x.p, d_xp.p, M, K, in_act, nullptr);
        linear_q6_wmma_packed(d_xp.p, v, d_y_new.p, M, out_act, nullptr);
    } else {
        Q8DeviceView v{d_q.p, d_s.p, d_m.p, N, K, G, layout};
        linear_q8_wmma(d_x.p, v, d_y_ref.p, M, in_act, out_act, nullptr);
        linear_pack_x_f16(d_x.p, d_xp.p, M, K, in_act, nullptr);
        linear_q8_wmma_packed(d_xp.p, v, d_y_new.p, M, out_act, nullptr);
    }
    STRIX_HIP_CHECK(hipDeviceSynchronize(), "sync");

    std::vector<uint8_t> h_ref(y_bytes), h_new(y_bytes);
    STRIX_HIP_CHECK(hipMemcpy(h_ref.data(), d_y_ref.p, y_bytes, hipMemcpyDeviceToHost), "ref d2h");
    STRIX_HIP_CHECK(hipMemcpy(h_new.data(), d_y_new.p, y_bytes, hipMemcpyDeviceToHost), "new d2h");

    if (std::memcmp(h_ref.data(), h_new.data(), y_bytes) != 0) {
        std::fprintf(stderr,
                     "MISMATCH BITS=%d G=%lld p16=%d M=%lld N=%lld K=%lld in=%s out=%s\n",
                     BITS, (long long)G, (int)p16, (long long)M, (long long)N, (long long)K,
                     act_name(in_act), act_name(out_act));
        std::abort();
    }
}

}  // namespace

int main() {
    struct Shape { int64_t M, N, K; };
    const Shape shapes[] = {
        {17, 67, 128},
        {65, 131, 256},
        {129, 256, 128},
        {257, 64, 64},
    };
    const int64_t Gs[] = {32, 64, 128};
    int count = 0;
    for (const auto &sh : shapes) {
        for (int64_t G : Gs) {
            if (sh.K % G != 0) continue;
            for (bool p16 : {false, true}) {
                for (auto [ia, oa] : std::vector<std::pair<Act, Act>>{
                         {Act::BF16, Act::BF16}, {Act::BF16, Act::F32}, {Act::F32, Act::F32}}) {
                    run_case<4>(sh.M, sh.N, sh.K, G, p16, ia, oa);
                    run_case<5>(sh.M, sh.N, sh.K, G, p16, ia, oa);
                    run_case<6>(sh.M, sh.N, sh.K, G, p16, ia, oa);
                    run_case<8>(sh.M, sh.N, sh.K, G, p16, ia, oa);
                    count += 4;
                }
            }
        }
    }
    std::printf("PASS: 0-ULP bit-identity across %d packed WMMA test cases\n", count);
    return 0;
}
