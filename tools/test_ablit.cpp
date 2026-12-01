#include "kernels/ablit.hpp"
#include "runtime/device_buffer.hpp"
#include "serve/qwen4exp_backend.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <vector>

namespace {

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void test_ablit_f32_and_bf16() {
    constexpr int64_t T = 5, D = 2560;
    std::vector<float> r(D);
    double norm2 = 0.0;
    for (int64_t d = 0; d < D; ++d) {
        r[(size_t)d] = std::sin((double)(d + 1) * 0.013);
        norm2 += (double)r[(size_t)d] * (double)r[(size_t)d];
    }
    const double inv = 1.0 / std::sqrt(norm2);
    for (float &v : r) v = (float)(v * inv);

    std::vector<float> y_f32((size_t)(T * D));
    std::vector<uint16_t> y_bf16((size_t)(T * D));
    for (int64_t i = 0; i < T * D; ++i) {
        const float val = std::cos((double)(i + 3) * 0.007) * 2.5;
        y_f32[(size_t)i] = val;
        y_bf16[(size_t)i] = f32_to_bf16(val);
    }

    strix::DeviceBuffer<float> d_r(D, "ablit test r");
    strix::DeviceBuffer<float> d_y32(T * D, "ablit test y32");
    strix::DeviceBuffer<uint16_t> d_y16(T * D, "ablit test y16");
    STRIX_HIP_CHECK(hipMemcpy(d_r.get(), r.data(), (size_t)D * 4, hipMemcpyHostToDevice), "copy r");
    STRIX_HIP_CHECK(hipMemcpy(d_y32.get(), y_f32.data(), (size_t)(T * D) * 4, hipMemcpyHostToDevice), "copy y32");
    STRIX_HIP_CHECK(hipMemcpy(d_y16.get(), y_bf16.data(), (size_t)(T * D) * 2, hipMemcpyHostToDevice), "copy y16");

    constexpr float W = 2.65f;
    // w == 0 must be a bit-identical no-op.
    strix::kernels::ablit_project(d_y32.get(), d_r.get(), 0.0f, T, D, strix::kernels::Act::F32, nullptr);
    STRIX_HIP_CHECK(hipDeviceSynchronize(), "sync w=0");
    std::vector<float> check0((size_t)(T * D));
    STRIX_HIP_CHECK(hipMemcpy(check0.data(), d_y32.get(), (size_t)(T * D) * 4, hipMemcpyDeviceToHost), "read w=0");
    STRIX_CHECK(std::memcmp(check0.data(), y_f32.data(), (size_t)(T * D) * 4) == 0, "w=0 modified y_f32");

    strix::kernels::ablit_project(d_y32.get(), d_r.get(), W, T, D, strix::kernels::Act::F32, nullptr);
    strix::kernels::ablit_project(d_y16.get(), d_r.get(), W, T, D, strix::kernels::Act::BF16, nullptr);
    STRIX_HIP_CHECK(hipDeviceSynchronize(), "sync project");

    std::vector<float> got32((size_t)(T * D));
    std::vector<uint16_t> got16((size_t)(T * D));
    STRIX_HIP_CHECK(hipMemcpy(got32.data(), d_y32.get(), (size_t)(T * D) * 4, hipMemcpyDeviceToHost), "read y32");
    STRIX_HIP_CHECK(hipMemcpy(got16.data(), d_y16.get(), (size_t)(T * D) * 2, hipMemcpyDeviceToHost), "read y16");

    float max_err32 = 0.0f, max_err16 = 0.0f;
    for (int64_t t = 0; t < T; ++t) {
        double dot32 = 0.0, dot16 = 0.0;
        for (int64_t d = 0; d < D; ++d) {
            dot32 += (double)y_f32[(size_t)(t * D + d)] * (double)r[(size_t)d];
            dot16 += (double)bf16_to_f32(y_bf16[(size_t)(t * D + d)]) * (double)r[(size_t)d];
        }
        for (int64_t d = 0; d < D; ++d) {
            const float ref32 = (float)((double)y_f32[(size_t)(t * D + d)] - (double)W * dot32 * (double)r[(size_t)d]);
            const float ref16 = bf16_to_f32(f32_to_bf16(
                (float)((double)bf16_to_f32(y_bf16[(size_t)(t * D + d)]) - (double)W * dot16 * (double)r[(size_t)d])));
            max_err32 = std::max(max_err32, std::abs(got32[(size_t)(t * D + d)] - ref32));
            max_err16 = std::max(max_err16, std::abs(bf16_to_f32(got16[(size_t)(t * D + d)]) - ref16));
        }
    }
    STRIX_CHECK(max_err32 < 1e-5f, "F32 max_err = ", max_err32);
    STRIX_CHECK(max_err16 < 2e-2f, "BF16 max_err = ", max_err16);
    std::printf("ablit kernel PASS (max_err_f32=%.2e, max_err_bf16=%.2e)\n", max_err32, max_err16);
}

void test_load_preset() {
    const std::string spec_path = "presets/qwen-uncensor-think/uncensor_spec.json";
    const strix::AblitSpec spec = strix::load_ablit_spec(spec_path);
    STRIX_CHECK(spec.hidden == 2560, "expected hidden 2560, got ", spec.hidden);
    STRIX_CHECK(spec.attn_w.size() == 48 && spec.mlp_w.size() == 48, "expected 48 layers");
    STRIX_CHECK(spec.r.size() == 2560, "expected r len 2560");
    double n2 = 0.0;
    for (float v : spec.r) n2 += (double)v * (double)v;
    STRIX_CHECK(std::abs(std::sqrt(n2) - 1.0) < 1e-5, "direction not unit norm: ", std::sqrt(n2));
    std::printf("ablit preset load PASS (hidden=%lld, ||r||=%.6f)\n", (long long)spec.hidden, std::sqrt(n2));
}

}  // namespace

int main() {
    test_ablit_f32_and_bf16();
    test_load_preset();
    return 0;
}
