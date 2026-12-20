#include "kernels/rope.hpp"

#include "common/hip_check.hpp"

#include <cmath>
#include <cstdint>

namespace faf::kernels {

std::vector<float> rope_inv_freq(float theta, int64_t rot_dim) {
    FAF_CHECK(std::isfinite(theta) && theta > 1.0f, "rope_inv_freq: theta = ", theta, ", expected finite and > 1");
    FAF_CHECK(rot_dim >= 2 && rot_dim % 2 == 0 && rot_dim <= 4096, "rope_inv_freq: rot_dim = ", rot_dim,
                ", expected even, 2..4096");
    std::vector<float> f((size_t)(rot_dim / 2));
    for (int64_t j = 0; j < rot_dim / 2; ++j)
        f[(size_t)j] = 1.0f / std::pow(theta, (float)(2 * j) / (float)rot_dim);  // FP32 pow + divide, as torch
    return f;
}

YarnRope rope_yarn(float theta, int64_t rot_dim, float factor, int64_t original_max_pos) {
    FAF_CHECK(std::isfinite(factor) && factor > 1.0f && factor <= 64.0f, "rope_yarn: factor = ", factor,
                ", expected finite, > 1 (1 is plain RoPE: use rope_inv_freq) and <= 64");
    FAF_CHECK(original_max_pos >= 64 && original_max_pos <= (1ll << 24), "rope_yarn: original_max_pos = ",
                original_max_pos, ", expected 64..2^24");
    (void)rope_inv_freq(theta, rot_dim);  // the same theta / rot_dim checks as plain RoPE
    const int64_t pairs = rot_dim / 2;
    // The pair index (fractional) at which a pair turns `turns` times over the original positions, in double as
    // transformers computes it: L * theta^(-2j/rot_dim) / (2 pi) = turns  ->  j = rot_dim ln(L / (2 pi turns)) / (2 ln theta).
    const double kPi = 3.14159265358979323846;
    auto pair_at_turns = [&](double turns) {
        return (double)rot_dim * std::log((double)original_max_pos / (turns * 2.0 * kPi)) / (2.0 * std::log((double)theta));
    };
    const double beta_fast = 32.0, beta_slow = 1.0;  // the paper's (and transformers') defaults
    // Ramp ends, rounded outward to whole pairs and clamped to the table.
    const double low = std::max(std::floor(pair_at_turns(beta_fast)), 0.0);
    double high = std::min(std::ceil(pair_at_turns(beta_slow)), (double)(rot_dim - 1));
    if (low == high) high += 0.001;  // as transformers: no zero-width ramp
    FAF_CHECK(high > low, "rope_yarn: ramp [", low, ", ", high, "] is empty - original_max_pos ", original_max_pos,
                " is too short for theta ", theta, " (no pair turns between ", beta_slow, " and ", beta_fast, " times)");
    YarnRope r;
    r.inv_freq.resize((size_t)pairs);
    const float ramp_den = (float)(high - low);
    for (int64_t j = 0; j < pairs; ++j) {
        // One FP32 operation per statement (no fused multiply-add), in transformers' order.
        const float power = std::pow(theta, (float)(2 * j) / (float)rot_dim);  // as rope_inv_freq
        const float extrapolated = 1.0f / power;
        const float scaled_power = factor * power;
        const float interpolated = 1.0f / scaled_power;
        const float ramp_num = (float)j - (float)low;
        float ramp = ramp_num / ramp_den;
        ramp = std::min(std::max(ramp, 0.0f), 1.0f);
        const float keep_weight = 1.0f - ramp;           // 1: keep the original frequency
        const float slow_weight = 1.0f - keep_weight;    // 1: divide it by the factor
        const float slow_part = interpolated * slow_weight;
        const float keep_part = extrapolated * keep_weight;
        r.inv_freq[(size_t)j] = slow_part + keep_part;
    }
    r.cos_sin_scale = (float)(0.1 * std::log((double)factor) + 1.0);
    return r;
}

}  // namespace faf::kernels
