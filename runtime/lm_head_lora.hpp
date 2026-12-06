#pragma once

// An LM-head LoRA as the runtime takes it (host-only, no HIP): a PEFT adapter whose one target is lm_head,
//
//   logits' = W * h + scale * B * (A * h)        A = lora_A [rank, d], B = lora_B [vocab, rank]
//
// with scale = lora_alpha / r (rsLoRA: / sqrt(r)) times the configured strength. serve/lm_head_lora.hpp reads one
// from a PEFT directory; Qwen4ExpModel / Qwen4MoeModel::set_lm_head_lora put it on the device, and the sessions
// add the delta to every logits row the LM head makes (kernels/logits_lora.hpp) - nothing is merged into the
// quantized head, so without an adapter the model is exactly the model.
//
// Both tensors are kept as BF16 bits: the published adapters' own dtype (so nothing is rounded), the dtype
// linear_bf16w takes for A, and half of FP32's bytes for B, which every logits forward reads whole.

#include "common/bf16.hpp"
#include "common/check.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace strix {

constexpr int64_t kLmHeadLoraMaxRank = 256;  // = kernels::kLogitsLoraMaxRank (asserted where both are seen)

struct LmHeadLora {
    int64_t rank = 0, d = 0, vocab = 0;
    float scale = 0.0f;            // effective: the adapter's own factor times the configured strength
    std::vector<uint16_t> a_bf16;  // lora_A [rank, d], row-major
    std::vector<uint16_t> b_bf16;  // lora_B [vocab, rank], row-major (row = token id)
    std::string source;            // the adapter directory (for messages)
    std::string base_model;        // adapter_config.json's base_model_name_or_path ("" if it has none)
    uint64_t fingerprint = 0;      // of the shape, the scale and both tensors (what cache keys carry)
    // An FP32 / FP16 adapter's values that BF16 doesn't hold were rounded to nearest: how many, and the largest
    // difference. 0 / 0 for a BF16 adapter (the published ones).
    int64_t rounded = 0;
    float max_rounding = 0.0f;

    // Throws unless this is an adapter for a model with hidden size model_d and model_vocab LM head rows - the
    // wrong model's adapter is the likely mistake, so the message names both sides.
    void check_model(int64_t model_d, int64_t model_vocab, const std::string &model_name) const {
        STRIX_CHECK(rank >= 1 && rank <= kLmHeadLoraMaxRank && d >= 1 && vocab >= 1 &&
                        (int64_t)a_bf16.size() == rank * d && (int64_t)b_bf16.size() == vocab * rank &&
                        std::isfinite(scale),
                    "LM-head LoRA '", source, "': not a loaded adapter (rank ", rank, ", A ", a_bf16.size(),
                    " values, B ", b_bf16.size(), " values, scale ", scale, ")");
        const std::string made_for =
            base_model.empty() ? std::string() : " (its adapter_config.json names base model '" + base_model + "')";
        STRIX_CHECK(d == model_d, "LM-head LoRA '", source, "'", made_for, ": lora_A is [", rank, ", ", d,
                    "], but ", model_name, " has hidden size ", model_d, " - this adapter is for another model");
        STRIX_CHECK(vocab == model_vocab, "LM-head LoRA '", source, "'", made_for, ": lora_B is [", vocab, ", ", rank,
                    "], but ", model_name, "'s LM head has ", model_vocab, " rows - this adapter is for another model");
    }
};

// Host references of the device path, for tests and offline checks.
// z [rows, rank] = A * h, h [rows, d] FP32 (a BF16 run's rows widened). Accumulated in FP64 and rounded once: the
// device (linear_bf16w) sums in FP32 in its own order, so compare with a tolerance.
inline void lm_head_lora_z_reference(const LmHeadLora &l, const float *h, int64_t rows, float *z) {
    for (int64_t t = 0; t < rows; ++t) {
        for (int64_t j = 0; j < l.rank; ++j) {
            const uint16_t *a = l.a_bf16.data() + j * l.d;
            const float *x = h + t * l.d;
            double acc = 0.0;
            for (int64_t k = 0; k < l.d; ++k) acc += (double)bf16_bits_to_f32(a[k]) * (double)x[k];
            z[t * l.rank + j] = (float)acc;
        }
    }
}
// logits [rows, ld] += scale * B * z over ids [0, n): kernels/logits_lora's arithmetic operation for operation
// (FP32 fma chain over j ascending, then fma(scale, acc, logit)), so given the same z the device adds these bits.
inline void lm_head_lora_add_reference(const LmHeadLora &l, const float *z, int64_t rows, float *logits, int64_t ld,
                                       int64_t n) {
    STRIX_CHECK(n >= 0 && n <= ld && n <= l.vocab, "lm_head_lora_add_reference: n = ", n, " ids of a row of ", ld,
                " and an adapter of ", l.vocab);
    for (int64_t t = 0; t < rows; ++t) {
        const float *zt = z + t * l.rank;
        for (int64_t id = 0; id < n; ++id) {
            const uint16_t *b = l.b_bf16.data() + id * l.rank;
            float acc = 0.0f;
            for (int64_t j = 0; j < l.rank; ++j) acc = std::fma(bf16_bits_to_f32(b[j]), zt[j], acc);
            logits[t * ld + id] = std::fma(l.scale, acc, logits[t * ld + id]);
        }
    }
}

}  // namespace strix
