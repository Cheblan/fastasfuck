#pragma once

// Reads an LM-head LoRA (runtime/lm_head_lora.hpp) straight from a PEFT adapter directory - adapter_config.json +
// adapter_model.safetensors, the layout peft's save_pretrained writes - with no conversion step. Host-only.
//
// Only what the runtime applies is accepted, and everything else is refused by name rather than half-applied:
// peft_type LORA; target_modules exactly ["lm_head"]; bias none; fan_in_fan_out false; no DoRA, no modules_to_save,
// no per-module rank / alpha patterns; the file holds exactly lm_head's lora_A [r, d] and lora_B [vocab, r] (r =
// the config's, 1..kLmHeadLoraMaxRank) in BF16, FP16 or FP32, every value finite. Whether d and vocab are the
// loaded model's is LmHeadLora::check_model's check, once the weights are there.

#include "runtime/lm_head_lora.hpp"

#include <string>

namespace strix {

// path: the adapter directory, or adapter_config.json / adapter_model.safetensors in it. strength: multiplies the
// adapter's own factor (lora_alpha / r; with use_rslora, / sqrt(r)) - llama.cpp's --lora-scaled value; > 0, finite.
// Throws strix::Error naming the file, the field and what was expected.
LmHeadLora load_lm_head_lora(const std::string &path, double strength = 1.0);

}  // namespace strix
