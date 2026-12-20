#pragma once

// Offline converter: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) safetensors -> weights.faf (v6 MXFP4 + Q8_G64).

#include <cstddef>
#include <cstdint>
#include <string>

namespace faf {

struct Mistral5ConvertOptions {
    std::string checkpoint_dir;
    std::string out_path;
    std::string prebuilt_ht4_dir;  // optional HT4 pre-quantized body shards (speedy-ht4)
    int threads = 16;
    int max_blocks = 0;  // 0 = all blocks + MTP; > 0 = first max_blocks only (truncated)
    bool q8_embeddings = false;
    bool vision = false;  // convert vision_encoder + patch_merger + adapter only -> vision.faf (BF16)
};

struct Mistral5ConvertResult {
    uint64_t file_bytes = 0;
    size_t tensors = 0;
};

Mistral5ConvertResult convert_mistral5(const Mistral5ConvertOptions &opt);

}  // namespace faf
