#include "serve/lm_head_lora.hpp"

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "formats/faf.hpp"  // strix_hash64
#include "formats/safetensors.hpp"
#include "serve/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace strix {

namespace {

bool ends_with(const std::string &s, const std::string &tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

// Whether `name` is module lm_head's tensor `leaf` ("lora_A.weight"): "lm_head.<leaf>" at the start of the name or
// after a dot (PEFT writes "base_model.model.lm_head.lora_A.weight"). "my_lm_head.lora_A.weight" is another module.
bool is_lm_head_tensor(const std::string &name, const char *leaf) {
    const std::string want = std::string("lm_head.") + leaf;
    return name == want || ends_with(name, "." + want);
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, mant = h & 0x03ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {  // subnormal: shift the leading 1 up to bit 10
            uint32_t m = mant, e = 127 - 14;
            while ((m & 0x0400u) == 0) m <<= 1, --e;
            u = sign | (e << 23) | ((m & 0x03ffu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// A tensor's values as BF16 bits. BF16: the file's bits. FP16 / FP32: rounded to nearest even, counting the values
// BF16 doesn't hold. Every value must be finite. The file's bytes are read with memcpy: a tensor starts at
// 8 + header length + its offset, which nothing aligns to the element size.
std::vector<uint16_t> to_bf16(const SafetensorsFile &sf, const TensorInfo &t, LmHeadLora &out) {
    const int64_t n = t.numel();
    std::vector<uint16_t> bits((size_t)n);
    const uint8_t *raw = static_cast<const uint8_t *>(sf.data(t));
    for (int64_t i = 0; i < n; ++i) {
        float v;
        uint16_t h;
        switch (t.dtype) {
        case Dtype::BF16:
            std::memcpy(&h, raw + (size_t)i * 2, 2);
            bits[(size_t)i] = h;
            v = bf16_bits_to_f32(h);
            break;
        case Dtype::F16:
            std::memcpy(&h, raw + (size_t)i * 2, 2);
            v = f16_bits_to_f32(h);
            break;
        case Dtype::F32: std::memcpy(&v, raw + (size_t)i * 4, 4); break;
        default:
            STRIX_FAIL("LM-head LoRA '", sf.path(), "': tensor '", t.name, "' is ", dtype_name(t.dtype),
                       ", expected BF16, F16 or F32");
        }
        STRIX_CHECK(std::isfinite(v), "LM-head LoRA '", sf.path(), "': tensor '", t.name, "' value ", i, " is ", v,
                    ", expected every value finite");
        if (t.dtype == Dtype::BF16) continue;
        bits[(size_t)i] = f32_to_bf16_bits(v);
        const float back = bf16_bits_to_f32(bits[(size_t)i]);
        STRIX_CHECK(std::isfinite(back), "LM-head LoRA '", sf.path(), "': tensor '", t.name, "' value ", i, " = ", v,
                    " overflows BF16");
        if (back != v) {
            ++out.rounded;
            out.max_rounding = std::max(out.max_rounding, std::fabs(back - v));
        }
    }
    return bits;
}

}  // namespace

LmHeadLora load_lm_head_lora(const std::string &path, double strength) {
    namespace fs = std::filesystem;
    STRIX_CHECK(!path.empty(), "LM-head LoRA: empty path");
    STRIX_CHECK(std::isfinite(strength) && strength > 0.0, "LM-head LoRA '", path, "': strength ", strength,
                ", expected a finite value > 0");
    std::error_code ec;
    fs::path dir(path);
    if (fs::is_regular_file(dir, ec)) {
        const std::string name = dir.filename().string();
        STRIX_CHECK(name == "adapter_config.json" || name == "adapter_model.safetensors", "LM-head LoRA '", path,
                    "' is a file that isn't adapter_config.json or adapter_model.safetensors - expected a PEFT "
                    "adapter directory holding both (a .gguf adapter is llama.cpp's format: use the same adapter's "
                    "peft/ directory)");
        // A bare file name has no directory part: the working directory.
        dir = dir.has_parent_path() ? dir.parent_path() : fs::path(".");
    }
    STRIX_CHECK(fs::is_directory(dir, ec), "LM-head LoRA '", path, "': no such file or directory - expected a PEFT adapter "
                "directory holding adapter_config.json and adapter_model.safetensors");
    const std::string cfg_path = (dir / "adapter_config.json").string();
    const std::string st_path = (dir / "adapter_model.safetensors").string();
    STRIX_CHECK(fs::is_regular_file(cfg_path, ec), "LM-head LoRA '", path, "': ", cfg_path, " is missing");
    STRIX_CHECK(fs::is_regular_file(st_path, ec), "LM-head LoRA '", path, "': ", st_path, " is missing (an "
                "adapter_model.bin pickle isn't read - save the adapter with safe_serialization)");

    // --- adapter_config.json
    std::ifstream cf(cfg_path, std::ios::binary);
    STRIX_CHECK(cf.good(), "LM-head LoRA: can't open ", cfg_path);
    std::ostringstream cs;
    cs << cf.rdbuf();
    const json::Value cfg = [&] {
        try {
            return json::Value::parse(cs.str());
        } catch (const Error &e) {  // the parser knows the byte, not the file
            STRIX_FAIL("LM-head LoRA: ", cfg_path, " isn't valid JSON: ", e.what());
        }
    }();
    STRIX_CHECK(cfg.is_object(), "LM-head LoRA: ", cfg_path, " isn't a JSON object");
    const auto field = [&](const char *k) -> const json::Value * {  // null for an absent key or a JSON null
        const json::Value *v = cfg.find(k);
        return v != nullptr && !v->is_null() ? v : nullptr;
    };
    const auto at = [&](const char *k) { return cfg_path + "." + k; };

    const json::Value *peft_type = field("peft_type");
    STRIX_CHECK(peft_type != nullptr && peft_type->is_string() && peft_type->as_string(at("peft_type")) == "LORA",
                "LM-head LoRA: ", at("peft_type"), " is ", peft_type ? peft_type->dump() : "missing",
                ", expected \"LORA\"");
    const json::Value *targets = field("target_modules");
    const bool one_target =
        targets != nullptr && ((targets->is_string() && targets->as_string(at("target_modules")) == "lm_head") ||
                               (targets->is_array() && targets->as_array(at("target_modules")).size() == 1 &&
                                targets->as_array(at("target_modules"))[0].is_string() &&
                                targets->as_array(at("target_modules"))[0].as_string(at("target_modules")) ==
                                    "lm_head"));
    STRIX_CHECK(one_target, "LM-head LoRA: ", at("target_modules"), " is ", targets ? targets->dump() : "missing",
                ", expected [\"lm_head\"] - only an adapter on the LM head alone is applied");
    const json::Value *r_v = field("r");
    STRIX_CHECK(r_v != nullptr && r_v->is_int(), "LM-head LoRA: ", at("r"), " is ", r_v ? r_v->dump() : "missing",
                ", expected an integer");
    const int64_t r = r_v->as_int(at("r"));
    STRIX_CHECK(r >= 1 && r <= kLmHeadLoraMaxRank, "LM-head LoRA: ", at("r"), " = ", r, ", expected 1..",
                kLmHeadLoraMaxRank);
    const json::Value *alpha_v = field("lora_alpha");
    STRIX_CHECK(alpha_v != nullptr && alpha_v->is_number(), "LM-head LoRA: ", at("lora_alpha"), " is ",
                alpha_v ? alpha_v->dump() : "missing", ", expected a number");
    const double alpha = alpha_v->as_double(at("lora_alpha"));
    STRIX_CHECK(std::isfinite(alpha) && alpha > 0.0, "LM-head LoRA: ", at("lora_alpha"), " = ", alpha,
                ", expected a finite value > 0");
    const auto flag = [&](const char *k) {  // an optional boolean, false when absent
        const json::Value *v = field(k);
        if (v == nullptr) return false;
        STRIX_CHECK(v->is_bool(), "LM-head LoRA: ", at(k), " is ", v->dump(), ", expected true or false");
        return v->as_bool(at(k));
    };
    STRIX_CHECK(!flag("fan_in_fan_out"), "LM-head LoRA: ", at("fan_in_fan_out"), " is true - a transposed lora "
                "layout isn't read; expected false");
    STRIX_CHECK(!flag("use_dora"), "LM-head LoRA: ", at("use_dora"), " is true - DoRA rescales the head's rows, "
                "which a logits delta can't express");
    if (const json::Value *bias = field("bias"))
        STRIX_CHECK(bias->is_string() && bias->as_string(at("bias")) == "none", "LM-head LoRA: ", at("bias"), " is ",
                    bias->dump(), ", expected \"none\" (no bias tensor is applied)");
    if (const json::Value *m = field("modules_to_save"))
        STRIX_CHECK(m->is_array() && m->as_array(at("modules_to_save")).empty(), "LM-head LoRA: ",
                    at("modules_to_save"), " is ", m->dump(), ", expected none (whole saved modules aren't applied)");
    for (const char *k : {"rank_pattern", "alpha_pattern"})
        if (const json::Value *v = field(k))
            STRIX_CHECK(v->is_object() && v->as_object(at(k)).empty(), "LM-head LoRA: ", at(k), " is ", v->dump(),
                        ", expected none (one rank and one alpha, the config's r and lora_alpha)");
    const bool rslora = flag("use_rslora");

    LmHeadLora out;
    out.source = dir.string();
    if (const json::Value *b = field("base_model_name_or_path"))
        if (b->is_string()) out.base_model = b->as_string(at("base_model_name_or_path"));
    out.rank = r;
    const double factor = (rslora ? alpha / std::sqrt((double)r) : alpha / (double)r) * strength;
    out.scale = (float)factor;
    STRIX_CHECK(std::isfinite(out.scale) && out.scale > 0.0f, "LM-head LoRA '", out.source, "': scale ", factor,
                " (lora_alpha ", alpha, ", r ", r, ", strength ", strength, ") isn't a finite FP32 value > 0");

    // --- adapter_model.safetensors: exactly lm_head's lora_A and lora_B
    const SafetensorsFile sf(st_path);
    const TensorInfo *a = nullptr, *b = nullptr;
    for (const TensorInfo &t : sf.tensors()) {
        if (is_lm_head_tensor(t.name, "lora_A.weight")) {
            STRIX_CHECK(a == nullptr, "LM-head LoRA: ", st_path, " has two lm_head lora_A tensors ('", a->name,
                        "' and '", t.name, "')");
            a = &t;
        } else if (is_lm_head_tensor(t.name, "lora_B.weight")) {
            STRIX_CHECK(b == nullptr, "LM-head LoRA: ", st_path, " has two lm_head lora_B tensors ('", b->name,
                        "' and '", t.name, "')");
            b = &t;
        } else {
            STRIX_FAIL("LM-head LoRA: ", st_path, " holds tensor '", t.name, "' - only lm_head.lora_A.weight and "
                       "lm_head.lora_B.weight are applied (an adapter on other modules isn't supported)");
        }
    }
    STRIX_CHECK(a != nullptr && b != nullptr, "LM-head LoRA: ", st_path, " has no ",
                a == nullptr ? "lm_head.lora_A.weight" : "lm_head.lora_B.weight", " (", sf.tensors().size(),
                " tensors)");
    STRIX_CHECK(a->shape.size() == 2 && a->shape[0] == r && a->shape[1] >= 1, "LM-head LoRA: ", st_path, " '",
                a->name, "' has shape ", list_str(a->shape), ", expected [r = ", r, ", hidden size] (r from ",
                cfg_path, ")");
    STRIX_CHECK(b->shape.size() == 2 && b->shape[1] == r && b->shape[0] >= 1, "LM-head LoRA: ", st_path, " '",
                b->name, "' has shape ", list_str(b->shape), ", expected [vocabulary, r = ", r, "] (r from ",
                cfg_path, ")");
    out.d = a->shape[1];
    out.vocab = b->shape[0];
    out.a_bf16 = to_bf16(sf, *a, out);
    out.b_bf16 = to_bf16(sf, *b, out);

    const uint64_t parts[6] = {strix_hash64(out.a_bf16.data(), out.a_bf16.size() * 2),
                               strix_hash64(out.b_bf16.data(), out.b_bf16.size() * 2),
                               (uint64_t)out.rank,
                               (uint64_t)out.d,
                               (uint64_t)out.vocab,
                               [&] {
                                   uint32_t u;
                                   std::memcpy(&u, &out.scale, 4);
                                   return (uint64_t)u;
                               }()};
    out.fingerprint = strix_hash64(parts, sizeof parts);
    return out;
}

}  // namespace strix
