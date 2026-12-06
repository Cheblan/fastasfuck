// LM-head LoRA, host only (no model, no GPU): the PEFT reader's checks and the delta's reference arithmetic.
//
//   test_lm_head_lora                                  the synthetic cases (adapters written to a temp directory)
//   test_lm_head_lora --adapter DIR --d N [--ref FILE] ... + a real adapter: DIR is its peft/ directory, N the
//                                                      hidden size of the model it is for; FILE is what
//                                                      tools/lm_head_lora_ref.py wrote for DIR (an independent
//                                                      NumPy computation of the same delta), compared here.
// --adapter / --d / --ref repeat as groups, one per adapter.

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "serve/lm_head_lora.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace strix;
namespace fs = std::filesystem;

struct TempDir {
    std::string path;
    explicit TempDir(const std::string &tag) {
        path = "/var/tmp/strix_test_lmlora_" + tag + "_" + std::to_string((long long)::getpid());
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct Tensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

template <typename T>
std::vector<uint8_t> bytes_of(const std::vector<T> &v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::vector<uint16_t> bf16_of(const std::vector<float> &v) {
    std::vector<uint16_t> b(v.size());
    for (size_t i = 0; i < v.size(); ++i) b[i] = f32_to_bf16_bits(v[i]);
    return b;
}

// odd_header: one more space after the usual padding to 8, so the data starts at an odd file offset (the format
// doesn't align it; writers only usually do).
void write_safetensors(const std::string &path, const std::vector<Tensor> &tensors, bool odd_header = false) {
    std::string header = "{";
    size_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const Tensor &t = tensors[i];
        header += (i ? "," : "") + std::string("\"") + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < t.shape.size(); ++k) header += (k ? "," : "") + std::to_string(t.shape[k]);
        header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}";
        off += t.bytes.size();
    }
    header += "}";
    while (header.size() % 8) header += ' ';
    if (odd_header) header += ' ';
    std::ofstream f(path, std::ios::binary);
    STRIX_CHECK(f.good(), "can't write ", path);
    const uint64_t n = header.size();
    f.write(reinterpret_cast<const char *>(&n), 8);
    f.write(header.data(), (std::streamsize)header.size());
    for (const Tensor &t : tensors) f.write(reinterpret_cast<const char *>(t.bytes.data()), (std::streamsize)t.bytes.size());
    STRIX_CHECK(f.good(), "write of ", path, " failed");
}

void write_text(const std::string &path, const std::string &body) {
    std::ofstream f(path, std::ios::binary);
    STRIX_CHECK(f.good(), "can't write ", path);
    f << body;
}

// The config PEFT writes for the published adapters; `over` replaces or adds fields (key, the value as JSON text).
using Fields = std::vector<std::pair<std::string, std::string>>;
std::string config_json(int64_t r, double alpha, const Fields &over = {}) {
    Fields f = {{"auto_mapping", "null"},  {"base_model_name_or_path", "\"Test/Model\""},
                {"bias", "\"none\""},      {"fan_in_fan_out", "false"},
                {"inference_mode", "true"}, {"init_lora_weights", "true"},
                {"lora_alpha", std::to_string(alpha)}, {"lora_dropout", "0.0"},
                {"modules_to_save", "null"}, {"peft_type", "\"LORA\""},
                {"r", std::to_string(r)},   {"revision", "null"},
                {"target_modules", "[\"lm_head\"]"}, {"task_type", "null"}};
    for (const auto &o : over) {
        bool found = false;
        for (auto &e : f)
            if (e.first == o.first) e.second = o.second, found = true;
        if (!found) f.push_back(o);
    }
    std::string s = "{";
    for (size_t i = 0; i < f.size(); ++i) s += (i ? ",\"" : "\"") + f[i].first + "\":" + f[i].second;
    return s + "}";
}

constexpr int64_t kR = 3, kD = 8, kV = 16;
const char *kNameA = "base_model.model.lm_head.lora_A.weight";
const char *kNameB = "base_model.model.lm_head.lora_B.weight";

// Small values BF16 holds exactly (multiples of 1/8 below 16), so every dtype stores the same numbers.
std::vector<float> synth_a() {
    std::vector<float> a((size_t)(kR * kD));
    for (size_t i = 0; i < a.size(); ++i) a[i] = (float)((int)(i * 7 % 23) - 11) * 0.125f;
    return a;
}
std::vector<float> synth_b() {
    std::vector<float> b((size_t)(kV * kR));
    for (size_t i = 0; i < b.size(); ++i) b[i] = (i % 5 == 0) ? 0.0f : -(float)((int)(i * 3 % 17)) * 0.25f;
    return b;
}

std::string make_adapter(const TempDir &tmp, const std::string &name, const std::string &cfg,
                         const std::vector<Tensor> &tensors, bool odd_header = false) {
    const std::string dir = tmp.path + "/" + name;
    fs::create_directories(dir);
    if (!cfg.empty()) write_text(dir + "/adapter_config.json", cfg);
    if (!tensors.empty()) write_safetensors(dir + "/adapter_model.safetensors", tensors, odd_header);
    return dir;
}

std::vector<Tensor> synth_tensors() {
    return {{kNameA, "BF16", {kR, kD}, bytes_of(bf16_of(synth_a()))},
            {kNameB, "BF16", {kV, kR}, bytes_of(bf16_of(synth_b()))}};
}

// The call must throw a strix::Error whose message has every one of `needles`.
template <typename F>
void expect_error(const char *what, F &&call, std::initializer_list<const char *> needles) {
    std::string msg;
    bool threw = false;
    try {
        call();
    } catch (const Error &e) {
        threw = true;
        msg = e.what();
    }
    STRIX_CHECK(threw, what, ": expected an error, the call went through");
    for (const char *n : needles)
        STRIX_CHECK(msg.find(n) != std::string::npos, what, ": the error doesn't mention '", n, "': ", msg);
}

void test_load() {
    TempDir tmp("load");
    const std::string dir = make_adapter(tmp, "ok", config_json(kR, 6), synth_tensors());
    const LmHeadLora l = load_lm_head_lora(dir);
    STRIX_CHECK(l.rank == kR && l.d == kD && l.vocab == kV, "shape ", l.rank, " / ", l.d, " / ", l.vocab);
    STRIX_CHECK(l.scale == 2.0f, "scale ", l.scale, ", expected lora_alpha / r = 2");
    STRIX_CHECK(l.a_bf16 == bf16_of(synth_a()) && l.b_bf16 == bf16_of(synth_b()), "tensor bits differ from the file's");
    STRIX_CHECK(l.base_model == "Test/Model" && l.source == dir, "base_model '", l.base_model, "', source '", l.source, "'");
    STRIX_CHECK(l.rounded == 0 && l.max_rounding == 0.0f, "a BF16 adapter counted ", l.rounded, " rounded values");
    l.check_model(kD, kV, "the test model");

    // Either file of the directory names the adapter too; the strength multiplies the adapter's own factor.
    const LmHeadLora by_cfg = load_lm_head_lora(dir + "/adapter_config.json", 0.5);
    const LmHeadLora by_st = load_lm_head_lora(dir + "/adapter_model.safetensors", 0.5);
    STRIX_CHECK(by_cfg.scale == 1.0f && by_st.scale == 1.0f, "scale at strength 0.5: ", by_cfg.scale, " / ", by_st.scale);
    STRIX_CHECK(by_cfg.a_bf16 == l.a_bf16 && by_st.b_bf16 == l.b_bf16, "the file paths loaded other tensors");
    STRIX_CHECK(by_cfg.fingerprint == by_st.fingerprint, "the same adapter and strength gave two fingerprints");
    STRIX_CHECK(by_cfg.fingerprint != l.fingerprint, "another strength kept the fingerprint");
    STRIX_CHECK(load_lm_head_lora(dir).fingerprint == l.fingerprint, "a reload changed the fingerprint");

    // rsLoRA: lora_alpha / sqrt(r). target_modules as a bare string is PEFT's other spelling.
    const LmHeadLora rs = load_lm_head_lora(
        make_adapter(tmp, "rs", config_json(4, 6, {{"use_rslora", "true"}, {"target_modules", "\"lm_head\""}}),
                     {{kNameA, "BF16", {4, kD}, bytes_of(std::vector<uint16_t>((size_t)(4 * kD), 0x3f80))},
                      {kNameB, "BF16", {kV, 4}, bytes_of(std::vector<uint16_t>((size_t)(kV * 4), 0xbf80))}}));
    STRIX_CHECK(rs.scale == 3.0f && rs.rank == 4, "rsLoRA scale ", rs.scale, ", expected 6 / sqrt(4) = 3");

    // FP32 and FP16 files of the same (BF16-exact) numbers load to the same bits; a value BF16 doesn't hold is
    // rounded to nearest and counted.
    std::vector<uint16_t> a16, b16;
    const auto f16 = [](float v) {  // exact for these values: multiples of 1/8 below 16
        const float m = std::fabs(v);
        if (m == 0.0f) return (uint16_t)(std::signbit(v) ? 0x8000u : 0u);  // synth_b has -0.0
        int e = 0;
        const float fr = std::frexp(m, &e);  // m = fr * 2^e, fr in [0.5, 1)
        const uint16_t bits = (uint16_t)(((e - 1 + 15) << 10) | ((int)(fr * 2048.0f) & 0x3ff));
        return (uint16_t)(bits | (v < 0 ? 0x8000u : 0u));
    };
    for (float v : synth_a()) a16.push_back(f16(v));
    for (float v : synth_b()) b16.push_back(f16(v));
    const LmHeadLora l32 = load_lm_head_lora(make_adapter(tmp, "f32", config_json(kR, 6),
                                                          {{kNameA, "F32", {kR, kD}, bytes_of(synth_a())},
                                                           {kNameB, "F32", {kV, kR}, bytes_of(synth_b())}}));
    const LmHeadLora l16 = load_lm_head_lora(make_adapter(tmp, "f16", config_json(kR, 6),
                                                          {{kNameA, "F16", {kR, kD}, bytes_of(a16)},
                                                           {kNameB, "F16", {kV, kR}, bytes_of(b16)}}));
    STRIX_CHECK(l32.a_bf16 == l.a_bf16 && l32.b_bf16 == l.b_bf16 && l32.rounded == 0, "the FP32 file loaded other values");
    STRIX_CHECK(l16.a_bf16 == l.a_bf16 && l16.b_bf16 == l.b_bf16 && l16.rounded == 0, "the FP16 file loaded other values");
    STRIX_CHECK(l32.fingerprint == l.fingerprint && l16.fingerprint == l.fingerprint, "the dtypes' fingerprints differ");

    // A header of odd length puts every tensor at an odd file offset: the 16- and 32-bit values are then unaligned
    // in the mapping and must still load to the same bits (under UBSan: without a misaligned load).
    const std::vector<std::vector<Tensor>> files = {synth_tensors(),
                                                    {{kNameA, "F16", {kR, kD}, bytes_of(a16)}, {kNameB, "F16", {kV, kR}, bytes_of(b16)}},
                                                    {{kNameA, "F32", {kR, kD}, bytes_of(synth_a())},
                                                     {kNameB, "F32", {kV, kR}, bytes_of(synth_b())}}};
    for (size_t i = 0; i < files.size(); ++i) {
        const std::string odd = make_adapter(tmp, "odd" + std::to_string(i), config_json(kR, 6), files[i], true);
        std::ifstream f(odd + "/adapter_model.safetensors", std::ios::binary);
        uint64_t header_len = 0;
        f.read(reinterpret_cast<char *>(&header_len), 8);
        STRIX_CHECK(f.good() && header_len % 2 == 1, "the odd-header file has header length ", header_len);
        const LmHeadLora lo = load_lm_head_lora(odd);
        STRIX_CHECK(lo.a_bf16 == l.a_bf16 && lo.b_bf16 == l.b_bf16 && lo.rounded == 0 && lo.fingerprint == l.fingerprint,
                    "the ", files[i][0].dtype, " file with an odd header loaded other values");
    }

    // A bare file name (no directory part) names the adapter in the working directory.
    const fs::path cwd = fs::current_path();
    fs::current_path(dir);
    const LmHeadLora bare_cfg = load_lm_head_lora("adapter_config.json");
    const LmHeadLora bare_st = load_lm_head_lora("adapter_model.safetensors");
    fs::current_path(cwd);
    STRIX_CHECK(bare_cfg.fingerprint == l.fingerprint && bare_st.fingerprint == l.fingerprint,
                "a bare adapter_config.json / adapter_model.safetensors loaded another adapter");
    std::vector<float> a_inexact = synth_a();
    a_inexact[5] = 1.0f + 1.0f / 1024.0f;  // 11 significant bits: BF16 keeps 8
    const LmHeadLora lr = load_lm_head_lora(make_adapter(tmp, "f32r", config_json(kR, 6),
                                                         {{kNameA, "F32", {kR, kD}, bytes_of(a_inexact)},
                                                          {kNameB, "F32", {kV, kR}, bytes_of(synth_b())}}));
    STRIX_CHECK(lr.rounded == 1 && lr.max_rounding == 1.0f / 1024.0f && bf16_bits_to_f32(lr.a_bf16[5]) == 1.0f,
                "rounding: ", lr.rounded, " values, largest ", lr.max_rounding, ", stored ", bf16_bits_to_f32(lr.a_bf16[5]));
    std::printf("  [PASS] test_load\n");
}

void test_refusals() {
    TempDir tmp("refuse");
    const std::vector<Tensor> ok = synth_tensors();
    const auto load = [&](const std::string &name, const std::string &cfg, const std::vector<Tensor> &t) {
        const std::string dir = make_adapter(tmp, name, cfg, t);
        return [dir] { load_lm_head_lora(dir); };
    };
    expect_error("missing directory", [&] { load_lm_head_lora(tmp.path + "/nowhere"); }, {"no such file or directory"});
    write_text(tmp.path + "/adapter.gguf", "GGUF");
    expect_error("a .gguf file", [&] { load_lm_head_lora(tmp.path + "/adapter.gguf"); }, {"gguf", "peft/"});
    expect_error("no config", load("nocfg", "", ok), {"adapter_config.json", "missing"});
    expect_error("no safetensors", load("nost", config_json(kR, 6), {}), {"adapter_model.safetensors", "missing"});
    // A config that isn't JSON: the parser's position, under the file's name.
    expect_error("malformed JSON", load("badjson", "{\"peft_type\": \"LORA\", \"r\": }", ok),
                 {"badjson/adapter_config.json", "isn't valid JSON", "JSON parse error"});
    expect_error("truncated JSON", load("cutjson", config_json(kR, 6).substr(0, 40), ok),
                 {"cutjson/adapter_config.json", "isn't valid JSON"});
    expect_error("peft_type", load("loha", config_json(kR, 6, {{"peft_type", "\"LOHA\""}}), ok), {"peft_type", "LORA"});
    expect_error("another target", load("qproj", config_json(kR, 6, {{"target_modules", "[\"q_proj\"]"}}), ok),
                 {"target_modules", "lm_head"});
    expect_error("two targets", load("two", config_json(kR, 6, {{"target_modules", "[\"lm_head\",\"q_proj\"]"}}), ok),
                 {"target_modules", "lm_head"});
    expect_error("r = 0", load("r0", config_json(0, 6), ok), {".r = 0", "expected 1.."});
    expect_error("r past the limit", load("r300", config_json(300, 6), ok), {".r = 300", "expected 1.."});
    expect_error("r against the tensors", load("r4", config_json(4, 6), ok), {"shape [3,8]", "r = 4"});
    expect_error("lora_alpha <= 0", load("a0", config_json(kR, 0), ok), {"lora_alpha", "> 0"});
    expect_error("fan_in_fan_out", load("fifo", config_json(kR, 6, {{"fan_in_fan_out", "true"}}), ok), {"fan_in_fan_out"});
    expect_error("DoRA", load("dora", config_json(kR, 6, {{"use_dora", "true"}}), ok), {"use_dora"});
    expect_error("bias", load("bias", config_json(kR, 6, {{"bias", "\"all\""}}), ok), {".bias", "none"});
    expect_error("modules_to_save", load("mts", config_json(kR, 6, {{"modules_to_save", "[\"lm_head\"]"}}), ok),
                 {"modules_to_save"});
    expect_error("rank_pattern", load("rp", config_json(kR, 6, {{"rank_pattern", "{\"lm_head\":8}"}}), ok), {"rank_pattern"});

    std::vector<Tensor> extra = ok;
    extra.push_back({"base_model.model.layers.0.q_proj.lora_A.weight", "BF16", {kR, kD}, ok[0].bytes});
    expect_error("a tensor of another module", load("extra", config_json(kR, 6), extra), {"q_proj", "other modules"});
    std::vector<Tensor> other_head = ok;
    other_head[0].name = "base_model.model.my_lm_head.lora_A.weight";
    expect_error("a module that only ends in lm_head", load("myhead", config_json(kR, 6), other_head), {"my_lm_head"});
    expect_error("no lora_B", load("nob", config_json(kR, 6), {ok[0]}), {"no lm_head.lora_B.weight"});
    expect_error("an integer tensor",
                 load("i64", config_json(kR, 6), {ok[0], {kNameB, "I64", {kV, kR}, std::vector<uint8_t>((size_t)(kV * kR * 8))}}),
                 {"I64", "BF16, F16 or F32"});
    expect_error("a 1-D lora_A", load("a1d", config_json(kR, 6), {{kNameA, "BF16", {kR * kD}, ok[0].bytes}, ok[1]}),
                 {"shape [24]"});
    std::vector<uint16_t> nan_b = bf16_of(synth_b());
    nan_b[7] = 0x7fc0;
    expect_error("a NaN", load("nan", config_json(kR, 6), {ok[0], {kNameB, "BF16", {kV, kR}, bytes_of(nan_b)}}),
                 {"value 7", "finite"});
    const std::string good = make_adapter(tmp, "good", config_json(kR, 6), ok);
    for (double s : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        expect_error("strength", [&] { load_lm_head_lora(good, s); }, {"strength"});

    // The wrong model's adapter: both sides named.
    const LmHeadLora l = load_lm_head_lora(good);
    expect_error("another hidden size", [&] { l.check_model(2560, kV, "the test model"); },
                 {"[3, 8]", "hidden size 2560", "another model", "Test/Model"});
    expect_error("another vocabulary", [&] { l.check_model(kD, 248320, "the test model"); },
                 {"[16, 3]", "248320 rows", "another model"});
    expect_error("an empty adapter", [] { LmHeadLora().check_model(8, 16, "the test model"); }, {"not a loaded adapter"});
    std::printf("  [PASS] test_refusals\n");
}

// The reference pair against a plain FP64 evaluation of scale * B * (A * h).
void test_reference_math() {
    TempDir tmp("math");
    for (double strength : {1.0, 0.8}) {
        const LmHeadLora l = load_lm_head_lora(make_adapter(tmp, "m", config_json(kR, 6), synth_tensors()), strength);
        const int64_t rows = 3, ld = kV + 4;  // a row longer than the adapter's ids: the tail must stay untouched
        std::vector<float> h((size_t)(rows * kD)), z((size_t)(rows * kR)), logits((size_t)(rows * ld)), before;
        for (size_t i = 0; i < h.size(); ++i) h[i] = std::sin(0.37f * (float)i) * 3.0f;
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = std::cos(0.11f * (float)i) * 9.0f;
        before = logits;
        lm_head_lora_z_reference(l, h.data(), rows, z.data());
        lm_head_lora_add_reference(l, z.data(), rows, logits.data(), ld, kV);
        const std::vector<float> a = synth_a(), b = synth_b();
        double max_err = 0.0, max_delta = 0.0;
        for (int64_t t = 0; t < rows; ++t) {
            double z64[kR];
            for (int64_t j = 0; j < kR; ++j) {
                z64[j] = 0.0;
                for (int64_t k = 0; k < kD; ++k) z64[j] += (double)a[(size_t)(j * kD + k)] * (double)h[(size_t)(t * kD + k)];
                STRIX_CHECK(std::fabs(z64[j] - (double)z[(size_t)(t * kR + j)]) <= 1e-6 * (1.0 + std::fabs(z64[j])),
                            "z[", t, ", ", j, "] = ", z[(size_t)(t * kR + j)], ", expected ", z64[j]);
            }
            for (int64_t id = 0; id < ld; ++id) {
                double delta = 0.0;
                if (id < kV)
                    for (int64_t j = 0; j < kR; ++j) delta += (double)b[(size_t)(id * kR + j)] * z64[j];
                delta *= 2.0 * strength;
                const double got = (double)logits[(size_t)(t * ld + id)] - (double)before[(size_t)(t * ld + id)];
                if (id >= kV) STRIX_CHECK(got == 0.0, "logit [", t, ", ", id, "] past the adapter's ids moved by ", got);
                max_err = std::max(max_err, std::fabs(got - delta));
                max_delta = std::max(max_delta, std::fabs(delta));
            }
        }
        STRIX_CHECK(max_delta > 1.0, "the test's deltas are all tiny (", max_delta, ") - it checks nothing");
        STRIX_CHECK(max_err <= 2e-5 * max_delta, "strength ", strength, ": delta off by ", max_err, " (largest delta ",
                    max_delta, ")");
    }
    std::printf("  [PASS] test_reference_math\n");
}

// A published adapter: what the issue's two adapters must load as, the refusal on the other model's size, and
// (with ref) tools/lm_head_lora_ref.py's independent NumPy numbers for the same inputs.
void test_real_adapter(const std::string &dir, int64_t d, const std::string &ref) {
    const LmHeadLora l = load_lm_head_lora(dir);
    constexpr int64_t kVocab = 248320;
    STRIX_CHECK(l.rank == 29 && l.d == d && l.vocab == kVocab, dir, ": rank ", l.rank, ", d ", l.d, ", vocab ", l.vocab,
                ", expected 29 / ", d, " / ", kVocab);
    STRIX_CHECK(l.scale == 1.0f && l.rounded == 0, dir, ": scale ", l.scale, ", rounded ", l.rounded,
                ", expected 1 (lora_alpha = r = 29) and a BF16 file");
    STRIX_CHECK(!l.base_model.empty(), dir, ": no base_model_name_or_path");
    l.check_model(d, kVocab, "the model it is for");
    const int64_t other_d = d == 2048 ? 2560 : 2048;
    expect_error("the other model's hidden size", [&] { l.check_model(other_d, kVocab, "the other model"); },
                 {"another model", l.base_model.c_str()});
    STRIX_CHECK(load_lm_head_lora(dir, 0.8).scale == 0.8f, dir, ": scale at strength 0.8");
    std::printf("  [PASS] %s: %s, rank %lld, A [%lld, %lld], B [%lld, %lld], scale %g, fingerprint %016llx\n", dir.c_str(),
                l.base_model.c_str(), (long long)l.rank, (long long)l.rank, (long long)l.d, (long long)l.vocab,
                (long long)l.rank, (double)l.scale, (unsigned long long)l.fingerprint);
    if (ref.empty()) return;

    // The reference file: "LMLORAR1", int64 rows / d / vocab / rank, float64 strength, then FP32 h [rows, d],
    // z [rows, rank] and delta [rows, vocab] (z and delta evaluated in FP64 by NumPy, rounded once; the script
    // takes lora_alpha / r from adapter_config.json itself, so the scale is compared through the deltas).
    std::ifstream f(ref, std::ios::binary);
    STRIX_CHECK(f.good(), "can't open the reference file ", ref);
    char magic[8];
    int64_t dims[4];
    double scale = 0.0;
    f.read(magic, 8), f.read(reinterpret_cast<char *>(dims), sizeof dims), f.read(reinterpret_cast<char *>(&scale), 8);
    STRIX_CHECK(f.good() && std::memcmp(magic, "LMLORAR1", 8) == 0, ref, ": not a reference file");
    const int64_t rows = dims[0];
    STRIX_CHECK(rows >= 1 && rows <= 64 && dims[1] == l.d && dims[2] == l.vocab && dims[3] == l.rank, ref, ": made for [",
                dims[0], " rows, d ", dims[1], ", vocab ", dims[2], ", rank ", dims[3], "], the adapter is d ", l.d,
                ", vocab ", l.vocab, ", rank ", l.rank);
    const LmHeadLora ls = load_lm_head_lora(dir, scale);  // at the file's strength
    std::vector<float> h((size_t)(rows * l.d)), z_ref((size_t)(rows * l.rank)), d_ref((size_t)(rows * l.vocab));
    f.read(reinterpret_cast<char *>(h.data()), (std::streamsize)(h.size() * 4));
    f.read(reinterpret_cast<char *>(z_ref.data()), (std::streamsize)(z_ref.size() * 4));
    f.read(reinterpret_cast<char *>(d_ref.data()), (std::streamsize)(d_ref.size() * 4));
    STRIX_CHECK(f.good(), ref, ": truncated");

    std::vector<float> z((size_t)(rows * l.rank)), logits((size_t)(rows * l.vocab), 0.0f);
    lm_head_lora_z_reference(ls, h.data(), rows, z.data());
    double z_err = 0.0, z_max = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        z_err = std::max(z_err, std::fabs((double)z[i] - (double)z_ref[i]));
        z_max = std::max(z_max, std::fabs((double)z_ref[i]));
    }
    STRIX_CHECK(z_max > 1e-3 && z_err <= 1e-6 * (1.0 + z_max), ref, ": z = A * h off by ", z_err, " (largest |z| ", z_max, ")");
    lm_head_lora_add_reference(ls, z.data(), rows, logits.data(), l.vocab, l.vocab);  // onto zeros: the delta itself
    double d_err = 0.0, d_max = 0.0;
    int64_t nonzero = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        d_err = std::max(d_err, std::fabs((double)logits[i] - (double)d_ref[i]));
        d_max = std::max(d_max, std::fabs((double)d_ref[i]));
        nonzero += d_ref[i] != 0.0f;
    }
    STRIX_CHECK(d_max > 1e-2 && nonzero > rows * 1000, ref, ": the reference deltas are (nearly) all zero - largest ", d_max,
                ", ", nonzero, " non-zero");
    // FP32 fma chain over 29 terms against FP64: a few ulp of the largest partial sum.
    STRIX_CHECK(d_err <= 2e-5 * (1.0 + d_max), ref, ": delta off by ", d_err, " (largest |delta| ", d_max, ")");
    std::printf("  [PASS] %s vs %s: %lld rows at strength %g, z max err %.3g (max |z| %.3g), delta max err %.3g (max |delta| "
                "%.3g, %lld non-zero)\n",
                dir.c_str(), ref.c_str(), (long long)rows, scale, z_err, z_max, d_err, d_max, (long long)nonzero);
}

}  // namespace

int main(int argc, char **argv) {
    std::printf("Running LM-head LoRA tests...\n");
    test_load();
    test_refusals();
    test_reference_math();
    struct Real {
        std::string dir, ref;
        int64_t d = 0;
    };
    std::vector<Real> real;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        STRIX_CHECK(i + 1 < argc && (a == "--adapter" || a == "--d" || a == "--ref"), "usage: test_lm_head_lora "
                    "[--adapter DIR --d HIDDEN [--ref FILE]]...; got '", a, "'");
        const std::string v = argv[++i];
        if (a == "--adapter") real.push_back({v, "", 0});
        else {
            STRIX_CHECK(!real.empty(), a, " before any --adapter");
            if (a == "--d") real.back().d = std::stoll(v);
            else real.back().ref = v;
        }
    }
    for (const Real &r : real) {
        STRIX_CHECK(r.d > 0, "--adapter ", r.dir, " without its --d");
        test_real_adapter(r.dir, r.d, r.ref);
    }
    std::printf("All LM-head LoRA tests passed!\n");
    return 0;
}
