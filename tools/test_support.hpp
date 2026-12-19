#pragma once

#include "common/check.hpp"
#include "serve/engine.hpp"
#include "serve/json.hpp"
#include "serve/tokenizer.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace strix::test_support {

struct TempDir {
    std::string path;

    TempDir(const std::string &prefix, const std::string &tag) {
        path = "/var/tmp/" + prefix + "_" + tag + "_" + std::to_string((long long)::getpid());
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }

    ~TempDir() {
        std::error_code ec;
        ::chmod(path.c_str(), 0755);
        std::filesystem::remove_all(path, ec);
    }
};

class StubLmBackend : public LmBackend {
public:
    int64_t capacity() const override { return 4096; }
    int64_t max_chunk() const override { return 512; }
    int64_t logits_row() const override { return 16; }
    int64_t pos() const override { return 0; }
    void reset() override {}
    std::vector<float> forward(const std::vector<int32_t> &, bool) override { return {}; }
    void save_snapshot(int) override {}
    int64_t snapshot_pos(int) const override { return -1; }
    bool can_restore_snapshot(int) const override { return false; }
    void restore_snapshot(int) override {}
    void export_snapshot(int, HostBuffer &, int64_t) override {}
    uint64_t snapshot_bytes(int, int64_t) const override { return 0; }
    void import_state(const HostBuffer &, int64_t, int64_t) override {}
    std::string state_fingerprint() const override { return "stub"; }
    std::string describe() const override { return "stub"; }
};

inline std::string utf8_encode_cp(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return out;
}

inline std::string write_synthetic_tokenizer(const std::string &prefix,
        const std::vector<std::pair<std::string, std::string>> &merges = {}) {
    json::Value root = json::Value::object();

    json::Value norm = json::Value::object();
    norm.set("type", json::Value::string("NFC"));
    root.set("normalizer", std::move(norm));

    json::Value pat = json::Value::object();
    pat.set("Regex", json::Value::string(
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|"
        "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"));
    json::Value split = json::Value::object();
    split.set("type", json::Value::string("Split"));
    split.set("pattern", std::move(pat));
    split.set("behavior", json::Value::string("Isolated"));
    split.set("invert", json::Value::boolean(false));

    json::Value bl = json::Value::object();
    bl.set("type", json::Value::string("ByteLevel"));

    json::Value pres = json::Value::array();
    pres.push(std::move(split));
    pres.push(bl);

    json::Value pre = json::Value::object();
    pre.set("type", json::Value::string("Sequence"));
    pre.set("pretokenizers", std::move(pres));
    root.set("pre_tokenizer", std::move(pre));
    root.set("decoder", bl);

    json::Value vocab = json::Value::object();
    uint32_t next_cp = 256;
    for (uint32_t b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint32_t cp = printable ? b : next_cp++;
        vocab.set(utf8_encode_cp(cp), json::Value::integer((int64_t)b));
    }

    json::Value model = json::Value::object();
    model.set("type", json::Value::string("BPE"));
    model.set("unk_token", json::Value::null());
    model.set("byte_fallback", json::Value::boolean(false));
    model.set("ignore_merges", json::Value::boolean(false));
    model.set("continuing_subword_prefix", json::Value::string(""));
    model.set("end_of_word_suffix", json::Value::string(""));
    model.set("dropout", json::Value::null());
    json::Value pairs = json::Value::array();
    int64_t id = 256;
    for (const auto &[a, b] : merges) {
        vocab.set(a + b, json::Value::integer(id++));
        pairs.push(json::Value::string(a + " " + b));
    }
    model.set("vocab", std::move(vocab));
    model.set("merges", std::move(pairs));
    root.set("model", std::move(model));

    const char *specials[] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<think>", "</think>",
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
    };
    json::Value added = json::Value::array();
    for (const char *sp : specials) {
        json::Value t = json::Value::object();
        t.set("id", json::Value::integer(id++));
        t.set("content", json::Value::string(sp));
        t.set("special", json::Value::boolean(true));
        t.set("single_word", json::Value::boolean(false));
        t.set("lstrip", json::Value::boolean(false));
        t.set("rstrip", json::Value::boolean(false));
        t.set("normalized", json::Value::boolean(false));
        added.push(std::move(t));
    }
    root.set("added_tokens", std::move(added));

    const std::string path = "/tmp/" + prefix + "_tok_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    STRIX_CHECK(f.good(), "failed to write synthetic tokenizer to ", path);
    f << root.dump();
    f.close();
    return path;
}

class ScriptedBackend : public StubLmBackend {
public:
    explicit ScriptedBackend(const Tokenizer &tok)
        : vocab_(tok.size()), eos_id_(tok.id_of("<|im_end|>")) {}

    void set_script(std::vector<int32_t> tokens, int delay_ms = 0, int throw_after = -1) {
        std::lock_guard<std::mutex> lk(mu_);
        script_ = std::move(tokens);
        script_pos_ = 0;
        delay_ms_ = delay_ms;
        throw_after_ = throw_after;
        emitted_ = 0;
    }

    std::vector<int32_t> last_prompt() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_prompt_;
    }

    int64_t logits_row() const override { return vocab_; }
    int64_t pos() const override { return (int64_t)ctx_.size(); }
    void reset() override {
        ctx_.clear();
        snaps_.clear();
    }

    std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
        return forward(ids, (int64_t)(want_logits ? 1 : 0));
    }

    std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits) override {
        for (int32_t id : ids) {
            STRIX_CHECK(id >= 0 && id < vocab_, "ScriptedBackend: invalid token id ", id);
            ctx_.push_back(id);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            last_prompt_ = ctx_;
        }
        if (n_logits == 0) return {};

        int32_t next_tok = eos_id_;
        int delay = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (throw_after_ >= 0 && emitted_ >= throw_after_) {
                throw Error("simulated backend failure");
            }
            delay = delay_ms_;
            if (script_pos_ < script_.size()) {
                next_tok = script_[script_pos_++];
            }
            emitted_++;
        }
        if (delay > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        }

        std::vector<float> out((size_t)(n_logits * vocab_), -10.0f);
        for (int64_t r = 0; r < n_logits; ++r) {
            out[(size_t)(r * vocab_ + next_tok)] = 10.0f;
        }
        return out;
    }

    void save_snapshot(int slot) override { snaps_[slot] = ctx_; }
    int64_t snapshot_pos(int slot) const override {
        auto it = snaps_.find(slot);
        return it == snaps_.end() ? -1 : (int64_t)it->second.size();
    }
    bool can_restore_snapshot(int slot) const override { return snaps_.count(slot) != 0; }
    void restore_snapshot(int slot) override { ctx_ = snaps_.at(slot); }
    void export_snapshot(int, HostBuffer &, int64_t) override { STRIX_FAIL("no export"); }
    void import_state(const HostBuffer &, int64_t, int64_t) override { STRIX_FAIL("no import"); }
    std::string state_fingerprint() const override { return "scripted-fake"; }
    std::string describe() const override { return "scripted fake backend"; }

private:
    int64_t vocab_;
    int32_t eos_id_;
    mutable std::mutex mu_;
    std::vector<int32_t> ctx_, last_prompt_, script_;
    std::map<int, std::vector<int32_t>> snaps_;
    size_t script_pos_ = 0;
    int delay_ms_ = 0;
    int throw_after_ = -1;
    int emitted_ = 0;
};

struct SseEvent {
    std::string event;
    json::Value data;
};

inline std::vector<SseEvent> parse_sse(const std::string &body) {
    std::vector<SseEvent> out;
    std::istringstream ss(body);
    std::string line, cur_ev, cur_data;
    auto flush = [&]() {
        if (!cur_ev.empty() || !cur_data.empty()) {
            SseEvent e;
            e.event = cur_ev;
            if (!cur_data.empty()) e.data = json::Value::parse(cur_data);
            out.push_back(std::move(e));
            cur_ev.clear();
            cur_data.clear();
        }
    };
    while (std::getline(ss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            flush();
        } else if (line.rfind("event: ", 0) == 0) {
            cur_ev = line.substr(7);
        } else if (line.rfind("data: ", 0) == 0) {
            cur_data = line.substr(6);
        }
    }
    flush();
    return out;
}

}  // namespace strix::test_support
