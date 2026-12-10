// Route-level tests for POST /v1/messages and /v1/messages/count_tokens: an in-process HttpServer on a scripted fake
// backend (tools/test_responses_api.cpp's harness: a synthetic byte-level Qwen tokenizer, a backend that answers a
// token script, the real Engine and OutputParser), driven over HTTP by httplib's client. Covered: the SSE event
// sequence and the message body of a reasoning + text + tool call answer, the tool loop's next turn, ?beta=true,
// count_tokens against the prompt the route bills, the api key (x-api-key, the Anthropic 401 body), and a prompt
// past the context.
// Usage: test_messages_api

#include "common/check.hpp"
#include "serve/engine.hpp"
#include "serve/http_server.hpp"
#include "serve/json.hpp"
#include "serve/tokenizer.hpp"

#include <httplib.h>

#include <cctype>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strix;

std::string utf8_encode_cp(uint32_t cp) {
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

// One token per byte (no merges) plus the Qwen special tokens the template and the parser use.
std::string write_synthetic_tokenizer() {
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
        vocab.set(utf8_encode_cp(printable ? b : next_cp++), json::Value::integer((int64_t)b));
    }
    json::Value model = json::Value::object();
    model.set("type", json::Value::string("BPE"));
    model.set("unk_token", json::Value::null());
    model.set("byte_fallback", json::Value::boolean(false));
    model.set("ignore_merges", json::Value::boolean(false));
    model.set("continuing_subword_prefix", json::Value::string(""));
    model.set("end_of_word_suffix", json::Value::string(""));
    model.set("dropout", json::Value::null());
    model.set("vocab", std::move(vocab));
    model.set("merges", json::Value::array());
    root.set("model", std::move(model));

    json::Value added = json::Value::array();
    int64_t id = 256;
    for (const char *sp : {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
                           "</tool_call>", "<tool_response>", "</tool_response>"}) {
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

    const std::string path = "/tmp/test_messages_api_tok_" +
                             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    STRIX_CHECK(f.good(), "failed to write synthetic tokenizer to ", path);
    f << root.dump();
    return path;
}

// Answers its token script one token per decode step, then <|im_end|>; a 4096-token context.
class ScriptedBackend : public LmBackend {
public:
    explicit ScriptedBackend(const Tokenizer &tok) : vocab_(tok.size()), eos_id_(tok.id_of("<|im_end|>")) {}

    void set_script(std::vector<int32_t> tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        script_ = std::move(tokens);
        script_pos_ = 0;
    }

    int64_t capacity() const override { return 4096; }
    int64_t max_chunk() const override { return 512; }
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
        if (n_logits == 0) return {};
        int32_t next_tok = eos_id_;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (script_pos_ < script_.size()) next_tok = script_[script_pos_++];
        }
        std::vector<float> out((size_t)(n_logits * vocab_), -10.0f);
        for (int64_t r = 0; r < n_logits; ++r) out[(size_t)(r * vocab_ + next_tok)] = 10.0f;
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
    uint64_t snapshot_bytes(int, int64_t) const override { return 0; }
    void import_state(const HostBuffer &, int64_t, int64_t) override { STRIX_FAIL("no import"); }
    std::string state_fingerprint() const override { return "scripted-fake"; }
    std::string describe() const override { return "scripted fake backend"; }

private:
    int64_t vocab_;
    int32_t eos_id_;
    std::mutex mu_;
    std::vector<int32_t> ctx_, script_;
    std::map<int, std::vector<int32_t>> snaps_;
    size_t script_pos_ = 0;
};

struct SseEvent {
    std::string event;
    json::Value data;
};

std::vector<SseEvent> parse_sse(const std::string &body) {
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

const json::Value &get(const json::Value &o, const char *key) {
    const json::Value *v = o.find(key);
    STRIX_CHECK(v != nullptr, "no '", key, "' in ", o.dump());
    return *v;
}
std::string str(const json::Value &o, const char *key) { return get(o, key).as_string(key); }

// Every usage field a number (opencode's schema), and the prompt they bill: input + cache read + cache creation.
int64_t billed(const json::Value &usage) {
    for (const char *k : {"input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"})
        STRIX_CHECK(get(usage, k).is_int(), "usage.", k, " is not a number: ", usage.dump());
    return get(usage, "input_tokens").as_int("in") + get(usage, "cache_read_input_tokens").as_int("cr") +
           get(usage, "cache_creation_input_tokens").as_int("cc");
}

bool tool_id_ok(const std::string &id) {
    if (id.rfind("toolu_", 0) != 0) return false;
    for (char c : id)
        if (!std::isalnum((unsigned char)c) && c != '_' && c != '-') return false;
    return true;
}

// Claude Code's shape: system blocks, adaptive thinking, one custom tool.
json::Value request(bool stream, const std::string &messages = R"([{"role":"user","content":"hi"}])") {
    return json::Value::parse(std::string(R"({"model":"test-model","max_tokens":1200,"stream":)") +
                              (stream ? "true" : "false") +
                              R"(,"system":[{"type":"text","text":"You are helpful."}],"thinking":{"type":"adaptive"},)"
                              R"("tools":[{"name":"ask","description":"Ask a question","input_schema":{"type":"object",)"
                              R"("properties":{"q":{"type":"string"}},"required":["q"]}}],"messages":)" +
                              messages + "}");
}

// Reasoning, text, then a call: what the real OutputParser turns into a thinking, a text and a tool_use block.
const char *kToolAnswer = "plan\n</think>\n\nLet me ask.\n<tool_call>\n<function=ask>\n<parameter=q>\nhello\n"
                          "</parameter>\n</function>\n</tool_call>";

// 1. Streamed: the whole event sequence; then the same request as one message.
void streamed_and_message(httplib::Client &cli, ScriptedBackend *be, const Tokenizer &tok, int64_t &billed_prompt,
                          json::Value &first_content) {
    int64_t stream_prompt = 0;
    be->set_script(tok.encode(kToolAnswer));
    auto res = cli.Post("/v1/messages", request(true).dump(), "application/json");
    STRIX_CHECK(res && res->status == 200, "stream: HTTP status ", res ? res->status : -1);
    STRIX_CHECK(res->get_header_value("Content-Type").rfind("text/event-stream", 0) == 0, "stream: content type");
    std::string seq, partial_json, thinking, text;
    for (const SseEvent &e : parse_sse(res->body)) {
        const std::string type = str(e.data, "type");
        STRIX_CHECK(e.event == type, "stream: event '", e.event, "' carries data.type '", type, "'");
        if (type == "ping") continue;
        std::string label = type;
        if (type == "message_start") {
            const json::Value &m = get(e.data, "message");
            STRIX_CHECK(get(m, "content").dump() == "[]", "message_start content: ", m.dump());
            stream_prompt = billed(get(m, "usage"));
        } else if (type == "content_block_start") {
            const json::Value &b = get(e.data, "content_block");
            label += ":" + str(b, "type");
            if (str(b, "type") == "thinking")
                STRIX_CHECK(str(b, "thinking").empty() && str(b, "signature").empty(), "thinking start: ", b.dump());
            if (str(b, "type") == "text") STRIX_CHECK(str(b, "text").empty(), "text start: ", b.dump());
            if (str(b, "type") == "tool_use")
                STRIX_CHECK(get(b, "input").dump() == "{}" && str(b, "name") == "ask" && tool_id_ok(str(b, "id")),
                            "tool_use start: ", b.dump());
        } else if (type == "content_block_delta") {
            const json::Value &d = get(e.data, "delta");
            label = str(d, "type");
            if (label == "thinking_delta") thinking += str(d, "thinking");
            if (label == "text_delta") text += str(d, "text");
            if (label == "input_json_delta") partial_json += str(d, "partial_json");
            if (label == "signature_delta") STRIX_CHECK(!str(d, "signature").empty(), "empty signature_delta");
        } else if (type == "message_delta") {
            STRIX_CHECK(str(get(e.data, "delta"), "stop_reason") == "tool_use", "stop_reason: ", e.data.dump());
            STRIX_CHECK(get(get(e.data, "usage"), "output_tokens").as_int("out") > 0, "output_tokens");
            billed(get(e.data, "usage"));
        }
        if (seq.size() < label.size() || seq.compare(seq.size() - label.size(), label.size(), label) != 0)
            seq += (seq.empty() ? "" : " ") + label;  // a run of one delta type counts once
    }
    STRIX_CHECK(seq == "message_start content_block_start:thinking thinking_delta signature_delta content_block_stop "
                       "content_block_start:text text_delta content_block_stop content_block_start:tool_use "
                       "input_json_delta content_block_stop message_delta message_stop",
                "stream: event sequence: ", seq);
    STRIX_CHECK(thinking.find("plan") != std::string::npos && text == "Let me ask.", "stream: thinking '", thinking,
                "' text '", text, "'");
    STRIX_CHECK(json::Value::parse(partial_json).dump() == R"({"q":"hello"})", "stream: input ", partial_json);

    be->set_script(tok.encode(kToolAnswer));
    res = cli.Post("/v1/messages", request(false).dump(), "application/json");
    STRIX_CHECK(res && res->status == 200, "message: HTTP status ", res ? res->status : -1);
    const json::Value m = json::Value::parse(res->body);
    STRIX_CHECK(str(m, "type") == "message" && str(m, "stop_reason") == "tool_use" && get(m, "stop_sequence").is_null(),
                "message: ", m.dump());
    const auto &blocks = get(m, "content").as_array("content");
    STRIX_CHECK(blocks.size() == 3 && str(blocks[0], "type") == "thinking" && !str(blocks[0], "signature").empty() &&
                    str(blocks[1], "type") == "text" && str(blocks[1], "text") == "Let me ask." &&
                    str(blocks[2], "type") == "tool_use" && get(blocks[2], "input").dump() == R"({"q":"hello"})" &&
                    tool_id_ok(str(blocks[2], "id")),
                "message content: ", m.dump());
    billed_prompt = billed(get(m, "usage"));
    STRIX_CHECK(billed_prompt == stream_prompt, "the same prompt billed ", billed_prompt, " vs ", stream_prompt);
    first_content = get(m, "content");
    std::printf("[PASS] 1. /v1/messages streamed event sequence and message body (thinking, text, tool_use)\n");
}

// 2. The tool loop's next turn: the answer and its tool_result in the history.
void next_turn(httplib::Client &cli, ScriptedBackend *be, const Tokenizer &tok, const json::Value &first_content) {
    const std::string id = str(first_content.as_array("content")[2], "id");
    be->set_script(tok.encode("done\n</think>\n\nThe answer is 42."));
    const std::string history = R"([{"role":"user","content":"hi"},{"role":"assistant","content":)" +
                                first_content.dump() + R"(},{"role":"user","content":[{"type":"tool_result",)"
                                R"("tool_use_id":")" + id + R"(","content":"42"}]}])";
    auto res = cli.Post("/v1/messages", request(false, history).dump(), "application/json");
    STRIX_CHECK(res && res->status == 200, "next turn: HTTP status ", res ? res->status : -1, " ", res ? res->body : "");
    const json::Value m = json::Value::parse(res->body);
    const auto &blocks = get(m, "content").as_array("content");
    STRIX_CHECK(str(m, "stop_reason") == "end_turn" && !blocks.empty() && str(blocks.back(), "type") == "text" &&
                    str(blocks.back(), "text") == "The answer is 42.",
                "next turn: ", m.dump());
    std::printf("[PASS] 2. tool_use / tool_result history -> end_turn\n");
}

// 3. Claude Code's ?beta=true on both routes.
void beta_query(httplib::Client &cli, ScriptedBackend *be, const Tokenizer &tok) {
    be->set_script(tok.encode("ok\n</think>\n\nfine"));
    auto res = cli.Post("/v1/messages?beta=true", request(false).dump(), "application/json");
    STRIX_CHECK(res && res->status == 200 && str(json::Value::parse(res->body), "stop_reason") == "end_turn",
                "?beta=true: ", res ? res->body : "no response");
    res = cli.Post("/v1/messages/count_tokens?beta=true", request(false).dump(), "application/json");
    STRIX_CHECK(res && res->status == 200, "count_tokens ?beta=true: ", res ? res->body : "no response");
    std::printf("[PASS] 3. ?beta=true\n");
}

// 4. count_tokens: the prompt the messages route bills for the same request.
void count_tokens(httplib::Client &cli, int64_t billed_prompt) {
    auto res = cli.Post("/v1/messages/count_tokens", request(false).dump(), "application/json");
    STRIX_CHECK(res && res->status == 200, "count_tokens: HTTP status ", res ? res->status : -1);
    const json::Value c = json::Value::parse(res->body);
    STRIX_CHECK(c.as_object("count").size() == 1 && get(c, "input_tokens").as_int("n") == billed_prompt,
                "count_tokens: ", c.dump(), " vs billed ", billed_prompt);

    // Low max_tokens without explicit thinking triggers thinking_left_out identically on both endpoints.
    json::Value low = json::Value::parse(
        R"({"model":"test-model","max_tokens":128,"stream":false,"system":[{"type":"text","text":"You are helpful."}],"tools":[{"name":"ask","description":"Ask a question","input_schema":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}}],"messages":[{"role":"user","content":"hi"}]})");
    auto res_low_cnt = cli.Post("/v1/messages/count_tokens", low.dump(), "application/json");
    STRIX_CHECK(res_low_cnt && res_low_cnt->status == 200, "count_tokens low: ",
                res_low_cnt ? res_low_cnt->status : -1);
    const int64_t low_cnt = get(json::Value::parse(res_low_cnt->body), "input_tokens").as_int("n");
    STRIX_CHECK(low_cnt < billed_prompt, "expected thinking_left_out shrink: ", low_cnt, " vs ", billed_prompt);
    std::printf("[PASS] 4. count_tokens == billed prompt (%lld tokens, low-budget %lld)\n", (long long)billed_prompt,
                (long long)low_cnt);
}

// 5. An api key: missing -> the Anthropic 401 body; x-api-key accepted.
void api_key(Engine &engine, const Tokenizer &tok, const ServerConfig &scfg, int64_t billed_prompt) {
    ServerConfig kcfg = scfg;
    kcfg.api_key = "sekret";
    HttpServer keyed(engine, tok, kcfg);
    const int kport = keyed.bind();
    STRIX_CHECK(kport > 0, "failed to bind the keyed server");
    std::thread kthread([&]() { keyed.serve(); });
    httplib::Client kcli("127.0.0.1", kport);
    auto res = kcli.Post("/v1/messages", request(false).dump(), "application/json");
    STRIX_CHECK(res && res->status == 401, "no key: status ", res ? res->status : -1);
    const json::Value e = json::Value::parse(res->body);
    STRIX_CHECK(e.as_object("e").size() == 2 && str(e, "type") == "error" &&
                    get(e, "error").as_object("error").size() == 2 &&
                    str(get(e, "error"), "type") == "authentication_error" && !str(get(e, "error"), "message").empty(),
                "401 body: ", res->body);
    res = kcli.Post("/v1/messages/count_tokens", httplib::Headers{{"x-api-key", "sekret"}}, request(false).dump(), "application/json");
    STRIX_CHECK(res && res->status == 200 && get(json::Value::parse(res->body), "input_tokens").as_int("n") == billed_prompt,
                "x-api-key: ", res ? res->body : "no response");
    keyed.stop();
    kthread.join();
    std::printf("[PASS] 5. api-key: 401 authentication_error, x-api-key accepted\n");
}

// 6. A prompt past the 4096-token context: the words the clients compact on.
void too_long(httplib::Client &cli) {
    std::string longer;
    for (int k = 0; k < 1000; ++k) longer += "word ";
    json::Value req = request(true);
    json::Value msgs = json::Value::array();
    json::Value user = json::Value::object();
    user.set("role", json::Value::string("user"));
    user.set("content", json::Value::string(longer));
    msgs.push(std::move(user));
    req.set("messages", std::move(msgs));
    auto res = cli.Post("/v1/messages", req.dump(), "application/json");
    STRIX_CHECK(res && res->status == 400, "too long: status ", res ? res->status : -1, " ", res ? res->body : "");
    const json::Value e = get(json::Value::parse(res->body), "error");
    long long n = 0, max = 0;
    STRIX_CHECK(str(e, "type") == "invalid_request_error" &&
                    std::sscanf(str(e, "message").c_str(), "prompt is too long: %lld tokens > %lld maximum", &n, &max) == 2 &&
                    n > 4096 && max == 4095,
                "too long: ", res->body);
    std::printf("[PASS] 6. prompt past the context -> 400 \"%s\"\n", str(e, "message").c_str());
}

}  // namespace

int main() {
    const std::string tok_path = write_synthetic_tokenizer();
    Tokenizer tok(tok_path);
    auto backend = std::make_unique<ScriptedBackend>(tok);
    ScriptedBackend *be = backend.get();
    Engine::Options eng_opt;
    eng_opt.think_close_on_call = true;
    Engine engine(*backend, tok, eng_opt);

    ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.model_id = "test-model";
    scfg.defaults.temperature = 0.0;
    scfg.defaults.top_k = 1;
    scfg.defaults.top_p = 1.0;
    HttpServer server(engine, tok, scfg);
    const int port = server.bind();
    STRIX_CHECK(port > 0, "failed to bind server");
    std::thread srv_thread([&]() { server.serve(); });
    httplib::Client cli("127.0.0.1", port);

    int64_t billed_prompt = 0;
    json::Value first_content;
    streamed_and_message(cli, be, tok, billed_prompt, first_content);
    next_turn(cli, be, tok, first_content);
    beta_query(cli, be, tok);
    count_tokens(cli, billed_prompt);
    api_key(engine, tok, scfg, billed_prompt);
    too_long(cli);

    server.stop();
    srv_thread.join();
    std::remove(tok_path.c_str());
    std::printf("test_messages_api: all tests passed\n");
    return 0;
}
