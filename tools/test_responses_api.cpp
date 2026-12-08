#include "common/check.hpp"
#include "serve/engine.hpp"
#include "serve/http_server.hpp"
#include "serve/json.hpp"
#include "serve/tokenizer.hpp"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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
    model.set("vocab", std::move(vocab));
    model.set("merges", json::Value::array());
    root.set("model", std::move(model));

    const char *specials[] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<think>", "</think>",
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
    };
    json::Value added = json::Value::array();
    int64_t id = 256;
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

    const std::string path = "/tmp/test_responses_api_tok_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    STRIX_CHECK(f.good(), "failed to write synthetic tokenizer to ", path);
    f << root.dump();
    f.close();
    return path;
}

class ScriptedBackend : public LmBackend {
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
    uint64_t snapshot_bytes(int, int64_t) const override { return 0; }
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

json::Value make_tools() {
    json::Value props = json::Value::object();
    json::Value q = json::Value::object();
    q.set("type", json::Value::string("string"));
    props.set("q", std::move(q));
    json::Value params = json::Value::object();
    params.set("type", json::Value::string("object"));
    params.set("properties", std::move(props));
    json::Value tool = json::Value::object();
    tool.set("type", json::Value::string("function"));
    tool.set("name", json::Value::string("ask"));
    tool.set("description", json::Value::string("Ask a question"));
    tool.set("parameters", std::move(params));
    json::Value tools = json::Value::array();
    tools.push(std::move(tool));
    return tools;
}

std::vector<json::Value> read_ws_until_terminal(httplib::ws::WebSocketClient &ws) {
    std::vector<json::Value> frames;
    std::string msg;
    while (ws.read(msg) == httplib::ws::ReadResult::Text) {
        json::Value v = json::Value::parse(msg);
        std::string t = v.find("type") ? v.find("type")->as_string("") : "";
        frames.push_back(std::move(v));
        if (t == "response.completed" || t == "response.incomplete" || t == "response.failed" || t == "error") {
            break;
        }
    }
    return frames;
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

    // 1. HTTP SSE streaming tool call + reasoning + reasoning_tokens
    {
        be->set_script(tok.encode("plan\n</think>\n\n<tool_call>\n<function=ask>\n<parameter=q>\nhello\n</parameter>\n</function>\n</tool_call>"));
        httplib::Client cli("127.0.0.1", port);
        json::Value req = json::Value::object();
        req.set("model", json::Value::string("test-model"));
        req.set("input", json::Value::string("hi"));
        req.set("tools", make_tools());
        req.set("stream", json::Value::boolean(true));
        auto res = cli.Post("/v1/responses", req.dump(), "application/json");
        STRIX_CHECK(res && res->status == 200, "SSE tool call HTTP status");
        auto evs = parse_sse(res->body);
        bool saw_args_delta = false, saw_args_done = false, saw_completed = false;
        std::string args_accum;
        for (const auto &e : evs) {
            if (e.event == "response.function_call_arguments.delta") {
                saw_args_delta = true;
                args_accum += e.data.find("delta")->as_string("");
            } else if (e.event == "response.function_call_arguments.done") {
                saw_args_done = true;
                STRIX_CHECK(e.data.find("arguments")->as_string("") == "{\"q\":\"hello\"}", "SSE args done mismatch");
            } else if (e.event == "response.completed") {
                saw_completed = true;
                const auto *resp = e.data.find("response");
                STRIX_CHECK(resp->find("output")->as_array("output").size() == 2, "SSE expected 2 output items");
                STRIX_CHECK(resp->find("usage")->find("output_tokens_details")->find("reasoning_tokens")->as_int("rt") > 0,
                            "SSE expected reasoning_tokens > 0");
            }
        }
        STRIX_CHECK(saw_args_delta && saw_args_done && saw_completed, "SSE missing expected tool call events");
        STRIX_CHECK(args_accum == "{\"q\":\"hello\"}", "SSE accumulated args mismatch: ", args_accum);
        std::printf("[PASS] 1. HTTP SSE streamed tool call + reasoning_tokens\n");
    }

    // 2. WS streaming reasoning + text content + 2 parallel tool calls (item closing order)
    {
        be->set_script(tok.encode(
            "think\n</think>\n\nChecking...\n"
            "<tool_call>\n<function=ask>\n<parameter=q>\none\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=ask>\n<parameter=q>\ntwo\n</parameter>\n</function>\n</tool_call>"));
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/responses");
        STRIX_CHECK(ws.connect(), "WS connect 2 failed");
        ws.set_read_timeout(5, 0);

        json::Value req = json::Value::object();
        req.set("type", json::Value::string("response.create"));
        req.set("model", json::Value::string("test-model"));
        req.set("input", json::Value::string("run two"));
        req.set("tools", make_tools());
        STRIX_CHECK(ws.send(req.dump()), "WS send 2 failed");

        auto frames = read_ws_until_terminal(ws);
        STRIX_CHECK(!frames.empty() && frames.back().find("type")->as_string("") == "response.completed",
                    "WS 2 did not complete");
        const auto &out = frames.back().find("response")->find("output")->as_array("output");
        STRIX_CHECK(out.size() == 4, "WS 2 expected 4 output items, got ", out.size());
        STRIX_CHECK(out[0].find("type")->as_string("") == "reasoning", "item 0 must be reasoning");
        STRIX_CHECK(out[1].find("type")->as_string("") == "message", "item 1 must be message");
        STRIX_CHECK(out[2].find("type")->as_string("") == "function_call", "item 2 must be function_call");
        STRIX_CHECK(out[3].find("type")->as_string("") == "function_call", "item 3 must be function_call");
        ws.close();
        std::printf("[PASS] 2. WS reasoning + content + 2 parallel tool calls\n");
    }

    // 3. Mid-stream backend error (HTTP SSE & WS) -> response.failed
    {
        be->set_script(tok.encode("partial text that fails mid way"), 0, 2);
        httplib::Client cli("127.0.0.1", port);
        json::Value req = json::Value::object();
        req.set("model", json::Value::string("test-model"));
        req.set("input", json::Value::string("fail"));
        req.set("stream", json::Value::boolean(true));
        auto res = cli.Post("/v1/responses", req.dump(), "application/json");
        STRIX_CHECK(res && res->status == 200, "SSE err HTTP status");
        auto evs = parse_sse(res->body);
        STRIX_CHECK(!evs.empty() && evs.back().event == "response.failed", "SSE mid-stream error must emit response.failed");
        const auto *r = evs.back().data.find("response");
        STRIX_CHECK(r->find("status")->as_string("") == "failed", "SSE failed status");
        STRIX_CHECK(!r->find("error")->find("message")->as_string("").empty(), "SSE failed error.message");

        be->set_script(tok.encode("partial text that fails mid way"), 0, 2);
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/responses");
        STRIX_CHECK(ws.connect(), "WS connect 3 failed");
        ws.set_read_timeout(5, 0);
        req.set("type", json::Value::string("response.create"));
        STRIX_CHECK(ws.send(req.dump()), "WS send 3 failed");
        auto frames = read_ws_until_terminal(ws);
        STRIX_CHECK(!frames.empty() && frames.back().find("type")->as_string("") == "response.failed",
                    "WS mid-stream error must emit response.failed");
        const auto *wr = frames.back().find("response");
        STRIX_CHECK(wr->find("status")->as_string("") == "failed", "WS failed status");
        STRIX_CHECK(wr->find("error")->find("type")->as_string("") == "server_error", "WS failed error.type");
        ws.close();
        std::printf("[PASS] 3. Mid-stream error emits response.failed on SSE and WS\n");
    }

    // 4. WS wrapped error frames (400) & socket stays open
    {
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/responses");
        STRIX_CHECK(ws.connect(), "WS connect 4 failed");
        ws.set_read_timeout(5, 0);

        STRIX_CHECK(ws.send("{not json"), "WS send bad json");
        auto f1 = read_ws_until_terminal(ws);
        STRIX_CHECK(f1.size() == 1 && f1[0].find("type")->as_string("") == "error", "expected error frame");
        STRIX_CHECK(f1[0].find("status")->as_int("status") == 400, "expected status 400 on bad json");

        json::Value bad_prev = json::Value::object();
        bad_prev.set("type", json::Value::string("response.create"));
        bad_prev.set("previous_response_id", json::Value::string("resp_does_not_exist"));
        bad_prev.set("input", json::Value::string("hi"));
        STRIX_CHECK(ws.send(bad_prev.dump()), "WS send bad prev");
        auto f2 = read_ws_until_terminal(ws);
        STRIX_CHECK(f2.size() == 1 && f2[0].find("type")->as_string("") == "error", "expected error frame 2");
        STRIX_CHECK(f2[0].find("status")->as_int("status") == 400, "expected status 400 on bad prev");
        STRIX_CHECK(f2[0].find("error")->find("code")->as_string("") == "previous_response_not_found",
                    "expected previous_response_not_found");

        be->set_script(tok.encode("\n</think>\n\nok"));
        json::Value good = json::Value::object();
        good.set("type", json::Value::string("response.create"));
        good.set("input", json::Value::string("still alive?"));
        STRIX_CHECK(ws.send(good.dump()), "WS send good after errors");
        auto f3 = read_ws_until_terminal(ws);
        STRIX_CHECK(!f3.empty() && f3.back().find("type")->as_string("") == "response.completed",
                    "WS must stay open after error frames");
        ws.close();
        std::printf("[PASS] 4. WS wrapped error frames (status=400, code) & socket reuse\n");
    }

    // 5. WS generate: false prewarm + Turn 1 continuation == cold Turn 1 prompt (100% cache hit)
    {
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/responses");
        STRIX_CHECK(ws.connect(), "WS connect 5 failed");
        ws.set_read_timeout(5, 0);

        json::Value prewarm = json::Value::object();
        prewarm.set("type", json::Value::string("response.create"));
        prewarm.set("instructions", json::Value::string("You are helpful."));
        prewarm.set("tools", make_tools());
        prewarm.set("input", json::Value::array());
        prewarm.set("generate", json::Value::boolean(false));
        STRIX_CHECK(ws.send(prewarm.dump()), "WS send prewarm");
        auto fp = read_ws_until_terminal(ws);
        STRIX_CHECK(!fp.empty() && fp.back().find("type")->as_string("") == "response.completed", "prewarm must complete");
        const auto *pr = fp.back().find("response");
        const std::string prewarm_id = pr->find("id")->as_string("");
        const int64_t prewarm_in = pr->find("usage")->find("input_tokens")->as_int("in");
        STRIX_CHECK(prewarm_in > 0, "prewarm input_tokens > 0");
        STRIX_CHECK(pr->find("usage")->find("output_tokens")->as_int("out") == 0, "prewarm output_tokens == 0");
        STRIX_CHECK(pr->find("output")->as_array("output").empty(), "prewarm output must be empty");

        be->set_script(tok.encode("\n</think>\n\nhi"));
        json::Value t1 = json::Value::object();
        t1.set("type", json::Value::string("response.create"));
        t1.set("previous_response_id", json::Value::string(prewarm_id));
        t1.set("input", json::Value::string("hi"));
        STRIX_CHECK(ws.send(t1.dump()), "WS send turn 1");
        auto ft1 = read_ws_until_terminal(ws);
        STRIX_CHECK(!ft1.empty() && ft1.back().find("type")->as_string("") == "response.completed", "turn 1 must complete");
        const int64_t cached = ft1.back().find("response")->find("usage")->find("input_tokens_details")->find("cached_tokens")->as_int("cached");
        STRIX_CHECK(cached == prewarm_in, "expected 100% cache hit on prewarm continuation, cached=", cached, " prewarm=", prewarm_in);
        const auto prewarm_full_seq = be->last_prompt();

        // Compare against cold Turn 1
        be->set_script(tok.encode("\n</think>\n\nhi"));
        json::Value cold = json::Value::object();
        cold.set("type", json::Value::string("response.create"));
        cold.set("instructions", json::Value::string("You are helpful."));
        cold.set("tools", make_tools());
        cold.set("input", json::Value::string("hi"));
        STRIX_CHECK(ws.send(cold.dump()), "WS send cold");
        auto fc = read_ws_until_terminal(ws);
        STRIX_CHECK(!fc.empty() && fc.back().find("type")->as_string("") == "response.completed", "cold must complete");
        const auto cold_full_seq = be->last_prompt();
        STRIX_CHECK(prewarm_full_seq == cold_full_seq, "prewarm + turn1 token stream must match cold turn1 identically");

        // Completely empty prewarm + continuation
        json::Value empty_pw = json::Value::object();
        empty_pw.set("type", json::Value::string("response.create"));
        empty_pw.set("input", json::Value::array());
        empty_pw.set("generate", json::Value::boolean(false));
        STRIX_CHECK(ws.send(empty_pw.dump()), "WS send empty prewarm");
        auto fep = read_ws_until_terminal(ws);
        STRIX_CHECK(!fep.empty() && fep.back().find("type")->as_string("") == "response.completed", "empty prewarm complete");
        const std::string ep_id = fep.back().find("response")->find("id")->as_string("");
        const int64_t ep_in = fep.back().find("response")->find("usage")->find("input_tokens")->as_int("in");
        STRIX_CHECK(ep_in > 0, "default-system prewarm input_tokens > 0");

        be->set_script(tok.encode("\n</think>\n\nyo"));
        json::Value after_ep = json::Value::object();
        after_ep.set("type", json::Value::string("response.create"));
        after_ep.set("previous_response_id", json::Value::string(ep_id));
        after_ep.set("input", json::Value::string("yo"));
        STRIX_CHECK(ws.send(after_ep.dump()), "WS send after empty prewarm");
        auto faep = read_ws_until_terminal(ws);
        STRIX_CHECK(!faep.empty() && faep.back().find("type")->as_string("") == "response.completed",
                    "continuation after empty prewarm must complete");
        STRIX_CHECK(faep.back().find("response")->find("usage")->find("input_tokens_details")->find("cached_tokens")->as_int("cached") == ep_in,
                    "expected 100% cache hit after default-system prewarm");
        ws.close();
        std::printf("[PASS] 5. WS generate=false prewarm matches cold Turn 1 (100%% KV hit) + empty prewarm\n");
    }

    // 6. WS response.interrupt (idle fail, mismatch fail, active accept -> response.incomplete, socket reusable)
    {
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/responses");
        STRIX_CHECK(ws.connect(), "WS connect 6 failed");
        ws.set_read_timeout(5, 0);

        json::Value intr_idle = json::Value::object();
        intr_idle.set("type", json::Value::string("response.interrupt"));
        STRIX_CHECK(ws.send(intr_idle.dump()), "send idle interrupt");
        std::string msg;
        STRIX_CHECK(ws.read(msg) == httplib::ws::ReadResult::Text, "read idle interrupt ack");
        STRIX_CHECK(json::Value::parse(msg).find("type")->as_string("") == "response.interrupt.failed",
                    "idle interrupt must fail");

        be->set_script(tok.encode("\n</think>\n\n" + std::string(40, 'a')), 30);
        json::Value req = json::Value::object();
        req.set("type", json::Value::string("response.create"));
        req.set("input", json::Value::string("slow stream"));
        STRIX_CHECK(ws.send(req.dump()), "send slow stream");

        // Wait for response.created
        STRIX_CHECK(ws.read(msg) == httplib::ws::ReadResult::Text, "read response.created");
        json::Value created = json::Value::parse(msg);
        STRIX_CHECK(created.find("type")->as_string("") == "response.created", "expected response.created");
        const std::string active_id = created.find("response")->find("id")->as_string("");

        // Mismatched id fails
        json::Value intr_bad = json::Value::object();
        intr_bad.set("type", json::Value::string("response.interrupt"));
        intr_bad.set("response_id", json::Value::string("resp_wrong"));
        STRIX_CHECK(ws.send(intr_bad.dump()), "send bad interrupt");

        // Matching id accepts
        json::Value intr_ok = json::Value::object();
        intr_ok.set("type", json::Value::string("response.interrupt"));
        intr_ok.set("response_id", json::Value::string(active_id));
        STRIX_CHECK(ws.send(intr_ok.dump()), "send matching interrupt");

        bool saw_bad_fail = false, saw_ok_accept = false, saw_incomplete = false;
        while (ws.read(msg) == httplib::ws::ReadResult::Text) {
            json::Value f = json::Value::parse(msg);
            std::string t = f.find("type")->as_string("");
            if (t == "response.interrupt.failed") saw_bad_fail = true;
            else if (t == "response.interrupt.accepted") {
                STRIX_CHECK(f.find("response_id")->as_string("") == active_id, "accepted response_id mismatch");
                saw_ok_accept = true;
            } else if (t == "response.incomplete") {
                STRIX_CHECK(f.find("response")->find("status")->as_string("") == "incomplete", "incomplete status");
                STRIX_CHECK(f.find("response")->find("incomplete_details")->find("reason")->as_string("") == "cancelled",
                            "incomplete reason");
                saw_incomplete = true;
                break;
            }
        }
        STRIX_CHECK(saw_bad_fail && saw_ok_accept && saw_incomplete, "interrupt flow incomplete");

        // Socket reusable
        be->set_script(tok.encode("\n</think>\n\nok"));
        json::Value next = json::Value::object();
        next.set("type", json::Value::string("response.create"));
        next.set("input", json::Value::string("after interrupt"));
        STRIX_CHECK(ws.send(next.dump()), "send after interrupt");
        auto fn = read_ws_until_terminal(ws);
        STRIX_CHECK(!fn.empty() && fn.back().find("type")->as_string("") == "response.completed",
                    "WS must remain reusable after interrupt");
        ws.close();
        std::printf("[PASS] 6. WS response.interrupt + response.incomplete + socket reuse\n");
    }

    // 7. Non-streaming POST /v1/responses (tool call + reasoning_tokens + store:false + generate:false)
    {
        be->set_script(tok.encode("thought\n</think>\n\n<tool_call>\n<function=ask>\n<parameter=q>\nhi\n</parameter>\n</function>\n</tool_call>"));
        httplib::Client cli("127.0.0.1", port);
        json::Value req = json::Value::object();
        req.set("model", json::Value::string("test-model"));
        req.set("input", json::Value::string("nonstream"));
        req.set("tools", make_tools());
        req.set("stream", json::Value::boolean(false));
        req.set("store", json::Value::boolean(false));
        auto res = cli.Post("/v1/responses", req.dump(), "application/json");
        STRIX_CHECK(res && res->status == 200, "non-stream HTTP status");
        json::Value body = json::Value::parse(res->body);
        STRIX_CHECK(body.find("usage")->find("output_tokens_details")->find("reasoning_tokens")->as_int("rt") > 0,
                    "non-stream reasoning_tokens > 0");
        const std::string rid = body.find("id")->as_string("");
        auto get_res = cli.Get("/v1/responses/" + rid);
        STRIX_CHECK(get_res && get_res->status == 404, "store:false must not expose GET /v1/responses/{id}");

        // Non-streaming generate:false
        json::Value pw = json::Value::object();
        pw.set("model", json::Value::string("test-model"));
        pw.set("instructions", json::Value::string("sys"));
        pw.set("input", json::Value::array());
        pw.set("generate", json::Value::boolean(false));
        auto pw_res = cli.Post("/v1/responses", pw.dump(), "application/json");
        STRIX_CHECK(pw_res && pw_res->status == 200, "non-stream prewarm HTTP status");
        json::Value pw_body = json::Value::parse(pw_res->body);
        STRIX_CHECK(pw_body.find("output")->as_array("output").empty(), "non-stream prewarm output must be empty");
        std::printf("[PASS] 7. Non-streaming /v1/responses (usage, store:false, generate:false)\n");
    }

    server.stop();
    srv_thread.join();
    std::remove(tok_path.c_str());
    return 0;
}
