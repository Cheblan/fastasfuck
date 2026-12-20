#include "common/check.hpp"
#include "serve/engine.hpp"
#include "serve/http_server.hpp"
#include "serve/json.hpp"
#include "serve/tokenizer.hpp"
#include "tools/test_support.hpp"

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

using namespace faf;
using test_support::ScriptedBackend;
using test_support::SseEvent;
using test_support::parse_sse;

std::string write_synthetic_tokenizer() {
    return test_support::write_synthetic_tokenizer("test_responses_api");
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
    FAF_CHECK(port > 0, "failed to bind server");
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
        FAF_CHECK(res && res->status == 200, "SSE tool call HTTP status");
        auto evs = parse_sse(res->body);
        bool saw_args_delta = false, saw_args_done = false, saw_completed = false;
        std::string args_accum;
        for (const auto &e : evs) {
            if (e.event == "response.function_call_arguments.delta") {
                saw_args_delta = true;
                args_accum += e.data.find("delta")->as_string("");
            } else if (e.event == "response.function_call_arguments.done") {
                saw_args_done = true;
                FAF_CHECK(e.data.find("arguments")->as_string("") == "{\"q\":\"hello\"}", "SSE args done mismatch");
            } else if (e.event == "response.completed") {
                saw_completed = true;
                const auto *resp = e.data.find("response");
                FAF_CHECK(resp->find("output")->as_array("output").size() == 2, "SSE expected 2 output items");
                FAF_CHECK(resp->find("usage")->find("output_tokens_details")->find("reasoning_tokens")->as_int("rt") > 0,
                            "SSE expected reasoning_tokens > 0");
            }
        }
        FAF_CHECK(saw_args_delta && saw_args_done && saw_completed, "SSE missing expected tool call events");
        FAF_CHECK(args_accum == "{\"q\":\"hello\"}", "SSE accumulated args mismatch: ", args_accum);
        std::printf("[PASS] 1. HTTP SSE streamed tool call + reasoning_tokens\n");
    }

    // 2. WS streaming reasoning + text content + 2 parallel tool calls (item closing order)
    {
        be->set_script(tok.encode(
            "think\n</think>\n\nChecking...\n"
            "<tool_call>\n<function=ask>\n<parameter=q>\none\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=ask>\n<parameter=q>\ntwo\n</parameter>\n</function>\n</tool_call>"));
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/responses");
        FAF_CHECK(ws.connect(), "WS connect 2 failed");
        ws.set_read_timeout(5, 0);

        json::Value req = json::Value::object();
        req.set("type", json::Value::string("response.create"));
        req.set("model", json::Value::string("test-model"));
        req.set("input", json::Value::string("run two"));
        req.set("tools", make_tools());
        FAF_CHECK(ws.send(req.dump()), "WS send 2 failed");

        auto frames = read_ws_until_terminal(ws);
        FAF_CHECK(!frames.empty() && frames.back().find("type")->as_string("") == "response.completed",
                    "WS 2 did not complete");
        const auto &out = frames.back().find("response")->find("output")->as_array("output");
        FAF_CHECK(out.size() == 4, "WS 2 expected 4 output items, got ", out.size());
        FAF_CHECK(out[0].find("type")->as_string("") == "reasoning", "item 0 must be reasoning");
        FAF_CHECK(out[1].find("type")->as_string("") == "message", "item 1 must be message");
        FAF_CHECK(out[2].find("type")->as_string("") == "function_call", "item 2 must be function_call");
        FAF_CHECK(out[3].find("type")->as_string("") == "function_call", "item 3 must be function_call");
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
        FAF_CHECK(res && res->status == 200, "SSE err HTTP status");
        auto evs = parse_sse(res->body);
        FAF_CHECK(!evs.empty() && evs.back().event == "response.failed", "SSE mid-stream error must emit response.failed");
        const auto *r = evs.back().data.find("response");
        FAF_CHECK(r->find("status")->as_string("") == "failed", "SSE failed status");
        FAF_CHECK(!r->find("error")->find("message")->as_string("").empty(), "SSE failed error.message");

        be->set_script(tok.encode("partial text that fails mid way"), 0, 2);
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/responses");
        FAF_CHECK(ws.connect(), "WS connect 3 failed");
        ws.set_read_timeout(5, 0);
        req.set("type", json::Value::string("response.create"));
        FAF_CHECK(ws.send(req.dump()), "WS send 3 failed");
        auto frames = read_ws_until_terminal(ws);
        FAF_CHECK(!frames.empty() && frames.back().find("type")->as_string("") == "response.failed",
                    "WS mid-stream error must emit response.failed");
        const auto *wr = frames.back().find("response");
        FAF_CHECK(wr->find("status")->as_string("") == "failed", "WS failed status");
        FAF_CHECK(wr->find("error")->find("type")->as_string("") == "server_error", "WS failed error.type");
        ws.close();
        std::printf("[PASS] 3. Mid-stream error emits response.failed on SSE and WS\n");
    }

    // 4. WS wrapped error frames (400) & socket stays open
    {
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/responses");
        FAF_CHECK(ws.connect(), "WS connect 4 failed");
        ws.set_read_timeout(5, 0);

        FAF_CHECK(ws.send("{not json"), "WS send bad json");
        auto f1 = read_ws_until_terminal(ws);
        FAF_CHECK(f1.size() == 1 && f1[0].find("type")->as_string("") == "error", "expected error frame");
        FAF_CHECK(f1[0].find("status")->as_int("status") == 400, "expected status 400 on bad json");

        json::Value bad_prev = json::Value::object();
        bad_prev.set("type", json::Value::string("response.create"));
        bad_prev.set("previous_response_id", json::Value::string("resp_does_not_exist"));
        bad_prev.set("input", json::Value::string("hi"));
        FAF_CHECK(ws.send(bad_prev.dump()), "WS send bad prev");
        auto f2 = read_ws_until_terminal(ws);
        FAF_CHECK(f2.size() == 1 && f2[0].find("type")->as_string("") == "error", "expected error frame 2");
        FAF_CHECK(f2[0].find("status")->as_int("status") == 400, "expected status 400 on bad prev");
        FAF_CHECK(f2[0].find("error")->find("code")->as_string("") == "previous_response_not_found",
                    "expected previous_response_not_found");

        be->set_script(tok.encode("\n</think>\n\nok"));
        json::Value good = json::Value::object();
        good.set("type", json::Value::string("response.create"));
        good.set("input", json::Value::string("still alive?"));
        FAF_CHECK(ws.send(good.dump()), "WS send good after errors");
        auto f3 = read_ws_until_terminal(ws);
        FAF_CHECK(!f3.empty() && f3.back().find("type")->as_string("") == "response.completed",
                    "WS must stay open after error frames");
        ws.close();
        std::printf("[PASS] 4. WS wrapped error frames (status=400, code) & socket reuse\n");
    }

    // 5. WS generate: false prewarm + Turn 1 continuation == cold Turn 1 prompt (100% cache hit)
    {
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/responses");
        FAF_CHECK(ws.connect(), "WS connect 5 failed");
        ws.set_read_timeout(5, 0);

        json::Value prewarm = json::Value::object();
        prewarm.set("type", json::Value::string("response.create"));
        prewarm.set("instructions", json::Value::string("You are helpful."));
        prewarm.set("tools", make_tools());
        prewarm.set("input", json::Value::array());
        prewarm.set("generate", json::Value::boolean(false));
        FAF_CHECK(ws.send(prewarm.dump()), "WS send prewarm");
        auto fp = read_ws_until_terminal(ws);
        FAF_CHECK(!fp.empty() && fp.back().find("type")->as_string("") == "response.completed", "prewarm must complete");
        const auto *pr = fp.back().find("response");
        const std::string prewarm_id = pr->find("id")->as_string("");
        const int64_t prewarm_in = pr->find("usage")->find("input_tokens")->as_int("in");
        FAF_CHECK(prewarm_in > 0, "prewarm input_tokens > 0");
        FAF_CHECK(pr->find("usage")->find("output_tokens")->as_int("out") == 0, "prewarm output_tokens == 0");
        FAF_CHECK(pr->find("output")->as_array("output").empty(), "prewarm output must be empty");

        be->set_script(tok.encode("\n</think>\n\nhi"));
        json::Value t1 = json::Value::object();
        t1.set("type", json::Value::string("response.create"));
        t1.set("previous_response_id", json::Value::string(prewarm_id));
        t1.set("input", json::Value::string("hi"));
        FAF_CHECK(ws.send(t1.dump()), "WS send turn 1");
        auto ft1 = read_ws_until_terminal(ws);
        FAF_CHECK(!ft1.empty() && ft1.back().find("type")->as_string("") == "response.completed", "turn 1 must complete");
        const int64_t cached = ft1.back().find("response")->find("usage")->find("input_tokens_details")->find("cached_tokens")->as_int("cached");
        FAF_CHECK(cached == prewarm_in, "expected 100% cache hit on prewarm continuation, cached=", cached, " prewarm=", prewarm_in);
        const auto prewarm_full_seq = be->last_prompt();

        // Compare against cold Turn 1
        be->set_script(tok.encode("\n</think>\n\nhi"));
        json::Value cold = json::Value::object();
        cold.set("type", json::Value::string("response.create"));
        cold.set("instructions", json::Value::string("You are helpful."));
        cold.set("tools", make_tools());
        cold.set("input", json::Value::string("hi"));
        FAF_CHECK(ws.send(cold.dump()), "WS send cold");
        auto fc = read_ws_until_terminal(ws);
        FAF_CHECK(!fc.empty() && fc.back().find("type")->as_string("") == "response.completed", "cold must complete");
        const auto cold_full_seq = be->last_prompt();
        FAF_CHECK(prewarm_full_seq == cold_full_seq, "prewarm + turn1 token stream must match cold turn1 identically");

        // Completely empty prewarm + continuation
        json::Value empty_pw = json::Value::object();
        empty_pw.set("type", json::Value::string("response.create"));
        empty_pw.set("input", json::Value::array());
        empty_pw.set("generate", json::Value::boolean(false));
        FAF_CHECK(ws.send(empty_pw.dump()), "WS send empty prewarm");
        auto fep = read_ws_until_terminal(ws);
        FAF_CHECK(!fep.empty() && fep.back().find("type")->as_string("") == "response.completed", "empty prewarm complete");
        const std::string ep_id = fep.back().find("response")->find("id")->as_string("");
        const int64_t ep_in = fep.back().find("response")->find("usage")->find("input_tokens")->as_int("in");
        FAF_CHECK(ep_in > 0, "default-system prewarm input_tokens > 0");

        be->set_script(tok.encode("\n</think>\n\nyo"));
        json::Value after_ep = json::Value::object();
        after_ep.set("type", json::Value::string("response.create"));
        after_ep.set("previous_response_id", json::Value::string(ep_id));
        after_ep.set("input", json::Value::string("yo"));
        FAF_CHECK(ws.send(after_ep.dump()), "WS send after empty prewarm");
        auto faep = read_ws_until_terminal(ws);
        FAF_CHECK(!faep.empty() && faep.back().find("type")->as_string("") == "response.completed",
                    "continuation after empty prewarm must complete");
        FAF_CHECK(faep.back().find("response")->find("usage")->find("input_tokens_details")->find("cached_tokens")->as_int("cached") == ep_in,
                    "expected 100% cache hit after default-system prewarm");
        ws.close();
        std::printf("[PASS] 5. WS generate=false prewarm matches cold Turn 1 (100%% KV hit) + empty prewarm\n");
    }

    // 6. WS response.interrupt (idle fail, mismatch fail, active accept -> response.incomplete, socket reusable)
    {
        httplib::ws::WebSocketClient ws("ws://127.0.0.1:" + std::to_string(port) + "/v1/responses");
        FAF_CHECK(ws.connect(), "WS connect 6 failed");
        ws.set_read_timeout(5, 0);

        json::Value intr_idle = json::Value::object();
        intr_idle.set("type", json::Value::string("response.interrupt"));
        FAF_CHECK(ws.send(intr_idle.dump()), "send idle interrupt");
        std::string msg;
        FAF_CHECK(ws.read(msg) == httplib::ws::ReadResult::Text, "read idle interrupt ack");
        FAF_CHECK(json::Value::parse(msg).find("type")->as_string("") == "response.interrupt.failed",
                    "idle interrupt must fail");

        be->set_script(tok.encode("\n</think>\n\n" + std::string(40, 'a')), 30);
        json::Value req = json::Value::object();
        req.set("type", json::Value::string("response.create"));
        req.set("input", json::Value::string("slow stream"));
        FAF_CHECK(ws.send(req.dump()), "send slow stream");

        // Wait for response.created
        FAF_CHECK(ws.read(msg) == httplib::ws::ReadResult::Text, "read response.created");
        json::Value created = json::Value::parse(msg);
        FAF_CHECK(created.find("type")->as_string("") == "response.created", "expected response.created");
        const std::string active_id = created.find("response")->find("id")->as_string("");

        // Mismatched id fails
        json::Value intr_bad = json::Value::object();
        intr_bad.set("type", json::Value::string("response.interrupt"));
        intr_bad.set("response_id", json::Value::string("resp_wrong"));
        FAF_CHECK(ws.send(intr_bad.dump()), "send bad interrupt");

        // Matching id accepts
        json::Value intr_ok = json::Value::object();
        intr_ok.set("type", json::Value::string("response.interrupt"));
        intr_ok.set("response_id", json::Value::string(active_id));
        FAF_CHECK(ws.send(intr_ok.dump()), "send matching interrupt");

        bool saw_bad_fail = false, saw_ok_accept = false, saw_incomplete = false;
        while (ws.read(msg) == httplib::ws::ReadResult::Text) {
            json::Value f = json::Value::parse(msg);
            std::string t = f.find("type")->as_string("");
            if (t == "response.interrupt.failed") saw_bad_fail = true;
            else if (t == "response.interrupt.accepted") {
                FAF_CHECK(f.find("response_id")->as_string("") == active_id, "accepted response_id mismatch");
                saw_ok_accept = true;
            } else if (t == "response.incomplete") {
                FAF_CHECK(f.find("response")->find("status")->as_string("") == "incomplete", "incomplete status");
                FAF_CHECK(f.find("response")->find("incomplete_details")->find("reason")->as_string("") == "cancelled",
                            "incomplete reason");
                saw_incomplete = true;
                break;
            }
        }
        FAF_CHECK(saw_bad_fail && saw_ok_accept && saw_incomplete, "interrupt flow incomplete");

        // Socket reusable
        be->set_script(tok.encode("\n</think>\n\nok"));
        json::Value next = json::Value::object();
        next.set("type", json::Value::string("response.create"));
        next.set("input", json::Value::string("after interrupt"));
        FAF_CHECK(ws.send(next.dump()), "send after interrupt");
        auto fn = read_ws_until_terminal(ws);
        FAF_CHECK(!fn.empty() && fn.back().find("type")->as_string("") == "response.completed",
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
        FAF_CHECK(res && res->status == 200, "non-stream HTTP status");
        json::Value body = json::Value::parse(res->body);
        FAF_CHECK(body.find("usage")->find("output_tokens_details")->find("reasoning_tokens")->as_int("rt") > 0,
                    "non-stream reasoning_tokens > 0");
        const std::string rid = body.find("id")->as_string("");
        auto get_res = cli.Get("/v1/responses/" + rid);
        FAF_CHECK(get_res && get_res->status == 404, "store:false must not expose GET /v1/responses/{id}");

        // Non-streaming generate:false
        json::Value pw = json::Value::object();
        pw.set("model", json::Value::string("test-model"));
        pw.set("instructions", json::Value::string("sys"));
        pw.set("input", json::Value::array());
        pw.set("generate", json::Value::boolean(false));
        auto pw_res = cli.Post("/v1/responses", pw.dump(), "application/json");
        FAF_CHECK(pw_res && pw_res->status == 200, "non-stream prewarm HTTP status");
        json::Value pw_body = json::Value::parse(pw_res->body);
        FAF_CHECK(pw_body.find("output")->as_array("output").empty(), "non-stream prewarm output must be empty");
        std::printf("[PASS] 7. Non-streaming /v1/responses (usage, store:false, generate:false)\n");
    }

    // 8. text-end-guard suppression after tool calls + strix_agg_cut_tails_total /metrics header when span == 0
    {
        httplib::Client cli("127.0.0.1", port);
        // Case A: >256-char preamble ending in ':' followed by a real tool call must not veto or set cut_tail.
        const std::string long_preamble(280, 'a');
        be->set_script(tok.encode("thought\n</think>\n\n" + long_preamble +
                                  ":\n<tool_call>\n<function=ask>\n<parameter=q>\nhi\n</parameter>\n</function>\n</tool_call>"));
        json::Value req = json::Value::object();
        req.set("model", json::Value::string("test-model"));
        req.set("input", json::Value::string("call with colon preamble"));
        req.set("tools", make_tools());
        req.set("stream", json::Value::boolean(false));
        auto res = cli.Post("/v1/responses", req.dump(), "application/json");
        FAF_CHECK(res && res->status == 200, "8A HTTP status");
        json::Value body = json::Value::parse(res->body);
        const json::Value *strix = body.find("strix");
        if (strix) {
            FAF_CHECK(strix->find("cut_tail") == nullptr, "8A tool-call turn must not set cut_tail");
            FAF_CHECK(strix->find("text_end_blocked") == nullptr, "8A tool-call turn must not block end of turn");
        }

        // Case B: answer cut by max_tokens inside an open fence (cut_tail_span == 0, cut_tail_fence > 0)
        be->set_script(tok.encode("</think>\n\nHere is a snippet:\n```python\nprint(1)\nprint(2)\nprint(3)\n```\n"));
        json::Value fence_req = json::Value::object();
        fence_req.set("model", json::Value::string("test-model"));
        fence_req.set("input", json::Value::string("cut fence"));
        fence_req.set("max_output_tokens", json::Value::integer(30));
        fence_req.set("stream", json::Value::boolean(false));
        auto fres = cli.Post("/v1/responses", fence_req.dump(), "application/json");
        FAF_CHECK(fres && fres->status == 200, "8B HTTP status");

        auto mres = cli.Get("/metrics");
        FAF_CHECK(mres && mres->status == 200, "8B /metrics HTTP status");
        FAF_CHECK(mres->body.find("# HELP strix_agg_cut_tails_total") != std::string::npos,
                    "8B /metrics missing # HELP strix_agg_cut_tails_total");
        FAF_CHECK(mres->body.find("# TYPE strix_agg_cut_tails_total counter") != std::string::npos,
                    "8B /metrics missing # TYPE strix_agg_cut_tails_total");
        FAF_CHECK(mres->body.find("strix_agg_cut_tails_total{tail=\"fence\"} 1") != std::string::npos,
                    "8B /metrics missing cut_tails{tail=\"fence\"} 1");
        std::printf("[PASS] 8. text-end-guard tool-call suppression + /metrics cut_tails header\n");
    }

    server.stop();
    srv_thread.join();
    std::remove(tok_path.c_str());
    return 0;
}
