// Host-only tests for the Anthropic Messages translation (serve/anthropic_api.hpp): request bodies into chat
// completions bodies (and through parse_chat_request / render_chat), the SSE stream and the message body built from
// OutputEvents - every event checked against the documented schema, key for key - and the error bodies. With a
// tokenizer.json, the real OutputParser's streamed calls (well-formed, cut off, malformed) through AnthropicStream, and
// its stop string report.
// Usage: test_anthropic_api [tokenizer.json]

#include "common/check.hpp"
#include "serve/anthropic_api.hpp"
#include "serve/chat_template.hpp"
#include "serve/openai.hpp"
#include "serve/tokenizer.hpp"

#include <cstdio>
#include <functional>
#include <initializer_list>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace strix;

json::Value J(const std::string &text) { return json::Value::parse(text); }

// A body with the required fields around `rest` (the remaining members, comma-led when non-empty).
json::Value body(const std::string &messages, const std::string &rest = "") {
    return J("{\"model\":\"local\",\"max_tokens\":256,\"messages\":" + messages + rest + "}");
}

// fn must refuse with a 400 naming `param`.
void expect_400(const std::function<void()> &fn, const std::string &param, const char *what) {
    try {
        fn();
    } catch (const ApiError &e) {
        STRIX_CHECK(e.status == 400, what, ": status ", e.status, ", expected 400 (", e.what(), ")");
        STRIX_CHECK(e.param == param, what, ": param '", e.param, "', expected '", param, "' (", e.what(), ")");
        return;
    }
    STRIX_CHECK(false, what, ": accepted, expected a 400 naming '", param, "'");
}

const json::Value &at(const json::Value &v, size_t k) { return v.as_array("test")[k]; }
const json::Value &get(const json::Value &v, const char *key) {
    const json::Value *f = v.find(key);
    STRIX_CHECK(f != nullptr, "no '", key, "' in ", v.dump());
    return *f;
}
size_t len(const json::Value &v) { return v.as_array("test").size(); }

// o has exactly these keys.
void keys(const json::Value &o, std::initializer_list<const char *> want, const std::string &what) {
    STRIX_CHECK(o.is_object(), what, ": not an object: ", o.dump());
    std::set<std::string> w(want.begin(), want.end()), have;
    for (const auto &[k, v] : o.as_object(what)) have.insert(k);
    STRIX_CHECK(have == w, what, ": keys of ", o.dump(), " are not the schema's");
}
void usage_schema(const json::Value &u, const std::string &what) {
    keys(u, {"input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"}, what);
    for (const auto &[k, v] : u.as_object(what)) STRIX_CHECK(v.is_int(), what, ".", k, " must be a number");
}
void block_schema(const json::Value &b, const std::string &what) {
    const std::string &t = get(b, "type").as_string(what);
    if (t == "text") keys(b, {"type", "text"}, what);
    else if (t == "thinking") keys(b, {"type", "thinking", "signature"}, what);
    else if (t == "tool_use") {
        keys(b, {"type", "id", "name", "input"}, what);
        STRIX_CHECK(get(b, "input").is_object(), what, ": tool_use input is not an object");
    } else {
        STRIX_CHECK(false, what, ": block type '", t, "' is not one this server may send");
    }
}
void message_schema(const json::Value &m, const std::string &what) {
    keys(m, {"id", "type", "role", "model", "content", "stop_reason", "stop_sequence", "usage"}, what);
    STRIX_CHECK(get(m, "type").as_string(what) == "message" && get(m, "role").as_string(what) == "assistant", what);
    for (const json::Value &b : get(m, "content").as_array(what)) block_schema(b, what + ".content");
    usage_schema(get(m, "usage"), what + ".usage");
}

// One streamed event, checked against the documented schema (opencode's zod schemas reject anything else).
void event_schema(const json::Value &e) {
    const std::string &t = get(e, "type").as_string("type");
    if (t == "message_start") {
        keys(e, {"type", "message"}, t);
        message_schema(get(e, "message"), t + ".message");
    } else if (t == "content_block_start") {
        keys(e, {"type", "index", "content_block"}, t);
        block_schema(get(e, "content_block"), t + ".content_block");
    } else if (t == "content_block_delta") {
        keys(e, {"type", "index", "delta"}, t);
        const json::Value &d = get(e, "delta");
        const std::string &dt = get(d, "type").as_string("delta.type");
        if (dt == "text_delta") keys(d, {"type", "text"}, dt);
        else if (dt == "thinking_delta") keys(d, {"type", "thinking"}, dt);
        else if (dt == "signature_delta") keys(d, {"type", "signature"}, dt);
        else if (dt == "input_json_delta") keys(d, {"type", "partial_json"}, dt);
        else STRIX_CHECK(false, "delta type '", dt, "' is not one this server may send");
    } else if (t == "content_block_stop") {
        keys(e, {"type", "index"}, t);
    } else if (t == "message_delta") {
        keys(e, {"type", "delta", "usage"}, t);
        keys(get(e, "delta"), {"stop_reason", "stop_sequence"}, t + ".delta");
        STRIX_CHECK(get(get(e, "delta"), "stop_reason").is_string(), "message_delta: stop_reason must be set");
        usage_schema(get(e, "usage"), t + ".usage");
    } else if (t == "message_stop" || t == "ping") {
        keys(e, {"type"}, t);
    } else if (t == "error") {
        keys(e, {"type", "error"}, t);
        keys(get(e, "error"), {"type", "message"}, t + ".error");
    } else {
        STRIX_CHECK(false, "event type '", t, "' is not one this server may send");
    }
}

// SSE text -> its events ("event: <type>\ndata: <json>\n\n", the name equal to the data's type), schema-checked.
std::vector<json::Value> events(const std::string &sse) {
    std::vector<json::Value> out;
    for (size_t at = 0; at < sse.size();) {
        const size_t end = sse.find("\n\n", at);
        STRIX_CHECK(end != std::string::npos, "SSE: unterminated frame at byte ", at, ": ", sse.substr(at));
        const std::string f = sse.substr(at, end - at);
        const size_t nl = f.find('\n');
        STRIX_CHECK(f.rfind("event: ", 0) == 0 && nl != std::string::npos && f.compare(nl + 1, 6, "data: ") == 0,
                    "SSE: frame not 'event: ...\\ndata: ...': ", f);
        json::Value data = J(f.substr(nl + 7));
        STRIX_CHECK(get(data, "type").as_string("type") == f.substr(7, nl - 7), "SSE: event name vs data.type: ", f);
        event_schema(data);
        out.push_back(std::move(data));
        at = end + 2;
    }
    return out;
}

std::string types(const std::vector<json::Value> &evs) {
    std::string s;
    for (const json::Value &e : evs) {
        std::string t = get(e, "type").as_string("type");
        if (t == "content_block_start") t += ":" + get(get(e, "content_block"), "type").as_string("t");
        if (t == "content_block_delta") t = get(get(e, "delta"), "type").as_string("t");
        s += (s.empty() ? "" : " ") + t;
    }
    return s;
}

// The tool_use block at `index`: its partial_json pieces joined (each one non-empty).
std::string tool_input(const std::vector<json::Value> &evs, int64_t index) {
    std::string out;
    for (const json::Value &e : evs)
        if (get(e, "type").as_string("t") == "content_block_delta" && get(e, "index").as_int("i") == index &&
            get(get(e, "delta"), "type").as_string("t") == "input_json_delta") {
            const std::string &piece = get(get(e, "delta"), "partial_json").as_string("p");
            STRIX_CHECK(!piece.empty(), "an empty partial_json piece went out");
            out += piece;
        }
    return out;
}

ChatRequest parsed(const json::Value &chat) { return parse_chat_request(chat, SamplingParams{}, /*vision_enabled=*/true); }

void test_system() {
    json::Value c = anthropic_to_chat(body(R"([{"role":"user","content":"hi"}])", R"(,"system":"Be brief.")"));
    STRIX_CHECK(get(c, "model").as_string("m") == "local" && get(c, "max_tokens").as_int("m") == 256, c.dump());
    STRIX_CHECK(get(c, "messages").dump() ==
                    R"([{"role":"system","content":"Be brief."},{"role":"user","content":"hi"}])",
                "system string: ", get(c, "messages").dump());
    c = anthropic_to_chat(body(R"([{"role":"user","content":"hi"}])",
                               R"(,"system":[{"type":"text","text":"A","cache_control":{"type":"ephemeral"}},)"
                               R"({"type":"text","text":"B"}])"));
    STRIX_CHECK(at(get(c, "messages"), 0).dump() == R"({"role":"system","content":"A\n\nB"})",
                "system blocks: ", get(c, "messages").dump());
    expect_400([] { anthropic_to_chat(body(R"([{"role":"user","content":"hi"}])", R"(,"system":[{"type":"image"}])")); },
               "system[0].type", "system image block");
}

void test_mid_conversation_system() {
    const json::Value c = anthropic_to_chat(body(
        R"([{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},)"
        R"({"role":"system","content":"note"},{"role":"user","content":[{"type":"text","text":"go"}]}])"));
    STRIX_CHECK(get(c, "messages").dump() == R"([{"role":"user","content":"hi"},{"role":"assistant","content":"hello"},)"
                                             R"({"role":"user","content":"note\n\ngo"}])",
                "mid-conversation system: ", get(c, "messages").dump());
    // Consecutive user turns merge too, a blank line between them.
    const json::Value m = anthropic_to_chat(body(R"([{"role":"user","content":"a"},{"role":"user","content":"b"}])"));
    STRIX_CHECK(get(m, "messages").dump() == R"([{"role":"user","content":"a\n\nb"}])", get(m, "messages").dump());
}

void test_assistant_history() {
    const json::Value c = anthropic_to_chat(body(
        R"([{"role":"user","content":"read it"},{"role":"assistant","content":[)"
        R"({"type":"thinking","thinking":"plan","signature":"sig"},{"type":"redacted_thinking","data":"x"},)"
        R"({"type":"text","text":"Let me look."},)"
        R"({"type":"tool_use","id":"toolu_1","name":"read","input":{"path":"a.txt","limit":5}}]},)"
        R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"x"}]}])"));
    const json::Value &a = at(get(c, "messages"), 1);
    STRIX_CHECK(a.dump() == R"({"role":"assistant","content":"Let me look.","reasoning_content":"plan","tool_calls":[)"
                            R"({"id":"toolu_1","type":"function","function":{"name":"read","arguments":)"
                            R"({"path":"a.txt","limit":5}}}]})",
                "assistant turn: ", a.dump());
    // Text and tool_use in separate assistant messages merge into one turn.
    const json::Value m = anthropic_to_chat(body(
        R"([{"role":"user","content":"q"},{"role":"assistant","content":"t"},)"
        R"({"role":"assistant","content":[{"type":"tool_use","id":"toolu_2","name":"ls","input":{}}]},)"
        R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_2","content":"ok"}]}])"));
    STRIX_CHECK(len(get(m, "messages")) == 3 && get(at(get(m, "messages"), 1), "content").as_string("c") == "t" &&
                    len(get(at(get(m, "messages"), 1), "tool_calls")) == 1,
                "merged assistant turns: ", get(m, "messages").dump());
    expect_400([] { anthropic_to_chat(body(R"([{"role":"user","content":"q"},{"role":"assistant","content":[)"
                                           R"({"type":"server_tool_use","id":"s","name":"web_search","input":{}}]},)"
                                           R"({"role":"user","content":"go"}])")); },
               "messages[1].content[0].type", "server_tool_use block");
}

void test_tool_results() {
    // Text ahead of the results in the block order: the results still go first, each its own tool message.
    const json::Value c = anthropic_to_chat(body(
        R"([{"role":"user","content":"go"},{"role":"assistant","content":[)"
        R"({"type":"tool_use","id":"toolu_1","name":"a","input":{}},{"type":"tool_use","id":"toolu_2","name":"b","input":{}},)"
        R"({"type":"tool_use","id":"toolu_3","name":"c","input":{}}]},)"
        R"({"role":"user","content":[{"type":"text","text":"next"},)"
        R"({"type":"tool_result","tool_use_id":"toolu_1","content":"file text","is_error":true},)"
        R"({"type":"tool_result","tool_use_id":"toolu_2","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},)"
        R"({"type":"tool_result","tool_use_id":"toolu_3","content":[{"type":"text","text":"shot"},)"
        R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}]}]}])"));
    const json::Value &ms = get(c, "messages");
    STRIX_CHECK(len(ms) == 6, "tool results: ", ms.dump());
    STRIX_CHECK(at(ms, 2).dump() == R"({"role":"tool","tool_call_id":"toolu_1","content":"file text"})", at(ms, 2).dump());
    // Text-only content stays a plain string (collect_suffix_lookup_tokens reads only those).
    STRIX_CHECK(at(ms, 3).dump() == R"({"role":"tool","tool_call_id":"toolu_2","content":"ab"})", at(ms, 3).dump());
    STRIX_CHECK(at(ms, 4).dump() == R"({"role":"tool","tool_call_id":"toolu_3","content":[{"type":"text","text":"shot"},)"
                                    R"({"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]})",
                at(ms, 4).dump());
    STRIX_CHECK(at(ms, 5).dump() == R"({"role":"user","content":"next"})", at(ms, 5).dump());
    // The chat path takes it: one image (the tool result's), and the template renders the results as tool responses.
    const ChatRequest cr = parsed(c);
    STRIX_CHECK(cr.images.size() == 1 && cr.images[0].mime == "image/png", "images: ", cr.images.size());
    const std::string prompt = render_chat(cr.messages, nullptr, cr.template_options, nullptr, /*vision=*/true);
    STRIX_CHECK(prompt.find("<|im_start|>user\n<tool_response>\nfile text\n</tool_response>\n<tool_response>\nab\n"
                            "</tool_response>") != std::string::npos,
                "rendered tool results: ", prompt);
    STRIX_CHECK(prompt.find("</tool_response><|im_end|>\n<|im_start|>user\nnext<|im_end|>") != std::string::npos,
                "user text after the results: ", prompt);
}

// A user turn of tool results and white-space text (opencode's shape): the tool messages only, no blank user turn
// after them; white space next to an image stays. A last user turn that translates to nothing is no user turn.
void test_blank_turns() {
    const std::string call = R"([{"role":"user","content":"go"},{"role":"assistant","content":[)"
                             R"({"type":"tool_use","id":"toolu_1","name":"ls","input":{}}]},)";
    const json::Value c = anthropic_to_chat(body(call + R"({"role":"user","content":[)"
                                                        R"({"type":"tool_result","tool_use_id":"toolu_1","content":"ok"},)"
                                                        R"({"type":"text","text":"\n"},{"type":"text","text":" "}]}])"));
    const json::Value &ms = get(c, "messages");
    STRIX_CHECK(len(ms) == 3 && get(at(ms, 2), "role").as_string("r") == "tool", "white space after results: ", ms.dump());
    const ChatRequest cr = parsed(c);
    const std::string prompt = render_chat(cr.messages, nullptr, cr.template_options, nullptr, false);
    STRIX_CHECK(prompt.find("<|im_start|>user\n<|im_end|>") == std::string::npos &&
                    prompt.find("ok\n</tool_response><|im_end|>\n<|im_start|>assistant\n") != std::string::npos,
                "no blank user turn: ", prompt);
    const json::Value img = anthropic_to_chat(body(R"([{"role":"user","content":[{"type":"text","text":" "},)"
                                                   R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}]}])"));
    STRIX_CHECK(len(get(img, "messages")) == 1, "white space next to an image: ", img.dump());

    for (const char *last : {R"({"role":"user","content":[]})", R"({"role":"user","content":[{"type":"text","text":" "}]})",
                             R"({"role":"user","content":"\n"})"}) {
        try {
            anthropic_to_chat(body(R"([{"role":"user","content":"hi"},{"role":"assistant","content":"yo"},)" + std::string(last) + "]"));
            STRIX_CHECK(false, last, ": accepted, expected the prefill 400");
        } catch (const ApiError &e) {
            STRIX_CHECK(e.status == 400 && e.param == "messages" && std::string(e.what()).find("prefill") != std::string::npos,
                        last, ": ", e.status, " ", e.param, " ", e.what());
        }
    }
    expect_400([] { anthropic_to_chat(body(R"([{"role":"user","content":[]}])", R"(,"system":"s")")); }, "messages",
               "only an empty user turn");
}

void test_images() {
    const json::Value c = anthropic_to_chat(body(
        R"([{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"/9j/4AAQ"}},)"
        R"({"type":"text","text":"what is it"},{"type":"document","source":{"type":"text","media_type":"text/plain","data":" doc"}}]}])"));
    STRIX_CHECK(get(at(get(c, "messages"), 0), "content").dump() ==
                    R"([{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,/9j/4AAQ"}},)"
                    R"({"type":"text","text":"what is it"},{"type":"text","text":" doc"}])",
                "image: ", c.dump());
    STRIX_CHECK(parsed(c).images.size() == 1, "image parsed");
    expect_400([] { anthropic_to_chat(body(R"([{"role":"user","content":[{"type":"image","source":)"
                                           R"({"type":"url","url":"https://x/y.png"}}]}])")); },
               "messages[0].content[0].source.type", "url image");
    expect_400([] { anthropic_to_chat(body(R"([{"role":"user","content":[{"type":"document","source":)"
                                           R"({"type":"base64","media_type":"application/pdf","data":"JVBE"}}]}])")); },
               "messages[0].content[0].source.type", "pdf document");
    expect_400([] { anthropic_to_chat(body(R"([{"role":"user","content":[{"type":"tool_result","tool_use_id":"t",)"
                                           R"("content":[{"type":"search_result","source":"s","title":"t","content":[]}]}]}])")); },
               "messages[0].content[0].content[0].type", "search_result in a tool result");
}

void test_tools() {
    const json::Value c = anthropic_to_chat(body(
        R"([{"role":"user","content":"hi"}])",
        R"(,"tools":[{"name":"read","description":"Read a file","cache_control":{"type":"ephemeral"},"strict":true,)"
        R"("input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}},)"
        R"({"type":"custom","name":"ls","input_schema":{"type":"object","properties":{}},"defer_loading":false}])"));
    // What an OpenAI client sends for the same tools: the template prints them (dump_python) byte for byte alike.
    const json::Value openai = J(
        R"([{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object",)"
        R"( "properties": {"path": {"type": "string"}}, "required": ["path"]}}}, {"type": "function", "function": )"
        R"({"name": "ls", "parameters": {"type": "object", "properties": {}}}}])");
    STRIX_CHECK(get(c, "tools").dump_python() == openai.dump_python(), "tools: ", get(c, "tools").dump());
    STRIX_CHECK(!parsed(c).tools.is_null(), "tools parsed");
    for (const char *typed : {"bash_20250124", "text_editor_20250728", "web_search_20250305", "web_fetch_20250910",
                              "code_execution_20250825", "memory_20250818", "tool_search_tool_regex_20251119"})
        expect_400([&] { anthropic_to_chat(body(R"([{"role":"user","content":"hi"}])",
                                                std::string(R"(,"tools":[{"type":")") + typed + R"(","name":"x"}])")); },
                   "tools[0].type", typed);
}

void test_tool_choice() {
    const std::string tools = R"(,"tools":[{"name":"read","input_schema":{"type":"object","properties":{}}},)"
                              R"({"name":"ls","input_schema":{"type":"object","properties":{}}}])";
    const auto tc = [&](const std::string &choice) {
        return anthropic_to_chat(body(R"([{"role":"user","content":"hi"}])", tools + R"(,"tool_choice":)" + choice));
    };
    STRIX_CHECK(get(tc(R"({"type":"auto"})"), "tool_choice").dump() == R"("auto")", "auto");
    STRIX_CHECK(get(tc(R"({"type":"none"})"), "tool_choice").dump() == R"("none")", "none");
    json::Value c = tc(R"({"type":"any","disable_parallel_tool_use":true})");
    STRIX_CHECK(get(c, "tool_choice").dump() == R"("required")" && get(c, "parallel_tool_calls").dump() == "false", c.dump());
    ChatRequest cr = parsed(c);
    STRIX_CHECK(cr.tool_choice_required && cr.tool_choice_name.empty() && !cr.parallel_tool_calls, "any parsed");
    c = tc(R"({"type":"tool","name":"ls"})");
    STRIX_CHECK(get(c, "tool_choice").dump() == R"({"type":"function","function":{"name":"ls"}})" &&
                    !c.find("parallel_tool_calls"),
                c.dump());
    cr = parsed(c);
    STRIX_CHECK(cr.tool_choice_required && cr.tool_choice_name == "ls" && len(cr.tools) == 1, "named parsed");
    STRIX_CHECK(parsed(tc(R"({"type":"none"})")).tools.is_null(), "none: no tools rendered");
    expect_400([&] { tc(R"({"type":"function"})"); }, "tool_choice.type", "bad tool_choice");
}

void test_thinking_effort_stop() {
    const std::string user = R"([{"role":"user","content":"hi"}])";
    json::Value c = anthropic_to_chat(body(user, R"(,"thinking":{"type":"enabled","budget_tokens":2048,"display":"summarized"})"));
    STRIX_CHECK(get(c, "thinking").dump() == R"({"type":"enabled","budget_tokens":2048})", c.dump());
    ChatRequest cr = parsed(c);
    STRIX_CHECK(cr.thinking_budget == 2048 && cr.template_options.enable_thinking == true, "enabled parsed");
    for (const char *t : {"adaptive", "between_tools"}) {
        c = anthropic_to_chat(body(user, std::string(R"(,"thinking":{"type":")") + t + R"("})"));
        STRIX_CHECK(get(c, "thinking").dump() == R"({"type":"enabled"})", t, ": ", c.dump());
        cr = parsed(c);
        STRIX_CHECK(!cr.thinking_budget && cr.template_options.enable_thinking == true, t, " parsed");
    }
    c = anthropic_to_chat(body(user, R"(,"thinking":{"type":"disabled"})"));
    STRIX_CHECK(parsed(c).template_options.enable_thinking == false, "disabled parsed");
    STRIX_CHECK(!parsed(anthropic_to_chat(body(user))).template_options.enable_thinking, "absent: the server's default");
    expect_400([&] { anthropic_to_chat(body(user, R"(,"thinking":{"type":"on"})")); }, "thinking.type", "bad thinking");

    const std::pair<const char *, const char *> efforts[] = {{"low", "low"}, {"medium", "medium"}, {"high", "xhigh"},
                                                             {"xhigh", "xhigh"}, {"max", "xhigh"}};
    for (const auto &[asked, served] : efforts) {
        c = anthropic_to_chat(body(user, std::string(R"(,"output_config":{"effort":")") + asked + R"("})"));
        STRIX_CHECK(parsed(c).template_options.reasoning_effort == served, "effort ", asked);
    }
    expect_400([&] { anthropic_to_chat(body(user, R"(,"output_config":{"effort":"ultra"})")); }, "output_config.effort",
               "bad effort");
    c = anthropic_to_chat(body(user, R"(,"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}})"));
    cr = parsed(c);
    STRIX_CHECK(cr.response_format == ChatRequest::ResponseFormat::JsonSchema && cr.response_schema_name == "output",
                "format: ", c.dump());

    c = anthropic_to_chat(body(user, R"(,"stop_sequences":["END","###"],"temperature":0.2,"top_p":0.9,"top_k":5,)"
                                     R"("stream":true,"metadata":{"user_id":"u"},"service_tier":"auto","context_management":{})"));
    cr = parsed(c);
    STRIX_CHECK(cr.stop == std::vector<std::string>({"END", "###"}) && cr.sampling.temperature == 0.2 &&
                    cr.sampling.top_p == 0.9 && cr.sampling.top_k == 5 && cr.stream && *cr.max_tokens == 256,
                "sampling / stop / stream: ", c.dump());
    STRIX_CHECK(!c.find("metadata") && !c.find("service_tier") && !c.find("context_management"), "ignored fields kept");
}

void test_refusals() {
    expect_400([] { anthropic_to_chat(body(R"([{"role":"user","content":"hi"},{"role":"assistant","content":"The answer is"}])")); },
               "messages", "prefill");
    expect_400([] { anthropic_to_chat(J(R"({"model":"m","messages":[{"role":"user","content":"hi"}]})")); }, "max_tokens",
               "missing max_tokens");
    expect_400([] { anthropic_to_chat(J(R"({"max_tokens":5,"messages":[{"role":"user","content":"hi"}]})")); }, "model",
               "missing model");
    expect_400([] { anthropic_to_chat(J(R"({"model":"m","max_tokens":5,"messages":[]})")); }, "messages", "no messages");
    expect_400([] { anthropic_to_chat(body(R"([{"role":"tool","content":"x"}])")); }, "messages[0].role", "bad role");
    // count_tokens: no max_tokens needed, but keeps max_tokens if provided (for thinking_left_out parity).
    const json::Value c = anthropic_to_chat(J(R"({"model":"m","messages":[{"role":"user","content":"hi"}]})"), true);
    STRIX_CHECK(!c.find("max_tokens") && !parsed(c).max_tokens, "count_tokens: ", c.dump());
    const json::Value cm =
        anthropic_to_chat(J(R"({"model":"m","max_tokens":128,"messages":[{"role":"user","content":"hi"}]})"), true);
    STRIX_CHECK(get(cm, "max_tokens").as_int("mt") == 128 && parsed(cm).max_tokens == 128, "count_tokens mt: ",
                cm.dump());
}

// What the clients send: Claude Code's shape (system blocks, history with thinking / tool_use / tool_result and a
// reminder text block, tools, thinking budget) and opencode's tool history with no tools at all (tool_choice none:
// the SDK leaves them out) - both through parse_chat_request and render_chat.
void test_client_bodies() {
    const std::string history =
        R"([{"role":"user","content":[{"type":"text","text":"fix it"}]},)"
        R"({"role":"assistant","content":[{"type":"thinking","thinking":"look first","signature":"fastasfuck-unsigned"},)"
        R"({"type":"tool_use","id":"toolu_abc","name":"Read","input":{"file_path":"/a.c"}}]},)"
        R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_abc","content":"int x;"},)"
        R"({"type":"text","text":" "},{"type":"text","text":"<system-reminder>be careful</system-reminder>","cache_control":{"type":"ephemeral"}}]}])";
    json::Value c = anthropic_to_chat(body(history,
        R"(,"system":[{"type":"text","text":"You are Claude Code."},{"type":"text","text":"Rules."}],)"
        R"("tools":[{"name":"Read","description":"Reads","input_schema":{"type":"object","properties":{"file_path":)"
        R"({"type":"string"}},"required":["file_path"]}}],"thinking":{"type":"enabled","budget_tokens":1024},"stream":true)"));
    ChatRequest cr = parsed(c);
    STRIX_CHECK(len(cr.messages) == 5 && cr.stream && cr.thinking_budget == 1024, "claude code body: ", c.dump());
    std::string prompt = render_chat(cr.messages, &cr.tools, cr.template_options, nullptr, false);
    STRIX_CHECK(prompt.find("You are Claude Code.\n\nRules.<|im_end|>") != std::string::npos &&
                    prompt.find("<think>\nlook first\n</think>\n\n<tool_call>\n<function=Read>\n<parameter=file_path>\n/a.c\n"
                                "</parameter>\n</function>\n</tool_call><|im_end|>") != std::string::npos &&
                    prompt.find("<tool_response>\nint x;\n</tool_response><|im_end|>\n<|im_start|>user\n"
                                "<system-reminder>be careful</system-reminder><|im_end|>") != std::string::npos,
                "claude code prompt: ", prompt);
    c = anthropic_to_chat(body(history, R"(,"tool_choice":{"type":"none"})"));
    cr = parsed(c);
    STRIX_CHECK(cr.tools.is_null(), "opencode body: no tools");
    prompt = render_chat(cr.messages, nullptr, cr.template_options, nullptr, false);
    STRIX_CHECK(prompt.find("<tool_call>\n<function=Read>") != std::string::npos, "tool history without tools: ", prompt);
}

GenerationResult result(const char *finish, int64_t prompt, int64_t cached, int64_t completion) {
    GenerationResult r;
    r.finish_reason = finish, r.prompt_tokens = prompt, r.cached_tokens = cached, r.completion_tokens = completion;
    return r;
}
OutputEvent text_event(OutputEvent::Kind k, const std::string &text) { return {k, text, {}, {}}; }
OutputEvent call_event(OutputEvent::Kind k, const std::string &id, const std::string &name, json::Value args = {}) {
    OutputEvent e{k, {}, {}, {}};
    e.call.id = id, e.call.name = name, e.call.arguments = std::move(args);
    return e;
}
OutputEvent args_event(const std::string &piece) { return text_event(OutputEvent::Kind::ToolCallArgs, piece); }

void test_stream_sequence() {
    AnthropicStream st("msg_1", "local");
    std::string sse = st.start(100);
    sse += st.feed(text_event(OutputEvent::Kind::Reasoning, "Let me"));
    sse += st.feed(text_event(OutputEvent::Kind::Reasoning, " think"));
    sse += AnthropicStream::ping();
    sse += st.feed(text_event(OutputEvent::Kind::Content, "Reading."));
    sse += st.feed(call_event(OutputEvent::Kind::ToolCallStart, "call_abc", "read"));
    // The parser's pieces for {"path":"src/a.txt","limit":5}: a string key and value piece by piece (the closing quote
    // once the value's end is certain), a typed one whole.
    for (const char *piece : {"{", "\"path\":\"", "src/a", ".txt"}) sse += st.feed(args_event(piece));
    // Only the "{" went out so far: the open string value waits for its close.
    STRIX_CHECK(tool_input(events(sse), 2) == "{", "inside the value: ", tool_input(events(sse), 2));
    sse += st.feed(args_event("\""));
    STRIX_CHECK(tool_input(events(sse), 2) == R"({"path":"src/a.txt")", "value closed: ", tool_input(events(sse), 2));
    sse += st.feed(args_event(",\"limit\":5"));
    sse += st.feed(args_event("}"));
    sse += st.finish(result("tool_calls", 100, 40, 25), false);
    const std::vector<json::Value> ev = events(sse);
    STRIX_CHECK(types(ev) == "message_start content_block_start:thinking thinking_delta thinking_delta ping "
                             "signature_delta content_block_stop content_block_start:text text_delta content_block_stop "
                             "content_block_start:tool_use input_json_delta input_json_delta input_json_delta "
                             "input_json_delta content_block_stop message_delta message_stop",
                "sequence: ", types(ev));
    const json::Value &m = get(ev[0], "message");
    STRIX_CHECK(get(m, "content").dump() == "[]" && get(m, "stop_reason").is_null() && get(m, "model").as_string("m") == "local" &&
                    get(get(m, "usage"), "input_tokens").as_int("u") == 100,
                "message_start: ", ev[0].dump());
    STRIX_CHECK(ev[1].dump() == R"({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}})", ev[1].dump());
    STRIX_CHECK(get(get(ev[5], "delta"), "signature").as_string("s") != "", "signature");
    STRIX_CHECK(get(ev[6], "index").as_int("i") == 0 && get(ev[7], "index").as_int("i") == 1, "indexes");
    STRIX_CHECK(ev[10].dump() == R"({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_abc","name":"read","input":{}}})", ev[10].dump());
    STRIX_CHECK(J(tool_input(ev, 2)).dump() == R"({"path":"src/a.txt","limit":5})", "input: ", tool_input(ev, 2));
    STRIX_CHECK(ev[16].dump() == R"({"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},)"
                                 R"("usage":{"input_tokens":60,"cache_creation_input_tokens":0,"cache_read_input_tokens":40,"output_tokens":25}})",
                ev[16].dump());
}

void test_stream_malformed_calls() {
    // Cut off inside the second parameter (or the call left open by stray text): only whole parameters, then "}".
    {
        AnthropicStream st("msg_2", "local");
        std::string sse = st.start(10) + st.feed(call_event(OutputEvent::Kind::ToolCallStart, "call_x", "write"));
        for (const char *piece : {"{", "\"path\":\"", "a.txt", "\"", ",\"content\":\"", "half of the fi"}) sse += st.feed(args_event(piece));
        sse += st.feed(text_event(OutputEvent::Kind::Content, "after"));  // the call never closed: the next event ends it
        sse += st.finish(result("length", 10, 0, 50), false);
        const std::vector<json::Value> ev = events(sse);
        STRIX_CHECK(tool_input(ev, 0) == R"({"path":"a.txt"})", "cut off: ", tool_input(ev, 0));
        STRIX_CHECK(get(get(ev[ev.size() - 2], "delta"), "stop_reason").as_string("s") == "max_tokens", "length: max_tokens");
    }
    {
        AnthropicStream st("msg_3", "local");
        std::string sse = st.start(10) + st.feed(call_event(OutputEvent::Kind::ToolCallStart, "call_y", "write"));
        for (const char *piece : {"{", "\"path\":\"", "a.t"}) sse += st.feed(args_event(piece));
        sse += st.finish(result("length", 10, 0, 50), true);
        const std::vector<json::Value> ev = events(sse);
        STRIX_CHECK(tool_input(ev, 0) == "{}", "cut off in the first parameter: ", tool_input(ev, 0));
        STRIX_CHECK(get(get(ev[ev.size() - 2], "delta"), "stop_reason").as_string("s") == "model_context_window_exceeded",
                    "length clamped");
    }
    // Nested values and escaped quotes / commas inside strings don't end a parameter.
    {
        AnthropicStream st("msg_4", "local");
        std::string sse = st.start(10) + st.feed(call_event(OutputEvent::Kind::ToolCallStart, "call_z", "edit"));
        for (const char *piece : {"{", "\"a\":\"x,\\\"y\\\",z\"", ",\"b\":{\"c\":[1,2],\"d\":\"}\"}", ",\"e\":\"tail"})
            sse += st.feed(args_event(piece));
        sse += st.feed(call_event(OutputEvent::Kind::ToolCallStart, "call_w", "ls"));  // the next call ends this one
        sse += st.feed(args_event("{"));
        sse += st.feed(args_event("}"));
        sse += st.finish(result("tool_calls", 10, 0, 50), false);
        const std::vector<json::Value> ev = events(sse);
        STRIX_CHECK(J(tool_input(ev, 0)).dump() == R"({"a":"x,\"y\",z","b":{"c":[1,2],"d":"}"}})", "nested: ", tool_input(ev, 0));
        STRIX_CHECK(tool_input(ev, 1) == "{}", "second call: ", tool_input(ev, 1));
    }
    // A buffered ToolCall: start, one input_json_delta, stop.
    {
        AnthropicStream st("msg_5", "local");
        const std::string sse = st.start(10) +
                                st.feed(call_event(OutputEvent::Kind::ToolCall, "call_b", "read", J(R"({"path":"b","n":[1]})"))) +
                                st.finish(result("tool_calls", 10, 0, 5), false);
        const std::vector<json::Value> ev = events(sse);
        STRIX_CHECK(types(ev) == "message_start content_block_start:tool_use input_json_delta content_block_stop message_delta message_stop",
                    "buffered call: ", types(ev));
        STRIX_CHECK(tool_input(ev, 0) == R"({"path":"b","n":[1]})" && get(get(ev[1], "content_block"), "id").as_string("i") == "toolu_b",
                    "buffered call input / id");
    }
}

void test_stop_reasons_and_body() {
    GenerationResult r = result("stop", 30, 10, 7);
    STRIX_CHECK(std::string(anthropic_stop_reason(r, false, false)) == "end_turn", "eos");
    r.stop_sequence = "END";
    STRIX_CHECK(std::string(anthropic_stop_reason(r, false, false)) == "stop_sequence", "stop string");
    STRIX_CHECK(std::string(anthropic_stop_reason(result("tool_calls", 1, 0, 1), false, false)) == "end_turn",
                "tool_calls without a block");
    STRIX_CHECK(std::string(anthropic_stop_reason(result("length", 1, 0, 1), false, true)) == "max_tokens", "length");
    AnthropicStream st("msg_6", "local");
    const std::vector<json::Value> ev = events(st.start(30) + st.feed(text_event(OutputEvent::Kind::Content, "a")) + st.finish(r, false));
    STRIX_CHECK(get(ev[ev.size() - 2], "delta").dump() == R"({"stop_reason":"stop_sequence","stop_sequence":"END"})",
                ev[ev.size() - 2].dump());

    ToolCallOut call{"call_q", "read", J(R"({"path":"a"})")};
    const json::Value m = J(anthropic_message_body("msg_7", "local", "hmm", "Here.", {call}, result("tool_calls", 30, 10, 7), false));
    message_schema(m, "message body");
    STRIX_CHECK(m.dump() == R"({"id":"msg_7","type":"message","role":"assistant","model":"local","content":[)"
                            R"({"type":"thinking","thinking":"hmm","signature":"fastasfuck-unsigned"},{"type":"text","text":"Here."},)"
                            R"({"type":"tool_use","id":"toolu_q","name":"read","input":{"path":"a"}}],"stop_reason":"tool_use",)"
                            R"("stop_sequence":null,"usage":{"input_tokens":20,"cache_creation_input_tokens":0,)"
                            R"("cache_read_input_tokens":10,"output_tokens":7}})",
                m.dump());
    const json::Value empty = J(anthropic_message_body("msg_8", "local", "", "", {}, result("stop", 3, 0, 1), false));
    message_schema(empty, "empty body");
    STRIX_CHECK(get(empty, "content").dump() == "[]" && get(empty, "stop_reason").as_string("s") == "end_turn", empty.dump());
}

void test_errors() {
    const std::pair<int, const char *> map[] = {{400, "invalid_request_error"}, {401, "authentication_error"},
                                                {403, "permission_error"},      {404, "not_found_error"},
                                                {413, "request_too_large"},     {429, "rate_limit_error"},
                                                {500, "api_error"},             {503, "overloaded_error"},
                                                {529, "overloaded_error"}};
    for (const auto &[status, type] : map)
        STRIX_CHECK(anthropic_error_body(status, "m") == std::string(R"({"type":"error","error":{"type":")") + type +
                                                             R"(","message":"m"}})",
                    status, ": ", anthropic_error_body(status, "m"));
    // The chat path's own refusal, mapped to the words the clients compact on - also as the vision path rethrows it
    // (a plain 400 with the same words).
    try {
        bool clamped = false;
        clamp_max_tokens(std::nullopt, 5000, 4096, clamped);
        STRIX_CHECK(false, "clamp_max_tokens accepted a prompt past the context");
    } catch (const ApiError &e) {
        STRIX_CHECK(e.type == "context_length_exceeded", "clamp_max_tokens' error type: ", e.type);
        for (const ApiError &err : {e, ApiError(400, e.what(), "messages")}) {
            const json::Value b = J(anthropic_error_body(err.status, err.what()));
            STRIX_CHECK(b.dump() == R"({"type":"error","error":{"type":"invalid_request_error",)"
                                    R"("message":"prompt is too long: 5000 tokens > 4095 maximum"}})",
                        b.dump());
        }
    }
    const std::vector<json::Value> ev = events(AnthropicStream::error(503, "kv budget spent"));
    STRIX_CHECK(ev.size() == 1 && ev[0].dump() == R"({"type":"error","error":{"type":"overloaded_error","message":"kv budget spent"}})",
                "error event");
    STRIX_CHECK(AnthropicStream::ping() == "event: ping\ndata: {\"type\":\"ping\"}\n\n", "ping frame");
}

// The real OutputParser (streamed calls, as /v1/messages streams them) through AnthropicStream: a well-formed call's
// input is the buffered parse's arguments; a call cut off or left open by stray text still joins into an object.
std::string stream_text(const Tokenizer &tok, const std::string &text, const json::Value &tools, bool stream_calls,
                        std::string *buffered_args = nullptr) {
    OutputParser::Config cfg;
    cfg.thinking = true, cfg.tools = &tools, cfg.stream_calls = stream_calls;
    OutputParser parser(tok, cfg);
    AnthropicStream st("msg_t", "local");
    std::string sse = st.start(5);
    std::vector<OutputEvent> out;
    for (int32_t id : tok.encode(text)) parser.feed(id, out);
    parser.finish(out);
    for (const OutputEvent &e : out) {
        sse += st.feed(e);
        if (buffered_args && e.kind == OutputEvent::Kind::ToolCall) *buffered_args = e.call.arguments.dump();
    }
    GenerationResult r = result(parser.tool_calls() + parser.malformed_calls() > 0 ? "tool_calls" : "stop", 5, 0, 9);
    return sse + st.finish(r, false);
}

void test_with_tokenizer(const std::string &path) {
    const Tokenizer tok(path);
    const json::Value tools = J(R"([{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":)"
                                R"({"path":{"type":"string"},"limit":{"type":"integer"}}}}}])");
    const std::string call = "Plan.\n</think>\n\nReading.\n<tool_call>\n<function=read>\n<parameter=path>\nsrc/a, \"b\".txt\n"
                             "</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>";
    std::string buffered;
    stream_text(tok, call, tools, false, &buffered);
    STRIX_CHECK(buffered == R"({"path":"src/a, \"b\".txt","limit":5})", "buffered parse: ", buffered);
    std::vector<json::Value> ev = events(stream_text(tok, call, tools, true));
    STRIX_CHECK(types(ev).find("content_block_start:thinking") != std::string::npos &&
                    types(ev).find("content_block_start:text") != std::string::npos,
                "streamed: ", types(ev));
    STRIX_CHECK(tool_input(ev, 2) == buffered, "streamed input: ", tool_input(ev, 2), " vs ", buffered);
    // Cut off inside the second value; then stray text after </function>.
    ev = events(stream_text(tok, call.substr(0, call.find("5\n</parameter>")), tools, true));
    STRIX_CHECK(tool_input(ev, 2) == R"({"path":"src/a, \"b\".txt"})", "cut off: ", tool_input(ev, 2));
    // Text after </function>: the last value's close stays unsent (its tags may be the value's text), the call open.
    const std::string stray = call.substr(0, call.find("</tool_call>")) + "oops\n</tool_call>";
    ev = events(stream_text(tok, stray, tools, true));
    STRIX_CHECK(tool_input(ev, 2) == R"({"path":"src/a, \"b\".txt"})", "stray text: ", tool_input(ev, 2));

    // The stop string a parser stopped at, the earliest one found.
    OutputParser::Config cfg;
    cfg.thinking = false, cfg.stop = {"world", "END"};
    OutputParser parser(tok, cfg);
    std::vector<OutputEvent> out;
    bool stopped = false;
    for (int32_t id : tok.encode("Hello END world")) {
        stopped = parser.feed(id, out);
        if (stopped) break;
    }
    STRIX_CHECK(stopped && parser.stop_sequence() == "END", "stop_sequence: '", parser.stop_sequence(), "'");
    OutputParser none(tok, cfg);
    for (int32_t id : tok.encode("Hello")) none.feed(id, out);
    STRIX_CHECK(none.stop_sequence().empty(), "no stop string: '", none.stop_sequence(), "'");
    std::printf("test_anthropic_api: OutputParser -> AnthropicStream passed for %s\n", path.c_str());
}

}  // namespace

int main(int argc, char **argv) {
    test_system();
    test_mid_conversation_system();
    test_assistant_history();
    test_tool_results();
    test_blank_turns();
    test_images();
    test_tools();
    test_tool_choice();
    test_thinking_effort_stop();
    test_refusals();
    test_client_bodies();
    test_stream_sequence();
    test_stream_malformed_calls();
    test_stop_reasons_and_body();
    test_errors();
    std::printf("test_anthropic_api: translation, stream and error tests passed\n");
    if (argc > 1) test_with_tokenizer(argv[1]);
    return 0;
}
