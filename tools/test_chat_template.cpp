// Unit tests for render_chat's Qwen4 variant (serve/chat_template.cpp): the effort line (default high, the
// xhigh / low levels, thinking off via enable_thinking or effort "none"), the request's system message as the
// second system block behind the tools preamble, preserve_thinking-off reasoning trimming before the last user
// turn, and tool-result ordering by the answered calls' ids (arrival order kept when an id does not resolve).
// Usage: test_chat_template

#include "common/check.hpp"
#include "serve/chat_template.hpp"
#include "serve/json.hpp"

#include <cstdio>
#include <string>

namespace {

using namespace faf;

json::Value str_msg(const char *role, const char *content) {
    json::Value m = json::Value::object();
    m.set("role", json::Value::string(role));
    m.set("content", json::Value::string(content));
    return m;
}

json::Value user_msg(const char *content) { return str_msg("user", content); }

ChatTemplateOptions qwen4_opts(bool add_generation_prompt = true) {
    ChatTemplateOptions opt;
    opt.variant = ChatTemplate::Qwen4;
    opt.add_generation_prompt = add_generation_prompt;
    return opt;
}

std::string render(const json::Value &messages, const json::Value *tools, const ChatTemplateOptions &opt) {
    return render_chat(messages, tools, opt);
}

size_t index_of(const std::string &hay, const char *needle) {
    const size_t at = hay.find(needle);
    FAF_CHECK(at != std::string::npos, "expected block not found: ", needle);
    return at;
}

// One user turn, no tools: the whole render is three lines and comparable byte for byte.
void test_effort_grid() {
    json::Value msgs = json::Value::array();
    msgs.push(user_msg("hi"));

    const std::string def = render(msgs, nullptr, qwen4_opts());
    FAF_CHECK(def == "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                       "<|im_start|>user\nhi<|im_end|>\n"
                       "<|im_start|>assistant\n<think>",
                "default effort render mismatch: '", def, "'");

    ChatTemplateOptions xh = qwen4_opts();
    xh.reasoning_effort = std::string("xhigh");
    FAF_CHECK(render(msgs, nullptr, xh).find("Reasoning effort is set to xhigh.") != std::string::npos,
                "xhigh effort line missing");

    ChatTemplateOptions lo = qwen4_opts();
    lo.reasoning_effort = std::string("low");
    FAF_CHECK(render(msgs, nullptr, lo).find("Reasoning effort is set to low.") != std::string::npos,
                "low effort line missing");
}

// Thinking off, both spellings: the effort line says off and the generation prompt closes the empty think block.
void test_thinking_off() {
    json::Value msgs = json::Value::array();
    msgs.push(user_msg("hi"));

    ChatTemplateOptions no_think = qwen4_opts();
    no_think.enable_thinking = false;
    const std::string out = render(msgs, nullptr, no_think);
    FAF_CHECK(out.find("Reasoning effort is set to off.") != std::string::npos, "off effort line missing");
    FAF_CHECK(out.find("<|im_start|>assistant\n<think></think>") != std::string::npos,
                "generation prompt with thinking off must close the think block: '", out, "'");

    ChatTemplateOptions none_level = qwen4_opts();
    none_level.reasoning_effort = std::string("none");
    FAF_CHECK(render(msgs, nullptr, none_level).find("Reasoning effort is set to off.") != std::string::npos,
                "effort none must render off");
}

// The request's system message is the second system block, behind the effort line and the tools preamble.
void test_system_second_block_and_tools() {
    json::Value params = json::Value::object();
    params.set("type", json::Value::string("object"));
    json::Value fn = json::Value::object();
    fn.set("name", json::Value::string("get_weather"));
    fn.set("parameters", std::move(params));
    json::Value tool = json::Value::object();
    tool.set("type", json::Value::string("function"));
    tool.set("function", std::move(fn));
    json::Value tools = json::Value::array();
    tools.push(std::move(tool));

    json::Value msgs = json::Value::array();
    msgs.push(str_msg("system", "Be terse."));
    msgs.push(user_msg("q"));

    const std::string out = render(msgs, &tools, qwen4_opts());
    FAF_CHECK(out.find("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more "
                         "functions to assist with the user query.") != std::string::npos,
                "tools preamble missing");
    FAF_CHECK(out.find("</tools>\n\nIf you choose to call a function, use exactly this format:") != std::string::npos,
                "tools format block missing");
    FAF_CHECK(out.find("get_weather") != std::string::npos, "tool schema missing from the preamble");
    FAF_CHECK(out.find("<|im_end|>\n<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>user\nq<|im_end|>\n"
                         "<|im_start|>assistant\n<think>") != std::string::npos,
                "system message must render as the second system block behind the preamble");
}

// With preserve_thinking off, reasoning survives only on and after the last user turn.
void test_reasoning_trimming() {
    json::Value a0 = str_msg("assistant", "earlier");
    a0.set("reasoning_content", json::Value::string("old thoughts"));
    json::Value a2 = str_msg("assistant", "later");
    a2.set("reasoning_content", json::Value::string("fresh thoughts"));
    json::Value a4 = str_msg("assistant", "answer");
    a4.set("reasoning_content", json::Value::string("latest thoughts"));
    json::Value msgs = json::Value::array();
    msgs.push(std::move(a0));
    msgs.push(user_msg("mid"));
    msgs.push(std::move(a2));
    msgs.push(user_msg("final"));
    msgs.push(std::move(a4));

    ChatTemplateOptions trim = qwen4_opts(false);
    trim.preserve_thinking = false;
    const std::string out = render(msgs, nullptr, trim);
    FAF_CHECK(out.find("<|im_start|>assistant\n<think></think>earlier<|im_end|>") != std::string::npos,
                "reasoning before the last user turn must be trimmed (first assistant)");
    FAF_CHECK(out.find("<|im_start|>assistant\n<think></think>later<|im_end|>") != std::string::npos,
                "reasoning before the last user turn must be trimmed (second assistant)");
    FAF_CHECK(out.find("<|im_start|>assistant\n<think>latest thoughts</think>answer<|im_end|>") != std::string::npos,
                "reasoning on the last user turn or later must survive");

    ChatTemplateOptions keep = qwen4_opts(false);
    const std::string all = render(msgs, nullptr, keep);
    FAF_CHECK(all.find("<think>old thoughts</think>earlier") != std::string::npos,
                "preserved reasoning missing (first assistant)");
    FAF_CHECK(all.find("<think>fresh thoughts</think>later") != std::string::npos,
                "preserved reasoning missing (second assistant)");
    FAF_CHECK(all.find("<think>latest thoughts</think>answer") != std::string::npos,
                "preserved reasoning missing (last assistant)");
}

json::Value tool_call(const char *id, const char *fn_name, const char *arg_name, const char *arg_value) {
    json::Value args = json::Value::object();
    args.set(arg_name, json::Value::string(arg_value));
    json::Value fn = json::Value::object();
    fn.set("name", json::Value::string(fn_name));
    fn.set("arguments", std::move(args));
    json::Value call = json::Value::object();
    call.set("id", json::Value::string(id));
    call.set("type", json::Value::string("function"));
    call.set("function", std::move(fn));
    return call;
}

json::Value assistant_with_calls(json::Value calls) {
    json::Value m = str_msg("assistant", "");
    m.set("tool_calls", std::move(calls));
    return m;
}

json::Value tool_msg(const char *call_id, const char *content) {
    json::Value m = str_msg("tool", content);
    m.set("tool_call_id", json::Value::string(call_id));
    return m;
}

// Two calls declared b then a, results arriving a then b: the run re-renders in the calls' order.
void test_tool_result_ordering() {
    json::Value calls = json::Value::array();
    calls.push(tool_call("call-b", "get_weather", "city", "Berlin"));
    calls.push(tool_call("call-a", "get_weather", "city", "Rome"));
    json::Value msgs = json::Value::array();
    msgs.push(user_msg("weather?"));
    msgs.push(assistant_with_calls(std::move(calls)));
    msgs.push(tool_msg("call-a", "rome 21C"));
    msgs.push(tool_msg("call-b", "berlin 4C"));

    const std::string out = render(msgs, nullptr, qwen4_opts(false));
    FAF_CHECK(out.find("<tool_call>\n<function=get_weather>\n<parameter=city>\nBerlin\n</parameter>\n</function>\n"
                         "</tool_call>") != std::string::npos,
                "tool call envelope mismatch");
    const size_t berlin = index_of(out, "<|im_start|>tool\nberlin 4C\n<|im_end|>");
    const size_t rome = index_of(out, "<|im_start|>tool\nrome 21C\n<|im_end|>");
    FAF_CHECK(berlin < rome, "tool results must render in the answered calls' order (call-b before call-a)");
}

// An id that does not resolve keeps the whole run in arrival order.
void test_tool_result_fallback() {
    json::Value calls = json::Value::array();
    calls.push(tool_call("call-x", "get_weather", "city", "Paris"));
    json::Value msgs = json::Value::array();
    msgs.push(user_msg("weather?"));
    msgs.push(assistant_with_calls(std::move(calls)));
    msgs.push(tool_msg("zzz-unknown", "??"));
    msgs.push(tool_msg("call-x", "paris 10C"));

    const std::string out = render(msgs, nullptr, qwen4_opts(false));
    const size_t unknown = index_of(out, "<|im_start|>tool\n??\n<|im_end|>");
    const size_t paris = index_of(out, "<|im_start|>tool\nparis 10C\n<|im_end|>");
    FAF_CHECK(unknown < paris, "an unresolved id must keep the run in arrival order");
}

}  // namespace

int main() {
    test_effort_grid();
    test_thinking_off();
    test_system_second_block_and_tools();
    test_reasoning_trimming();
    test_tool_result_ordering();
    test_tool_result_fallback();
    std::printf("test_chat_template: Qwen4 renderer unit tests passed\n");
    return 0;
}
