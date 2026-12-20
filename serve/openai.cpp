#include "serve/openai.hpp"

#include "common/check.hpp"
#include "serve/api_json.hpp"
#include "serve/unicode.hpp"

#include <algorithm>
#include <cmath>

namespace faf {

namespace {

using api_json::find_field;
using api_json::get_bool;
using api_json::get_int;
using api_json::get_number;
using api_json::get_string;

[[noreturn]] void bad(const std::string &param, const std::string &msg) { throw ApiError(400, msg, param); }
inline const json::Value *field(const json::Value &body, const char *name) { return find_field(body, name); }

// The level the template renders. Qwen4's has high of its own; Flash-Next's does not, and high is its xhigh.
// OpenAI clients commonly send "medium"; on Qwen4 (whose grid has no medium rung) it lands on high.
std::string effort_of(const std::string &e, const char *param, ChatTemplate variant) {
    if (variant == ChatTemplate::Qwen4) {
        if (e == "medium") return "high";
        if (e == "xhigh" || e == "high" || e == "low") return e;
        bad(param, "'" + std::string(param) + "' is '" + e + "'; supported: xhigh, high, medium (= high), low, off (thinking off), none (thinking off)");
    }
    if (variant == ChatTemplate::Mistral5) {
        if (e == "max" || e == "xhigh") return "max";
        if (e == "high" || e == "medium") return "high";
        if (e == "low" || e == "minimal") return "low";
        bad(param, "'" + std::string(param) + "' is '" + e + "'; supported: max, xhigh (= max), high, medium (= high), low, minimal (= low), off (thinking off), none (thinking off)");
    }
    if (e == "xhigh" || e == "high") return "xhigh";
    if (e == "medium") return "medium";
    if (e == "low" || e == "minimal") return "low";
    bad(param, "'" + std::string(param) + "' is '" + e + "'; supported: xhigh, high (= xhigh), medium, low, minimal (= low), none (thinking off)");
}

void check_tools(const json::Value &tools) {
    if (!tools.is_array()) bad("tools", std::string("'tools' must be an array, got ") + json::type_name(tools.type()));
    const auto &ts = tools.as_array("tools");
    for (size_t k = 0; k < ts.size(); ++k) {
        const std::string p = "tools[" + std::to_string(k) + "]";
        const json::Value &t = ts[k];
        if (!t.is_object()) bad(p, "'" + p + "' must be an object");
        const json::Value *type = t.find("type");
        if (!type || !type->is_string() || type->as_string("type") != "function")
            bad(p + ".type", "'" + p + ".type' must be \"function\"");
        const json::Value *fn = t.find("function");
        if (!fn || !fn->is_object()) bad(p + ".function", "'" + p + ".function' must be an object");
        const json::Value *name = fn->find("name");
        if (!name || !name->is_string() || name->as_string("name").empty())
            bad(p + ".function.name", "'" + p + ".function.name' must be a non-empty string");
        const json::Value *params = fn->find("parameters");
        if (params && !params->is_null() && !params->is_object())
            bad(p + ".function.parameters", "'" + p + ".function.parameters' must be an object");
    }
}

// Several leading system messages (opencode sends two) become one, their texts joined by a blank line - the
// template accepts a single system message, first. Content may be a string or text parts. OpenAI's newer clients
// send the instructions as role "developer" (its name for system with reasoning models): a leading developer
// message is a system message here, so even a lone one is rewritten (upstream PR #28).
json::Value merge_leading_system(const json::Value &messages) {
    const auto &ms = messages.as_array("messages");
    size_t n = 0;
    bool developer = false;
    for (; n < ms.size(); ++n) {
        const json::Value *role = ms[n].is_object() ? ms[n].find("role") : nullptr;
        if (!role || !role->is_string()) break;
        const std::string &r = role->as_string("role");
        if (r != "system" && r != "developer") break;
        developer = developer || r == "developer";
    }
    if (n < 2 && !developer) return messages;
    std::string text;
    for (size_t k = 0; k < n; ++k) {
        const json::Value *c = ms[k].find("content");
        std::string part;
        if (c && c->is_string()) part = c->as_string("content");
        else if (c && c->is_array())
            for (const json::Value &p : c->as_array("content")) {
                const json::Value *t = p.is_object() ? p.find("text") : nullptr;
                if (!t || !t->is_string()) bad("messages[" + std::to_string(k) + "].content", "system content parts must be text");
                part += t->as_string("text");
            }
        else if (c && !c->is_null()) bad("messages[" + std::to_string(k) + "].content", "system content must be a string or text parts");
        if (part.empty()) continue;
        if (!text.empty()) text += "\n\n";
        text += part;
    }
    json::Value out = json::Value::array();
    json::Value sys = json::Value::object();
    sys.set("role", json::Value::string("system"));
    sys.set("content", json::Value::string(text));
    out.push(std::move(sys));
    for (size_t k = n; k < ms.size(); ++k) out.push(ms[k]);
    return out;
}

// The fields /v1/chat/completions and /v1/completions share: stream, return_progress, max_tokens, sampling, stop, and
// the known fields that are refused rather than ignored. R has stream, return_progress, max_tokens, sampling, seeded,
// sampling_asked, stop.
template <typename R> void parse_common(const json::Value &body, R &r, bool legacy_completions) {
    if (const json::Value *v = field(body, "stream")) r.stream = get_bool(*v, "stream");
    if (const json::Value *v = field(body, "return_progress")) r.return_progress = get_bool(*v, "return_progress");
    const json::Value *mt = field(body, "max_completion_tokens");
    if (!mt) mt = field(body, "max_tokens");
    if (mt) {
        r.max_tokens = get_int(*mt, "max_tokens");
        if (*r.max_tokens < 1) bad("max_tokens", "'max_tokens' must be >= 1, got " + std::to_string(*r.max_tokens));
    }
    api_json::parse_sampling_params(body, r.sampling, &r.seeded, &r.sampling_asked);
    api_json::parse_stop_strings(body, r.stop);
    if (const json::Value *v = field(body, "n")) {
        const int64_t n = get_int(*v, "n");
        if (n < 1 || n > 16) bad("n", "'n' must be in [1, 16]");
        r.n = (int)n;
    }
    if (const json::Value *v = field(body, "stream_options")) {
        if (!v->is_object()) bad("stream_options", "'stream_options' must be an object");
        if (const json::Value *iu = v->find("include_usage"); iu && !iu->is_null())
            r.stream_include_usage = get_bool(*iu, "stream_options.include_usage");
    }
    if (legacy_completions) {
        if (const json::Value *v = field(body, "logprobs")) {
            const int64_t lp = get_int(*v, "logprobs");
            if (lp < 0 || lp > 20) bad("logprobs", "'logprobs' must be in [0, 20]");
            r.logprobs = (int)lp;
        }
        if (field(body, "top_logprobs"))
            bad("top_logprobs", "'top_logprobs' is only supported on chat completions");
    } else {
        if (const json::Value *v = field(body, "logprobs")) {
            if constexpr (std::is_same_v<R, ChatRequest>) r.logprobs = get_bool(*v, "logprobs");
        }
        if (const json::Value *v = field(body, "top_logprobs")) {
            const int64_t tl = get_int(*v, "top_logprobs");
            if (tl < 0 || tl > 20) bad("top_logprobs", "'top_logprobs' must be in [0, 20]");
            if constexpr (std::is_same_v<R, ChatRequest>) {
                if (!r.logprobs) bad("top_logprobs", "'top_logprobs' requires 'logprobs' to be true");
                r.top_logprobs = (int)tl;
            }
        }
    }
    r.logit_bias = api_json::parse_logit_bias(body, &r.sampling_asked);
}

}  // namespace

std::string error_body(const std::string &message, const std::string &type, const std::string &param, const std::string &code) {
    json::Value e = json::Value::object();
    e.set("message", json::Value::string(message));
    e.set("type", json::Value::string(type));
    e.set("param", param.empty() ? json::Value() : json::Value::string(param));
    e.set("code", code.empty() ? json::Value() : json::Value::string(code));
    json::Value b = json::Value::object();
    b.set("error", std::move(e));
    return b.dump();
}

ChatRequest parse_chat_request(const json::Value &body, const SamplingParams &defaults, bool vision_enabled,
                               ChatTemplate variant) {
    if (!body.is_object()) bad("", std::string("the request body must be a JSON object, got ") + json::type_name(body.type()));
    ChatRequest r;
    r.sampling = defaults;
    r.template_options.variant = variant;
    const json::Value *messages = field(body, "messages");
    if (!messages || !messages->is_array() || messages->as_array("messages").empty())
        bad("messages", "'messages' must be a non-empty array");
    r.messages = merge_leading_system(*messages);
    for (size_t k = 0; k < r.messages.as_array("messages").size(); ++k) {
        const json::Value &m = r.messages.as_array("messages")[k];
        const std::string mp = "messages[" + std::to_string(k) + "].content";
        const json::Value *c = m.is_object() ? m.find("content") : nullptr;
        if (c && c->is_array())
            for (const json::Value &part : c->as_array("content")) {
                const json::Value *type = part.is_object() ? part.find("type") : nullptr;
                if (!(type && type->is_string() && type->as_string("type") != "text")) continue;  // text / shapeless
                const std::string t = type->as_string("type");
                if (t == "image_url" || t == "image") {
                    if (!vision_enabled)
                        bad(mp, "content part type '" + t + "' is not supported (text only; no vision)");
                    const std::string missing = "an " + t + " part needs image_url.url (a data: URL string)";
                    r.images.push_back(api_json::extract_image_data_url(part, mp, missing.c_str()));
                    continue;
                }
                if (t == "video")
                    bad(mp, "content part type 'video' is not supported (videos are not served)");
                bad(mp, "content part type '" + t + "' is not supported (text only; no vision)");
            }
    }
    parse_common(body, r, /*legacy_completions=*/false);
    // Structured output: the shape is checked here, the schema itself where it is
    // compiled (HttpServer: a 400 naming the keyword it can't enforce). An unknown type stays a 400 worded the way
    // OpenAI-compatible clients recognize an unsupported parameter ("... is not supported") - never unconstrained.
    if (const json::Value *v = field(body, "response_format")) {
        if (!v->is_object()) bad("response_format", std::string("'response_format' must be an object, got ") + json::type_name(v->type()));
        const json::Value *type = v->find("type");
        const std::string kind = type && type->is_string() ? type->as_string("type") : std::string("(none)");
        if (kind == "text") {
            r.response_format = ChatRequest::ResponseFormat::Text;
        } else if (kind == "json_object") {
            r.response_format = ChatRequest::ResponseFormat::JsonObject;
        } else if (kind == "json_schema") {
            const json::Value *spec = v->find("json_schema");
            if (!spec || !spec->is_object())
                bad("response_format.json_schema", "response_format type 'json_schema' needs a 'json_schema' object "
                                                   "({\"name\": ..., \"schema\": {...}})");
            const json::Value *schema = spec->find("schema");
            if (!schema || !(schema->is_object() || schema->is_bool()))
                bad("response_format.json_schema.schema", "response_format.json_schema needs a 'schema' (an object)");
            if (const json::Value *strict = spec->find("strict"); strict && !strict->is_null())
                get_bool(*strict, "response_format.json_schema.strict");
            if (const json::Value *name = spec->find("name"); name && !name->is_null())
                r.response_schema_name = get_string(*name, "response_format.json_schema.name");
            r.response_format = ChatRequest::ResponseFormat::JsonSchema;
            r.response_schema = *schema;
        } else {
            bad("response_format", "response_format type '" + kind + "' is not supported (text, json_object, json_schema)");
        }
    }
    // Tools.
    if (const json::Value *v = field(body, "parallel_tool_calls"))
        r.parallel_tool_calls = get_bool(*v, "parallel_tool_calls");
    enum class TcMode { Auto, None, Required, Named };
    TcMode tc_mode = TcMode::Auto;
    std::string tc_name;
    if (const json::Value *v = field(body, "tool_choice")) {
        if (v->is_string()) {
            const std::string tc = v->as_string("tool_choice");
            if (tc == "auto") tc_mode = TcMode::Auto;
            else if (tc == "none") tc_mode = TcMode::None;
            else if (tc == "required") tc_mode = TcMode::Required;
            else bad("tool_choice", "'tool_choice' string must be \"auto\", \"none\", or \"required\", got \"" + tc + "\"");
        } else if (v->is_object()) {
            if (const json::Value *tp = field(*v, "type")) {
                if (!tp->is_string() || tp->as_string("tool_choice.type") != "function")
                    bad("tool_choice.type", "'tool_choice.type' must be \"function\"");
            }
            const json::Value *fn = field(*v, "function");
            if (!fn || !fn->is_object() || !field(*fn, "name") || !field(*fn, "name")->is_string()) {
                bad("tool_choice", "named 'tool_choice' needs a 'function' object with a 'name' string");
            }
            tc_mode = TcMode::Named;
            tc_name = field(*fn, "name")->as_string("tool_choice.function.name");
            if (tc_name.empty()) bad("tool_choice.function.name", "'tool_choice.function.name' must be non-empty");
        } else {
            bad("tool_choice", "'tool_choice' must be a string or object");
        }
    }
    if (const json::Value *v = field(body, "tools")) {
        check_tools(*v);
        if (tc_mode == TcMode::None) {
            // "none": model will not call any tool: tools array is omitted
        } else if (tc_mode == TcMode::Auto || tc_mode == TcMode::Required) {
            if (!v->as_array("tools").empty()) {
                r.tools = *v;
                if (tc_mode == TcMode::Required) {
                    r.tool_choice_required = true;
                    if (v->as_array("tools").size() == 1) {
                        const json::Value *fn = field(v->as_array("tools")[0], "function");
                        if (fn && field(*fn, "name")) r.tool_choice_name = field(*fn, "name")->as_string("");
                    }
                }
            }
        } else {
            json::Value filtered = json::Value::array();
            for (const json::Value &t : v->as_array("tools")) {
                const json::Value *fn = field(t, "function");
                if (fn && fn->is_object() && field(*fn, "name") && field(*fn, "name")->as_string("") == tc_name) {
                    filtered.push(t);
                }
            }
            if (filtered.as_array("tools").empty()) {
                bad("tool_choice", "named tool '" + tc_name + "' was not found in 'tools'");
            }
            r.tools = std::move(filtered);
            r.tool_choice_required = true;
            r.tool_choice_name = tc_name;
        }
    }
    if ((tc_mode == TcMode::Required || tc_mode == TcMode::Named) &&
        !(r.tools.is_array() && !r.tools.as_array("tools").empty())) {
        bad("tool_choice", "'tool_choice' requires a non-empty 'tools' array");
    }
    // A JSON answer and tool calls exclude each other: the grammar holds the whole answer, so the model couldn't call
    // a tool - refused rather than tools silently dropped.
    if (r.response_format != ChatRequest::ResponseFormat::Text && !r.tools.is_null())
        bad("response_format", "response_format json_object / json_schema together with tools is not supported (the "
                               "answer is either a JSON document or tool calls) - send no tools, or tool_choice \"none\"");
    // Thinking budget: any of four spellings; two that disagree are refused, not silently resolved.
    {
        std::vector<std::pair<std::string, int64_t>> budgets;
        const auto take = [&](const json::Value *v, const std::string &name) {
            if (!v || v->is_null()) return;
            const int64_t b = get_int(*v, name.c_str());
            if (b < 0) bad(name, "'" + name + "' must be >= 0, got " + std::to_string(b));
            budgets.emplace_back(name, b);
        };
        take(field(body, "max_thinking_tokens"), "max_thinking_tokens");
        if (const json::Value *o = field(body, "reasoning"); o && o->is_object()) take(o->find("max_tokens"), "reasoning.max_tokens");
        if (const json::Value *o = field(body, "thinking"); o && o->is_object()) take(o->find("budget_tokens"), "thinking.budget_tokens");
        if (const json::Value *o = field(body, "chat_template_kwargs"); o && o->is_object())
            take(o->find("thinking_budget"), "chat_template_kwargs.thinking_budget");
        for (const auto &[name, b] : budgets)
            if (b != budgets[0].second)
                bad(name, "thinking budgets disagree: '" + budgets[0].first + "' = " + std::to_string(budgets[0].second) +
                              ", '" + name + "' = " + std::to_string(b));
        if (!budgets.empty()) r.thinking_budget = budgets[0].second;
    }
    // Thinking on / off: three spellings clients use (the Anthropic- and vLLM-style ones used to be
    // silently ignored) - chat_template_kwargs.enable_thinking, top-level enable_thinking, thinking.type
    // ("enabled" / "disabled") - plus reasoning_effort "none" (OpenAI's "no reasoning"; Hermes Agent sends it for its
    // auxiliary calls - they used to be refused, its title retry among them). Two that disagree are refused,
    // as for the budgets.
    std::vector<std::pair<std::string, bool>> on_off;
    // Reasoning effort: a level, or "none" = thinking off.
    const auto effort = [&](const json::Value &v, const char *param) {
        const std::string e = get_string(v, param);
        if (e == "none" || ((variant == ChatTemplate::Qwen4 || variant == ChatTemplate::Mistral5) && e == "off"))
            on_off.emplace_back(param, false);
        else r.template_options.reasoning_effort = effort_of(e, param, variant);
    };
    if (const json::Value *v = field(body, "reasoning_effort")) effort(*v, "reasoning_effort");
    if (const json::Value *v = field(body, "enable_thinking"); v && !v->is_null())
        on_off.emplace_back("enable_thinking", get_bool(*v, "enable_thinking"));
    if (const json::Value *o = field(body, "thinking"); o && o->is_object())
        if (const json::Value *t = o->find("type"); t && !t->is_null()) {
            const std::string type = get_string(*t, "thinking.type");
            if (type != "enabled" && type != "disabled")
                bad("thinking.type", "'thinking.type' must be \"enabled\" or \"disabled\", got \"" + type + "\"");
            on_off.emplace_back("thinking.type", type == "enabled");
        }
    if (const json::Value *k = field(body, "chat_template_kwargs")) {
        if (!k->is_object()) bad("chat_template_kwargs", "'chat_template_kwargs' must be an object");
        for (const auto &[key, v] : k->as_object("chat_template_kwargs")) {
            if (v.is_null()) continue;
            if (key == "enable_thinking") on_off.emplace_back("chat_template_kwargs.enable_thinking", get_bool(v, "chat_template_kwargs.enable_thinking"));
            else if (key == "preserve_thinking") r.template_options.preserve_thinking = get_bool(v, "chat_template_kwargs.preserve_thinking");
            else if (key == "thinking_budget") continue;  // read above with the other budget fields
            else if (key == "reasoning_effort") effort(v, "chat_template_kwargs.reasoning_effort");
            else bad("chat_template_kwargs." + key, "chat_template_kwargs '" + key + "' is not supported (enable_thinking, preserve_thinking, reasoning_effort)");
        }
    }
    for (const auto &[name, on] : on_off)
        if (on != on_off[0].second)
            bad(name, "thinking on / off disagree: '" + on_off[0].first + "' says " + (on_off[0].second ? "on" : "off") +
                          ", '" + name + "' says " + (on ? "on" : "off"));
    if (!on_off.empty()) r.template_options.enable_thinking = on_off[0].second;
    if (const json::Value *v = field(body, "model"); v && v->is_string()) r.model = v->as_string("model");
    return r;
}

bool thinking_requested(const ChatRequest &r) {
    return (r.template_options.enable_thinking.has_value() && *r.template_options.enable_thinking) ||
           r.template_options.reasoning_effort.has_value() || r.thinking_budget.has_value();
}

bool thinking_left_out(const ChatRequest &r, int64_t max_tokens) {
    const bool thinking = !(r.template_options.enable_thinking.has_value() && !*r.template_options.enable_thinking);
    return thinking && !thinking_requested(r) && thinking_budget_for(r, max_tokens) == 0;
}

int64_t thinking_budget_for(const ChatRequest &r, int64_t max_tokens) {
    if (r.template_options.enable_thinking.has_value() && !*r.template_options.enable_thinking) return -1;
    if (r.thinking_budget.has_value()) return *r.thinking_budget;
    // The answer room: 1024 tokens by default (halogen 0.11's), but only kExplicitAnswerRoom when the request asked for
    // thinking - then a 600-token cap still thinks (~510) and answers (~90, the ~25-token stop text included).
    const int64_t floor = thinking_requested(r) ? kExplicitAnswerRoom : 1024;
    const int64_t room = std::max<int64_t>(floor, max_tokens * 15 / 100);
    return std::max<int64_t>(0, max_tokens - room);
}

int64_t clamp_max_tokens(const std::optional<int64_t> &asked, int64_t prompt_tokens, int64_t capacity, bool &clamped) {
    const int64_t room = capacity - prompt_tokens;
    if (room < 1)
        throw ApiError(400, "the prompt is " + std::to_string(prompt_tokens) + " tokens; the context holds " +
                                std::to_string(capacity) + " (prompt + at least 1 generated token)",
                       "messages", "context_length_exceeded");
    clamped = !asked.has_value() || *asked > room;
    return asked.has_value() ? std::min(*asked, room) : room;
}

json::Value usage_json(const GenerationResult &r) {
    json::Value u = json::Value::object();
    u.set("prompt_tokens", json::Value::integer(r.prompt_tokens));
    u.set("completion_tokens", json::Value::integer(r.completion_tokens));
    u.set("total_tokens", json::Value::integer(r.prompt_tokens + r.completion_tokens));
    json::Value pd = json::Value::object();
    pd.set("cached_tokens", json::Value::integer(r.cached_tokens));
    u.set("prompt_tokens_details", std::move(pd));
    json::Value cd = json::Value::object();
    cd.set("reasoning_tokens", json::Value::integer(r.reasoning_tokens));
    u.set("completion_tokens_details", std::move(cd));
    return u;
}

json::Value timings_json(const GenerationResult &r) {
    json::Value t = json::Value::object();
    const int64_t prefilled = r.prompt_tokens - r.cached_tokens;
    t.set("prompt_n", json::Value::integer(prefilled));
    t.set("prompt_ms", json::Value::number(r.prompt_ms));
    t.set("prompt_per_second", json::Value::number(r.prompt_ms > 0 ? prefilled / (r.prompt_ms / 1e3) : 0.0));
    t.set("predicted_n", json::Value::integer(r.completion_tokens));
    t.set("predicted_ms", json::Value::number(r.decode_ms));
    t.set("predicted_per_second",
          json::Value::number(r.decode_ms > 0 && r.completion_tokens > 1 ? (r.completion_tokens - 1) / (r.decode_ms / 1e3) : 0.0));
    t.set("cache_n", json::Value::integer(r.cached_tokens));
    t.set("queue_ms", json::Value::number(r.queue_ms));
    return t;
}

json::Value tool_call_start_delta(const ToolCallOut &c, int index) {
    json::Value fn = json::Value::object();
    fn.set("name", json::Value::string(c.name));
    fn.set("arguments", json::Value::string(""));
    json::Value tc = json::Value::object();
    tc.set("index", json::Value::integer(index));
    tc.set("id", json::Value::string(c.id));
    tc.set("type", json::Value::string("function"));
    tc.set("function", std::move(fn));
    return tc;
}

json::Value tool_call_args_delta(const std::string &piece, int index) {
    json::Value fn = json::Value::object();
    fn.set("arguments", json::Value::string(piece));
    json::Value tc = json::Value::object();
    tc.set("index", json::Value::integer(index));
    tc.set("function", std::move(fn));
    return tc;
}

json::Value tool_call_delta(const ToolCallOut &c, int index) {
    json::Value fn = json::Value::object();
    fn.set("name", json::Value::string(c.name));
    fn.set("arguments", json::Value::string(c.arguments.dump()));
    json::Value tc = json::Value::object();
    tc.set("index", json::Value::integer(index));
    tc.set("id", json::Value::string(c.id));
    tc.set("type", json::Value::string("function"));
    tc.set("function", std::move(fn));
    return tc;
}

namespace {
json::Value envelope(const ResponseMeta &m, const char *object) {
    json::Value b = json::Value::object();
    b.set("id", json::Value::string(m.id));
    b.set("object", json::Value::string(object));
    b.set("created", json::Value::integer(m.created));
    b.set("model", json::Value::string(m.model));
    if (!m.system_fingerprint.empty()) b.set("system_fingerprint", json::Value::string(m.system_fingerprint));
    return b;
}
json::Value faf_ext(const GenerationResult &r, bool clamped, const std::string &thinking) {
    json::Value s = json::Value::object();
    s.set("max_tokens_clamped", json::Value::boolean(clamped));
    if (r.dropped_partial_call) s.set("dropped_partial_tool_call", json::Value::boolean(true));
    if (r.ends_on_written_call) s.set("written_tool_call", json::Value::boolean(true));
    if (r.cut_tail != TailRule::Finished) {
        s.set("cut_tail", json::Value::string(tail_rule_name(r.cut_tail)));
        if (r.cut_tail_certain) s.set("cut_tail_certain", json::Value::boolean(true));
    }
    if (r.malformed_tool_calls > 0) s.set("malformed_tool_calls", json::Value::integer(r.malformed_tool_calls));
    s.set("thinking_budget_hit", json::Value::boolean(r.thinking_budget_hit));
    if (r.think_nudges > 0) s.set("think_nudges", json::Value::integer(r.think_nudges));
    if (r.think_end_blocked > 0) s.set("think_end_blocked", json::Value::integer(r.think_end_blocked));
    if (r.text_end_blocked > 0) s.set("text_end_blocked", json::Value::integer(r.text_end_blocked));
    if (r.think_closed_for_call > 0) s.set("think_closed_for_call", json::Value::integer(r.think_closed_for_call));
    if (!thinking.empty()) s.set("thinking", json::Value::string(thinking));
    if (thinking == "skipped")
        s.set("thinking_skipped_reason",
              json::Value::string("max_tokens <= 1024 leaves no room to think; ask for thinking (enable_thinking / "
                                  "thinking.type / reasoning_effort) or a budget to keep it"));
    if (r.mtp_drafted_tokens > 0 || r.mtp_draft_calls > 0) {
        s.set("mtp_drafted_tokens", json::Value::integer(r.mtp_drafted_tokens));
        s.set("mtp_accepted_tokens", json::Value::integer(r.mtp_accepted_tokens));
        s.set("mtp_acceptance_rate", json::Value::number(r.mtp_drafted_tokens > 0 ? 100.0 * (double)r.mtp_accepted_tokens / (double)r.mtp_drafted_tokens : 0.0));
        s.set("mtp_draft_calls", json::Value::integer(r.mtp_draft_calls));
        s.set("suffix_rounds", json::Value::integer(r.suffix_rounds));
        s.set("suffix_drafted_tokens", json::Value::integer(r.suffix_drafted_tokens));
        s.set("suffix_accepted_tokens", json::Value::integer(r.suffix_accepted_tokens));
        s.set("suffix_line_rounds", json::Value::integer(r.suffix_line_rounds));
        s.set("mtp_draft_ms", json::Value::number(r.mtp_draft_ms));
        s.set("mtp_avg_draft_ms", json::Value::number(r.mtp_draft_calls > 0 ? r.mtp_draft_ms / (double)r.mtp_draft_calls : 0.0));
    }
    return s;
}
}  // namespace

CompletionRequest parse_completion_request(const json::Value &body, const SamplingParams &defaults) {
    if (!body.is_object()) bad("", std::string("the request body must be a JSON object, got ") + json::type_name(body.type()));
    CompletionRequest r;
    r.sampling = defaults;
    const json::Value *p = field(body, "prompt");
    if (!p) bad("prompt", "'prompt' is required");
    const auto parse_int_arr = [](const std::vector<json::Value> &arr, const char *where) {
        if (arr.empty()) bad(where, "'prompt' token array must not be empty");
        std::vector<int32_t> ids;
        ids.reserve(arr.size());
        for (const json::Value &el : arr) {
            const int64_t id = get_int(el, where);
            if (id < 0 || id > INT32_MAX) bad(where, "'prompt' token id out of range");
            ids.push_back((int32_t)id);
        }
        return ids;
    };
    if (p->is_string()) {
        const std::string &s = p->as_string("prompt");
        if (s.empty()) bad("prompt", "'prompt' must not be empty");
        r.prompts.push_back(CompletionPrompt{s, {}, false});
    } else if (p->is_array()) {
        const auto &arr = p->as_array("prompt");
        if (arr.empty()) bad("prompt", "'prompt' must not be empty");
        if (arr[0].is_int() || arr[0].is_number()) {
            r.prompts.push_back(CompletionPrompt{{}, parse_int_arr(arr, "prompt"), true});
        } else if (arr[0].is_string()) {
            if (arr.size() > 16) bad("prompt", "at most 16 batched prompts");
            for (const json::Value &el : arr) {
                const std::string &s = get_string(el, "prompt");
                if (s.empty()) bad("prompt", "'prompt' items must not be empty");
                r.prompts.push_back(CompletionPrompt{s, {}, false});
            }
        } else if (arr[0].is_array()) {
            if (arr.size() > 16) bad("prompt", "at most 16 batched prompts");
            for (const json::Value &el : arr) {
                if (!el.is_array()) bad("prompt", "batched token-id 'prompt' elements must all be arrays");
                r.prompts.push_back(CompletionPrompt{{}, parse_int_arr(el.as_array("prompt"), "prompt"), true});
            }
        } else {
            bad("prompt", "'prompt' must be a string, token-id array, or batch of strings/token-id arrays");
        }
    } else {
        bad("prompt", "'prompt' must be a string or an array");
    }
    if (const json::Value *v = field(body, "model"); v && v->is_string()) r.model = v->as_string("model");
    parse_common(body, r, /*legacy_completions=*/true);
    if (const json::Value *v = field(body, "echo")) r.echo = get_bool(*v, "echo");
    r.best_of = r.n;
    if (const json::Value *v = field(body, "best_of")) {
        const int64_t bo = get_int(*v, "best_of");
        if (bo < 1 || bo > 16) bad("best_of", "'best_of' must be in [1, 16]");
        if (bo < r.n) bad("best_of", "'best_of' must be >= 'n'");
        if (r.stream && bo > r.n) bad("best_of", "'best_of' > 'n' is not supported with stream=true");
        r.best_of = (int)bo;
    }
    if (r.prompts.size() * (size_t)std::max(r.n, r.best_of) > 32)
        bad("n", "total choices (prompts * max(n, best_of)) must be <= 32");
    if (const json::Value *v = field(body, "suffix")) {
        r.suffix = get_string(*v, "suffix");
        if (!r.suffix.empty()) {
            for (const auto &pr : r.prompts)
                if (pr.is_tokens) bad("suffix", "'suffix' cannot be combined with token-id prompts");
        }
    }
    return r;
}

namespace {
double finite_lp(float v) { return std::isfinite(v) ? (double)v : -1e30; }

int64_t utf8_codepoints(const std::string &s) {
    int64_t n = 0;
    for (uint8_t c : s)
        if ((c & 0xC0) != 0x80) ++n;
    return n;
}

json::Value bytes_array(const std::string &s) {
    json::Value a = json::Value::array();
    for (uint8_t b : s) a.push(json::Value::integer(b));
    return a;
}
}  // namespace

json::Value chat_logprobs_json(const std::vector<TokenLogprob> &lps, const Tokenizer &tok) {
    json::Value content = json::Value::array();
    for (const TokenLogprob &lp : lps) {
        const std::string raw = tok.decode({lp.id});
        json::Value item = json::Value::object();
        item.set("token", json::Value::string(unicode::replace_invalid_utf8(raw)));
        item.set("logprob", json::Value::number(finite_lp(lp.logprob)));
        item.set("bytes", bytes_array(raw));
        json::Value tops = json::Value::array();
        for (const TokenLogprobEntry &t : lp.top) {
            const std::string traw = tok.decode({t.id});
            json::Value ti = json::Value::object();
            ti.set("token", json::Value::string(unicode::replace_invalid_utf8(traw)));
            ti.set("logprob", json::Value::number(finite_lp(t.logprob)));
            ti.set("bytes", bytes_array(traw));
            tops.push(std::move(ti));
        }
        item.set("top_logprobs", std::move(tops));
        content.push(std::move(item));
    }
    json::Value out = json::Value::object();
    out.set("content", std::move(content));
    out.set("refusal", json::Value());
    return out;
}

json::Value text_logprobs_json(const std::vector<TokenLogprob> &lps, const Tokenizer &tok, int64_t &text_offset) {
    json::Value tokens = json::Value::array();
    json::Value token_lps = json::Value::array();
    json::Value top_lps = json::Value::array();
    json::Value offsets = json::Value::array();
    for (const TokenLogprob &lp : lps) {
        const std::string raw = tok.decode({lp.id});
        const std::string safe = unicode::replace_invalid_utf8(raw);
        tokens.push(json::Value::string(safe));
        token_lps.push(json::Value::number(finite_lp(lp.logprob)));
        offsets.push(json::Value::integer(text_offset));
        text_offset += utf8_codepoints(safe);
        json::Value top_map = json::Value::object();
        for (const TokenLogprobEntry &t : lp.top) {
            const std::string key = unicode::replace_invalid_utf8(tok.decode({t.id}));
            if (!top_map.find(key)) top_map.set(key, json::Value::number(finite_lp(t.logprob)));
        }
        top_lps.push(std::move(top_map));
    }
    json::Value out = json::Value::object();
    out.set("tokens", std::move(tokens));
    out.set("token_logprobs", std::move(token_lps));
    out.set("top_logprobs", std::move(top_lps));
    out.set("text_offset", std::move(offsets));
    return out;
}

std::string chunk_body(const ResponseMeta &m, const json::Value &delta, const char *finish_reason, int index,
                       const json::Value *logprobs) {
    json::Value b = envelope(m, "chat.completion.chunk");
    json::Value choice = json::Value::object();
    choice.set("index", json::Value::integer(index));
    choice.set("delta", delta);
    choice.set("logprobs", logprobs ? *logprobs : json::Value());
    choice.set("finish_reason", finish_reason ? json::Value::string(finish_reason) : json::Value());
    json::Value choices = json::Value::array();
    choices.push(std::move(choice));
    b.set("choices", std::move(choices));
    return b.dump();
}

namespace {
std::string usage_chunk_impl(const ResponseMeta &m, const GenerationResult &r, bool clamped, const char *obj) {
    json::Value b = envelope(m, obj);
    b.set("choices", json::Value::array());
    b.set("usage", usage_json(r));
    b.set("timings", timings_json(r));
    b.set("strix", faf_ext(r, clamped, m.thinking));
    return b.dump();
}
}  // namespace

std::string usage_chunk_body(const ResponseMeta &m, const GenerationResult &r, bool clamped) {
    return usage_chunk_impl(m, r, clamped, "chat.completion.chunk");
}

std::string completion_body_multi(const ResponseMeta &m, const std::vector<ChatChoiceResult> &choices_in,
                                  const GenerationResult &r, bool clamped, bool has_logprobs,
                                  const Tokenizer *tok) {
    json::Value b = envelope(m, "chat.completion");
    json::Value choices = json::Value::array();
    for (size_t i = 0; i < choices_in.size(); ++i) {
        const ChatChoiceResult &c = choices_in[i];
        json::Value msg = json::Value::object();
        msg.set("role", json::Value::string("assistant"));
        msg.set("content", c.content.empty() && !c.calls.empty() ? json::Value() : json::Value::string(c.content));
        if (!c.reasoning.empty()) msg.set("reasoning_content", json::Value::string(c.reasoning));
        if (!c.calls.empty()) {
            json::Value tcs = json::Value::array();
            for (size_t k = 0; k < c.calls.size(); ++k) tcs.push(tool_call_delta(c.calls[k], (int)k));
            msg.set("tool_calls", std::move(tcs));
        }
        json::Value choice = json::Value::object();
        choice.set("index", json::Value::integer((int64_t)i));
        choice.set("message", std::move(msg));
        choice.set("logprobs", has_logprobs && tok ? chat_logprobs_json(c.logprobs, *tok) : json::Value());
        choice.set("finish_reason", json::Value::string(c.finish_reason.empty() ? r.finish_reason : c.finish_reason));
        choices.push(std::move(choice));
    }
    b.set("choices", std::move(choices));
    b.set("usage", usage_json(r));
    b.set("timings", timings_json(r));
    b.set("strix", faf_ext(r, clamped, m.thinking));
    return b.dump();
}

namespace {
json::Value text_choice(const std::string &text, const json::Value &finish_reason, int index = 0,
                        const json::Value *logprobs = nullptr) {
    json::Value c = json::Value::object();
    c.set("index", json::Value::integer(index));
    c.set("text", json::Value::string(text));
    c.set("logprobs", logprobs ? *logprobs : json::Value());
    c.set("finish_reason", finish_reason);
    return c;
}
}  // namespace

std::string text_completion_body_multi(const ResponseMeta &m, const std::vector<TextChoiceResult> &choices_in,
                                       const GenerationResult &r, bool clamped, bool has_logprobs,
                                       const Tokenizer *tok) {
    json::Value b = envelope(m, "text_completion");
    json::Value choices = json::Value::array();
    for (size_t i = 0; i < choices_in.size(); ++i) {
        const TextChoiceResult &c = choices_in[i];
        json::Value lp;
        bool has_lp = false;
        if (has_logprobs && tok) {
            int64_t off = c.initial_offset;
            lp = text_logprobs_json(c.logprobs, *tok, off);
            has_lp = true;
        }
        choices.push(text_choice(c.text, json::Value::string(c.finish_reason.empty() ? r.finish_reason : c.finish_reason),
                                 (int)i, has_lp ? &lp : nullptr));
    }
    b.set("choices", std::move(choices));
    b.set("usage", usage_json(r));
    b.set("timings", timings_json(r));
    b.set("strix", faf_ext(r, clamped, m.thinking));
    return b.dump();
}

std::string text_chunk_body(const ResponseMeta &m, const std::string &text, const char *finish_reason, int index,
                            const json::Value *logprobs) {
    json::Value b = envelope(m, "text_completion");
    json::Value choices = json::Value::array();
    choices.push(text_choice(text, finish_reason ? json::Value::string(finish_reason) : json::Value(), index, logprobs));
    b.set("choices", std::move(choices));
    return b.dump();
}

std::string text_usage_chunk_body(const ResponseMeta &m, const GenerationResult &r, bool clamped) {
    return usage_chunk_impl(m, r, clamped, "text_completion");
}

std::string prompt_progress_chunk_body(const ResponseMeta &m, bool legacy_completions, const PrefillProgress &p) {
    json::Value b = envelope(m, legacy_completions ? "text_completion" : "chat.completion.chunk");
    json::Value choices = json::Value::array();
    if (legacy_completions) {
        choices.push(text_choice("", json::Value()));
    } else {
        json::Value choice = json::Value::object();
        choice.set("index", json::Value::integer(0));
        choice.set("delta", json::Value::object());
        choice.set("finish_reason", json::Value());
        choices.push(std::move(choice));
    }
    b.set("choices", std::move(choices));
    json::Value pp = json::Value::object();
    pp.set("total", json::Value::integer(p.total));
    pp.set("cache", json::Value::integer(p.cached));
    pp.set("processed", json::Value::integer(p.processed));
    pp.set("time_ms", json::Value::integer((int64_t)p.ms));
    b.set("prompt_progress", std::move(pp));
    return b.dump();
}

}  // namespace faf
