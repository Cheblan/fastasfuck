#include "serve/anthropic_api.hpp"

#include "serve/openai.hpp"

#include <cstdio>

namespace strix {

namespace {

[[noreturn]] void bad(const std::string &param, const std::string &msg) { throw ApiError(400, msg, param); }

// A field that is there and not null.
const json::Value *field(const json::Value &o, const char *name) {
    const json::Value *v = o.is_object() ? o.find(name) : nullptr;
    return v && !v->is_null() ? v : nullptr;
}
const std::string &get_string(const json::Value &v, const std::string &path) {
    if (!v.is_string()) bad(path, "'" + path + "' must be a string, got " + json::type_name(v.type()));
    return v.as_string(path);
}
// o.name, required and a string; path names o ("" at the top level).
const std::string &string_field(const json::Value &o, const char *name, const std::string &path) {
    const std::string p = path.empty() ? std::string(name) : path + "." + name;
    const json::Value *v = field(o, name);
    if (!v) bad(p, "'" + p + "' is required");
    return get_string(*v, p);
}
// A content block's type: the block must be an object that has one.
const std::string &block_type(const json::Value &b, const std::string &path) {
    if (!b.is_object()) bad(path, "'" + path + "' must be an object, got " + json::type_name(b.type()));
    return string_field(b, "type", path);
}

json::Value text_part(std::string text) {
    json::Value p = json::Value::object();
    p.set("type", json::Value::string("text"));
    p.set("text", json::Value::string(std::move(text)));
    return p;
}

json::Value message(const char *role, json::Value content) {
    json::Value m = json::Value::object();
    m.set("role", json::Value::string(role));
    m.set("content", std::move(content));
    return m;
}

// A user-side block that renders as content: text (cache_control / citations dropped), a base64 image as the chat
// image_url part with its data: URL (a url / file source is refused: the server fetches nothing), a plain-text
// document as its text.
json::Value user_part(const json::Value &b, const std::string &type, const std::string &path) {
    if (type == "text") return text_part(string_field(b, "text", path));
    if (type != "image" && type != "document")
        bad(path + ".type", "content block type '" + type + "' is not supported (text, image, document, tool_result)");
    const json::Value *src = field(b, "source");
    if (!src || !src->is_object()) bad(path + ".source", "'" + path + ".source' must be an object");
    const std::string sp = path + ".source";
    const std::string &kind = string_field(*src, "type", sp);
    if (type == "document") {
        if (kind != "text")
            bad(sp + ".type", "document source type '" + kind + "' is not supported (text only)");
        return text_part(string_field(*src, "data", sp));
    }
    if (kind != "base64")
        bad(sp + ".type", "image source type '" + kind + "' is not supported (base64 only: the server fetches nothing)");
    json::Value url = json::Value::object();
    url.set("url", json::Value::string("data:" + string_field(*src, "media_type", sp) + ";base64," +
                                       string_field(*src, "data", sp)));
    json::Value p = json::Value::object();
    p.set("type", json::Value::string("image_url"));
    p.set("image_url", std::move(url));
    return p;
}

// Parts as chat content: text only joins into a plain string (what the template makes of text parts; a tool message
// must have one - collect_suffix_lookup_tokens reads only string tool content), the parts themselves when an image
// is among them.
json::Value chat_content(std::vector<json::Value> parts) {
    std::string text;
    for (const json::Value &p : parts) {
        if (p.find("image_url")) {
            json::Value out = json::Value::array();
            for (json::Value &q : parts) out.push(std::move(q));
            return out;
        }
        text += p.find("text")->as_string("text");
    }
    return json::Value::string(std::move(text));
}

// A tool_result block as the chat tool message (is_error ignored: the clients word the failure in the content).
json::Value tool_message(const json::Value &b, const std::string &path) {
    json::Value m = json::Value::object();
    m.set("role", json::Value::string("tool"));
    const json::Value *id = field(b, "tool_use_id");
    m.set("tool_call_id", json::Value::string(id ? get_string(*id, path + ".tool_use_id") : std::string()));
    std::vector<json::Value> parts;
    if (const json::Value *c = field(b, "content")) {
        if (c->is_string()) {
            parts.push_back(text_part(c->as_string(path + ".content")));
        } else if (c->is_array()) {
            const auto &blocks = c->as_array(path + ".content");
            for (size_t k = 0; k < blocks.size(); ++k) {
                const std::string bp = path + ".content[" + std::to_string(k) + "]";
                parts.push_back(user_part(blocks[k], block_type(blocks[k], bp), bp));
            }
        } else {
            bad(path + ".content", "'" + path + ".content' must be a string or an array of blocks");
        }
    }
    m.set("content", chat_content(std::move(parts)));
    return m;
}

// Consecutive messages of one role merged into one turn, as Anthropic does.
struct Turn {
    std::string role;  // user | assistant
    std::vector<json::Value> tool_results, parts;  // parts: user text / images, assistant text
    std::string reasoning;
    json::Value calls = json::Value::array();
    bool joined = false;  // a later message merged in: a blank line goes between its text and the turn's
};

void add_part(Turn &t, json::Value part) {
    if (t.joined && !t.parts.empty()) t.parts.push_back(text_part("\n\n"));
    t.joined = false;
    t.parts.push_back(std::move(part));
}

// Text parts only, all white space (opencode sends such a text block after tool results): no user message for them.
bool blank(const std::vector<json::Value> &parts) {
    for (const json::Value &p : parts) {
        const json::Value *text = field(p, "text");
        if (!text || text->as_string("text").find_first_not_of(" \t\r\n") != std::string::npos) return false;
    }
    return true;
}

// The turn's chat messages: a user turn's tool results first (each its own tool message, in order), then its text.
void flush(Turn &t, json::Value &messages) {
    if (t.role == "user") {
        for (json::Value &m : t.tool_results) messages.push(std::move(m));
        if (!blank(t.parts)) messages.push(message("user", chat_content(std::move(t.parts))));
    } else if (t.role == "assistant") {
        json::Value m = message("assistant", chat_content(std::move(t.parts)));
        if (!t.reasoning.empty()) m.set("reasoning_content", json::Value::string(t.reasoning));
        if (!t.calls.as_array("tool_calls").empty()) m.set("tool_calls", std::move(t.calls));
        messages.push(std::move(m));
    }
}

void add_block(Turn &t, const std::string &role, const json::Value &b, const std::string &path) {
    const std::string &type = block_type(b, path);
    if (role == "system") {  // a system turn mid-conversation: its text becomes the user's
        if (type != "text") bad(path + ".type", "a system message holds text blocks only, got '" + type + "'");
        add_part(t, text_part(string_field(b, "text", path)));
    } else if (role == "user") {
        if (type == "tool_result") t.tool_results.push_back(tool_message(b, path));
        else add_part(t, user_part(b, type, path));
    } else if (type == "text") {
        add_part(t, text_part(string_field(b, "text", path)));
    } else if (type == "thinking") {
        const std::string &text = string_field(b, "thinking", path);
        if (!t.reasoning.empty() && !text.empty()) t.reasoning += "\n\n";
        t.reasoning += text;
    } else if (type == "tool_use") {
        const json::Value *input = field(b, "input");
        if (input && !input->is_object()) bad(path + ".input", "'" + path + ".input' must be an object");
        json::Value fn = json::Value::object();
        fn.set("name", json::Value::string(string_field(b, "name", path)));
        fn.set("arguments", input ? *input : json::Value::object());
        json::Value call = json::Value::object();
        call.set("id", json::Value::string(string_field(b, "id", path)));
        call.set("type", json::Value::string("function"));
        call.set("function", std::move(fn));
        t.calls.push(std::move(call));
    } else if (type != "redacted_thinking") {  // redacted thinking: nothing the template can render
        bad(path + ".type",
            "assistant content block type '" + type + "' is not supported (text, thinking, redacted_thinking, tool_use)");
    }
}

json::Value translate_messages(const json::Value &body) {
    json::Value out = json::Value::array();
    if (const json::Value *s = field(body, "system")) {
        std::string text;
        if (s->is_string()) {
            text = s->as_string("system");
        } else if (s->is_array()) {
            const auto &blocks = s->as_array("system");
            for (size_t k = 0; k < blocks.size(); ++k) {
                const std::string bp = "system[" + std::to_string(k) + "]";
                if (block_type(blocks[k], bp) != "text") bad(bp + ".type", "'" + bp + ".type' must be \"text\"");
                const std::string &part = string_field(blocks[k], "text", bp);
                if (!text.empty() && !part.empty()) text += "\n\n";
                text += part;
            }
        } else {
            bad("system", "'system' must be a string or an array of text blocks");
        }
        out.push(message("system", json::Value::string(std::move(text))));
    }
    const json::Value *msgs = field(body, "messages");
    if (!msgs || !msgs->is_array() || msgs->as_array("messages").empty())
        bad("messages", "'messages' must be a non-empty array");
    const auto &ms = msgs->as_array("messages");
    Turn turn;
    for (size_t k = 0; k < ms.size(); ++k) {
        const std::string mp = "messages[" + std::to_string(k) + "]";
        if (!ms[k].is_object()) bad(mp, "'" + mp + "' must be an object");
        const std::string &role = string_field(ms[k], "role", mp);
        if (role != "user" && role != "assistant" && role != "system")
            bad(mp + ".role", "'" + mp + ".role' must be \"user\" or \"assistant\", got \"" + role + "\"");
        const std::string turn_role = role == "assistant" ? "assistant" : "user";
        if (turn.role != turn_role) {
            flush(turn, out);
            turn = Turn{};
            turn.role = turn_role;
        } else {
            turn.joined = true;
        }
        const json::Value *c = field(ms[k], "content");
        if (c && c->is_string()) {
            add_part(turn, text_part(c->as_string(mp + ".content")));
        } else if (c && c->is_array()) {
            const auto &blocks = c->as_array(mp + ".content");
            for (size_t j = 0; j < blocks.size(); ++j)
                add_block(turn, role, blocks[j], mp + ".content[" + std::to_string(j) + "]");
        } else {
            bad(mp + ".content", "'" + mp + ".content' must be a string or an array of content blocks");
        }
    }
    flush(turn, out);
    // A final assistant turn asks to continue it; render_chat has no continue-final-message. Checked on what was
    // emitted: a last user turn that translates to nothing (no blocks, or white space only) leaves the one before last.
    const auto &chat = out.as_array("messages");
    const std::string last = chat.empty() ? std::string() : field(chat.back(), "role")->as_string("role");
    if (last == "assistant")
        bad("messages", "assistant prefill is not supported: the conversation must end with a user message");
    if (last != "user" && last != "tool") bad("messages", "'messages' holds no user content");
    return out;
}

json::Value translate_tools(const json::Value &v) {
    if (!v.is_array()) bad("tools", "'tools' must be an array");
    json::Value tools = json::Value::array();
    const auto &ts = v.as_array("tools");
    for (size_t k = 0; k < ts.size(); ++k) {
        const std::string tp = "tools[" + std::to_string(k) + "]";
        const json::Value &t = ts[k];
        if (!t.is_object()) bad(tp, "'" + tp + "' must be an object");
        if (const json::Value *type = field(t, "type"); type && !(type->is_string() && type->as_string("type") == "custom"))
            bad(tp + ".type", "tool type '" + (type->is_string() ? type->as_string("type") : json::type_name(type->type())) +
                                  "' is not supported (custom tools only: name, description, input_schema)");
        // An OpenAI client's tool, key for key: the template prints the tools as sent (dump_python).
        json::Value fn = json::Value::object();
        fn.set("name", json::Value::string(string_field(t, "name", tp)));
        if (const json::Value *d = field(t, "description"))
            fn.set("description", json::Value::string(get_string(*d, tp + ".description")));
        if (const json::Value *s = field(t, "input_schema")) fn.set("parameters", *s);
        json::Value tool = json::Value::object();
        tool.set("type", json::Value::string("function"));
        tool.set("function", std::move(fn));
        tools.push(std::move(tool));
    }
    return tools;
}

const char *error_type(int status) {
    switch (status) {
    case 400: return "invalid_request_error";
    case 401: return "authentication_error";
    case 403: return "permission_error";
    case 404: return "not_found_error";
    case 413: return "request_too_large";
    case 429: return "rate_limit_error";
    case 503:
    case 529: return "overloaded_error";
    default: return status >= 500 ? "api_error" : "invalid_request_error";
    }
}

// An opaque signature for the thinking blocks: the clients keep a thinking block (and send it back next turn) only
// with one; nothing here ever checks it.
constexpr const char *kThinkingSignature = "fastasfuck-unsigned";

std::string tool_id(const std::string &call_id) {
    return "toolu_" + (call_id.rfind("call_", 0) == 0 ? call_id.substr(5) : call_id);
}

json::Value typed(const char *type) {
    json::Value v = json::Value::object();
    v.set("type", json::Value::string(type));
    return v;
}

json::Value thinking_block(const std::string &text) {
    json::Value b = typed("thinking");
    b.set("thinking", json::Value::string(text));
    b.set("signature", json::Value::string(text.empty() ? "" : kThinkingSignature));
    return b;
}
json::Value text_block(const std::string &text) {
    json::Value b = typed("text");
    b.set("text", json::Value::string(text));
    return b;
}
json::Value tool_use_block(const ToolCallOut &c, json::Value input) {
    json::Value b = typed("tool_use");
    b.set("id", json::Value::string(tool_id(c.id)));
    b.set("name", json::Value::string(c.name));
    b.set("input", std::move(input));
    return b;
}

json::Value message_json(const std::string &id, const std::string &model, json::Value content, json::Value stop_reason,
                         json::Value stop_sequence, json::Value usage) {
    json::Value m = json::Value::object();
    m.set("id", json::Value::string(id));
    m.set("type", json::Value::string("message"));
    m.set("role", json::Value::string("assistant"));
    m.set("model", json::Value::string(model));
    m.set("content", std::move(content));
    m.set("stop_reason", std::move(stop_reason));
    m.set("stop_sequence", std::move(stop_sequence));
    m.set("usage", std::move(usage));
    return m;
}

std::string frame(const json::Value &event) {
    return "event: " + event.find("type")->as_string("type") + "\ndata: " + event.dump() + "\n\n";
}

}  // namespace

json::Value anthropic_to_chat(const json::Value &body, bool count_tokens) {
    if (!body.is_object()) bad("", std::string("the request body must be a JSON object, got ") + json::type_name(body.type()));
    json::Value out = json::Value::object();
    out.set("model", json::Value::string(string_field(body, "model", "")));
    if (!count_tokens) {
        const json::Value *mt = field(body, "max_tokens");
        if (!mt) bad("max_tokens", "'max_tokens' is required");
        out.set("max_tokens", *mt);
    }
    out.set("messages", translate_messages(body));
    if (const json::Value *v = field(body, "tools")) out.set("tools", translate_tools(*v));
    if (const json::Value *v = field(body, "tool_choice")) {
        if (!v->is_object()) bad("tool_choice", "'tool_choice' must be an object");
        const std::string type = string_field(*v, "type", "tool_choice");
        if (type == "auto" || type == "none") {
            out.set("tool_choice", json::Value::string(type));
        } else if (type == "any") {
            out.set("tool_choice", json::Value::string("required"));
        } else if (type == "tool") {
            json::Value fn = json::Value::object();
            fn.set("name", json::Value::string(string_field(*v, "name", "tool_choice")));
            json::Value tc = json::Value::object();
            tc.set("type", json::Value::string("function"));
            tc.set("function", std::move(fn));
            out.set("tool_choice", std::move(tc));
        } else {
            bad("tool_choice.type", "'tool_choice.type' must be \"auto\", \"any\", \"tool\" or \"none\", got \"" + type + "\"");
        }
        if (const json::Value *p = field(*v, "disable_parallel_tool_use")) {
            if (!p->is_bool()) bad("tool_choice.disable_parallel_tool_use", "'tool_choice.disable_parallel_tool_use' must be a boolean");
            if (p->as_bool("tool_choice.disable_parallel_tool_use")) out.set("parallel_tool_calls", json::Value::boolean(false));
        }
    }
    // Thinking: enabled with its budget; adaptive / between_tools leave the budget to the server (the answer room);
    // absent: the server's default (config thinking).
    if (const json::Value *v = field(body, "thinking")) {
        if (!v->is_object()) bad("thinking", "'thinking' must be an object");
        const std::string type = string_field(*v, "type", "thinking");
        json::Value t = json::Value::object();
        if (type == "enabled" || type == "adaptive" || type == "between_tools") {
            t.set("type", json::Value::string("enabled"));
            if (const json::Value *b = field(*v, "budget_tokens"); b && type == "enabled") t.set("budget_tokens", *b);
        } else if (type == "disabled") {
            t.set("type", json::Value::string("disabled"));
        } else {
            bad("thinking.type", "'thinking.type' must be \"enabled\", \"adaptive\", \"between_tools\" or \"disabled\", got \"" +
                                     type + "\"");
        }
        out.set("thinking", std::move(t));
    }
    if (const json::Value *v = field(body, "output_config")) {
        if (!v->is_object()) bad("output_config", "'output_config' must be an object");
        if (const json::Value *e = field(*v, "effort")) {
            const std::string effort = get_string(*e, "output_config.effort");
            if (effort != "low" && effort != "medium" && effort != "high" && effort != "xhigh" && effort != "max")
                bad("output_config.effort", "'output_config.effort' must be low, medium, high, xhigh or max, got '" + effort + "'");
            out.set("reasoning_effort", json::Value::string(effort == "max" ? "xhigh" : effort));
        }
        if (const json::Value *f = field(*v, "format")) {
            const std::string type = block_type(*f, "output_config.format");
            if (type != "json_schema")
                bad("output_config.format.type", "output_config.format type '" + type + "' is not supported (json_schema)");
            const json::Value *schema = field(*f, "schema");
            if (!schema) bad("output_config.format.schema", "'output_config.format.schema' is required");
            json::Value js = json::Value::object();
            js.set("name", json::Value::string("output"));
            js.set("schema", *schema);
            json::Value rf = json::Value::object();
            rf.set("type", json::Value::string("json_schema"));
            rf.set("json_schema", std::move(js));
            out.set("response_format", std::move(rf));
        }
    }
    for (const char *name : {"temperature", "top_p", "top_k", "stream"})
        if (const json::Value *v = field(body, name)) out.set(name, *v);
    if (const json::Value *v = field(body, "stop_sequences")) {
        if (!v->is_array()) bad("stop_sequences", "'stop_sequences' must be an array of strings");
        out.set("stop", *v);
    }
    return out;
}

std::string anthropic_error_body(int status, const std::string &message) {
    std::string text = message;
    long long prompt = 0, context = 0;
    // clamp_max_tokens' words: the prompt alone fills the context, whose last token must stay free for the answer.
    if (std::sscanf(message.c_str(), "the prompt is %lld tokens; the context holds %lld", &prompt, &context) == 2)
        text = "prompt is too long: " + std::to_string(prompt) + " tokens > " + std::to_string(context - 1) + " maximum";
    json::Value e = typed(error_type(status));
    e.set("message", json::Value::string(text));
    json::Value b = typed("error");
    b.set("error", std::move(e));
    return b.dump();
}

json::Value anthropic_usage(const GenerationResult &r) {
    json::Value u = json::Value::object();
    u.set("input_tokens", json::Value::integer(r.prompt_tokens - r.cached_tokens));
    u.set("cache_creation_input_tokens", json::Value::integer(0));
    u.set("cache_read_input_tokens", json::Value::integer(r.cached_tokens));
    u.set("output_tokens", json::Value::integer(r.completion_tokens));
    return u;
}

const char *anthropic_stop_reason(const GenerationResult &r, bool clamped, bool tool_used) {
    if (r.finish_reason == "tool_calls" && tool_used) return "tool_use";
    if (r.finish_reason == "length") return clamped ? "model_context_window_exceeded" : "max_tokens";
    if (r.finish_reason == "stop" && !r.stop_sequence.empty()) return "stop_sequence";
    return "end_turn";
}

std::string anthropic_message_body(const std::string &id, const std::string &model, const std::string &reasoning,
                                   const std::string &content, const std::vector<ToolCallOut> &calls,
                                   const GenerationResult &r, bool clamped) {
    json::Value blocks = json::Value::array();
    if (!reasoning.empty()) blocks.push(thinking_block(reasoning));
    if (!content.empty()) blocks.push(text_block(content));
    for (const ToolCallOut &c : calls) blocks.push(tool_use_block(c, c.arguments));
    const std::string reason = anthropic_stop_reason(r, clamped, !calls.empty());
    return message_json(id, model, std::move(blocks), json::Value::string(reason),
                        reason == "stop_sequence" ? json::Value::string(r.stop_sequence) : json::Value(),
                        anthropic_usage(r))
        .dump();
}

AnthropicStream::AnthropicStream(std::string id, std::string model) : id_(std::move(id)), model_(std::move(model)) {}

std::string AnthropicStream::start(int64_t prompt_tokens) {
    json::Value u = json::Value::object();
    u.set("input_tokens", json::Value::integer(prompt_tokens));
    u.set("cache_creation_input_tokens", json::Value::integer(0));
    u.set("cache_read_input_tokens", json::Value::integer(0));
    u.set("output_tokens", json::Value::integer(1));
    json::Value e = typed("message_start");
    e.set("message", message_json(id_, model_, json::Value::array(), json::Value(), json::Value(), std::move(u)));
    return frame(e);
}

std::string AnthropicStream::ping() { return frame(typed("ping")); }

std::string AnthropicStream::error(int status, const std::string &message) {
    return "event: error\ndata: " + anthropic_error_body(status, message) + "\n\n";
}

std::string AnthropicStream::delta(json::Value d) const {
    json::Value e = typed("content_block_delta");
    e.set("index", json::Value::integer(index_));
    e.set("delta", std::move(d));
    return frame(e);
}

std::string AnthropicStream::open(Block kind, json::Value content_block) {
    std::string out = close();
    block_ = kind, ++index_;
    if (kind == Block::ToolUse) {
        tool_used_ = true;
        args_.clear();
        args_sent_ = args_safe_ = args_scan_ = 0, depth_ = 0;
        in_string_ = escape_ = args_closed_ = false;
    }
    json::Value e = typed("content_block_start");
    e.set("index", json::Value::integer(index_));
    e.set("content_block", std::move(content_block));
    return out + frame(e);
}

std::string AnthropicStream::close() {
    if (block_ == Block::None) return {};
    std::string out;
    if (block_ == Block::Thinking) {
        json::Value d = typed("signature_delta");
        d.set("signature", json::Value::string(kThinkingSignature));
        out += delta(std::move(d));
    } else if (block_ == Block::ToolUse && !args_closed_ && args_sent_ > 0) {
        json::Value d = typed("input_json_delta");  // the call never closed: its whole parameters, closed
        d.set("partial_json", json::Value::string("}"));
        out += delta(std::move(d));
    }
    json::Value e = typed("content_block_stop");
    e.set("index", json::Value::integer(index_));
    block_ = Block::None;
    return out + frame(e);
}

// The arguments' text as far as whole parameters go: to the end of a piece that leaves the object's top level outside
// a string (the parser's pieces end a value only once it is certain), or through the object's "}".
std::string AnthropicStream::args(const std::string &piece) {
    if (args_closed_) return {};
    args_ += piece;
    for (; args_scan_ < args_.size() && !args_closed_; ++args_scan_) {
        const char c = args_[args_scan_];
        if (in_string_) {
            if (escape_) escape_ = false;
            else if (c == '\\') escape_ = true;
            else if (c == '"') in_string_ = false;
        } else if (c == '"') {
            in_string_ = true;
        } else if (c == '{' || c == '[') {
            ++depth_;
        } else if ((c == '}' || c == ']') && --depth_ == 0) {
            args_safe_ = args_scan_ + 1, args_closed_ = true;
        }
    }
    if (!args_closed_ && depth_ == 1 && !in_string_) args_safe_ = args_.size();
    if (args_safe_ <= args_sent_) return {};
    json::Value d = typed("input_json_delta");
    d.set("partial_json", json::Value::string(args_.substr(args_sent_, args_safe_ - args_sent_)));
    args_sent_ = args_safe_;
    return delta(std::move(d));
}

std::string AnthropicStream::feed(const OutputEvent &e) {
    switch (e.kind) {
    case OutputEvent::Kind::Reasoning:
    case OutputEvent::Kind::Content: {
        if (e.text.empty()) return {};
        const bool thinking = e.kind == OutputEvent::Kind::Reasoning;
        const Block kind = thinking ? Block::Thinking : Block::Text;
        std::string out = block_ == kind ? std::string() : open(kind, thinking ? thinking_block("") : text_block(""));
        json::Value d = typed(thinking ? "thinking_delta" : "text_delta");
        d.set(thinking ? "thinking" : "text", json::Value::string(e.text));
        return out + delta(std::move(d));
    }
    case OutputEvent::Kind::ToolCallStart: return open(Block::ToolUse, tool_use_block(e.call, json::Value::object()));
    case OutputEvent::Kind::ToolCallArgs: return block_ == Block::ToolUse ? args(e.text) : std::string();
    case OutputEvent::Kind::ToolCall: {
        std::string out = open(Block::ToolUse, tool_use_block(e.call, json::Value::object()));
        out += args(e.call.arguments.dump());
        return out + close();
    }
    }
    return {};
}

std::string AnthropicStream::finish(const GenerationResult &r, bool clamped) {
    std::string out = close();
    const std::string reason = anthropic_stop_reason(r, clamped, tool_used_);
    json::Value d = json::Value::object();
    d.set("stop_reason", json::Value::string(reason));
    d.set("stop_sequence", reason == "stop_sequence" ? json::Value::string(r.stop_sequence) : json::Value());
    json::Value e = typed("message_delta");
    e.set("delta", std::move(d));
    e.set("usage", anthropic_usage(r));
    return out + frame(e) + frame(typed("message_stop"));
}

}  // namespace strix
