#include "serve/chat_template.hpp"

#include "common/check.hpp"
#include "serve/unicode.hpp"

#include <algorithm>
#include <cctype>

namespace faf {

namespace {

// A past turn's thinking that ends in a budget stop is rendered without that last paragraph. A budget stop: a
// paragraph of at most 300 bytes starting "Considering" that speaks of the user's time ("limited time", "time
// constraint", "user's time"), any case - the engine's kThinkingStop, or the model's own copies of it. Sent back in
// history (clients that return past reasoning), the injected sentence teaches the model to open its thinking with it
// and skip thinking, in drifting wordings ("Considering the user's limited time, I have to answer directly ...",
// "Considering the user's time constraints, I must answer directly from thinking right now."). The length bound keeps
// a real conclusion that happens to start the same way.
std::string drop_budget_stop(const std::string &reasoning) {
    static const std::string kOpen = "considering";
    static const char *const kTime[] = {"limited time", "time constraint", "user's time", "user\u2019s time"};
    constexpr size_t kMaxStop = 300;
    const size_t para = reasoning.rfind("\n\n");
    const size_t start = para == std::string::npos ? 0 : para + 2;
    if (reasoning.size() - start > kMaxStop) return reasoning;
    std::string last = reasoning.substr(start);
    for (char &ch : last) ch = (char)std::tolower((unsigned char)ch);
    if (last.compare(0, kOpen.size(), kOpen) != 0) return reasoning;
    bool about_time = false;
    for (const char *k : kTime) about_time = about_time || last.find(k) != std::string::npos;
    if (!about_time) return reasoning;
    return unicode::python_strip(reasoning.substr(0, para == std::string::npos ? 0 : para));
}

constexpr const char *kXhigh =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider "
    "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
constexpr const char *kLow =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion "
    "without unnecessary elaboration.";
constexpr const char *kToolsIntro = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
constexpr const char *kToolsFormat =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in "
    "natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer "
    "the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>";

bool starts_with(const std::string &s, const char *p) { return s.rfind(p, 0) == 0; }
bool ends_with(const std::string &s, const std::string &p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

// The template's render_content macro, then |trim. With vision on, an image part renders as one
// placeholder byte in `text` (0x01 - NOT 0x1f: Python's str.strip() treats 0x1c..0x1f as whitespace and would
// trim a placeholder at a content edge, while interior text is kept byte-exactly) and its offset goes in
// `images`; render_chat expands only the recorded offsets. The request's own text may hold 0x01 too (a tool
// result that printed a binary file): those bytes are plain text, never an image.
// With vision off the v1 refusal stands, word for word.
constexpr char kVisionPlaceholder = '\x01';
constexpr const char *kVisionTokens = kVisionTriplet;  // serve/chat_template.hpp

struct Content {
    std::string text;
    std::vector<size_t> images;  // byte offsets in text of the image placeholders, ascending
};

Content content_of(const json::Value &msg, const std::string &path, bool is_system, bool vision) {
    const json::Value *c = msg.find("content");
    if (!c || c->is_null()) return {};
    if (c->is_string()) return {unicode::python_strip(c->as_string(path)), {}};
    FAF_CHECK(c->is_array(), "chat template: '", path, "' must be a string, null or an array of parts, got ",
                json::type_name(c->type()), " (Unexpected content type.)");
    std::string out;
    std::vector<size_t> images;
    const auto &parts = c->as_array(path);
    for (size_t k = 0; k < parts.size(); ++k) {
        const std::string pp = path + "[" + std::to_string(k) + "]";
        const json::Value &part = parts[k];
        FAF_CHECK(part.is_object(), "chat template: '", pp, "' must be an object, got ", json::type_name(part.type()));
        const json::Value *type = part.find("type");
        const bool image = part.find("image") || part.find("image_url") || (type && type->is_string() && type->as_string(pp) == "image");
        const bool video = part.find("video") || (type && type->is_string() && type->as_string(pp) == "video");
        FAF_CHECK(!(is_system && (image || video)), "chat template: '", pp, "': System message cannot contain images or videos.");
        FAF_CHECK(!video, "chat template: '", pp, "' is a video part; videos are not served");
        if (image) {
            FAF_CHECK(vision, "chat template: '", pp, "' is an image / video part; vision is not served (v1)");
            images.push_back(out.size());
            out += kVisionPlaceholder;
            continue;
        }
        const json::Value *text = part.find("text");
        FAF_CHECK(text != nullptr, "chat template: '", pp, "' has no 'text' (Unexpected item type in content.)");
        out += text->as_string(pp + ".text");
    }
    std::string text = unicode::python_strip(out);
    if (images.empty()) return {std::move(text), {}};
    // The placeholders are not whitespace, so the strip removed only a leading and a trailing run around them:
    // the result starts at the first non-whitespace byte, where it is first found.
    const size_t lead = out.find(text);
    FAF_CHECK(lead != std::string::npos && lead <= images.front() && images.back() < lead + text.size(),
                "chat template: '", path, "': the trimmed content (", text.size(), " of ", out.size(),
                " bytes, at ", lead, ") does not keep the image placeholders at ", images.front(), "..",
                images.back());
    for (size_t &at : images) {
        at -= lead;
        FAF_CHECK(text[at] == kVisionPlaceholder, "chat template: '", path, "': image placeholder expected at byte ",
                    at, " of the trimmed content, found byte ", (int)(unsigned char)text[at]);
    }
    return {std::move(text), std::move(images)};
}

const std::string &role_of(const json::Value &msg, const std::string &path) {
    FAF_CHECK(msg.is_object(), "chat template: '", path, "' must be an object, got ", json::type_name(msg.type()));
    const json::Value *r = msg.find("role");
    FAF_CHECK(r != nullptr, "chat template: '", path, "' has no 'role'");
    return r->as_string(path + ".role");
}

// A tool call's arguments as the object the template iterates: an object as is, a JSON string parsed (it must
// hold an object). nullptr = render no parameters: absent, the empty string, or an object's JSON left open the way
// a streamed call that was cut off or malformed leaves it ("}" or "\"}" would close it), sent back as received.
std::optional<json::Value> arguments_of(const json::Value &call, const std::string &path) {
    const json::Value *a = call.find("arguments");
    if (!a) return std::nullopt;
    if (a->is_string()) {
        const std::string &s = a->as_string(path);
        if (s.empty()) return std::nullopt;
        json::Value v;
        try {
            v = json::Value::parse(s);
        } catch (const Error &e) {
            for (const char *close : {"}", "\"}"}) {
                try {
                    if (json::Value::parse(s + close).is_object()) return std::nullopt;
                } catch (const Error &) {
                }
            }
            FAF_FAIL("chat template: '", path, ".arguments' is a string but not JSON: ", e.what());
        }
        FAF_CHECK(v.is_object(), "chat template: '", path, ".arguments' must hold a JSON object, got ",
                    json::type_name(v.type()));
        return v;
    }
    FAF_CHECK(a->is_object(), "chat template: '", path, ".arguments' must be an object or a JSON string, got ",
                json::type_name(a->type()));
    return *a;
}

// Appends request-supplied text, recording its span (render_chat's `plain`): the bytes at `images` are the vision
// placeholder, each expanded to the template's vision triplet - server control tokens, outside the spans.
void append_plain(std::string &out, std::vector<std::pair<size_t, size_t>> *spans, const std::string &raw,
                  const std::vector<size_t> &images = {}, const char *vision_marker = kVisionTokens) {
    size_t at = 0;
    for (size_t k = 0; k <= images.size(); ++k) {
        const size_t nxt = k < images.size() ? images[k] : raw.size();
        FAF_CHECK(nxt >= at && nxt <= raw.size() && (k == images.size() || raw[nxt] == kVisionPlaceholder),
                    "chat template: image offset ", k, " of ", images.size(), " is ", nxt,
                    " - expected ascending placeholder bytes inside the ", raw.size(), "-byte text (from ", at, ")");
        if (nxt > at) {
            if (spans) spans->emplace_back(out.size(), out.size() + (nxt - at));
            out.append(raw, at, nxt - at);
        }
        if (k == images.size()) break;
        out += vision_marker;
        at = nxt + 1;
    }
}

// ---- Qwen4's chat template (ChatTemplate::Qwen4): Qwen4-35B-A3B's chat_template.jinja, rendered by hand like
// Flash-Next's above; the differences are listed at ChatTemplate. What the Jinja renders through Python
// (json.dumps with ensure_ascii=False, str.strip) is dump_python / unicode::python_strip, as above. One
// tolerance, the one llama.cpp grants before it templates: a tool call's `arguments` may be a JSON string
// holding the object (the template reads a dict only).
constexpr const char *kQ4ToolsIntro =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
constexpr const char *kQ4ToolsFormat =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
    "</function>\n</tool_call>";

// render_content: a string as is; an array's parts concatenated - a string part, a text part's text (missing
// or null: ''), an image part as the placeholder; any other part type is the template's exception. Untrimmed:
// the template trims only an assistant turn's content and reasoning.
Content q4_content_of(const json::Value &msg, const std::string &path, bool vision) {
    const json::Value *c = msg.find("content");
    if (!c || c->is_null()) return {};
    if (c->is_string()) return {c->as_string(path), {}};
    FAF_CHECK(c->is_array(), "chat template: '", path, "' must be a string, null or an array of parts, got ",
                json::type_name(c->type()), " (Unexpected content type.)");
    std::string text;
    std::vector<size_t> images;
    const auto &parts = c->as_array(path);
    for (size_t k = 0; k < parts.size(); ++k) {
        const std::string pp = path + "[" + std::to_string(k) + "]";
        const json::Value &part = parts[k];
        if (part.is_string()) {
            text += part.as_string(pp);
            continue;
        }
        FAF_CHECK(part.is_object(), "chat template: '", pp, "' must be a string or an object, got ",
                    json::type_name(part.type()));
        const json::Value *type = part.find("type");
        const std::string t = type && type->is_string() ? type->as_string(pp) : "";
        if (t == "text") {
            const json::Value *text_v = part.find("text");
            if (text_v && !text_v->is_null()) text += text_v->as_string(pp + ".text");
        } else if (t == "image" || t == "image_url") {
            FAF_CHECK(vision, "chat template: '", pp, "' is an image / video part; vision is not served (v1)");
            images.push_back(text.size());
            text += kVisionPlaceholder;
        } else if (t == "video" || t == "video_url" || t == "audio" || t == "audio_url") {
            FAF_FAIL("chat template: '", pp, "' is a ", t, " part; videos and audio are not served");
        } else {
            FAF_FAIL("chat template: Unexpected content part type ", t, ". Supported types are text, image, "
                      "image_url, video, video_url, audio and audio_url.");
        }
    }
    return {std::move(text), std::move(images)};
}

// render_reasoning: a string as is; an array's parts - a string, a text part's text (a part with no type or a
// text type), anything else as JSON; any other non-null value as JSON. Untrimmed.
std::string q4_reasoning_of(const json::Value &m, const std::string &path) {
    const json::Value *r = m.find("reasoning_content");
    if (!r) r = m.find("reasoning");
    if (!r || r->is_null()) return {};
    if (r->is_string()) return r->as_string(path);
    if (!r->is_array()) return r->dump_python();
    std::string out;
    const auto &parts = r->as_array(path);
    for (size_t k = 0; k < parts.size(); ++k) {
        const json::Value &part = parts[k];
        if (part.is_string()) {
            out += part.as_string(path);
            continue;
        }
        const json::Value *type = part.is_object() ? part.find("type") : nullptr;
        if (type && !type->is_null() && !(type->is_string() && type->as_string(path) == "text")) {
            out += part.dump_python();
            continue;
        }
        const json::Value *text_v = part.find("text");
        if (text_v && !text_v->is_null()) out += text_v->as_string(path);
    }
    return out;
}

// render_tool_calls: `<tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n...</function>\n</tool_call>`
// per call, nothing between calls. `arguments` as the template iterates it (see the tolerance above); null or
// absent arguments render no parameters.
void q4_append_tool_calls(const json::Value &m, const std::string &path, std::string &out,
                          std::vector<std::pair<size_t, size_t>> *spans) {
    const json::Value *calls = m.find("tool_calls");
    if (!calls || calls->is_null()) return;
    FAF_CHECK(calls->is_array(), "chat template: '", path, ".tool_calls' must be an array, got ",
                json::type_name(calls->type()));
    const auto &cs = calls->as_array(path + ".tool_calls");
    for (size_t j = 0; j < cs.size(); ++j) {
        const std::string cp = path + ".tool_calls[" + std::to_string(j) + "]";
        const json::Value &c = cs[j];
        FAF_CHECK(c.is_object(), "chat template: '", cp, "' must be an object");
        const json::Value *fn = c.find("function");
        const bool nested = fn && fn->is_object();
        const json::Value &call = nested ? *fn : c;
        const std::string fp = nested ? cp + ".function" : cp;
        const json::Value *name = call.find("name");
        out += "<tool_call>\n<function=" + (name && name->is_string() ? name->as_string(fp + ".name") : std::string()) + ">\n";
        const json::Value *a = call.find("arguments");
        if (a && !a->is_null()) {
            if (const auto args = arguments_of(call, fp)) {
                for (const auto &[an, av] : args->as_object(fp + ".arguments")) {
                    out += "<parameter=" + an + ">\n";
                    append_plain(out, spans, av.is_string() ? av.as_string(an) : av.dump_python());
                    out += "\n</parameter>\n";
                }
            }
        }
        out += "</function>\n</tool_call>";
    }
}

// The template's `tool | tojson` for the three tool shapes it accepts: {type: function, function}, {function},
// or the bare function schema.
std::string q4_tool_json(const json::Value &tool) {
    const json::Value *type = tool.find("type");
    if (type && type->is_string() && type->as_string("type") == "function" && tool.find("function")) return tool.dump_python();
    json::Value wrapped = json::Value::object();
    wrapped.set("type", json::Value::string("function"));
    if (const json::Value *fn = tool.find("function")) wrapped.set("function", *fn);
    else wrapped.set("function", tool);
    return wrapped.dump_python();
}

// The template's call ids of an assistant message: `call.id | string` for the calls that have one.
std::vector<std::string> q4_call_ids(const json::Value &m) {
    std::vector<std::string> ids;
    const json::Value *calls = m.find("tool_calls");
    if (!calls || !calls->is_array()) return ids;
    for (const json::Value &c : calls->as_array("tool_calls")) {
        if (!c.is_object()) continue;
        const json::Value *id = c.find("id");
        if (id && !id->is_null()) ids.push_back(id->is_string() ? id->as_string("id") : id->dump_python());
    }
    return ids;
}

std::string render_chat_qwen4(const json::Value &messages, const json::Value *tools, const ChatTemplateOptions &opt,
                              std::vector<std::pair<size_t, size_t>> *plain_spans, bool vision) {
    if (plain_spans) plain_spans->clear();
    const auto &msgs = messages.as_array("messages");
    FAF_CHECK(opt.allow_no_user || !msgs.empty(), "chat template: No messages provided.");
    const size_t n = msgs.size();
    std::vector<std::string> roles(n);
    for (size_t k = 0; k < n; ++k) roles[k] = role_of(msgs[k], "messages[" + std::to_string(k) + "]");

    // The effort: thinking off (enable_thinking false, or the level "off" - "none" is OpenAI's spelling of it)
    // renders "off"; otherwise the request's level, high when it sent none. The two conflicts the template
    // refuses.
    const std::string level = opt.reasoning_effort.value_or("");
    const bool off_level = level == "off" || level == "none";
    std::string effort = "off";
    if ((opt.enable_thinking.has_value() && !*opt.enable_thinking) || off_level) {
        FAF_CHECK(!opt.enable_thinking.has_value() || !*opt.enable_thinking,
                    "chat template: Conflicting thinking settings: enable_thinking=true with reasoning_effort=", level, ".");
        FAF_CHECK(off_level || level.empty(),
                    "chat template: Conflicting thinking settings: enable_thinking=false with reasoning_effort=", level, ".");
    } else {
        effort = level.empty() ? "high" : level;
        FAF_CHECK(effort == "xhigh" || effort == "high" || effort == "low",
                    "chat template: Unexpected reasoning effort ", effort, ". Supported efforts are xhigh, high, low and off.");
    }

    std::string out;
    const auto plain = [&](const std::string &raw, const std::vector<size_t> &images = {}) {
        append_plain(out, plain_spans, raw, images);
    };

    // The first system block - always: the effort line, then the tools section when there are tools.
    out += "<|im_start|>system\nReasoning effort is set to " + effort + ".";
    if (tools && tools->is_array() && !tools->as_array("tools").empty()) {
        out += "\n\n";
        out += kQ4ToolsIntro;
        for (const json::Value &tool : tools->as_array("tools")) {
            FAF_CHECK(tool.is_object(), "chat template: Unexpected tool spec ", tool.dump_python(),
                        ". Expected a function schema dict.");
            plain(q4_tool_json(tool));
            out += "\n";
        }
        out += kQ4ToolsFormat;
    }
    out += "<|im_end|>\n";

    // Tool-result ordering: a run of tool messages is rendered in the order of the calls they answer (by
    // tool_call_id, against the latest assistant message's calls) when every one of them resolves - a missing or
    // unknown id, or a media part, keeps the run in arrival order. Everything else stays where it is.
    std::vector<size_t> order;
    order.reserve(n);
    std::vector<size_t> pending, position;
    std::vector<std::string> call_ids;
    bool unresolved = false;
    const auto flush = [&] {
        if (!unresolved && !pending.empty()) {
            std::vector<size_t> by_position(pending.size());
            for (size_t i = 0; i < by_position.size(); ++i) by_position[i] = i;
            std::stable_sort(by_position.begin(), by_position.end(),
                             [&](size_t a, size_t b) { return position[a] < position[b]; });
            for (const size_t i : by_position) order.push_back(pending[i]);
        } else {
            for (const size_t k : pending) order.push_back(k);
        }
        pending.clear();
        position.clear();
        unresolved = false;
    };
    for (size_t k = 0; k <= n; ++k) {
        if (k == n || roles[k] != "tool") {
            flush();
            if (k < n) {
                if (roles[k] == "assistant") call_ids = q4_call_ids(msgs[k]);
                order.push_back(k);
            }
            continue;
        }
        const std::string path = "messages[" + std::to_string(k) + "]";
        if (!q4_content_of(msgs[k], path + ".content", vision).images.empty()) unresolved = true;
        const json::Value *cid = msgs[k].find("tool_call_id");
        const bool has_cid = cid && !cid->is_null();
        const std::string cid_s = has_cid ? (cid->is_string() ? cid->as_string(path + ".tool_call_id") : cid->dump_python()) : "";
        size_t pos = 0;
        bool match = false;
        for (size_t i = 0; i < call_ids.size() && !match; ++i)
            if (has_cid && call_ids[i] == cid_s) {
                pos = i;
                match = true;
            }
        if (!match) unresolved = true;
        pending.push_back(k);
        position.push_back(pos);
    }

    // With preserve_thinking off, reasoning survives only on and after the last user turn.
    long last_user = -1;
    for (size_t i = 0; i < order.size(); ++i)
        if (roles[order[i]] == "user") last_user = (long)i;
    const bool preserve = !opt.preserve_thinking.has_value() || *opt.preserve_thinking;

    for (size_t i = 0; i < order.size(); ++i) {
        const size_t k = order[i];
        const std::string path = "messages[" + std::to_string(k) + "]";
        std::string role = roles[k];
        if (role == "developer") role = "system";
        if (role == "system" || role == "user") {
            out += "<|im_start|>" + role + "\n";
            const Content c = q4_content_of(msgs[k], path + ".content", vision);
            plain(c.text, c.images);
            out += "<|im_end|>\n";
        } else if (role == "assistant") {
            const std::string reasoning =
                (!preserve && (long)i < last_user) ? std::string() : unicode::python_strip(q4_reasoning_of(msgs[k], path));
            const Content c = q4_content_of(msgs[k], path + ".content", vision);
            FAF_CHECK(c.images.empty(), "chat template: '", path, ".content': assistant messages cannot contain image parts");
            out += "<|im_start|>assistant\n<think>" + reasoning + "</think>" + unicode::python_strip(c.text);
            q4_append_tool_calls(msgs[k], path, out, plain_spans);
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            out += "<|im_start|>tool\n";
            const Content c = q4_content_of(msgs[k], path + ".content", vision);
            plain(c.text, c.images);
            out += "\n<|im_end|>\n";
        } else {
            FAF_FAIL("chat template: Unexpected message role ", role, ". Supported roles are system, developer, "
                      "user, assistant and tool.");
        }
    }
    if (opt.add_generation_prompt) {
        out += "<|im_start|>assistant\n<think>";
        if (effort == "off") out += "</think>";
    }
    return out;
}

}  // namespace

std::string dump_mistral5_tools_py(const json::Value &tools) {
    json::Value out = json::Value::array();
    for (const json::Value &t : tools.as_array("tools")) {
        if (!t.is_object()) {
            out.push(t);
            continue;
        }
        json::Value tc = json::Value::object();
        for (const auto &[k, v] : t.as_object("tools[]")) {
            if (k == "function" && v.is_object()) {
                json::Value fn = json::Value::object();
                for (const auto &[fk, fv] : v.as_object("tools[].function")) {
                    if (fk != "strict") fn.set(fk, fv);
                }
                tc.set(k, std::move(fn));
            } else {
                tc.set(k, v);
            }
        }
        out.push(std::move(tc));
    }
    return out.dump_python();
}

std::string render_chat_mistral5(const json::Value &messages, const json::Value *tools, const ChatTemplateOptions &opt,
                                  std::vector<std::pair<size_t, size_t>> *plain_spans, bool vision) {
    if (plain_spans) plain_spans->clear();
    const auto &msgs = messages.as_array("messages");
    FAF_CHECK(opt.allow_no_user || !msgs.empty(), "chat template: No messages provided.");

    const std::string raw_level = opt.reasoning_effort.value_or("");
    const bool off_level = (raw_level == "off" || raw_level == "none");
    bool thinking = !off_level && (!opt.enable_thinking.has_value() || *opt.enable_thinking);
    std::string effort = "high";
    if (thinking && !raw_level.empty()) {
        if (raw_level == "xhigh" || raw_level == "max") effort = "max";
        else if (raw_level == "high" || raw_level == "medium") effort = "high";
        else if (raw_level == "low") effort = "low";
        else FAF_FAIL("chat template: Unexpected reasoning effort ", raw_level, " for mistral5");
    }

    std::string out = "<s>";
    const auto plain = [&](const std::string &raw, const std::vector<size_t> &images = {}) {
        append_plain(out, plain_spans, raw, images, "[IMG]");
    };

    size_t start_idx = 0;
    while (start_idx < msgs.size()) {
        std::string r = role_of(msgs[start_idx], "messages[" + std::to_string(start_idx) + "]");
        if (r != "developer" && r != "system") break;
        const Content c = content_of(msgs[start_idx], "messages[" + std::to_string(start_idx) + "].content", true, vision);
        if (!c.text.empty()) {
            out += "[SYSTEM_PROMPT]";
            plain(c.text);
            out += "[/SYSTEM_PROMPT]";
        }
        ++start_idx;
    }

    bool emitted_first_user_prefix = false;
    const auto emit_tools_and_settings = [&]() {
        if (emitted_first_user_prefix) return;
        emitted_first_user_prefix = true;
        if (tools && tools->is_array() && !tools->as_array("tools").empty()) {
            out += "[AVAILABLE_TOOLS]";
            plain(dump_mistral5_tools_py(*tools));
            out += "[/AVAILABLE_TOOLS]";
        }
        if (thinking) {
            out += "[MODEL_SETTINGS]{\"reasoning_effort\": \"" + effort + "\"}[/MODEL_SETTINGS]";
        }
    };

    const bool preserve_think = opt.preserve_thinking.value_or(true);
    for (size_t k = start_idx; k < msgs.size(); ++k) {
        const std::string mp = "messages[" + std::to_string(k) + "]";
        std::string role = role_of(msgs[k], mp);
        if (role == "developer") role = "system";
        FAF_CHECK(role != "system", "chat template: ", mp, ": System message must be first.");

        if (role == "user") {
            emit_tools_and_settings();
            const Content c = content_of(msgs[k], mp + ".content", false, vision);
            out += "[INST]";
            plain(c.text, c.images);
            out += "[/INST]";
        } else if (role == "assistant") {
            const Content c = content_of(msgs[k], mp + ".content", false, vision);
            const json::Value *rc = msgs[k].find("reasoning_content");
            const std::string reasoning =
                (preserve_think && rc && rc->is_string()) ? rc->as_string(mp + ".reasoning_content") : std::string();
            if (!reasoning.empty()) {
                out += "[THINK]";
                plain(reasoning);
                out += "[/THINK]";
            }
            if (!c.text.empty()) plain(c.text);
            const json::Value *tcs = msgs[k].find("tool_calls");
            if (tcs && tcs->is_array()) {
                for (size_t ti = 0; ti < tcs->as_array(mp + ".tool_calls").size(); ++ti) {
                    const json::Value &tc = tcs->as_array(mp + ".tool_calls")[ti];
                    const std::string tp = mp + ".tool_calls[" + std::to_string(ti) + "]";
                    const json::Value *fn = tc.find("function");
                    FAF_CHECK(fn && fn->is_object(), "chat template: ", tp, " missing function");
                    const std::string &name = fn->find("name")->as_string(tp + ".function.name");
                    const json::Value *argv = fn->find("arguments");
                    std::string args_str = "{}";
                    if (argv && argv->is_string()) {
                        const std::string &raw_args = argv->as_string(tp + ".arguments");
                        try {
                            args_str = json::Value::parse(raw_args).dump_python();
                        } catch (...) {
                            args_str = raw_args;
                        }
                    } else if (argv && argv->is_object()) {
                        args_str = argv->dump_python();
                    }
                    out += "[TOOL_CALLS]";
                    plain(name);
                    out += "[ARGS]";
                    plain(args_str);
                }
            }
            out += "</s>";
        } else if (role == "tool") {
            const Content c = content_of(msgs[k], mp + ".content", false, vision);
            out += "[TOOL_RESULTS]";
            plain(c.text, c.images);
            out += "[/TOOL_RESULTS]";
        } else {
            FAF_FAIL("chat template: ", mp, ": unexpected role '", role, "'");
        }
    }
    emit_tools_and_settings();

    if (opt.add_generation_prompt && !thinking) {
        out += "[THINK][/THINK]";
    }
    return out;
}

std::string render_chat(const json::Value &messages, const json::Value *tools, const ChatTemplateOptions &opt,
                        std::vector<std::pair<size_t, size_t>> *plain_spans, bool vision) {
    if (plain_spans) plain_spans->clear();
    if (opt.variant == ChatTemplate::Qwen4) return render_chat_qwen4(messages, tools, opt, plain_spans, vision);
    if (opt.variant == ChatTemplate::Mistral5) return render_chat_mistral5(messages, tools, opt, plain_spans, vision);
    const auto &msgs = messages.as_array("messages");
    FAF_CHECK(opt.allow_no_user || !msgs.empty(), "chat template: No messages provided.");
    std::vector<std::string> roles;
    for (size_t k = 0; k < msgs.size(); ++k) {
        std::string r = role_of(msgs[k], "messages[" + std::to_string(k) + "]");
        if (r == "developer") r = "system";
        roles.push_back(std::move(r));
    }

    std::string reasoning;
    if (!opt.enable_thinking.has_value() || *opt.enable_thinking) {
        const std::string effort = opt.reasoning_effort.value_or("xhigh");
        FAF_CHECK(effort == "xhigh" || effort == "medium" || effort == "low", "chat template: Unexpected reasoning effort ",
                    effort, ". Supported types are xhigh (default), medium, and low.");
        if (effort == "xhigh") reasoning = kXhigh;
        else if (effort == "low") reasoning = kLow;
    }

    std::string out;
    // Appends request-supplied text, recording its span.
    // Request text, span-marked - except at the image offsets (content_of's `images`, ascending, each
    // holding the placeholder byte): the template's own vision tokens go in UNMARKED (a plain span means
    // "the user's text - never a control token"; these are the server's control tokens). Every other byte,
    // 0x01 included, is the request's text. With no images the lambda is today's, byte-identical.
    const auto plain = [&](const std::string &raw, const std::vector<size_t> &images = {}) {
        append_plain(out, plain_spans, raw, images);
    };
    const bool have_tools = tools && tools->is_array() && !tools->as_array("tools").empty();
    const bool first_is_system = !roles.empty() && roles[0] == "system";
    const std::string sys_text =
        first_is_system ? content_of(msgs[0], "messages[0].content", true, vision).text : std::string();
    if (have_tools || !sys_text.empty() || !reasoning.empty()) {
        out += "<|im_start|>system\n";
        if (!reasoning.empty()) out += reasoning + ((have_tools || !sys_text.empty()) ? "\n\n" : "");
        if (have_tools) {
            out += kToolsIntro;
            for (const json::Value &tool : tools->as_array("tools")) out += "\n", plain(tool.dump_python());
            out += "\n</tools>";
            out += kToolsFormat;
            if (!sys_text.empty()) out += "\n\n", plain(sys_text);
        } else if (!sys_text.empty()) {
            plain(sys_text);
        }
        out += "<|im_end|>\n";
    }

    // The last real user query (a user message that isn't just wrapped tool responses).
    long last_query = -1;
    for (size_t k = msgs.size(); k-- > 0;) {
        if (roles[k] != "user") continue;
        const std::string c = content_of(msgs[k], "messages[" + std::to_string(k) + "].content", false, vision).text;
        if (!(starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>"))) {
            last_query = (long)k;
            break;
        }
    }
    FAF_CHECK(opt.allow_no_user || last_query >= 0, "chat template: No user query found in messages.");

    for (size_t k = 0; k < msgs.size(); ++k) {
        const std::string path = "messages[" + std::to_string(k) + "]";
        const json::Value &m = msgs[k];
        const std::string &role = roles[k];
        const Content parsed = content_of(m, path + ".content", role == "system", vision);
        const std::string &content = parsed.text;
        if (role == "assistant")
            FAF_CHECK(parsed.images.empty(), "chat template: '", path,
                        ".content': assistant messages cannot contain image parts");
        if (role == "system") {
            FAF_CHECK(k == 0, "chat template: '", path, "': System message must be at the beginning.");
        } else if (role == "user") {
            out += "<|im_start|>user\n";
            // Tool results a client wrapped in a user message (the template's own test above): the wrapper stays markup.
            const std::string open = "<tool_response>", close = "</tool_response>";
            if (content.size() >= open.size() + close.size() && starts_with(content, open.c_str()) && ends_with(content, close)) {
                out += open;
                std::vector<size_t> inner = parsed.images;  // none sit in the wrapper: it is text at both ends
                for (size_t &at : inner) at -= open.size();
                plain(content.substr(open.size(), content.size() - open.size() - close.size()), inner);
                out += close;
            } else {
                plain(content, parsed.images);
            }
            out += "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning_content;
            if (const json::Value *r = m.find("reasoning_content"); r && r->is_string())
                reasoning_content = drop_budget_stop(unicode::python_strip(r->as_string(path)));
            if (!opt.preserve_thinking.has_value() || *opt.preserve_thinking || (long)k > last_query)
                out += "<|im_start|>assistant\n<think>\n" + reasoning_content + "\n</think>\n\n" + content;
            else
                out += "<|im_start|>assistant\n" + content;
            const json::Value *calls = m.find("tool_calls");
            if (calls && calls->is_array()) {
                const auto &cs = calls->as_array(path + ".tool_calls");
                for (size_t j = 0; j < cs.size(); ++j) {
                    const std::string cp = path + ".tool_calls[" + std::to_string(j) + "]";
                    FAF_CHECK(cs[j].is_object(), "chat template: '", cp, "' must be an object");
                    const json::Value *fn = cs[j].find("function");
                    const json::Value &call = fn ? *fn : cs[j];
                    const std::string fp = fn ? cp + ".function" : cp;
                    FAF_CHECK(call.is_object(), "chat template: '", fp, "' must be an object");
                    const json::Value *name = call.find("name");
                    FAF_CHECK(name != nullptr, "chat template: '", fp, "' has no 'name'");
                    const std::string &nm = name->as_string(fp + ".name");
                    if (j == 0) out += (content.empty() ? "" : "\n\n");
                    else out += "\n";
                    out += "<tool_call>\n<function=" + nm + ">\n";
                    if (const auto args = arguments_of(call, fp))
                        for (const auto &[an, av] : args->as_object(fp + ".arguments")) {
                            out += "<parameter=" + an + ">\n";
                            plain(av.is_string() ? av.as_string(an) : av.dump_python());
                            out += "\n</parameter>\n";
                        }
                    out += "</function>\n</tool_call>";
                }
            } else {
                FAF_CHECK(!calls || calls->is_null(), "chat template: '", path, ".tool_calls' must be an array, got ",
                            json::type_name(calls->type()));
            }
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            if (k > 0 && roles[k - 1] != "tool") out += "<|im_start|>user";
            out += "\n<tool_response>\n";
            plain(content, parsed.images);
            out += "\n</tool_response>";
            if (k + 1 == msgs.size() || roles[k + 1] != "tool") out += "<|im_end|>\n";
        } else {
            FAF_FAIL("chat template: '", path, ".role' is '", role, "': Unexpected message role.");
        }
    }
    if (opt.add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        out += opt.enable_thinking.has_value() && !*opt.enable_thinking ? "<think>\n\n</think>\n\n" : "<think>\n";
    }
    return out;
}

ChatTemplate parse_chat_template(const std::string &name) {
    if (name == "flash-next") return ChatTemplate::FlashNext;
    if (name == "qwen4") return ChatTemplate::Qwen4;
    if (name == "mistral5") return ChatTemplate::Mistral5;
    FAF_FAIL("parse_chat_template: chat-template '", name, "', expected flash-next, qwen4 or mistral5");
}

}  // namespace faf
