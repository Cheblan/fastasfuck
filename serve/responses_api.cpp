#include "serve/responses_api.hpp"

#include "common/check.hpp"
#include "serve/chat_template.hpp"
#include "serve/openai.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <sstream>

namespace strix {

namespace {

[[noreturn]] void bad_req(const std::string &param, const std::string &msg, const std::string &code = {}) {
    throw ApiError(400, msg, param, "invalid_request_error", code);
}

const json::Value *find_field(const json::Value &body, const char *name) {
    const json::Value *v = body.find(name);
    return v && !v->is_null() ? v : nullptr;
}

std::string get_str(const json::Value &v, const char *name) {
    if (!v.is_string()) bad_req(name, std::string("'") + name + "' must be a string");
    return v.as_string(name);
}

int64_t get_integer(const json::Value &v, const char *name) {
    if (v.is_number() && !v.is_int()) {
        const double d = v.as_double(name);
        if (d == std::floor(d) && std::fabs(d) < 9e15) return (int64_t)d;
    }
    if (!v.is_int()) bad_req(name, std::string("'") + name + "' must be an integer");
    try {
        return v.as_int(name);
    } catch (const Error &) {
        bad_req(name, std::string("'") + name + "' is out of range");
    }
}

double get_flt(const json::Value &v, const char *name) {
    if (!v.is_number()) bad_req(name, std::string("'") + name + "' must be a number");
    return v.as_double(name);
}

bool get_boolean(const json::Value &v, const char *name) {
    if (!v.is_bool()) bad_req(name, std::string("'") + name + "' must be a boolean");
    return v.as_bool(name);
}

// One content / output parts array, parsed into: text (appended to `text`), the byte offsets of the image
// parts (`at`, into `text`), and their decoded images (`images`). Image parts are the input_image / image /
// image_url shapes carrying a data: URL (parse_data_url refuses remote http(s) and malformed base64, naming
// the field); file / file_id parts refuse too - an image the server cannot fetch is the client's error, never
// a silent drop. Text parts (text / output_text / a bare text field) concatenate; a refusal part (an assistant
// echo) renders nothing.
void parse_content_parts(const std::vector<json::Value> &parts, const std::string &where, bool vision_enabled,
                         bool images_allowed, std::string &text, std::vector<size_t> &at,
                         std::vector<vision::ParsedImage> &images) {
    for (size_t k = 0; k < parts.size(); ++k) {
        const json::Value &p = parts[k];
        const std::string pp = where + "[" + std::to_string(k) + "]";
        if (!p.is_object()) bad_req(pp, "parts must be objects");
        std::string type;
        if (const json::Value *t = find_field(p, "type")) type = get_str(*t, "type");
        const bool image = type == "input_image" || type == "image" || p.find("image_url") || p.find("image");
        if (image) {
            if (!images_allowed)
                bad_req(pp, "image parts are only accepted in user messages and tool outputs");
            if (!vision_enabled) bad_req(pp, "input_image parts are not supported (no vision tower)");
            const json::Value *iu = p.find("image_url"), *im = p.find("image");
            std::string url;
            if (im && im->is_string()) url = im->as_string(pp + ".image");
            else if (iu && iu->is_object() && iu->find("url") && iu->find("url")->is_string())
                url = iu->find("url")->as_string(pp + ".image_url.url");
            else if (iu && iu->is_string()) url = iu->as_string(pp + ".image_url");
            else bad_req(pp, "an image part needs image_url (a data: URL string)");
            at.push_back(text.size());
            try {
                images.push_back(vision::parse_data_url(url, pp));
            } catch (const Error &e) {
                bad_req(pp, e.what());
            }
            continue;
        }
        if (type == "file" || type == "input_file" || p.find("file_id"))
            bad_req(pp, "file parts are not served (data: image URLs only)");
        if (const json::Value *txt = find_field(p, "text")) {
            text += get_str(*txt, "text");
            continue;
        }
        if (type == "refusal") continue;
        bad_req(pp, "unsupported content part type '" + (type.empty() ? "(none)" : type) + "'");
    }
}

// Responses API supports flat tools: {"type": "function", "name": "foo", "description": "bar", "parameters": {...}}
// Wrap into nested {"type": "function", "function": {...}} if flat, preserving backward compatibility with nested.
json::Value normalize_tools_for_render(const json::Value &tools) {
    if (!tools.is_array()) return json::Value();
    json::Value norm = json::Value::array();
    for (const json::Value &t : tools.as_array("tools")) {
        if (!t.is_object()) continue;
        if (t.find("function") && t.find("function")->is_object()) {
            norm.push(t);
        } else if (t.find("name") && t.find("name")->is_string()) {
            json::Value wrapped = json::Value::object();
            wrapped.set("type", json::Value::string("function"));
            json::Value fn = json::Value::object();
            fn.set("name", json::Value::string(t.find("name")->as_string("name")));
            if (const json::Value *d = t.find("description"); d && d->is_string())
                fn.set("description", json::Value::string(d->as_string("description")));
            if (const json::Value *p = t.find("parameters"); p && p->is_object())
                fn.set("parameters", *p);
            wrapped.set("function", std::move(fn));
            norm.push(std::move(wrapped));
        } else {
            norm.push(t);
        }
    }
    return norm;
}

}  // namespace

uint64_t compute_responses_config_hash(const std::optional<std::string> &instructions, const json::Value &tools) {
    std::string s = instructions.value_or("");
    s += "|";
    if (tools.is_array()) s += tools.dump();
    uint64_t h = 14695981039346656037ull;
    for (uint8_t c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

ResponsesRequest parse_responses_request(const json::Value &body, const SamplingParams &defaults,
                                          bool vision_enabled, ChatTemplate variant) {
    if (!body.is_object()) bad_req("", "Request body must be a JSON object");
    ResponsesRequest r;
    r.template_options.variant = variant;
    r.sampling = defaults;

    if (const json::Value *m = find_field(body, "model")) r.model = get_str(*m, "model");
    if (const json::Value *ins = find_field(body, "instructions")) r.instructions = get_str(*ins, "instructions");
    if (const json::Value *prev = find_field(body, "previous_response_id")) r.previous_response_id = get_str(*prev, "previous_response_id");
    if (const json::Value *st = find_field(body, "stream")) r.stream = get_boolean(*st, "stream");
    if (const json::Value *gen = find_field(body, "generate")) r.generate = get_boolean(*gen, "generate");
    // store: false in Responses API does NOT disable in-memory continuation; we always allow ResponseStore chaining
    if (const json::Value *store = find_field(body, "store")) r.store = get_boolean(*store, "store");

    const json::Value *mot = find_field(body, "max_output_tokens");
    if (!mot) mot = find_field(body, "max_tokens");
    if (mot) {
        r.max_output_tokens = get_integer(*mot, "max_output_tokens");
        if (*r.max_output_tokens < 1) bad_req("max_output_tokens", "'max_output_tokens' must be >= 1");
    }

    if (const json::Value *v = find_field(body, "temperature")) {
        r.sampling.temperature = get_flt(*v, "temperature");
        if (!(r.sampling.temperature >= 0 && r.sampling.temperature <= 2)) bad_req("temperature", "'temperature' must be in [0, 2]");
    }
    if (const json::Value *v = find_field(body, "top_p")) {
        r.sampling.top_p = get_flt(*v, "top_p");
        if (!(r.sampling.top_p > 0 && r.sampling.top_p <= 1)) bad_req("top_p", "'top_p' must be in (0, 1]");
    }
    if (const json::Value *v = find_field(body, "top_k")) {
        r.sampling.top_k = get_integer(*v, "top_k");
        if (r.sampling.top_k < 0) bad_req("top_k", "'top_k' must be >= 0");
    }
    if (const json::Value *v = find_field(body, "seed")) r.sampling.seed = (uint64_t)get_integer(*v, "seed");
    if (const json::Value *v = find_field(body, "min_p")) {
        r.sampling.min_p = get_flt(*v, "min_p");
        if (!(std::isfinite(r.sampling.min_p) && r.sampling.min_p >= 0.0 && r.sampling.min_p <= 1.0))
            bad_req("min_p", "'min_p' must be in [0, 1]");
    }
    if (const json::Value *v = find_field(body, "presence_penalty")) {
        r.sampling.presence_penalty = get_flt(*v, "presence_penalty");
        if (!(std::isfinite(r.sampling.presence_penalty) && r.sampling.presence_penalty >= -2.0 &&
              r.sampling.presence_penalty <= 2.0))
            bad_req("presence_penalty", "'presence_penalty' must be in [-2, 2]");
    }
    if (const json::Value *v = find_field(body, "frequency_penalty")) {
        r.sampling.frequency_penalty = get_flt(*v, "frequency_penalty");
        if (!(std::isfinite(r.sampling.frequency_penalty) && r.sampling.frequency_penalty >= -2.0 &&
              r.sampling.frequency_penalty <= 2.0))
            bad_req("frequency_penalty", "'frequency_penalty' must be in [-2, 2]");
    }
    if (const json::Value *v = find_field(body, "repetition_penalty")) {
        r.sampling.repetition_penalty = get_flt(*v, "repetition_penalty");
        if (!(std::isfinite(r.sampling.repetition_penalty) && r.sampling.repetition_penalty > 0.0 &&
              r.sampling.repetition_penalty <= 2.0))
            bad_req("repetition_penalty", "'repetition_penalty' must be in (0, 2]");
    }

    // Reasoning effort mapping: reasoning: {"effort": "none" | "low" | "medium" | "high"}
    // OpenAI clients commonly send "medium"; on Qwen4 (whose grid has no medium rung) it lands on high.
    // Flash-Next has no "high" of its own, where high is its xhigh.
    const auto map_effort = [variant](const std::string &e) -> std::string {
        if (variant == ChatTemplate::Qwen4) return e == "medium" ? "high" : e;
        return e == "high" ? "xhigh" : e;
    };
    if (const json::Value *re = find_field(body, "reasoning")) {
        if (re->is_object()) {
            if (const json::Value *eff = find_field(*re, "effort"); eff && eff->is_string()) {
                const std::string effort_str = eff->as_string("reasoning.effort");
                if (effort_str == "none") {
                    r.template_options.enable_thinking = false;
                } else if (effort_str == "low" || effort_str == "medium" || effort_str == "high" || effort_str == "xhigh") {
                    r.template_options.enable_thinking = true;
                    r.template_options.reasoning_effort = map_effort(effort_str);
                }
            }
        }
    }
    if (const json::Value *reff = find_field(body, "reasoning_effort"); reff && reff->is_string()) {
        const std::string effort_str = reff->as_string("reasoning_effort");
        if (effort_str == "none") r.template_options.enable_thinking = false;
        else if (effort_str == "low" || effort_str == "medium" || effort_str == "high" || effort_str == "xhigh") {
            r.template_options.enable_thinking = true;
            r.template_options.reasoning_effort = map_effort(effort_str);
        }
    }

    // Tools (flat or nested)
    if (const json::Value *pt = find_field(body, "parallel_tool_calls"))
        r.parallel_tool_calls = get_boolean(*pt, "parallel_tool_calls");
    enum class TcMode { Auto, None, Required, Named };
    TcMode tc_mode = TcMode::Auto;
    std::string tc_name;
    if (const json::Value *tc = find_field(body, "tool_choice")) {
        if (tc->is_string()) {
            const std::string s = tc->as_string("tool_choice");
            if (s == "auto") tc_mode = TcMode::Auto;
            else if (s == "none") tc_mode = TcMode::None;
            else if (s == "required") tc_mode = TcMode::Required;
            else bad_req("tool_choice", "'tool_choice' string must be \"auto\", \"none\", or \"required\"");
            r.tool_choice = s;
        } else if (tc->is_object()) {
            if (const json::Value *name = tc->find("name"); name && name->is_string()) {
                tc_mode = TcMode::Named;
                tc_name = name->as_string("tool_choice.name");
            } else if (const json::Value *fn = tc->find("function"); fn && fn->is_object()) {
                if (const json::Value *name = fn->find("name"); name && name->is_string()) {
                    tc_mode = TcMode::Named;
                    tc_name = name->as_string("tool_choice.function.name");
                }
            }
            if (tc_name.empty()) bad_req("tool_choice", "named 'tool_choice' needs a non-empty 'name'");
            r.tool_choice = tc_name;
        } else {
            bad_req("tool_choice", "'tool_choice' must be a string or object");
        }
    }
    if (const json::Value *t = find_field(body, "tools")) {
        if (!t->is_array()) bad_req("tools", "'tools' must be an array");
        if (tc_mode != TcMode::None) {
            r.tools = normalize_tools_for_render(*t);
        }
    }
    const bool has_tools_now = r.tools.is_array() && !r.tools.as_array("tools").empty();
    if (tc_mode == TcMode::Required) {
        if (!has_tools_now && r.previous_response_id.empty())
            bad_req("tool_choice", "'tool_choice' \"required\" needs a non-empty 'tools' array");
        r.tool_choice_required = true;
        if (has_tools_now && r.tools.as_array("tools").size() == 1) {
            const json::Value *fn = r.tools.as_array("tools")[0].find("function");
            if (fn && fn->find("name") && fn->find("name")->is_string())
                r.tool_choice_name = fn->find("name")->as_string("");
        }
    } else if (tc_mode == TcMode::Named) {
        if (has_tools_now) {
            bool found = false;
            for (const json::Value &el : r.tools.as_array("tools")) {
                const json::Value *fn = el.find("function");
                if (fn && fn->find("name") && fn->find("name")->is_string() && fn->find("name")->as_string("") == tc_name)
                    found = true;
            }
            if (!found) bad_req("tool_choice", "named tool '" + tc_name + "' was not found in 'tools'");
        } else if (r.previous_response_id.empty()) {
            bad_req("tool_choice", "named 'tool_choice' needs a non-empty 'tools' array");
        }
        r.tool_choice_required = true;
        r.tool_choice_name = tc_name;
    }

    if (const json::Value *v = find_field(body, "stop")) {
        if (v->is_string()) r.stop.push_back(v->as_string("stop"));
        else if (v->is_array())
            for (const json::Value &s : v->as_array("stop")) r.stop.push_back(get_str(s, "stop"));
        else bad_req("stop", "'stop' must be a string or an array of strings");
        if (r.stop.size() > 16) bad_req("stop", "at most 16 stop strings");
        for (const std::string &s : r.stop)
            if (s.empty()) bad_req("stop", "stop strings must be non-empty");
    }

    if (const json::Value *v = find_field(body, "logit_bias")) {
        if (!v->is_object()) bad_req("logit_bias", "'logit_bias' must be an object mapping token ids to biases");
        std::vector<std::pair<int32_t, float>> entries;
        for (const auto &[key, value] : v->as_object("logit_bias")) {
            const bool digits = !key.empty() && key.size() <= 9 &&
                                std::all_of(key.begin(), key.end(), [](char c) { return c >= '0' && c <= '9'; }) &&
                                (key.size() == 1 || key[0] != '0');
            if (!digits)
                bad_req("logit_bias", "'logit_bias' keys must be token ids in decimal (\"1234\")");
            const double b = get_flt(value, "logit_bias");
            if (!(std::isfinite(b) && b >= -LogitBias::kMax && b <= LogitBias::kMax))
                bad_req("logit_bias", "'logit_bias' of token " + key + " must be in [-100, 100]");
            if (b != 0) entries.push_back({(int32_t)std::stol(key), (float)b});
        }
        std::sort(entries.begin(), entries.end());
        auto bias = std::make_shared<LogitBias>();
        for (const auto &[id, b] : entries) bias->id.push_back(id), bias->v.push_back(b);
        if (!bias->empty()) r.logit_bias = std::move(bias);
    }

    if (const json::Value *tx = find_field(body, "text")) {
        if (!tx->is_object()) bad_req("text", "'text' must be an object");
        if (const json::Value *fmt = find_field(*tx, "format")) {
            if (!fmt->is_object()) bad_req("text.format", "'text.format' must be an object");
            const json::Value *tp = fmt->find("type");
            const std::string kind = tp && tp->is_string() ? tp->as_string("type") : std::string("(none)");
            if (kind == "text") {
                r.text_format = ResponsesRequest::TextFormat::Text;
            } else if (kind == "json_object") {
                r.text_format = ResponsesRequest::TextFormat::JsonObject;
            } else if (kind == "json_schema") {
                const json::Value *schema = fmt->find("schema");
                if (!schema || !(schema->is_object() || schema->is_bool()))
                    bad_req("text.format.schema", "text.format type 'json_schema' needs a 'schema' (an object)");
                if (const json::Value *strict = fmt->find("strict"); strict && !strict->is_null())
                    get_boolean(*strict, "text.format.strict");
                if (const json::Value *name = fmt->find("name"); name && !name->is_null())
                    r.text_schema_name = get_str(*name, "text.format.name");
                r.text_format = ResponsesRequest::TextFormat::JsonSchema;
                r.text_schema = *schema;
            } else {
                bad_req("text.format", "text.format type '" + kind + "' is not supported (text, json_object, json_schema)");
            }
        }
    }
    const bool has_tools = r.tools.is_array() && !r.tools.as_array("tools").empty();
    if (r.text_format != ResponsesRequest::TextFormat::Text && has_tools)
        bad_req("text.format", "text.format json_object / json_schema together with tools is not supported");

    // Input parsing: string or array of items (optional when generate=false or continuing previous_response_id)
    const json::Value *inp = find_field(body, "input");
    if (!inp) {
        if (r.generate && r.previous_response_id.empty()) bad_req("input", "'input' is required");
        return r;
    }
    if (inp->is_string()) {
        ResponsesInputItem item;
        item.kind = ResponsesInputItem::Kind::Message;
        item.role = "user";
        item.content = inp->as_string("input");
        r.input_items.push_back(std::move(item));
    } else if (inp->is_array()) {
        for (const json::Value &val : inp->as_array("input")) {
            if (!val.is_object()) bad_req("input", "input items must be objects");
            std::string type = "message";
            if (const json::Value *tp = find_field(val, "type")) type = get_str(*tp, "type");

            if (type == "message") {
                ResponsesInputItem item;
                item.kind = ResponsesInputItem::Kind::Message;
                if (const json::Value *rl = find_field(val, "role")) item.role = get_str(*rl, "role");
                if (const json::Value *c = find_field(val, "content")) {
                    if (c->is_string()) {
                        item.content = c->as_string("content");
                    } else if (c->is_array()) {
                        const bool user_role = item.role == "user" || item.role == "developer";
                        parse_content_parts(c->as_array("content"), "content", vision_enabled, user_role,
                                            item.content, item.image_at, item.images);
                    }
                }
                r.input_items.push_back(std::move(item));
            } else if (type == "function_call") {
                ResponsesInputItem item;
                item.kind = ResponsesInputItem::Kind::FunctionCall;
                if (const json::Value *cid = find_field(val, "call_id"); cid && cid->is_string()) {
                    item.call_id = cid->as_string("call_id");
                } else if (const json::Value *id = find_field(val, "id"); id && id->is_string()) {
                    item.call_id = id->as_string("id");
                }
                if (const json::Value *nm = find_field(val, "name")) item.name = get_str(*nm, "name");
                if (const json::Value *arg = find_field(val, "arguments")) {
                    if (arg->is_string()) item.arguments = arg->as_string("arguments");
                    else if (arg->is_object()) item.arguments = arg->dump();
                }
                r.input_items.push_back(std::move(item));
            } else if (type == "function_call_output") {
                ResponsesInputItem item;
                item.kind = ResponsesInputItem::Kind::FunctionCallOutput;
                if (const json::Value *cid = find_field(val, "call_id"); cid && cid->is_string()) {
                    item.call_id = cid->as_string("call_id");
                } else if (const json::Value *id = find_field(val, "id"); id && id->is_string()) {
                    item.call_id = id->as_string("id");
                }
                if (const json::Value *out = find_field(val, "output")) {
                    if (out->is_string()) {
                        item.output = out->as_string("output");
                    } else if (out->is_array()) {
                        // Tool outputs carry images too (a screenshot tool's result): input_image parts of the
                        // output array, their offsets into item.output.
                        parse_content_parts(out->as_array("output"), "output", vision_enabled, true, item.output,
                                            item.image_at, item.images);
                    }
                }
                r.input_items.push_back(std::move(item));
            } else if (type == "reasoning") {
                // OpenAI Responses API reasoning items from prior turns: safely ignore
                continue;
            }
        }
    } else {
        bad_req("input", "'input' must be a string or array of items");
    }

    return r;
}

std::vector<int32_t> build_responses_prompt(
    ResponsesRequest &req,
    ResponseStore &store,
    const Tokenizer &tok,
    bool &is_continuation,
    int64_t &prefix_len,
    int32_t image_pad_id,
    const std::vector<int64_t> &new_merged_counts
) {
    std::vector<std::pair<size_t, size_t>> plain_spans;
    // A content string as the template's parts: text runs with the image parts between them (render_chat
    // renders each to the vision triplet; content_of detects the part by its "image" key - the bytes are
    // parsed already, the value is not read). No images: the plain string, byte-identical to before.
    const auto set_parts = [](json::Value &m, const std::string &src, const std::vector<size_t> &at) {
        if (at.empty()) {
            m.set("content", json::Value::string(src));
            return;
        }
        json::Value parts = json::Value::array();
        size_t pos = 0;
        for (size_t k = 0; k <= at.size(); ++k) {
            const size_t end = k < at.size() ? at[k] : src.size();
            if (end > pos) {
                json::Value tp = json::Value::object();
                tp.set("type", json::Value::string("text"));
                tp.set("text", json::Value::string(src.substr(pos, end - pos)));
                parts.push(std::move(tp));
            }
            if (k < at.size()) {
                json::Value ip = json::Value::object();
                ip.set("type", json::Value::string("image"));
                ip.set("image", json::Value::string(""));
                parts.push(std::move(ip));
            }
            pos = end;
        }
        m.set("content", std::move(parts));
    };

    if (req.previous_response_id.empty()) {
        // Cold session: render full prompt from scratch
        json::Value messages = json::Value::array();
        std::vector<json::Value> msg_list;
        if (req.instructions.has_value() && !req.instructions->empty()) {
            json::Value sys = json::Value::object();
            sys.set("role", json::Value::string("system"));
            sys.set("content", json::Value::string(*req.instructions));
            msg_list.push_back(std::move(sys));
        }

        for (const auto &item : req.input_items) {
            if (item.kind == ResponsesInputItem::Kind::Message) {
                json::Value m = json::Value::object();
                std::string role = item.role;
                if (role == "developer") role = "system";
                m.set("role", json::Value::string(role));
                set_parts(m, item.content, item.image_at);
                msg_list.push_back(std::move(m));
            } else if (item.kind == ResponsesInputItem::Kind::FunctionCall) {
                json::Value tc = json::Value::object();
                tc.set("id", json::Value::string(item.call_id));
                tc.set("type", json::Value::string("function"));
                json::Value fn = json::Value::object();
                fn.set("name", json::Value::string(item.name));
                fn.set("arguments", json::Value::string(item.arguments));
                tc.set("function", std::move(fn));

                bool attached = false;
                if (!msg_list.empty()) {
                    auto *last_role = msg_list.back().find("role");
                    if (last_role && last_role->as_string("role") == "assistant") {
                        auto *calls = msg_list.back().find("tool_calls");
                        if (calls && calls->is_array()) {
                            calls->push(std::move(tc));
                        } else {
                            json::Value arr = json::Value::array();
                            arr.push(std::move(tc));
                            msg_list.back().set("tool_calls", std::move(arr));
                        }
                        attached = true;
                    }
                }
                if (!attached) {
                    json::Value asst = json::Value::object();
                    asst.set("role", json::Value::string("assistant"));
                    asst.set("content", json::Value::string(""));
                    json::Value arr = json::Value::array();
                    arr.push(std::move(tc));
                    asst.set("tool_calls", std::move(arr));
                    msg_list.push_back(std::move(asst));
                }
            } else if (item.kind == ResponsesInputItem::Kind::FunctionCallOutput) {
                json::Value m = json::Value::object();
                m.set("role", json::Value::string("tool"));
                set_parts(m, item.output, item.image_at);  // a tool result's screenshot renders its triplet too
                m.set("tool_call_id", json::Value::string(item.call_id));
                msg_list.push_back(std::move(m));
            }
        }

        for (auto &m : msg_list) {
            messages.push(std::move(m));
        }

        const json::Value *tools_ptr = req.tools.is_array() && !req.tools.as_array("tools").empty() ? &req.tools : nullptr;
        ChatTemplateOptions tpl = req.template_options;
        if (!req.generate) {
            tpl.add_generation_prompt = false;
            tpl.allow_no_user = true;
        }
        std::string rendered =
            render_chat(messages, tools_ptr, tpl, &plain_spans, !new_merged_counts.empty());
        is_continuation = false;
        prefix_len = 0;
        if (rendered.empty()) return {};
        std::vector<int32_t> ids = tok.encode(rendered, plain_spans);
        // A cold turn: every image of the prompt is new, so the counts cover the whole prompt.
        if (!new_merged_counts.empty()) ids = vision::expand_image_pads(ids, image_pad_id, new_merged_counts);
        return ids;
    }

    // Continuation with previous_response_id
    auto prev = store.get(req.previous_response_id);
    if (!prev.has_value()) {
        bad_req("previous_response_id", "Previous response '" + req.previous_response_id + "' not found or evicted from memory.",
                "previous_response_not_found");
    }

    // Inherit instructions and tools if omitted in new turn
    if (!req.instructions.has_value() && prev->instructions.has_value()) req.instructions = prev->instructions;
    if (req.tools.is_null() && prev->tools.has_value()) req.tools = *prev->tools;

    const uint64_t cur_hash = compute_responses_config_hash(req.instructions, req.tools);
    if (prev->config_hash != 0 && cur_hash != prev->config_hash) {
        bad_req("previous_response_id", "Configuration (instructions/tools) changed since previous response.",
                "previous_response_not_found");
    }

    // Splicing: previous turn tokens + delta. The real-id stream (prompt_tokens: expanded pads where the
    // session's images sit); a text session's equals its cache-key stream, and an entry stored before
    // prompt_tokens existed falls back to it.
    std::string delta_str;
    const int32_t im_end_id = tok.id_of("<|im_end|>");
    const std::vector<int32_t> nl_tokens = tok.encode("\n");
    const std::vector<int32_t> &base = prev->prompt_tokens.empty() ? prev->tokens : prev->prompt_tokens;
    const bool ends_with_im_end_nl =
        nl_tokens.size() == 1 && base.size() >= 2 &&
        base[base.size() - 2] == im_end_id && base.back() == nl_tokens[0];
    if (!base.empty() && !ends_with_im_end_nl && base.back() != im_end_id) {
        delta_str += "<|im_end|>\n";
    }

    // Handle tool results: group consecutive tool outputs inside one user turn
    std::vector<const ResponsesInputItem *> tool_outputs;
    for (const auto &item : req.input_items) {
        if (item.kind == ResponsesInputItem::Kind::FunctionCallOutput) tool_outputs.push_back(&item);
    }

    // Text runs go in as plain spans; an image part's vision triplet between them, outside the spans (server
    // control tokens, like the template's). No images: one span over the whole text, byte-identical to before.
    const auto append_with_pads = [&](const std::string &src, const std::vector<size_t> &at) {
        size_t pos = 0;
        for (size_t k = 0; k <= at.size(); ++k) {
            const size_t end = k < at.size() ? at[k] : src.size();
            if (end > pos) {
                const size_t s = delta_str.size();
                delta_str.append(src, pos, end - pos);
                plain_spans.emplace_back(s, delta_str.size());
            }
            if (k < at.size()) delta_str += kVisionTriplet;
            pos = end;
        }
    };

    if (!tool_outputs.empty()) {
        if (req.template_options.variant == ChatTemplate::Qwen4) {
            // Qwen4 renders each tool result as its own tool-channel block (no user-turn grouping).
            for (const auto *item : tool_outputs) {
                delta_str += "<|im_start|>tool\n";
                append_with_pads(item->output, item->image_at);
                delta_str += "\n<|im_end|>\n";
            }
        } else {
            delta_str += "<|im_start|>user";
            for (const auto *item : tool_outputs) {
                delta_str += "\n<tool_response>\n";
                append_with_pads(item->output, item->image_at);
                delta_str += "\n</tool_response>";
            }
            delta_str += "<|im_end|>\n";
        }
    }

    // Handle user/assistant messages in input
    for (const auto &item : req.input_items) {
        if (item.kind == ResponsesInputItem::Kind::Message) {
            std::string role = item.role;
            if (role == "developer") role = "system";
            delta_str += "<|im_start|>" + role + "\n";
            // Qwen4's template always wraps a history assistant turn's text in the think pair
            // (render_chat_qwen4 emits <think> reasoning </think> unconditionally); the
            // continuation delta must match it byte-for-byte.
            if (req.template_options.variant == ChatTemplate::Qwen4 && role == "assistant") delta_str += "<think></think>";
            append_with_pads(item.content, item.image_at);
            delta_str += "<|im_end|>\n";
        }
    }

    // Assistant generation prompt with thinking flag
    if (req.generate) {
        delta_str += "<|im_start|>assistant\n";
        const bool thinking = req.template_options.enable_thinking.value_or(true);
        if (req.template_options.variant == ChatTemplate::Qwen4) {
            // Qwen4 opens the think block without a trailing newline and closes it inline when thinking is off.
            delta_str += "<think>";
            if (!thinking) delta_str += "</think>";
        } else {
            if (thinking) delta_str += "<think>\n";
            else delta_str += "<think>\n\n</think>\n\n";
        }
    }

    std::vector<int32_t> delta_tokens = tok.encode(delta_str, plain_spans);
    // Expand only the delta: the stored turn's pads sit expanded in prev->tokens already.
    if (!new_merged_counts.empty())
        delta_tokens = vision::expand_image_pads(delta_tokens, image_pad_id, new_merged_counts);

    std::vector<int32_t> prompt = base;
    prefix_len = (int64_t)prompt.size();
    prompt.insert(prompt.end(), delta_tokens.begin(), delta_tokens.end());
    is_continuation = true;
    return prompt;
}

std::string response_event_frame(int64_t seq, const std::string &type, json::Value payload) {
    payload.set("type", json::Value::string(type));
    payload.set("sequence_number", json::Value::integer(seq));
    return payload.dump();
}

std::string response_created_event(int64_t seq, const std::string &resp_id, const std::string &model, int64_t created_at) {
    json::Value r = json::Value::object();
    r.set("id", json::Value::string(resp_id));
    r.set("object", json::Value::string("response"));
    r.set("status", json::Value::string("in_progress"));
    r.set("model", json::Value::string(model));
    r.set("created_at", json::Value::integer(created_at));
    r.set("output", json::Value::array());
    r.set("error", json::Value::null());
    r.set("incomplete_details", json::Value::null());
    json::Value b = json::Value::object();
    b.set("response", std::move(r));
    return response_event_frame(seq, "response.created", std::move(b));
}

std::string response_in_progress_event(int64_t seq, const std::string &resp_id, const std::string &model, int64_t created_at) {
    json::Value r = json::Value::object();
    r.set("id", json::Value::string(resp_id));
    r.set("object", json::Value::string("response"));
    r.set("status", json::Value::string("in_progress"));
    r.set("model", json::Value::string(model));
    r.set("created_at", json::Value::integer(created_at));
    r.set("output", json::Value::array());
    r.set("error", json::Value::null());
    r.set("incomplete_details", json::Value::null());
    json::Value b = json::Value::object();
    b.set("response", std::move(r));
    return response_event_frame(seq, "response.in_progress", std::move(b));
}

std::string response_output_item_added_event(int64_t seq, const std::string &resp_id, int output_index, const json::Value &item) {
    json::Value b = json::Value::object();
    b.set("response_id", json::Value::string(resp_id));
    b.set("output_index", json::Value::integer(output_index));
    b.set("item", item);
    return response_event_frame(seq, "response.output_item.added", std::move(b));
}

std::string response_output_item_done_event(int64_t seq, const std::string &resp_id, int output_index, const json::Value &item) {
    json::Value b = json::Value::object();
    b.set("response_id", json::Value::string(resp_id));
    b.set("output_index", json::Value::integer(output_index));
    b.set("item", item);
    return response_event_frame(seq, "response.output_item.done", std::move(b));
}

std::string response_content_part_added_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, int content_index) {
    json::Value p = json::Value::object();
    p.set("type", json::Value::string("output_text"));
    p.set("text", json::Value::string(""));
    json::Value b = json::Value::object();
    b.set("response_id", json::Value::string(resp_id));
    b.set("item_id", json::Value::string(item_id));
    b.set("output_index", json::Value::integer(output_index));
    b.set("content_index", json::Value::integer(content_index));
    b.set("part", std::move(p));
    return response_event_frame(seq, "response.content_part.added", std::move(b));
}

std::string response_output_text_delta_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, int content_index, const std::string &delta) {
    json::Value b = json::Value::object();
    b.set("response_id", json::Value::string(resp_id));
    b.set("item_id", json::Value::string(item_id));
    b.set("output_index", json::Value::integer(output_index));
    b.set("content_index", json::Value::integer(content_index));
    b.set("delta", json::Value::string(delta));
    return response_event_frame(seq, "response.output_text.delta", std::move(b));
}

std::string response_output_text_done_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, int content_index, const std::string &text) {
    json::Value b = json::Value::object();
    b.set("response_id", json::Value::string(resp_id));
    b.set("item_id", json::Value::string(item_id));
    b.set("output_index", json::Value::integer(output_index));
    b.set("content_index", json::Value::integer(content_index));
    b.set("text", json::Value::string(text));
    return response_event_frame(seq, "response.output_text.done", std::move(b));
}

std::string response_content_part_done_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, int content_index, const std::string &text) {
    json::Value p = json::Value::object();
    p.set("type", json::Value::string("output_text"));
    p.set("text", json::Value::string(text));
    json::Value b = json::Value::object();
    b.set("response_id", json::Value::string(resp_id));
    b.set("item_id", json::Value::string(item_id));
    b.set("output_index", json::Value::integer(output_index));
    b.set("content_index", json::Value::integer(content_index));
    b.set("part", std::move(p));
    return response_event_frame(seq, "response.content_part.done", std::move(b));
}

std::string response_reasoning_text_delta_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, const std::string &delta) {
    json::Value b = json::Value::object();
    b.set("response_id", json::Value::string(resp_id));
    b.set("item_id", json::Value::string(item_id));
    b.set("output_index", json::Value::integer(output_index));
    b.set("delta", json::Value::string(delta));
    return response_event_frame(seq, "response.reasoning_text.delta", std::move(b));
}

std::string response_reasoning_text_done_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, const std::string &text) {
    json::Value b = json::Value::object();
    b.set("response_id", json::Value::string(resp_id));
    b.set("item_id", json::Value::string(item_id));
    b.set("output_index", json::Value::integer(output_index));
    b.set("text", json::Value::string(text));
    return response_event_frame(seq, "response.reasoning_text.done", std::move(b));
}

std::string response_function_call_args_delta_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, const std::string &call_id, const std::string &delta) {
    json::Value b = json::Value::object();
    b.set("response_id", json::Value::string(resp_id));
    b.set("item_id", json::Value::string(item_id));
    b.set("output_index", json::Value::integer(output_index));
    b.set("call_id", json::Value::string(call_id));
    b.set("delta", json::Value::string(delta));
    return response_event_frame(seq, "response.function_call_arguments.delta", std::move(b));
}

std::string response_function_call_args_done_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, const std::string &call_id, const std::string &arguments) {
    json::Value b = json::Value::object();
    b.set("response_id", json::Value::string(resp_id));
    b.set("item_id", json::Value::string(item_id));
    b.set("output_index", json::Value::integer(output_index));
    b.set("call_id", json::Value::string(call_id));
    b.set("arguments", json::Value::string(arguments));
    return response_event_frame(seq, "response.function_call_arguments.done", std::move(b));
}

namespace {

json::Value build_responses_usage(const GenerationResult &res) {
    json::Value u = json::Value::object();
    u.set("input_tokens", json::Value::integer(res.prompt_tokens));
    u.set("output_tokens", json::Value::integer(res.completion_tokens));
    u.set("total_tokens", json::Value::integer(res.prompt_tokens + res.completion_tokens));
    json::Value itd = json::Value::object();
    itd.set("cached_tokens", json::Value::integer(res.cached_tokens));
    u.set("input_tokens_details", std::move(itd));
    json::Value otd = json::Value::object();
    otd.set("reasoning_tokens", json::Value::integer(res.reasoning_tokens));
    u.set("output_tokens_details", std::move(otd));
    return u;
}

std::string random_item_id() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    static const char *kAlnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string s;
    s.reserve(24);
    for (int k = 0; k < 24; ++k) s += kAlnum[rng() % 62];
    return s;
}

}  // namespace

std::string response_completed_event(
    int64_t seq, const std::string &resp_id, const std::string &model, int64_t created_at,
    const json::Value &output_items, const GenerationResult &res,
    bool incomplete
) {
    json::Value r = json::Value::object();
    r.set("id", json::Value::string(resp_id));
    r.set("object", json::Value::string("response"));
    r.set("status", json::Value::string(incomplete ? "incomplete" : "completed"));
    r.set("model", json::Value::string(model));
    r.set("created_at", json::Value::integer(created_at));
    r.set("output", output_items);
    r.set("usage", build_responses_usage(res));
    r.set("error", json::Value::null());
    if (incomplete) {
        json::Value inc = json::Value::object();
        std::string reason = (res.finish_reason == "length") ? "max_output_tokens" : "cancelled";
        inc.set("reason", json::Value::string(reason));
        r.set("incomplete_details", std::move(inc));
    } else {
        r.set("incomplete_details", json::Value::null());
    }

    json::Value b = json::Value::object();
    b.set("response", std::move(r));
    return response_event_frame(seq, incomplete ? "response.incomplete" : "response.completed", std::move(b));
}

std::string response_failed_event(
    int64_t seq, const std::string &resp_id, const std::string &model, int64_t created_at,
    const json::Value &output_items, const GenerationResult &res,
    const std::string &err_type, const std::string &err_code
) {
    json::Value err = json::Value::object();
    err.set("type", json::Value::string(err_type.empty() ? "server_error" : err_type));
    err.set("message", json::Value::string(res.error));
    if (!err_code.empty()) err.set("code", json::Value::string(err_code));

    json::Value r = json::Value::object();
    r.set("id", json::Value::string(resp_id));
    r.set("object", json::Value::string("response"));
    r.set("status", json::Value::string("failed"));
    r.set("model", json::Value::string(model));
    r.set("created_at", json::Value::integer(created_at));
    r.set("output", output_items);
    r.set("usage", build_responses_usage(res));
    r.set("error", std::move(err));
    r.set("incomplete_details", json::Value::null());

    json::Value b = json::Value::object();
    b.set("response", std::move(r));
    return response_event_frame(seq, "response.failed", std::move(b));
}

std::string response_ws_error_event(
    int status, const std::string &msg, const std::string &type,
    const std::string &code, const std::string &param
) {
    json::Value err = json::Value::object();
    err.set("type", json::Value::string("error"));
    err.set("status", json::Value::integer(status));
    json::Value ed = json::Value::object();
    ed.set("type", json::Value::string(type.empty() ? "server_error" : type));
    ed.set("message", json::Value::string(msg));
    if (!code.empty()) ed.set("code", json::Value::string(code));
    if (!param.empty()) ed.set("param", json::Value::string(param));
    err.set("error", std::move(ed));
    return err.dump();
}

std::string response_non_stream_body(
    const std::string &resp_id, const std::string &model, int64_t created_at,
    const json::Value &output_items, const GenerationResult &res,
    bool incomplete
) {
    json::Value r = json::Value::object();
    r.set("id", json::Value::string(resp_id));
    r.set("object", json::Value::string("response"));
    r.set("status", json::Value::string(incomplete ? "incomplete" : "completed"));
    r.set("model", json::Value::string(model));
    r.set("created_at", json::Value::integer(created_at));
    r.set("output", output_items);
    r.set("usage", build_responses_usage(res));
    r.set("error", json::Value::null());
    if (incomplete) {
        json::Value inc = json::Value::object();
        std::string reason = (res.finish_reason == "length") ? "max_output_tokens" : "cancelled";
        inc.set("reason", json::Value::string(reason));
        r.set("incomplete_details", std::move(inc));
    } else {
        r.set("incomplete_details", json::Value::null());
    }
    return r.dump();
}

ResponsesStreamEmitter::ResponsesStreamEmitter(std::string resp_id, std::string model, int64_t created_at, SendFn send)
    : resp_id_(std::move(resp_id)), model_(std::move(model)), created_at_(created_at), send_(std::move(send)) {}

bool ResponsesStreamEmitter::send_ev(const std::string &ev_name, const std::string &json_data) {
    return send_ ? send_(ev_name, json_data) : false;
}

bool ResponsesStreamEmitter::start() {
    if (!send_ev("response.created", response_created_event(seq_++, resp_id_, model_, created_at_))) return false;
    if (!send_ev("response.in_progress", response_in_progress_event(seq_++, resp_id_, model_, created_at_))) return false;
    return true;
}

bool ResponsesStreamEmitter::close_active() {
    switch (active_) {
    case ActiveItem::None:
        return true;
    case ActiveItem::Reasoning: {
        if (!send_ev("response.reasoning_text.done",
                     response_reasoning_text_done_event(seq_++, resp_id_, rs_id_, output_index_, acc_reasoning_)))
            return false;
        json::Value item = json::Value::object();
        item.set("id", json::Value::string(rs_id_));
        item.set("type", json::Value::string("reasoning"));
        item.set("status", json::Value::string("completed"));
        item.set("summary", json::Value::array());
        if (!send_ev("response.output_item.done",
                     response_output_item_done_event(seq_++, resp_id_, output_index_, item)))
            return false;
        completed_output_items_.push(std::move(item));
        output_index_++;
        active_ = ActiveItem::None;
        acc_reasoning_.clear();
        return true;
    }
    case ActiveItem::Message: {
        if (!send_ev("response.output_text.done",
                     response_output_text_done_event(seq_++, resp_id_, msg_id_, output_index_, 0, acc_content_)))
            return false;
        if (!send_ev("response.content_part.done",
                     response_content_part_done_event(seq_++, resp_id_, msg_id_, output_index_, 0, acc_content_)))
            return false;
        json::Value item = json::Value::object();
        item.set("id", json::Value::string(msg_id_));
        item.set("type", json::Value::string("message"));
        item.set("status", json::Value::string("completed"));
        item.set("role", json::Value::string("assistant"));
        json::Value cparts = json::Value::array();
        json::Value p = json::Value::object();
        p.set("type", json::Value::string("output_text"));
        p.set("text", json::Value::string(acc_content_));
        cparts.push(std::move(p));
        item.set("content", std::move(cparts));
        if (!send_ev("response.output_item.done",
                     response_output_item_done_event(seq_++, resp_id_, output_index_, item)))
            return false;
        completed_output_items_.push(std::move(item));
        output_index_++;
        active_ = ActiveItem::None;
        acc_content_.clear();
        return true;
    }
    case ActiveItem::FunctionCall: {
        if (!send_ev("response.function_call_arguments.done",
                     response_function_call_args_done_event(seq_++, resp_id_, fc_id_, output_index_, fc_call_id_, acc_args_)))
            return false;
        json::Value item = json::Value::object();
        item.set("id", json::Value::string(fc_id_));
        item.set("type", json::Value::string("function_call"));
        item.set("status", json::Value::string("completed"));
        item.set("call_id", json::Value::string(fc_call_id_));
        item.set("name", json::Value::string(fc_name_));
        item.set("arguments", json::Value::string(acc_args_));
        if (!send_ev("response.output_item.done",
                     response_output_item_done_event(seq_++, resp_id_, output_index_, item)))
            return false;
        completed_output_items_.push(std::move(item));
        output_index_++;
        active_ = ActiveItem::None;
        acc_args_.clear();
        return true;
    }
    }
    return true;
}

bool ResponsesStreamEmitter::emit_events(const std::vector<OutputEvent> &events) {
    for (size_t i = 0; i < events.size(); ++i) {
        const OutputEvent &ev = events[i];
        if (ev.kind == OutputEvent::Kind::Reasoning) {
            if (active_ != ActiveItem::Reasoning) {
                if (!close_active()) return false;
                rs_id_ = "rs_" + random_item_id();
                acc_reasoning_.clear();
                json::Value item = json::Value::object();
                item.set("id", json::Value::string(rs_id_));
                item.set("type", json::Value::string("reasoning"));
                item.set("status", json::Value::string("in_progress"));
                item.set("summary", json::Value::array());
                if (!send_ev("response.output_item.added",
                             response_output_item_added_event(seq_++, resp_id_, output_index_, item)))
                    return false;
                active_ = ActiveItem::Reasoning;
            }
            if (!send_ev("response.reasoning_text.delta",
                         response_reasoning_text_delta_event(seq_++, resp_id_, rs_id_, output_index_, ev.text)))
                return false;
            acc_reasoning_ += ev.text;
        } else if (ev.kind == OutputEvent::Kind::Content) {
            if (active_ != ActiveItem::Message) {
                if (!close_active()) return false;
                msg_id_ = "msg_" + random_item_id();
                acc_content_.clear();
                json::Value item = json::Value::object();
                item.set("id", json::Value::string(msg_id_));
                item.set("type", json::Value::string("message"));
                item.set("status", json::Value::string("in_progress"));
                item.set("role", json::Value::string("assistant"));
                item.set("content", json::Value::array());
                if (!send_ev("response.output_item.added",
                             response_output_item_added_event(seq_++, resp_id_, output_index_, item)))
                    return false;
                if (!send_ev("response.content_part.added",
                             response_content_part_added_event(seq_++, resp_id_, msg_id_, output_index_, 0)))
                    return false;
                active_ = ActiveItem::Message;
            }
            if (!send_ev("response.output_text.delta",
                         response_output_text_delta_event(seq_++, resp_id_, msg_id_, output_index_, 0, ev.text)))
                return false;
            acc_content_ += ev.text;
        } else if (ev.kind == OutputEvent::Kind::ToolCallStart) {
            if (!close_active()) return false;
            fc_call_id_ = ev.call.id;
            fc_id_ = "fc_" + ev.call.id;
            fc_name_ = ev.call.name;
            acc_args_.clear();
            json::Value item = json::Value::object();
            item.set("id", json::Value::string(fc_id_));
            item.set("type", json::Value::string("function_call"));
            item.set("status", json::Value::string("in_progress"));
            item.set("call_id", json::Value::string(fc_call_id_));
            item.set("name", json::Value::string(fc_name_));
            item.set("arguments", json::Value::string(""));
            if (!send_ev("response.output_item.added",
                         response_output_item_added_event(seq_++, resp_id_, output_index_, item)))
                return false;
            active_ = ActiveItem::FunctionCall;
        } else if (ev.kind == OutputEvent::Kind::ToolCallArgs) {
            std::string delta = ev.text;
            while (i + 1 < events.size() && events[i + 1].kind == OutputEvent::Kind::ToolCallArgs) {
                delta += events[++i].text;
            }
            if (active_ == ActiveItem::FunctionCall && !delta.empty()) {
                acc_args_ += delta;
                if (!send_ev("response.function_call_arguments.delta",
                             response_function_call_args_delta_event(seq_++, resp_id_, fc_id_, output_index_,
                                                                     fc_call_id_, delta)))
                    return false;
            }
        } else if (ev.kind == OutputEvent::Kind::ToolCall) {
            if (!close_active()) return false;
            std::string fc_id = "fc_" + ev.call.id;
            json::Value item = json::Value::object();
            item.set("id", json::Value::string(fc_id));
            item.set("type", json::Value::string("function_call"));
            item.set("status", json::Value::string("in_progress"));
            item.set("call_id", json::Value::string(ev.call.id));
            item.set("name", json::Value::string(ev.call.name));
            item.set("arguments", json::Value::string(""));
            if (!send_ev("response.output_item.added",
                         response_output_item_added_event(seq_++, resp_id_, output_index_, item)))
                return false;
            std::string args_json = ev.call.arguments.dump();
            if (!send_ev("response.function_call_arguments.delta",
                         response_function_call_args_delta_event(seq_++, resp_id_, fc_id, output_index_,
                                                                 ev.call.id, args_json)))
                return false;
            if (!send_ev("response.function_call_arguments.done",
                         response_function_call_args_done_event(seq_++, resp_id_, fc_id, output_index_,
                                                                ev.call.id, args_json)))
                return false;
            item.set("status", json::Value::string("completed"));
            item.set("arguments", json::Value::string(args_json));
            if (!send_ev("response.output_item.done",
                         response_output_item_done_event(seq_++, resp_id_, output_index_, item)))
                return false;
            completed_output_items_.push(std::move(item));
            output_index_++;
        }
    }
    return true;
}

bool ResponsesStreamEmitter::finish(const GenerationResult &res, const std::string &err_type,
                                    const std::string &err_code) {
    if (!close_active()) return false;
    if (res.finish_reason == "error") {
        return send_ev("response.failed",
                       response_failed_event(seq_++, resp_id_, model_, created_at_, completed_output_items_, res,
                                             err_type, err_code));
    }
    const bool incomplete = (res.finish_reason == "length" || res.finish_reason == "cancelled");
    return send_ev(incomplete ? "response.incomplete" : "response.completed",
                   response_completed_event(seq_++, resp_id_, model_, created_at_, completed_output_items_, res,
                                            incomplete));
}

}  // namespace strix
