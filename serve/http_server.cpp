#include "serve/http_server.hpp"

#include "common/check.hpp"
#include "serve/chat_template.hpp"
#include "serve/log.hpp"
#include "serve/openai.hpp"
#include "serve/responses_api.hpp"
#include "serve/suffix_draft.hpp"

#ifndef CPPHTTPLIB_THREAD_POOL_COUNT
#define CPPHTTPLIB_THREAD_POOL_COUNT 64
#endif
#ifndef CPPHTTPLIB_WEBSOCKET_MAX_PAYLOAD_LENGTH
#define CPPHTTPLIB_WEBSOCKET_MAX_PAYLOAD_LENGTH 33554432
#endif
#include <httplib.h>  // third_party/cpp-httplib (vendored, SYSTEM include)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>

namespace strix {

namespace {

int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

std::vector<int32_t> collect_suffix_lookup_tokens(const json::Value &messages, const Tokenizer &tok) {
    std::vector<int32_t> out;
    if (!messages.is_array()) return out;
    for (const json::Value &msg : messages.as_array("messages")) {
        const json::Value *role = msg.find("role"), *content = msg.find("content");
        if (!role || !role->is_string() || !content || !content->is_string()) continue;
        const std::string &r = role->as_string("role");
        const std::string &c = content->as_string("content");
        if (r != "tool" && !(r == "user" && c.rfind("<tool_response>", 0) == 0)) continue;
        if (auto stripped = strip_line_numbers(c)) {
            if (!out.empty()) out.push_back(-1);
            std::vector<std::pair<size_t, size_t>> plain{{0, stripped->size()}};
            std::vector<int32_t> toks = tok.encode(*stripped, plain);
            out.insert(out.end(), toks.begin(), toks.end());
        }
    }
    return out;
}

std::string random_id(const char *prefix) {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    static const char *kAlnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string s = prefix;
    for (int k = 0; k < 24; ++k) s += kAlnum[rng() % 62];
    return s;
}

std::string fingerprint_of(const std::string &sf) {
    uint64_t h = 14695981039346656037ull;
    for (uint8_t c : sf) h = (h ^ c) * 1099511628211ull;
    char buf[16];
    std::snprintf(buf, sizeof buf, "fp_%012llx", (unsigned long long)(h & 0xffffffffffffull));
    return buf;
}

// The engine's events for one request, handed to the HTTP thread through a queue.
class QueueSink : public GenerationSink {
public:
    struct Item {
        enum class Kind { Start, Progress, Events, Done } kind;
        PrefillProgress progress;
        std::vector<OutputEvent> events;
        GenerationResult result;
    };
    void on_start() override { push({Item::Kind::Start, {}, {}, {}}); }
    void on_prefill(const PrefillProgress &p) override { push({Item::Kind::Progress, p, {}, {}}); }
    void on_events(std::vector<OutputEvent> &events) override {
        push({Item::Kind::Events, {}, std::move(events), {}});
        events.clear();
    }
    void on_done(const GenerationResult &r) override { push({Item::Kind::Done, {}, {}, r}); }
    bool cancelled() override { return cancelled_.load(); }
    void cancel() { cancelled_ = true; }

    // Waits up to `timeout` for the next item; false on timeout.
    bool pop(Item &out, double timeout_s) {
        std::unique_lock<std::mutex> lock(mu_);
        if (!cv_.wait_for(lock, std::chrono::duration<double>(timeout_s), [&] { return !q_.empty(); })) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

private:
    void push(Item it) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            q_.push_back(std::move(it));
        }
        cv_.notify_one();
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> q_;
    std::atomic<bool> cancelled_{false};
};

void send_error(httplib::Response &res, int status, const std::string &msg, const std::string &type = "invalid_request_error",
                const std::string &param = {}, const std::string &code = {}) {
    res.status = status;
    res.set_content(error_body(msg, type, param, code), "application/json");
}

// A request the engine failed: the spent K/V generation budget is 503 with its own error type (the server is up
// and serves the conversation its slot holds; a restart reclaims the budget), anything else 500 server_error.
int engine_error_status(const GenerationResult &r) { return r.error_type == kErrorKvBudget ? 503 : 500; }
std::string engine_error_type(const GenerationResult &r) { return r.error_type.empty() ? "server_error" : r.error_type; }

// A request answered with an error before reaching the engine (one line, no slot yet): 4xx the client's (warning),
// 5xx the server's (error). id 0: a route that takes no request id (/tokenize, /detokenize never reach the engine).
void log_error(int64_t id, const httplib::Request &req, int status, const std::string &msg) {
    LogEvent(status >= 500 ? LogLevel::Error : LogLevel::Warning, "failed", id, -1)
        .word("method", req.method)
        .word("path", req.path)
        .str("from", req.remote_addr)
        .num("status", (long long)status)
        .str("err", msg)
        .emit();
}

// The request's info start-line fields (GenerationRequest::log): the route before the engine's prompt / cached
// counts, max_tokens granted and the temperature after - "POST /v1/chat/completions stream=1 prompt=3379 cached=0
// max=1024 T=0". Left empty when info is off (nothing prints them).
void set_start_fields(GenerationRequest &gen, const char *method, const std::string &path, bool stream,
                      int64_t max_tokens, double temperature) {
    if (!log_enabled(LogLevel::Info)) return;
    gen.log.route = {log_word("method", method), log_word("path", path), log_flag("stream", stream)};
    gen.log.start = {log_int("max", max_tokens), log_num("T", temperature, -1)};
}

// The debug "request" line's head: the client, the body size, the model asked for (only logged: any name is served,
// and responses carry the real one).
std::vector<LogField> detail_fields(const httplib::Request &req, const std::string &model) {
    return {log_str("from", req.remote_addr), log_num("body", req.body.size() / 1e3, 1, "KB"),
            log_str("model", model.empty() ? "-" : model)};
}

// max_tokens when the request didn't get what it asked: none asked (the room the context leaves) or clamped to it.
void add_max_asked(std::vector<LogField> &d, const std::optional<int64_t> &asked, int64_t granted) {
    if (!asked) d.push_back(log_word("max_asked", "-"));
    else if (*asked > granted) d.push_back(log_int("max_asked", *asked));
}

// The sampling values beside T (on the start line), and which of them the request set itself (asked=-: all the
// server's defaults, generation_config.json or the conf) - so a report of odd output says what the client sent.
void add_sampling(std::vector<LogField> &d, const SamplingParams &s, bool seeded, const std::vector<std::string> &asked) {
    d.push_back(log_num("top_p", s.top_p, -1));
    d.push_back(log_int("top_k", (long long)s.top_k));
    // min_p and the penalties only when on (their off values - 0, and 1 for repetition_penalty - are left out).
    if (s.min_p > 0.0) d.push_back(log_num("min_p", s.min_p, -1));
    if (s.presence_penalty != 0.0) d.push_back(log_num("presence_penalty", s.presence_penalty, -1));
    if (s.frequency_penalty != 0.0) d.push_back(log_num("frequency_penalty", s.frequency_penalty, -1));
    if (s.repetition_penalty != 1.0) d.push_back(log_num("repetition_penalty", s.repetition_penalty, -1));
    if (seeded) d.push_back(log_uint("seed", (unsigned long long)s.seed));
    std::string names;
    for (const std::string &a : asked) names += (names.empty() ? "" : ",") + a;
    d.push_back(log_str("asked", names.empty() ? "-" : names));
}

// logprobs when asked, and how many top alternatives per token when any.
void add_logprobs(std::vector<LogField> &d, bool on, int top) {
    if (!on) return;
    d.push_back(log_flag("logprobs", true));
    if (top > 0) d.push_back(log_int("top_logprobs", (long long)top));
}

// tool_choice when it forces a call ("required", or the function it names) and parallel_tool_calls when off.
void add_tool_choice(std::vector<LogField> &d, bool required, const std::string &name, bool parallel) {
    if (required) d.push_back(log_str("tool_choice", name.empty() ? "required" : name));
    if (!parallel) d.push_back(log_flag("parallel_tool_calls", false));
}

// A request that runs as several generations - chat n, completions n / best_of over each prompt of a batch - has
// one id for all of them: each one's start line ends "job=<i> jobs=<total>" (0-based, the order submitted), and the
// debug "request" detail prints in full on job 0 only (the others' says which job they are).
void set_job_fields(GenerationRequest &g, size_t job, size_t jobs) {
    if (jobs <= 1) return;
    const std::vector<LogField> which = {log_int("job", (long long)job), log_int("jobs", (long long)jobs)};
    if (log_enabled(LogLevel::Info)) g.log.start.insert(g.log.start.end(), which.begin(), which.end());
    if (log_enabled(LogLevel::Debug)) {
        if (job > 0) g.log.detail.clear();
        g.log.detail.insert(g.log.detail.end(), which.begin(), which.end());
    }
}

// logit_bias against the tokenizer (the API layer can't know its size): an id past it is a 400 naming it.
std::shared_ptr<const LogitBias> checked_logit_bias(const std::shared_ptr<const LogitBias> &b, int64_t n_valid) {
    if (b == nullptr || b->empty()) return nullptr;
    for (int32_t id : b->id)
        if (id >= n_valid)
            throw ApiError(400, "'logit_bias' token id " + std::to_string(id) + " is outside the vocabulary (ids 0.." +
                                    std::to_string(n_valid - 1) + ")",
                           "logit_bias");
    return b;
}

// The logit_bias detail: how many tokens, how many pushed down / up and the strongest of each ("3 tokens: 2 down (to
// -100), 1 up (to +5)"; a direction with none is left out).
std::string logit_bias_text(const LogitBias &b) {
    int64_t down = 0, up = 0;
    float lowest = 0, highest = 0;
    for (float v : b.v) {
        if (v < 0) ++down, lowest = std::min(lowest, v);
        else ++up, highest = std::max(highest, v);
    }
    auto part = [](int64_t n, const char *dir, float extreme) {
        char buf[64];
        std::snprintf(buf, sizeof buf, " %s (to %+g)", dir, extreme);
        return fmt_n((long long)n) + buf;
    };
    std::string out = fmt_n((long long)b.id.size()) + " tokens:";
    if (down > 0) out += " " + part(down, "down", lowest);
    if (up > 0) out += std::string(down > 0 ? "," : "") + " " + part(up, "up", highest);
    return out;
}

// What a Responses request's debug "request" line shares with chat's: logit_bias, a forced tool_choice, text.format.
void add_responses_fields(std::vector<LogField> &d, const ResponsesRequest &rr, const GenerationRequest &gen) {
    if (gen.logit_bias) d.push_back(log_str("logit_bias", logit_bias_text(*gen.logit_bias)));
    add_tool_choice(d, rr.tool_choice_required, rr.tool_choice_name, rr.parallel_tool_calls);
    if (rr.text_format != ResponsesRequest::TextFormat::Text)
        d.push_back(log_str("format", std::string(rr.text_format == ResponsesRequest::TextFormat::JsonObject
                                                      ? "json_object"
                                                      : "json_schema") +
                                          (rr.text_schema_name.empty() ? "" : " '" + rr.text_schema_name + "'")));
}

}  // namespace

HttpServer::HttpServer(Engine &engine, const Tokenizer &tok, ServerConfig cfg)
    : engine_(engine), tok_(tok), cfg_(std::move(cfg)), started_(unix_now()), svr_(std::make_unique<httplib::Server>()) {
    STRIX_CHECK(cfg_.port >= 0 && cfg_.port <= 65535, "HttpServer: port ", cfg_.port);
    STRIX_CHECK(cfg_.keepalive_s > 0, "HttpServer: keepalive_s ", cfg_.keepalive_s);
    STRIX_CHECK(cfg_.request_read_timeout_s >= 1 && cfg_.request_read_timeout_s <= 3600,
                "HttpServer: request_read_timeout_s ", cfg_.request_read_timeout_s, ", expected 1..3600");
    // The sampling defaults (generation_config.json) seed every request that doesn't set them: a bad one fails
    // startup here, naming it, instead of every such request in the Sampler.
    try {
        Sampler probe(cfg_.defaults, 1);
    } catch (const std::exception &e) {
        STRIX_CHECK(false, "HttpServer: the sampling defaults (temperature ", cfg_.defaults.temperature, ", top_k ",
                    cfg_.defaults.top_k, ", top_p ", cfg_.defaults.top_p, ") are invalid: ", e.what());
    }
    // Pool of 64 base threads, up to 256 dynamic threads
    svr_->new_task_queue = [] {
        return new httplib::ThreadPool(64, 256);
    };

    svr_->set_payload_max_length(cfg_.max_body_bytes);
    // The default 5 s is httplib's, sized for local APIs: a multi-MB history over a weak Wi-Fi uplink can pause
    // longer than that mid-body (upstream #15).
    svr_->set_read_timeout(cfg_.request_read_timeout_s, 0);

    // Standard CORS headers on all responses
    svr_->set_default_headers({
        {"Access-Control-Allow-Origin", "*"},
        {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"},
        {"Access-Control-Allow-Headers", "Content-Type, Authorization, x-api-key, anthropic-version, openai-beta, *"},
        {"Access-Control-Max-Age", "86400"},
    });

    // Handle OPTIONS preflight requests globally (204 No Content)
    svr_->Options(".*", [](const httplib::Request &, httplib::Response &res) {
        res.status = 204;
    });

    // Pre-routing handler: WebSocket capacity limit check + API Key authentication
    svr_->set_pre_routing_handler([this](const httplib::Request &req, httplib::Response &res) {
        // Case-insensitive Upgrade header check
        std::string up = req.get_header_value("Upgrade");
        for (char &c : up) c = (char)::tolower(c);
        if (up == "websocket") {
            const int current = active_ws_conns_.load();
            if (current >= kMaxActiveWsConns) {
                res.status = 503;
                res.set_content(error_body("Too many active WebSocket connections (" + std::to_string(current) + " >= " + std::to_string(kMaxActiveWsConns) + ")", "server_error", "", "server_busy"), "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
        }

        if (req.method == "OPTIONS" || req.path == "/health" || req.path == "/metrics") {
            return httplib::Server::HandlerResponse::Unhandled;
        }

        if (!cfg_.api_key.empty()) {
            std::string auth = req.get_header_value("Authorization");
            std::string x_key = req.get_header_value("x-api-key");
            std::string token;
            if (auth.rfind("Bearer ", 0) == 0) {
                token = auth.substr(7);
            } else if (!x_key.empty()) {
                token = x_key;
            }
            if (token != cfg_.api_key) {
                res.status = 401;
                res.set_content(error_body("Incorrect API key provided.", "invalid_request_error", ""), "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    routes();
}

HttpServer::~HttpServer() { stop(); }

int HttpServer::bind() {
    const int port = cfg_.port == 0 ? svr_->bind_to_any_port(cfg_.host) : (svr_->bind_to_port(cfg_.host, cfg_.port) ? cfg_.port : -1);
    STRIX_CHECK(port > 0, "HttpServer: can't bind ", cfg_.host, ":", cfg_.port);
    return port;
}

void HttpServer::serve() { svr_->listen_after_bind(); }
void HttpServer::stop() {
    if (svr_) svr_->stop();
}

// The /v1/responses vision path - the chat path's vision block (above, in routes()) for the Responses API.
// The stored turn's images (the store's bytes) and this turn's input_image parts, preprocessed once (a repeat
// takes its grid from vision_memo_ and decodes nothing; the gate bounds the transient RAM, 503 when full), the
// delta's pads expanded to their merged rows, then the walk and the cache-key stream. A continuation
// re-attaches the stored images even when its own turn sends none: prev->tokens hold their expanded pads, and
// a cold prefill (the slot evicted) must forward real pixels over those rows, never bare pads.
std::vector<int32_t> HttpServer::responses_vision(GenerationRequest &gen, ResponsesRequest &rr,
                                                   bool &is_continuation, int64_t &prefix_len,
                                                   std::vector<StoredImage> &session_images) {
    std::vector<vision::ParsedImage> prev_images, new_images;
    if (!rr.previous_response_id.empty())
        if (auto prev = response_store_.get(rr.previous_response_id))
            for (StoredImage &si : prev->images)
                prev_images.push_back(vision::ParsedImage{std::move(si.bytes), si.mime});
    // Image order must match the renderer's stream order, or pad runs get the wrong pixels. A continuation
    // renders every tool output before every message (build_responses_prompt); the cold path renders items
    // in order, so item order is stream order there.
    const auto collect = [&](ResponsesInputItem::Kind kind) {
        for (const auto &item : rr.input_items)
            if (item.kind == kind)
                for (const auto &im : item.images) new_images.push_back(im);  // copies: prepare_images consumes
    };
    if (rr.previous_response_id.empty()) {
        for (const auto &item : rr.input_items)
            for (const auto &im : item.images) new_images.push_back(im);
    } else {
        collect(ResponsesInputItem::Kind::FunctionCallOutput);
        collect(ResponsesInputItem::Kind::Message);
    }
    if (prev_images.empty() && new_images.empty())
        return build_responses_prompt(rr, response_store_, tok_, is_continuation, prefix_len);
    if (cfg_.vision == nullptr)
        throw ApiError(400, "image parts need the server's vision tower (config vision)", "input");
    // What the store keeps for the next turn: every image's bytes, the stored ones first (stream order),
    // copied before prepare_images consumes the parsed list.
    session_images.clear();
    session_images.reserve(prev_images.size() + new_images.size());
    for (const auto &imgs : {prev_images, new_images})
        for (const auto &im : imgs) session_images.push_back(StoredImage{im.bytes, im.mime});
    vision::PreprocessGate::Slot preprocess_slot;
    try {
        preprocess_slot = vision_gate_.acquire(cfg_.vision_preprocess_limit);
    } catch (const Error &e) {
        throw ApiError(503, e.what(), "input");
    }
    std::vector<vision::ServedImage> served;
    try {
        std::vector<vision::ParsedImage> all = prev_images;
        all.insert(all.end(), new_images.begin(), new_images.end());
        served = vision::prepare_images(std::move(all), *cfg_.vision, &vision_memo_);
    } catch (const std::exception &e) {
        throw ApiError(400, e.what(), "input");
    }
    std::vector<int64_t> counts;
    counts.reserve(served.size());
    for (const vision::ServedImage &im : served) counts.push_back(im.merged_tokens);
    const auto n_new = (int64_t)new_images.size();
    std::vector<int64_t> new_counts(counts.end() - n_new, counts.end());  // cold: prev is empty, so all of them
    std::vector<int32_t> prompt = build_responses_prompt(rr, response_store_, tok_, is_continuation, prefix_len,
                                                          cfg_.vision->image_token_id, new_counts);
    int64_t decoded = 0;
    for (const vision::ServedImage &im : served) decoded += !im.prefill.pixel_values.empty();
    try {
        vision::VisionPromptPlan plan = vision::plan_vision_prompt(prompt, served, cfg_.vision->cfg,
                                                                   cfg_.vision->image_token_id,
                                                                   engine_.backend().max_positions());
        gen.image_pos3 = std::move(plan.pos3);
        gen.cache_key = std::move(plan.cache_prompt);
        gen.prefill_images.clear();
        for (vision::ServedImage &im : served)
            gen.prefill_images.push_back(PrefillImage{std::move(im.prefill), im.row_start, im.rows});
    } catch (const std::exception &e) {
        throw ApiError(400, e.what(), "input");
    }
    // An image block is forwarded whole in one forward (the session's forward limit is the chunk size).
    const int64_t max_block = engine_.backend().max_chunk();
    for (const PrefillImage &im : gen.prefill_images)
        if (im.rows > max_block)
            throw ApiError(400,
                           cat("the image expands to ", im.rows, " rows, past this server's forward chunk of ",
                               max_block, " (config chunk) - it cannot be forwarded in one piece"),
                           "input");
    if (log_enabled(LogLevel::Debug))
        gen.log.detail.push_back(log_str(
            "vision", cat(served.size(), " image", served.size() == 1 ? "" : "s", " (", decoded, " decoded, ",
                          served.size() - decoded, " known), ", prompt.size(), " tokens")));
    return prompt;
}

void HttpServer::routes() {
    svr_->Post("/v1/chat/completions", [this](const httplib::Request &req, httplib::Response &res) {
        const int64_t id = ++next_id_;
        ChatRequest cr;
        GenerationRequest gen;
        bool thinking_skipped = false, thinking_defaulted_off = false;
        bool clamped = false;
        std::string format_row;  // the debug request line's response_format, if one was asked
        std::string vision_note;  // the debug request line's images, if the request carried any
        try {
            json::Value body;
            try {
                body = json::Value::parse(req.body);
            } catch (const Error &e) {
                throw ApiError(400, std::string("request body: ") + e.what());
            }
            cr = parse_chat_request(body, cfg_.defaults, /*vision_enabled=*/cfg_.vision != nullptr);
            gen.logit_bias = checked_logit_bias(cr.logit_bias, tok_.size());
            // The server's thinking default (config `thinking`) for a request that doesn't say either way.
            if (!cfg_.thinking_default && !cr.template_options.enable_thinking.has_value() && !thinking_requested(cr)) {
                cr.template_options.enable_thinking = false;
                thinking_defaulted_off = true;
            }
            // Structured output: the response format compiled (or found compiled) here, on the HTTP thread; a schema
            // the compiler can't enforce is a 400 naming the keyword and where it is.
            if (cr.response_format != ChatRequest::ResponseFormat::Text) {
                const int64_t misses = grammars_.misses();
                try {
                    gen.grammar = cr.response_format == ChatRequest::ResponseFormat::JsonObject
                                      ? grammars_.any_object()
                                      : grammars_.schema(cr.response_schema, "response_format.json_schema.schema");
                } catch (const Error &e) {
                    // The check's own prefix (function, file:line, condition) goes to the log; the client gets the reason.
                    const std::string full = e.what();
                    const size_t at = full.find("failed: ");
                    throw ApiError(400, at == std::string::npos ? full : full.substr(at + 8), "response_format");
                }
                format_row = std::string(cr.response_format == ChatRequest::ResponseFormat::JsonObject ? "json_object"
                                                                                                        : "json_schema") +
                             (cr.response_schema_name.empty() ? "" : " '" + cr.response_schema_name + "'") + " (grammar " +
                             (grammars_.misses() > misses ? "compiled" : "cached") + ", " + fmt_n(grammars_.size()) +
                             " cached)";
            }
            std::string prompt;
            std::vector<std::pair<size_t, size_t>> plain_spans;  // what the request wrote: never control tokens
            const bool vision = !cr.images.empty();  // image parts (parsed only when the server has a tower)
            try {
                prompt = render_chat(cr.messages, cr.tools.is_null() ? nullptr : &cr.tools, cr.template_options,
                                     &plain_spans, vision);
            } catch (const Error &e) {
                throw ApiError(400, e.what(), "messages");
            }
            gen.prompt = tok_.encode(prompt, plain_spans);
            gen.suffix_lookup_tokens = collect_suffix_lookup_tokens(cr.messages, tok_);
            // A user message last (not a tool result): the disk cache keeps this turn as a checkpoint.
            if (cr.messages.is_array() && !cr.messages.as_array("messages").empty()) {
                const json::Value &last = cr.messages.as_array("messages").back();
                const json::Value *role = last.find("role"), *content = last.find("content");
                const bool tool_results = content && content->is_string() &&
                                          content->as_string("content").rfind("<tool_response>", 0) == 0;
                gen.user_turn = role && role->is_string() && role->as_string("role") == "user" && !tool_results;
                // One message, no tools: nothing a later turn extends - its cache entries stay in RAM only.
                gen.one_shot = cr.messages.as_array("messages").size() == 1 &&
                               (cr.tools.is_null() || (cr.tools.is_array() && cr.tools.as_array("tools").empty()));
            }
            gen.max_tokens = clamp_max_tokens(cr.max_tokens, (int64_t)gen.prompt.size(), engine_.capacity(), clamped);
            // No room to think (max_tokens <= the answer room, no budget asked): render without the think block.
            if (thinking_left_out(cr, gen.max_tokens)) {
                cr.template_options.enable_thinking = false;
                thinking_skipped = true;
                try {
                    prompt = render_chat(cr.messages, cr.tools.is_null() ? nullptr : &cr.tools, cr.template_options,
                                         &plain_spans, vision);
                } catch (const Error &e) {
                    throw ApiError(400, e.what(), "messages");
                }
                gen.prompt = tok_.encode(prompt, plain_spans);
            gen.suffix_lookup_tokens = collect_suffix_lookup_tokens(cr.messages, tok_);
                gen.max_tokens = clamp_max_tokens(cr.max_tokens, (int64_t)gen.prompt.size(), engine_.capacity(), clamped);
            }
            if (vision) {
                // The image pipeline: decode + resize + pack on this thread for every image the server hasn't
                // decoded before (a repeat takes its grid from vision_memo_ and keeps its bytes - the engine
                // decodes it only if its prefill reaches the block), the template's single pad expanded to each
                // image's merged rows, and the mRoPE walk + the cache-key stream.
                // Every failure here is the client's image (a 400 naming what was expected).
                if (cfg_.vision == nullptr)
                    throw ApiError(400, "image parts need the server's vision tower (config vision)", "messages");
                // The transient-RAM bound first, before any bytes decode (serve/vision_request.hpp
                // PreprocessGate): all slots held is a server-load refusal (503, retryable), not the
                // client's error. The slot releases when the vision block below unwinds.
                vision::PreprocessGate::Slot preprocess_slot;
                try {
                    preprocess_slot = vision_gate_.acquire(cfg_.vision_preprocess_limit);
                } catch (const Error &e) {
                    log_error(id, req, 503, e.what());
                    return send_error(res, 503, e.what(), "server_error", "messages");
                }
                try {
                    std::vector<vision::ServedImage> images = vision::prepare_images(std::move(cr.images), *cfg_.vision,
                                                                                      &vision_memo_);
                    int64_t decoded = 0;
                    for (const vision::ServedImage &im : images) decoded += !im.prefill.pixel_values.empty();
                    std::vector<int64_t> counts;
                    counts.reserve(images.size());
                    for (const vision::ServedImage &im : images) counts.push_back(im.merged_tokens);
                    const int64_t pre_tokens = (int64_t)gen.prompt.size();
                    gen.prompt = vision::expand_image_pads(gen.prompt, cfg_.vision->image_token_id, counts);
                    vision::VisionPromptPlan plan =
                        vision::plan_vision_prompt(gen.prompt, images, cfg_.vision->cfg,
                                                   cfg_.vision->image_token_id, engine_.backend().max_positions());
                    gen.image_pos3 = std::move(plan.pos3);
                    gen.cache_key = std::move(plan.cache_prompt);
                    gen.prefill_images.clear();
                    for (vision::ServedImage &im : images)
                        gen.prefill_images.push_back(PrefillImage{std::move(im.prefill), im.row_start, im.rows});
                    // An image block is forwarded whole in one forward (the session's forward limit is
                    // the chunk size): a server configured with a tiny chunk cannot serve big images.
                    const int64_t max_block = engine_.backend().max_chunk();
                    for (const PrefillImage &im : gen.prefill_images)
                        if (im.rows > max_block)
                            throw ApiError(400,
                                           cat("the image expands to ", im.rows, " rows, past this server's "
                                               "forward chunk of ", max_block, " (config chunk) - it cannot "
                                               "be forwarded in one piece"),
                                           "messages");
                    if (pre_tokens != (int64_t)gen.prompt.size())
                        vision_note = std::to_string((long long)images.size()) +
                                      (images.size() == 1 ? " image (" : " images (") +
                                      std::to_string((long long)decoded) + " decoded, " +
                                      std::to_string((long long)(images.size() - decoded)) + " known), " +
                                      std::to_string((long long)plan.merged_rows_total) + " expanded rows (prompt " +
                                      std::to_string((long long)pre_tokens) + " -> " +
                                      std::to_string((long long)gen.prompt.size()) + " tokens, rope positions to " +
                                      std::to_string((long long)plan.rope_positions_reached) + ")";
                    gen.max_tokens = clamp_max_tokens(cr.max_tokens, (int64_t)gen.prompt.size(), engine_.capacity(),
                                                      clamped);
                } catch (const Error &e) {
                    throw ApiError(400, e.what(), "messages");
                } catch (const std::exception &e) {
                    throw ApiError(400, e.what(), "messages");
                }
            }
        } catch (const ApiError &e) {
            log_error(id, req, e.status, e.what());
            return send_error(res, e.status, e.what(), e.type, e.param, e.code);
        } catch (const std::exception &e) {
            log_error(id, req, 500, e.what());
            return send_error(res, 500, e.what(), "server_error");
        }
        set_start_fields(gen, req.method.c_str(), req.path, cr.stream, gen.max_tokens, cr.sampling.temperature);
        if (log_enabled(LogLevel::Debug)) {
            const size_t msgs = cr.messages.is_array() ? cr.messages.as_array("messages").size() : 0;
            const size_t tools = cr.tools.is_array() ? cr.tools.as_array("tools").size() : 0;
            const bool thinking = !(cr.template_options.enable_thinking.has_value() && !*cr.template_options.enable_thinking);
            std::vector<LogField> &d = gen.log.detail;
            d = detail_fields(req, cr.model);
            d.push_back(log_int("msgs", (long long)msgs));
            d.push_back(log_int("tools", (long long)tools));
            d.push_back(log_word("think", thinking_skipped         ? "skipped"  // no room for it
                                          : thinking               ? "on"
                                          : thinking_defaulted_off ? "off-default"
                                                                   : "off"));
            add_max_asked(d, cr.max_tokens, gen.max_tokens);
            add_sampling(d, cr.sampling, cr.seeded, cr.sampling_asked);
            if (gen.logit_bias) d.push_back(log_str("logit_bias", logit_bias_text(*gen.logit_bias)));
            add_logprobs(d, cr.logprobs, cr.top_logprobs);
            add_tool_choice(d, cr.tool_choice_required, cr.tool_choice_name, cr.parallel_tool_calls);
            if (cr.n > 1) d.push_back(log_int("n", (long long)cr.n));
            if (!format_row.empty()) d.push_back(log_str("format", format_row));
            if (!vision_note.empty()) d.push_back(log_str("vision", vision_note));
        }
        gen.id = id, gen.stream = cr.stream;
        gen.logprobs = cr.logprobs;
        gen.top_logprobs = cr.top_logprobs;
        gen.parallel_tool_calls = cr.parallel_tool_calls;
        if (cr.tool_choice_required) {
            if (cr.tool_choice_name.empty()) {
                gen.force_tool_prefix = tok_.encode("<tool_call>\n<function=");
            } else {
                const std::string p0 = "<tool_call>\n<function=";
                const std::string pref = p0 + cr.tool_choice_name + ">\n";
                gen.force_tool_prefix = tok_.encode(pref, {{p0.size(), p0.size() + cr.tool_choice_name.size()}});
            }
        }
        gen.sampling = cr.sampling;
        auto tools = std::make_shared<json::Value>(cr.tools);  // outlives the request inside the engine
        gen.parser.thinking = !(cr.template_options.enable_thinking.has_value() && !*cr.template_options.enable_thinking);
        gen.parser.tools = tools->is_null() ? nullptr : tools.get();
        gen.parser.tools_owner = tools;
        gen.parser.stop = cr.stop;
        gen.parser.id_seed = std::random_device{}();
        gen.parser.stream_calls = cr.stream;
        gen.thinking_budget = thinking_budget_for(cr, gen.max_tokens);
        if (cfg_.thinking_cap > 0 && !cr.thinking_budget.has_value() && gen.thinking_budget > cfg_.thinking_cap) {
            gen.thinking_budget = cfg_.thinking_cap;
            gen.thinking_budget_grace = cfg_.thinking_cap_grace;
            if (log_enabled(LogLevel::Debug)) {  // the answer's room was larger; the grace runs to a sentence end
                gen.log.detail.push_back(log_int("think_cap", cfg_.thinking_cap));
                gen.log.detail.push_back(log_int("think_grace", cfg_.thinking_cap_grace));
            }
        }
        std::vector<std::shared_ptr<QueueSink>> sinks((size_t)cr.n);
        for (int ci = 0; ci < cr.n; ++ci) sinks[(size_t)ci] = std::make_shared<QueueSink>();
        const bool thinking_on = !(cr.template_options.enable_thinking.has_value() && !*cr.template_options.enable_thinking);
        const ResponseMeta meta{random_id("chatcmpl-"), cfg_.model_id, unix_now(),
                                thinking_skipped ? "skipped" : thinking_on ? "on" : "off",
                                fingerprint_of(engine_.backend().state_fingerprint())};
        try {
            for (int ci = 0; ci < cr.n; ++ci) {
                GenerationRequest g = gen;
                g.sampling.seed = cr.seeded ? (cr.sampling.seed + (uint64_t)ci) : std::random_device{}();
                g.parser.id_seed = std::random_device{}();
                set_job_fields(g, (size_t)ci, (size_t)cr.n);
                engine_.submit(std::move(g), sinks[(size_t)ci]);
            }
        } catch (const std::exception &e) {
            for (auto &s : sinks) s->cancel();
            log_error(id, req, 503, e.what());
            return send_error(res, 503, e.what(), "server_error");
        }
        const double keepalive = cfg_.keepalive_s;
        const auto cancel_all = [&sinks]() {
            for (auto &s : sinks) s->cancel();
        };

        if (!cr.stream) {
            std::vector<ChatChoiceResult> choices((size_t)cr.n);
            GenerationResult agg;
            for (int ci = 0; ci < cr.n; ++ci) {
                ChatChoiceResult &ch = choices[(size_t)ci];
                QueueSink::Item it;
                for (;;) {
                    if (!sinks[(size_t)ci]->pop(it, 0.25)) {
                        if (req.is_connection_closed()) cancel_all();
                        continue;
                    }
                    if (it.kind == QueueSink::Item::Kind::Events)
                        for (OutputEvent &e : it.events) {
                            if (e.kind == OutputEvent::Kind::Reasoning) ch.reasoning += e.text;
                            else if (e.kind == OutputEvent::Kind::Content) {
                                ch.content += e.text;
                                if (cr.logprobs && !e.logprobs.empty())
                                    ch.logprobs.insert(ch.logprobs.end(),
                                                       std::make_move_iterator(e.logprobs.begin()),
                                                       std::make_move_iterator(e.logprobs.end()));
                            } else if (e.kind == OutputEvent::Kind::ToolCall) ch.calls.push_back(std::move(e.call));
                        }
                    if (it.kind == QueueSink::Item::Kind::Done) break;
                }
                if (it.result.finish_reason == "error") {
                    cancel_all();
                    return send_error(res, engine_error_status(it.result), it.result.error, engine_error_type(it.result));
                }
                ch.finish_reason = it.result.finish_reason;
                if (ci == 0) {
                    agg = it.result;
                } else {
                    agg.completion_tokens += it.result.completion_tokens;
                    agg.reasoning_tokens += it.result.reasoning_tokens;
                    agg.decode_ms += it.result.decode_ms;
                }
            }
            res.set_content(completion_body_multi(meta, choices, agg, clamped, cr.logprobs, &tok_), "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [this, sinks, meta, clamped, keepalive, tools, rp = cr.return_progress, has_lp = cr.logprobs, inc_usage = cr.stream_include_usage](size_t, httplib::DataSink &out) {
            const auto send = [&](const std::string &data) {
                const std::string frame = "data: " + data + "\n\n";
                if (!out.write(frame.data(), frame.size())) {
                    for (auto &s : sinks) s->cancel();
                    return false;
                }
                return true;
            };
            const auto comment = [&](const std::string &text) {
                const std::string frame = ": " + text + "\n\n";
                if (!out.write(frame.data(), frame.size())) {
                    for (auto &s : sinks) s->cancel();
                    return false;
                }
                return true;
            };
            GenerationResult agg;
            bool aborted = false;
            for (size_t ci = 0; ci < sinks.size() && !aborted; ++ci) {
                bool first_sent = false;
                const auto ensure_first = [&]() {
                    if (first_sent) return true;
                    first_sent = true;
                    json::Value first = json::Value::object();
                    first.set("role", json::Value::string("assistant"));
                    first.set("content", json::Value::string(""));
                    return send(chunk_body(meta, first, nullptr, (int)ci));
                };
                int tool_index = 0;
                QueueSink::Item it;
                std::string progress;
                for (;;) {
                    if (!sinks[ci]->pop(it, keepalive)) {
                        if (!comment(progress.empty() ? "keep-alive" : progress)) return false;
                        continue;
                    }
                    bool done_choice = false;
                    switch (it.kind) {
                    case QueueSink::Item::Kind::Start: progress = "started"; break;
                    case QueueSink::Item::Kind::Progress:
                        progress = "prefill " + std::to_string(it.progress.processed) + "/" + std::to_string(it.progress.total);
                        if (ci == 0 && rp) {
                            if (!send(prompt_progress_chunk_body(meta, false, it.progress))) return false;
                        } else if (!comment(progress)) {
                            return false;
                        }
                        break;
                    case QueueSink::Item::Kind::Events:
                        if (!ensure_first()) return false;
                        for (size_t k = 0; k < it.events.size(); ++k) {
                            const OutputEvent &e = it.events[k];
                            json::Value d = json::Value::object();
                            json::Value lp_json;
                            bool attach_lp = false;
                            if (e.kind == OutputEvent::Kind::Reasoning) d.set("reasoning_content", json::Value::string(e.text));
                            else if (e.kind == OutputEvent::Kind::Content) {
                                d.set("content", json::Value::string(e.text));
                                if (has_lp && !e.logprobs.empty()) {
                                    lp_json = chat_logprobs_json(e.logprobs, tok_);
                                    attach_lp = true;
                                }
                            } else {
                                json::Value tcs = json::Value::array();
                                if (e.kind == OutputEvent::Kind::ToolCall) {
                                    tcs.push(tool_call_delta(e.call, tool_index++));
                                } else if (e.kind == OutputEvent::Kind::ToolCallStart) {
                                    tcs.push(tool_call_start_delta(e.call, tool_index++));
                                } else {
                                    std::string piece = e.text;
                                    while (k + 1 < it.events.size() && it.events[k + 1].kind == OutputEvent::Kind::ToolCallArgs)
                                        piece += it.events[++k].text;
                                    tcs.push(tool_call_args_delta(piece, tool_index - 1));
                                }
                                d.set("tool_calls", std::move(tcs));
                            }
                            if (!send(chunk_body(meta, d, nullptr, (int)ci, attach_lp ? &lp_json : nullptr))) return false;
                        }
                        break;
                    case QueueSink::Item::Kind::Done: {
                        const GenerationResult &r = it.result;
                        if (r.finish_reason == "error") {
                            for (auto &s : sinks) s->cancel();
                            const std::string err_frame = "event: error\ndata: " + error_body(r.error, engine_error_type(r), "") + "\n\n";
                            out.write(err_frame.data(), err_frame.size());
                            send(chunk_body(meta, json::Value::object(), "error", (int)ci));
                            aborted = true;
                        } else if (r.finish_reason == "cancelled") {
                            for (auto &s : sinks) s->cancel();
                            aborted = true;
                        } else {
                            if (!ensure_first() ||
                                !send(chunk_body(meta, json::Value::object(), r.finish_reason.c_str(), (int)ci)))
                                return false;
                            if (ci == 0) agg = r;
                            else {
                                agg.completion_tokens += r.completion_tokens;
                                agg.reasoning_tokens += r.reasoning_tokens;
                                agg.decode_ms += r.decode_ms;
                            }
                        }
                        done_choice = true;
                        break;
                    }
                    }
                    if (done_choice) break;
                }
            }
            if (!aborted) {
                if (inc_usage) send(usage_chunk_body(meta, agg, clamped));
                const std::string done = "data: [DONE]\n\n";
                out.write(done.data(), done.size());
            }
            out.done();
            return true;
        });
    });

    // OpenAI Responses API: stateful / incremental responses route
    svr_->Post("/v1/responses", [this](const httplib::Request &req, httplib::Response &res) {
        const int64_t id = ++next_id_;
        ResponsesRequest rr;
        GenerationRequest gen;
        gen.capture_tokens = true;  // enable token capture into res.tokens for ResponseStore
        const std::string resp_id = "resp_" + random_id("");
        const int64_t created_at = unix_now();
        bool is_continuation = false;
        int64_t prefix_len = 0;
        std::vector<StoredImage> session_images;  // what this turn's store entry keeps (vision)
        std::vector<int32_t> prompt_ids;          // the real-id prompt, for the store's prompt_tokens
        auto tools = std::make_shared<json::Value>();

        try {
            json::Value body;
            try {
                body = json::Value::parse(req.body);
            } catch (const Error &e) {
                throw ApiError(400, std::string("request body: ") + e.what());
            }

            rr = parse_responses_request(body, cfg_.defaults, cfg_.vision != nullptr);
            if (!cfg_.thinking_default && !rr.template_options.enable_thinking.has_value()) {
                rr.template_options.enable_thinking = false;
            }
            gen.logit_bias = checked_logit_bias(rr.logit_bias, tok_.size());
            gen.prompt = responses_vision(gen, rr, is_continuation, prefix_len, session_images);
            prompt_ids = gen.prompt;  // real ids for the store (gen moves into the engine)
            const bool has_tools = rr.tools.is_array() && !rr.tools.as_array("tools").empty();
            if (rr.text_format != ResponsesRequest::TextFormat::Text && has_tools)
                throw ApiError(400, "text.format json_object / json_schema together with tools is not supported",
                               "text.format");
            if (rr.tool_choice_required) {
                if (!has_tools) throw ApiError(400, "'tool_choice' requires a non-empty 'tools' array", "tool_choice");
                if (!rr.tool_choice_name.empty()) {
                    bool found = false;
                    for (const json::Value &el : rr.tools.as_array("tools")) {
                        const json::Value *fn = el.find("function");
                        if (fn && fn->find("name") && fn->find("name")->is_string() &&
                            fn->find("name")->as_string("") == rr.tool_choice_name)
                            found = true;
                    }
                    if (!found)
                        throw ApiError(400, "named tool '" + rr.tool_choice_name + "' was not found in 'tools'",
                                       "tool_choice");
                    const std::string p0 = "<tool_call>\n<function=";
                    const std::string pref = p0 + rr.tool_choice_name + ">\n";
                    gen.force_tool_prefix = tok_.encode(pref, {{p0.size(), p0.size() + rr.tool_choice_name.size()}});
                } else {
                    gen.force_tool_prefix = tok_.encode("<tool_call>\n<function=");
                }
            }
            if (rr.text_format != ResponsesRequest::TextFormat::Text) {
                try {
                    gen.grammar = rr.text_format == ResponsesRequest::TextFormat::JsonObject
                                      ? grammars_.any_object()
                                      : grammars_.schema(rr.text_schema, "text.format.schema");
                } catch (const Error &e) {
                    const std::string full = e.what();
                    const size_t at = full.find("failed: ");
                    throw ApiError(400, at == std::string::npos ? full : full.substr(at + 8), "text.format");
                }
            }
            *tools = rr.tools;
            gen.sampling = rr.sampling;
            gen.stream = rr.stream;
            gen.id = id;
            gen.parallel_tool_calls = rr.parallel_tool_calls;
            bool clamped = false;
            gen.max_tokens = clamp_max_tokens(rr.max_output_tokens, (int64_t)gen.prompt.size(), engine_.capacity(), clamped);

            const bool thinking = !(rr.template_options.enable_thinking.has_value() && !*rr.template_options.enable_thinking);
            gen.parser.thinking = thinking;
            gen.parser.tools = tools->is_null() ? nullptr : tools.get();
            gen.parser.tools_owner = tools;
            gen.parser.stop = rr.stop;
            gen.parser.id_seed = std::random_device{}();
            gen.parser.stream_calls = rr.stream;
            gen.thinking_budget = rr.thinking_budget.value_or(-1);
            if (cfg_.thinking_cap > 0 && gen.thinking_budget < 0) {
                gen.thinking_budget = cfg_.thinking_cap;
                gen.thinking_budget_grace = cfg_.thinking_cap_grace;
            }

            set_start_fields(gen, req.method.c_str(), req.path, rr.stream, gen.max_tokens, rr.sampling.temperature);
            if (log_enabled(LogLevel::Debug)) {
                std::vector<LogField> d = detail_fields(req, rr.model);
                d.push_back(log_word("turn", is_continuation ? "continuation" : "cold"));
                if (is_continuation) {
                    d.push_back(log_str("prev_resp", rr.previous_response_id));
                    d.push_back(log_int("delta_tokens", (long long)gen.prompt.size() - prefix_len));
                }
                add_responses_fields(d, rr, gen);
                gen.log.detail.insert(gen.log.detail.begin(), d.begin(), d.end());  // before responses_vision's
            }
        } catch (const ApiError &e) {
            log_error(id, req, e.status, e.what());
            return send_error(res, e.status, e.what(), e.type, e.param, e.code);
        } catch (const std::exception &e) {
            log_error(id, req, 500, e.what());
            return send_error(res, 500, e.what(), "server_error");
        }

        auto sink = std::make_shared<QueueSink>();
        try {
            engine_.submit(std::move(gen), sink);
        } catch (const Error &e) {
            log_error(id, req, 503, e.what());
            return send_error(res, 503, e.what(), "server_error");
        }

        if (!rr.stream) {
            std::string content_text;
            std::string reasoning_text;
            std::vector<ToolCallOut> calls;
            bool done = false;
            GenerationResult r;
            QueueSink::Item it;
            while (!done) {
                if (!sink->pop(it, 0.25)) {
                    if (req.is_connection_closed()) sink->cancel();
                    continue;
                }
                switch (it.kind) {
                case QueueSink::Item::Kind::Start:
                case QueueSink::Item::Kind::Progress:
                    break;
                case QueueSink::Item::Kind::Events:
                    for (const auto &ev : it.events) {
                        if (ev.kind == OutputEvent::Kind::Reasoning) reasoning_text += ev.text;
                        else if (ev.kind == OutputEvent::Kind::Content) content_text += ev.text;
                        else if (ev.kind == OutputEvent::Kind::ToolCall) calls.push_back(ev.call);
                    }
                    break;
                case QueueSink::Item::Kind::Done:
                    r = it.result;
                    done = true;
                    break;
                }
            }

            if (r.finish_reason == "error") {
                return send_error(res, engine_error_status(r), r.error, engine_error_type(r));
            }

            json::Value output_items = json::Value::array();
            if (!reasoning_text.empty()) {
                json::Value rs = json::Value::object();
                rs.set("id", json::Value::string("rs_" + random_id("")));
                rs.set("type", json::Value::string("reasoning"));
                rs.set("status", json::Value::string("completed"));
                rs.set("summary", json::Value::array());
                output_items.push(std::move(rs));
            }
            if (!content_text.empty() || calls.empty()) {
                json::Value msg = json::Value::object();
                msg.set("id", json::Value::string("msg_" + random_id("")));
                msg.set("type", json::Value::string("message"));
                msg.set("status", json::Value::string("completed"));
                msg.set("role", json::Value::string("assistant"));
                json::Value cparts = json::Value::array();
                json::Value p = json::Value::object();
                p.set("type", json::Value::string("output_text"));
                p.set("text", json::Value::string(content_text));
                cparts.push(std::move(p));
                msg.set("content", std::move(cparts));
                output_items.push(std::move(msg));
            }
            for (const auto &call : calls) {
                json::Value fc = json::Value::object();
                fc.set("id", json::Value::string("fc_" + call.id));
                fc.set("type", json::Value::string("function_call"));
                fc.set("status", json::Value::string("completed"));
                fc.set("call_id", json::Value::string(call.id));
                fc.set("name", json::Value::string(call.name));
                fc.set("arguments", json::Value::string(call.arguments.dump()));
                output_items.push(std::move(fc));
            }

            std::string body_str = response_non_stream_body(resp_id, cfg_.model_id, created_at, output_items, r,
                                                            r.finish_reason == "length");
            if (!r.tokens.empty()) {
                // The real-id stream: this turn's real prompt + the generated tail (r.tokens is the cache-key
                // stream - equal to this except at image blocks, where it holds pseudo-id runs).
                std::vector<int32_t> real = prompt_ids;
                if (r.tokens.size() > prompt_ids.size())
                    real.insert(real.end(), r.tokens.begin() + (int64_t)prompt_ids.size(), r.tokens.end());
                response_store_.put({
                    resp_id,
                    r.tokens,
                    std::move(real),
                    std::move(session_images),
                    rr.instructions,
                    rr.tools,
                    compute_responses_config_hash(rr.instructions, rr.tools),
                    created_at,
                    (rr.store && r.finish_reason != "cancelled") ? body_str : std::string()
                });
            }

            res.set_content(std::move(body_str), "application/json");
            return;
        }

        // Streaming SSE
        res.set_header("Content-Type", "text/event-stream");
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream",
                                         [this, sink, resp_id, created_at, rr, tools, session_images,
                                          prompt_ids](size_t, httplib::DataSink &out) {
            int64_t seq = 0;
            const auto send_ev = [&](const std::string &ev_name, const std::string &json_data) {
                const std::string frame = "event: " + ev_name + "\ndata: " + json_data + "\n\n";
                if (!out.write(frame.data(), frame.size())) {
                    sink->cancel();
                    return false;
                }
                return true;
            };

            if (!send_ev("response.created", response_created_event(seq++, resp_id, cfg_.model_id, created_at))) return false;
            if (!send_ev("response.in_progress", response_in_progress_event(seq++, resp_id, cfg_.model_id, created_at))) return false;

            int output_index = 0;
            bool reasoning_started = false;
            bool message_started = false;
            std::string rs_id = "rs_" + random_id("");
            std::string msg_id = "msg_" + random_id("");
            std::string acc_reasoning;
            std::string acc_content;
            json::Value completed_output_items = json::Value::array();

            QueueSink::Item it;
            for (;;) {
                if (!sink->pop(it, cfg_.keepalive_s)) {
                    const std::string frame = ": keep-alive\n\n";
                    if (!out.write(frame.data(), frame.size())) {
                        sink->cancel();
                        return false;
                    }
                    continue;
                }
                switch (it.kind) {
                case QueueSink::Item::Kind::Start:
                case QueueSink::Item::Kind::Progress:
                    break;
                case QueueSink::Item::Kind::Events:
                    for (const auto &ev : it.events) {
                        if (ev.kind == OutputEvent::Kind::Reasoning) {
                            if (!reasoning_started) {
                                json::Value item = json::Value::object();
                                item.set("id", json::Value::string(rs_id));
                                item.set("type", json::Value::string("reasoning"));
                                item.set("status", json::Value::string("in_progress"));
                                item.set("summary", json::Value::array());
                                if (!send_ev("response.output_item.added", response_output_item_added_event(seq++, resp_id, output_index, item))) return false;
                                reasoning_started = true;
                            }
                            if (!send_ev("response.reasoning_text.delta", response_reasoning_text_delta_event(seq++, resp_id, rs_id, output_index, ev.text))) return false;
                            acc_reasoning += ev.text;
                        } else if (ev.kind == OutputEvent::Kind::Content) {
                            if (reasoning_started) {
                                if (!send_ev("response.reasoning_text.done", response_reasoning_text_done_event(seq++, resp_id, rs_id, output_index, acc_reasoning))) return false;
                                json::Value item = json::Value::object();
                                item.set("id", json::Value::string(rs_id));
                                item.set("type", json::Value::string("reasoning"));
                                item.set("status", json::Value::string("completed"));
                                item.set("summary", json::Value::array());
                                if (!send_ev("response.output_item.done", response_output_item_done_event(seq++, resp_id, output_index, item))) return false;
                                completed_output_items.push(std::move(item));
                                reasoning_started = false;
                                output_index++;
                            }
                            if (!message_started) {
                                json::Value item = json::Value::object();
                                item.set("id", json::Value::string(msg_id));
                                item.set("type", json::Value::string("message"));
                                item.set("status", json::Value::string("in_progress"));
                                item.set("role", json::Value::string("assistant"));
                                item.set("content", json::Value::array());
                                if (!send_ev("response.output_item.added", response_output_item_added_event(seq++, resp_id, output_index, item))) return false;
                                if (!send_ev("response.content_part.added", response_content_part_added_event(seq++, resp_id, msg_id, output_index, 0))) return false;
                                message_started = true;
                            }
                            if (!send_ev("response.output_text.delta", response_output_text_delta_event(seq++, resp_id, msg_id, output_index, 0, ev.text))) return false;
                            acc_content += ev.text;
                        } else if (ev.kind == OutputEvent::Kind::ToolCall) {
                            if (reasoning_started) {
                                if (!send_ev("response.reasoning_text.done", response_reasoning_text_done_event(seq++, resp_id, rs_id, output_index, acc_reasoning))) return false;
                                json::Value item = json::Value::object();
                                item.set("id", json::Value::string(rs_id));
                                item.set("type", json::Value::string("reasoning"));
                                item.set("status", json::Value::string("completed"));
                                item.set("summary", json::Value::array());
                                if (!send_ev("response.output_item.done", response_output_item_done_event(seq++, resp_id, output_index, item))) return false;
                                completed_output_items.push(std::move(item));
                                reasoning_started = false;
                                output_index++;
                            }
                            std::string fc_id = "fc_" + ev.call.id;
                            json::Value item = json::Value::object();
                            item.set("id", json::Value::string(fc_id));
                            item.set("type", json::Value::string("function_call"));
                            item.set("status", json::Value::string("in_progress"));
                            item.set("call_id", json::Value::string(ev.call.id));
                            item.set("name", json::Value::string(ev.call.name));
                            item.set("arguments", json::Value::string(""));
                            if (!send_ev("response.output_item.added", response_output_item_added_event(seq++, resp_id, output_index, item))) return false;
                            std::string args_json = ev.call.arguments.dump();
                            if (!send_ev("response.function_call_arguments.delta", response_function_call_args_delta_event(seq++, resp_id, fc_id, output_index, ev.call.id, args_json))) return false;
                            if (!send_ev("response.function_call_arguments.done", response_function_call_args_done_event(seq++, resp_id, fc_id, output_index, ev.call.id, args_json))) return false;
                            item.set("status", json::Value::string("completed"));
                            item.set("arguments", json::Value::string(args_json));
                            if (!send_ev("response.output_item.done", response_output_item_done_event(seq++, resp_id, output_index, item))) return false;
                            completed_output_items.push(std::move(item));
                            output_index++;
                        }
                    }
                    break;
                case QueueSink::Item::Kind::Done: {
                    const GenerationResult &r = it.result;
                    if (reasoning_started) {
                        send_ev("response.reasoning_text.done", response_reasoning_text_done_event(seq++, resp_id, rs_id, output_index, acc_reasoning));
                        json::Value item = json::Value::object();
                        item.set("id", json::Value::string(rs_id));
                        item.set("type", json::Value::string("reasoning"));
                        item.set("status", json::Value::string("completed"));
                        item.set("summary", json::Value::array());
                        send_ev("response.output_item.done", response_output_item_done_event(seq++, resp_id, output_index, item));
                        completed_output_items.push(std::move(item));
                        output_index++;
                    }
                    if (message_started) {
                        send_ev("response.output_text.done", response_output_text_done_event(seq++, resp_id, msg_id, output_index, 0, acc_content));
                        send_ev("response.content_part.done", response_content_part_done_event(seq++, resp_id, msg_id, output_index, 0, acc_content));
                        json::Value item = json::Value::object();
                        item.set("id", json::Value::string(msg_id));
                        item.set("type", json::Value::string("message"));
                        item.set("status", json::Value::string("completed"));
                        item.set("role", json::Value::string("assistant"));
                        json::Value cparts = json::Value::array();
                        json::Value p = json::Value::object();
                        p.set("type", json::Value::string("output_text"));
                        p.set("text", json::Value::string(acc_content));
                        cparts.push(std::move(p));
                        item.set("content", std::move(cparts));
                        send_ev("response.output_item.done", response_output_item_done_event(seq++, resp_id, output_index, item));
                        completed_output_items.push(std::move(item));
                        output_index++;
                    }

                    std::vector<int32_t> tokens_to_save = r.tokens;
                    std::vector<int32_t> real_to_save = prompt_ids;
                    if (r.tokens.size() > prompt_ids.size())
                        real_to_save.insert(real_to_save.end(), r.tokens.begin() + (int64_t)prompt_ids.size(),
                                            r.tokens.end());
                    std::vector<StoredImage> images_to_save = session_images;
                    if (tokens_to_save.empty() && !rr.previous_response_id.empty()) {
                        if (auto prev = response_store_.get(rr.previous_response_id)) {
                            tokens_to_save = prev->tokens;
                            real_to_save = prev->prompt_tokens;
                            images_to_save = prev->images;  // the delta (its images too) never made the tokens
                        }
                    }
                    const bool ok_term = (r.finish_reason != "error" && r.finish_reason != "cancelled");
                    if (!tokens_to_save.empty() && ok_term) {
                        response_store_.put({
                            resp_id,
                            std::move(tokens_to_save),
                            std::move(real_to_save),
                            std::move(images_to_save),
                            rr.instructions,
                            rr.tools,
                            compute_responses_config_hash(rr.instructions, rr.tools),
                            created_at,
                            rr.store ? response_non_stream_body(resp_id, cfg_.model_id, created_at,
                                                                completed_output_items, r, r.finish_reason == "length")
                                     : std::string()
                        });
                    }

                    if (r.finish_reason == "error") {
                        send_ev("error", error_body(r.error, engine_error_type(r), ""));
                    } else if (r.finish_reason != "cancelled") {
                        send_ev(r.finish_reason == "length" ? "response.incomplete" : "response.completed",
                                response_completed_event(seq++, resp_id, cfg_.model_id, created_at, completed_output_items, r, r.finish_reason == "length"));
                    }
                    out.done();
                    return true;
                }
                }
            }
        });
    });

    svr_->Get(R"(/v1/responses/([^/]+))", [this](const httplib::Request &req, httplib::Response &res) {
        const std::string rid = req.matches[1];
        auto sr = response_store_.get(rid);
        if (!sr || sr->response_json.empty()) {
            return send_error(res, 404, "Response '" + rid + "' not found", "invalid_request_error", "response_id",
                              "not_found");
        }
        res.set_content(sr->response_json, "application/json");
    });

    svr_->Delete(R"(/v1/responses/([^/]+))", [this](const httplib::Request &req, httplib::Response &res) {
        const std::string rid = req.matches[1];
        if (!response_store_.erase(rid)) {
            return send_error(res, 404, "Response '" + rid + "' not found", "invalid_request_error", "response_id",
                              "not_found");
        }
        json::Value out = json::Value::object();
        out.set("id", json::Value::string(rid));
        out.set("object", json::Value::string("response"));
        out.set("deleted", json::Value::boolean(true));
        res.set_content(out.dump(), "application/json");
    });

    // WebSocket /v1/responses route for Codex CLI, OpenCode 2 and real-time agent workflows
    svr_->WebSocket("/v1/responses", [this](const httplib::Request &req, httplib::ws::WebSocket &ws) {
        active_ws_conns_++;
        struct WsGuard {
            std::atomic<int> &c;
            ~WsGuard() { c--; }
        } ws_guard{active_ws_conns_};

        struct SessionState {
            std::mutex mu;
            std::shared_ptr<QueueSink> active_sink;
            std::thread worker;
            std::atomic<bool> closed{false};

            void stop_worker() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (active_sink) active_sink->cancel();
                }
                if (worker.joinable()) {
                    worker.join();
                }
            }

            ~SessionState() {
                closed = true;
                stop_worker();
            }
        };
        auto state = std::make_shared<SessionState>();

        std::string msg;
        while (ws.read(msg) == httplib::ws::ReadResult::Text) {
            json::Value body;
            try {
                body = json::Value::parse(msg);
            } catch (const Error &e) {
                json::Value err = json::Value::object();
                err.set("type", json::Value::string("error"));
                json::Value ed = json::Value::object();
                ed.set("message", json::Value::string("Invalid JSON frame: " + std::string(e.what())));
                ed.set("type", json::Value::string("invalid_request_error"));
                err.set("error", std::move(ed));
                ws.send(err.dump());
                continue;
            }

            if (!body.is_object()) continue;
            std::string frame_type;
            if (const json::Value *ft = body.find("type"); ft && ft->is_string()) {
                frame_type = ft->as_string("type");
            }

            if (frame_type == "response.cancel") {
                std::lock_guard<std::mutex> lk(state->mu);
                if (state->active_sink) {
                    state->active_sink->cancel();
                }
                continue;
            }

            if (frame_type != "response.create" && !frame_type.empty()) {
                continue;
            }

            // Guaranteed cancel and join of previous worker before launching a new one
            state->stop_worker();

            // Merge top-level body with nested "response" (if present) so flat and nested formats both work
            json::Value req_obj = body;
            if (const json::Value *resp_field = body.find("response"); resp_field && resp_field->is_object()) {
                for (const auto &[k, v] : resp_field->as_object("response")) {
                    req_obj.set(k, v);
                }
            }

            const int64_t id = ++next_id_;
            const std::string resp_id = "resp_" + random_id("");
            const int64_t created_at = unix_now();

            ResponsesRequest rr;
            GenerationRequest gen;
            gen.capture_tokens = true;
            bool is_continuation = false;
            int64_t prefix_len = 0;
            std::vector<StoredImage> session_images;  // what this turn's store entry keeps (vision)
            std::vector<int32_t> prompt_ids;          // the real-id prompt, for the store's prompt_tokens
            auto tools = std::make_shared<json::Value>();
            try {
                rr = parse_responses_request(req_obj, cfg_.defaults, cfg_.vision != nullptr);
                if (!cfg_.thinking_default && !rr.template_options.enable_thinking.has_value()) {
                    rr.template_options.enable_thinking = false;
                }
                gen.logit_bias = checked_logit_bias(rr.logit_bias, tok_.size());
                gen.prompt = responses_vision(gen, rr, is_continuation, prefix_len, session_images);
                prompt_ids = gen.prompt;  // real ids for the store (gen moves into the engine)
                const bool has_tools = rr.tools.is_array() && !rr.tools.as_array("tools").empty();
                if (rr.text_format != ResponsesRequest::TextFormat::Text && has_tools)
                    throw ApiError(400, "text.format json_object / json_schema together with tools is not supported",
                                   "text.format");
                if (rr.tool_choice_required) {
                    if (!has_tools)
                        throw ApiError(400, "'tool_choice' requires a non-empty 'tools' array", "tool_choice");
                    if (!rr.tool_choice_name.empty()) {
                        bool found = false;
                        for (const json::Value &el : rr.tools.as_array("tools")) {
                            const json::Value *fn = el.find("function");
                            if (fn && fn->find("name") && fn->find("name")->is_string() &&
                                fn->find("name")->as_string("") == rr.tool_choice_name)
                                found = true;
                        }
                        if (!found)
                            throw ApiError(400, "named tool '" + rr.tool_choice_name + "' was not found in 'tools'",
                                           "tool_choice");
                        const std::string p0 = "<tool_call>\n<function=";
                        const std::string pref = p0 + rr.tool_choice_name + ">\n";
                        gen.force_tool_prefix = tok_.encode(pref, {{p0.size(), p0.size() + rr.tool_choice_name.size()}});
                    } else {
                        gen.force_tool_prefix = tok_.encode("<tool_call>\n<function=");
                    }
                }
                if (rr.text_format != ResponsesRequest::TextFormat::Text) {
                    try {
                        gen.grammar = rr.text_format == ResponsesRequest::TextFormat::JsonObject
                                          ? grammars_.any_object()
                                          : grammars_.schema(rr.text_schema, "text.format.schema");
                    } catch (const Error &e) {
                        const std::string full = e.what();
                        const size_t at = full.find("failed: ");
                        throw ApiError(400, at == std::string::npos ? full : full.substr(at + 8), "text.format");
                    }
                }
                *tools = rr.tools;
                gen.sampling = rr.sampling;
                gen.stream = true;
                gen.id = id;
                gen.parallel_tool_calls = rr.parallel_tool_calls;
                bool clamped = false;
                gen.max_tokens = clamp_max_tokens(rr.max_output_tokens, (int64_t)gen.prompt.size(), engine_.capacity(), clamped);

                const bool thinking = !(rr.template_options.enable_thinking.has_value() && !*rr.template_options.enable_thinking);
                gen.parser.thinking = thinking;
                gen.parser.tools = tools->is_null() ? nullptr : tools.get();
                gen.parser.tools_owner = tools;
                gen.parser.stop = rr.stop;
                gen.parser.id_seed = std::random_device{}();
                gen.parser.stream_calls = true;
                gen.thinking_budget = rr.thinking_budget.value_or(-1);
                if (cfg_.thinking_cap > 0 && gen.thinking_budget < 0) {
                    gen.thinking_budget = cfg_.thinking_cap;
                    gen.thinking_budget_grace = cfg_.thinking_cap_grace;
                }

                set_start_fields(gen, "WS", req.path, /*stream=*/true, gen.max_tokens, rr.sampling.temperature);
                if (log_enabled(LogLevel::Debug)) {
                    std::vector<LogField> d = {log_str("from", req.remote_addr), log_str("model", rr.model.empty() ? "-" : rr.model),
                                               log_word("turn", is_continuation ? "continuation" : "cold")};
                    if (is_continuation) {
                        d.push_back(log_str("prev_resp", rr.previous_response_id));
                        d.push_back(log_int("delta_tokens", (long long)gen.prompt.size() - prefix_len));
                    }
                    add_responses_fields(d, rr, gen);
                    gen.log.detail.insert(gen.log.detail.begin(), d.begin(), d.end());  // before responses_vision's
                }
            } catch (const ApiError &e) {
                json::Value err = json::Value::object();
                err.set("type", json::Value::string("error"));
                json::Value ed = json::Value::object();
                ed.set("message", json::Value::string(e.what()));
                ed.set("type", json::Value::string(e.type));
                if (!e.code.empty()) ed.set("code", json::Value::string(e.code));
                err.set("error", std::move(ed));
                ws.send(err.dump());
                continue;
            } catch (const std::exception &e) {
                json::Value err = json::Value::object();
                err.set("type", json::Value::string("error"));
                json::Value ed = json::Value::object();
                ed.set("message", json::Value::string(e.what()));
                ed.set("type", json::Value::string("server_error"));
                err.set("error", std::move(ed));
                ws.send(err.dump());
                continue;
            }

            auto sink = std::make_shared<QueueSink>();
            {
                std::lock_guard<std::mutex> lk(state->mu);
                state->active_sink = sink;
            }

            try {
                engine_.submit(std::move(gen), sink);
            } catch (const Error &e) {
                {
                    std::lock_guard<std::mutex> lk(state->mu);
                    state->active_sink = nullptr;
                }
                json::Value err = json::Value::object();
                err.set("type", json::Value::string("error"));
                json::Value ed = json::Value::object();
                ed.set("message", json::Value::string(e.what()));
                ed.set("type", json::Value::string("server_error"));
                err.set("error", std::move(ed));
                ws.send(err.dump());
                continue;
            }

            // Spawn streamer worker for this turn
            state->worker = std::thread([this, &ws, state, sink, tools, resp_id, created_at, rr, session_images,
                                         prompt_ids]() mutable {
                int64_t seq = 0;
                const auto send_ev = [&](const std::string &, const std::string &json_data) {
                    if (state->closed.load() || !ws.send(json_data)) {
                        sink->cancel();
                        return false;
                    }
                    return true;
                };

                if (!send_ev("response.created", response_created_event(seq++, resp_id, cfg_.model_id, created_at))) return;
                if (!send_ev("response.in_progress", response_in_progress_event(seq++, resp_id, cfg_.model_id, created_at))) return;

                int output_index = 0;
                bool reasoning_started = false;
                bool message_started = false;
                std::string rs_id = "rs_" + random_id("");
                std::string msg_id = "msg_" + random_id("");
                std::string acc_reasoning;
                std::string acc_content;
                json::Value completed_output_items = json::Value::array();

                QueueSink::Item it;
                bool client_disconnected = false;
                for (;;) {
                    if (!sink->pop(it, cfg_.keepalive_s)) {
                        if (!ws.is_open() || state->closed.load()) {
                            sink->cancel();
                            client_disconnected = true;
                            break;
                        }
                        continue;
                    }

                    switch (it.kind) {
                    case QueueSink::Item::Kind::Start:
                    case QueueSink::Item::Kind::Progress:
                        break;
                    case QueueSink::Item::Kind::Events:
                        for (const auto &ev : it.events) {
                            if (ev.kind == OutputEvent::Kind::Reasoning) {
                                if (!reasoning_started) {
                                    json::Value item = json::Value::object();
                                    item.set("id", json::Value::string(rs_id));
                                    item.set("type", json::Value::string("reasoning"));
                                    item.set("status", json::Value::string("in_progress"));
                                    item.set("summary", json::Value::array());
                                    if (!send_ev("response.output_item.added", response_output_item_added_event(seq++, resp_id, output_index, item))) {
                                        client_disconnected = true;
                                        break;
                                    }
                                    reasoning_started = true;
                                }
                                if (!send_ev("response.reasoning_text.delta", response_reasoning_text_delta_event(seq++, resp_id, rs_id, output_index, ev.text))) {
                                    client_disconnected = true;
                                    break;
                                }
                                acc_reasoning += ev.text;
                            } else if (ev.kind == OutputEvent::Kind::Content) {
                                if (reasoning_started) {
                                    if (!send_ev("response.reasoning_text.done", response_reasoning_text_done_event(seq++, resp_id, rs_id, output_index, acc_reasoning))) {
                                        client_disconnected = true;
                                        break;
                                    }
                                    json::Value item = json::Value::object();
                                    item.set("id", json::Value::string(rs_id));
                                    item.set("type", json::Value::string("reasoning"));
                                    item.set("status", json::Value::string("completed"));
                                    item.set("summary", json::Value::array());
                                    if (!send_ev("response.output_item.done", response_output_item_done_event(seq++, resp_id, output_index, item))) {
                                        client_disconnected = true;
                                        break;
                                    }
                                    completed_output_items.push(std::move(item));
                                    reasoning_started = false;
                                    output_index++;
                                }
                                if (!message_started) {
                                    json::Value item = json::Value::object();
                                    item.set("id", json::Value::string(msg_id));
                                    item.set("type", json::Value::string("message"));
                                    item.set("status", json::Value::string("in_progress"));
                                    item.set("role", json::Value::string("assistant"));
                                    item.set("content", json::Value::array());
                                    if (!send_ev("response.output_item.added", response_output_item_added_event(seq++, resp_id, output_index, item))) {
                                        client_disconnected = true;
                                        break;
                                    }
                                    if (!send_ev("response.content_part.added", response_content_part_added_event(seq++, resp_id, msg_id, output_index, 0))) {
                                        client_disconnected = true;
                                        break;
                                    }
                                    message_started = true;
                                }
                                if (!send_ev("response.output_text.delta", response_output_text_delta_event(seq++, resp_id, msg_id, output_index, 0, ev.text))) {
                                    client_disconnected = true;
                                    break;
                                }
                                acc_content += ev.text;
                            } else if (ev.kind == OutputEvent::Kind::ToolCall) {
                                if (reasoning_started) {
                                    if (!send_ev("response.reasoning_text.done", response_reasoning_text_done_event(seq++, resp_id, rs_id, output_index, acc_reasoning))) {
                                        client_disconnected = true;
                                        break;
                                    }
                                    json::Value item = json::Value::object();
                                    item.set("id", json::Value::string(rs_id));
                                    item.set("type", json::Value::string("reasoning"));
                                    item.set("status", json::Value::string("completed"));
                                    item.set("summary", json::Value::array());
                                    if (!send_ev("response.output_item.done", response_output_item_done_event(seq++, resp_id, output_index, item))) {
                                        client_disconnected = true;
                                        break;
                                    }
                                    completed_output_items.push(std::move(item));
                                    reasoning_started = false;
                                    output_index++;
                                }
                                std::string fc_id = "fc_" + ev.call.id;
                                json::Value item = json::Value::object();
                                item.set("id", json::Value::string(fc_id));
                                item.set("type", json::Value::string("function_call"));
                                item.set("status", json::Value::string("in_progress"));
                                item.set("call_id", json::Value::string(ev.call.id));
                                item.set("name", json::Value::string(ev.call.name));
                                item.set("arguments", json::Value::string(""));
                                if (!send_ev("response.output_item.added", response_output_item_added_event(seq++, resp_id, output_index, item))) {
                                    client_disconnected = true;
                                    break;
                                }
                                std::string args_json = ev.call.arguments.dump();
                                if (!send_ev("response.function_call_arguments.delta", response_function_call_args_delta_event(seq++, resp_id, fc_id, output_index, ev.call.id, args_json))) {
                                    client_disconnected = true;
                                    break;
                                }
                                if (!send_ev("response.function_call_arguments.done", response_function_call_args_done_event(seq++, resp_id, fc_id, output_index, ev.call.id, args_json))) {
                                    client_disconnected = true;
                                    break;
                                }
                                item.set("status", json::Value::string("completed"));
                                item.set("arguments", json::Value::string(args_json));
                                if (!send_ev("response.output_item.done", response_output_item_done_event(seq++, resp_id, output_index, item))) {
                                    client_disconnected = true;
                                    break;
                                }
                                completed_output_items.push(std::move(item));
                                output_index++;
                            }
                        }
                        break;
                    case QueueSink::Item::Kind::Done: {
                        const GenerationResult &r = it.result;
                        if (reasoning_started) {
                            send_ev("response.reasoning_text.done", response_reasoning_text_done_event(seq++, resp_id, rs_id, output_index, acc_reasoning));
                            json::Value item = json::Value::object();
                            item.set("id", json::Value::string(rs_id));
                            item.set("type", json::Value::string("reasoning"));
                            item.set("status", json::Value::string("completed"));
                            item.set("summary", json::Value::array());
                            send_ev("response.output_item.done", response_output_item_done_event(seq++, resp_id, output_index, item));
                            completed_output_items.push(std::move(item));
                            output_index++;
                        }
                        if (message_started) {
                            send_ev("response.output_text.done", response_output_text_done_event(seq++, resp_id, msg_id, output_index, 0, acc_content));
                            send_ev("response.content_part.done", response_content_part_done_event(seq++, resp_id, msg_id, output_index, 0, acc_content));
                            json::Value item = json::Value::object();
                            item.set("id", json::Value::string(msg_id));
                            item.set("type", json::Value::string("message"));
                            item.set("status", json::Value::string("completed"));
                            item.set("role", json::Value::string("assistant"));
                            json::Value cparts = json::Value::array();
                            json::Value p = json::Value::object();
                            p.set("type", json::Value::string("output_text"));
                            p.set("text", json::Value::string(acc_content));
                            cparts.push(std::move(p));
                            item.set("content", std::move(cparts));
                            send_ev("response.output_item.done", response_output_item_done_event(seq++, resp_id, output_index, item));
                            completed_output_items.push(std::move(item));
                            output_index++;
                        }

                        std::vector<int32_t> tokens_to_save = r.tokens;
                        std::vector<int32_t> real_to_save = prompt_ids;
                        if (r.tokens.size() > prompt_ids.size())
                            real_to_save.insert(real_to_save.end(),
                                                r.tokens.begin() + (int64_t)prompt_ids.size(), r.tokens.end());
                        std::vector<StoredImage> images_to_save = session_images;
                        if (tokens_to_save.empty() && !rr.previous_response_id.empty()) {
                            if (auto prev = response_store_.get(rr.previous_response_id)) {
                                tokens_to_save = prev->tokens;
                                real_to_save = prev->prompt_tokens;
                                images_to_save = prev->images;  // the delta (its images too) never made the tokens
                            }
                        }
                        const bool incomplete = (r.finish_reason == "length" || r.finish_reason == "cancelled");
                        if (!tokens_to_save.empty() && r.finish_reason != "error" && r.finish_reason != "cancelled") {
                            response_store_.put({
                                resp_id,
                                std::move(tokens_to_save),
                                std::move(real_to_save),
                                std::move(images_to_save),
                                rr.instructions,
                                rr.tools,
                                compute_responses_config_hash(rr.instructions, rr.tools),
                                created_at,
                                rr.store ? response_non_stream_body(resp_id, cfg_.model_id, created_at,
                                                                    completed_output_items, r, incomplete)
                                         : std::string()
                            });
                        }

                        const std::string term_ev = (r.finish_reason == "error") ? "response.failed"
                                                  : incomplete ? "response.incomplete" : "response.completed";
                        send_ev(term_ev, response_completed_event(seq++, resp_id, cfg_.model_id, created_at, completed_output_items, r, incomplete));
                        break;
                    }
                    }

                    if (client_disconnected || it.kind == QueueSink::Item::Kind::Done) break;
                }

                {
                    std::lock_guard<std::mutex> lk(state->mu);
                    state->active_sink = nullptr;
                }
            });
        }

        // Connection closed: clean up active turn and wait for worker thread to exit
        state->closed = true;
        state->stop_worker();
    });

    svr_->Post("/tokenize", [this](const httplib::Request &req, httplib::Response &res) {
        try {
            json::Value body = json::Value::parse(req.body);
            if (!body.is_object()) throw ApiError(400, "request body must be a JSON object");
            const json::Value *c = body.find("content");
            if (!c || c->is_null()) c = body.find("prompt");
            if (!c || !c->is_string()) throw ApiError(400, "'content' (or 'prompt') must be a string", "content");
            bool parse_special = false;
            if (const json::Value *ps = body.find("parse_special"); ps && !ps->is_null()) {
                if (!ps->is_bool()) throw ApiError(400, "'parse_special' must be a boolean", "parse_special");
                parse_special = ps->as_bool("parse_special");
            } else if (const json::Value *as = body.find("add_special"); as && !as->is_null()) {
                if (!as->is_bool()) throw ApiError(400, "'add_special' must be a boolean", "add_special");
                parse_special = as->as_bool("add_special");
            }
            const std::string &s = c->as_string("content");
            std::vector<int32_t> ids;
            if (parse_special) ids = tok_.encode(s);
            else ids = tok_.encode(s, {{0, s.size()}});
            json::Value arr = json::Value::array();
            for (int32_t tid : ids) arr.push(json::Value::integer(tid));
            json::Value out = json::Value::object();
            out.set("tokens", std::move(arr));
            out.set("count", json::Value::integer((int64_t)ids.size()));
            res.set_content(out.dump(), "application/json");
        } catch (const ApiError &e) {
            log_error(0, req, e.status, e.what());
            return send_error(res, e.status, e.what(), e.type, e.param, e.code);
        } catch (const Error &e) {
            log_error(0, req, 400, e.what());
            return send_error(res, 400, e.what(), "invalid_request_error");
        } catch (const std::exception &e) {
            log_error(0, req, 500, e.what());
            return send_error(res, 500, e.what(), "server_error");
        }
    });

    svr_->Post("/detokenize", [this](const httplib::Request &req, httplib::Response &res) {
        try {
            json::Value body = json::Value::parse(req.body);
            if (!body.is_object()) throw ApiError(400, "request body must be a JSON object");
            const json::Value *t = body.find("tokens");
            if (!t || !t->is_array()) throw ApiError(400, "'tokens' must be an array of integers", "tokens");
            std::vector<int32_t> ids;
            ids.reserve(t->as_array("tokens").size());
            for (const json::Value &el : t->as_array("tokens")) {
                if (!el.is_int()) throw ApiError(400, "'tokens' elements must be integers", "tokens");
                const int64_t id = el.as_int("tokens");
                if (id < 0 || id >= tok_.size())
                    throw ApiError(400, "token id " + std::to_string(id) + " out of range", "tokens");
                ids.push_back((int32_t)id);
            }
            json::Value out = json::Value::object();
            out.set("content", json::Value::string(utf8_safe_token(tok_.decode(ids))));
            res.set_content(out.dump(), "application/json");
        } catch (const ApiError &e) {
            log_error(0, req, e.status, e.what());
            return send_error(res, e.status, e.what(), e.type, e.param, e.code);
        } catch (const Error &e) {
            log_error(0, req, 400, e.what());
            return send_error(res, 400, e.what(), "invalid_request_error");
        } catch (const std::exception &e) {
            log_error(0, req, 500, e.what());
            return send_error(res, 500, e.what(), "server_error");
        }
    });

    // Legacy completions: the raw prompt as is - no chat template, no
    // thinking or tool parsing; the same engine, queue, prefix reuse and prompt cache as chat.
    svr_->Post("/v1/completions", [this](const httplib::Request &req, httplib::Response &res) {
        const int64_t id = ++next_id_;
        CompletionRequest cr;
        GenerationRequest base_gen;
        bool clamped = false;
        std::vector<std::vector<int32_t>> encoded_prompts;
        std::vector<int64_t> max_tokens_per_prompt;
        std::vector<std::string> echo_texts;
        try {
            json::Value body;
            try {
                body = json::Value::parse(req.body);
            } catch (const Error &e) {
                throw ApiError(400, std::string("request body: ") + e.what());
            }
            cr = parse_completion_request(body, cfg_.defaults);
            base_gen.logit_bias = checked_logit_bias(cr.logit_bias, tok_.size());
            encoded_prompts.reserve(cr.prompts.size());
            max_tokens_per_prompt.reserve(cr.prompts.size());
            echo_texts.reserve(cr.prompts.size());
            int32_t fim_pre = -1, fim_suf = -1, fim_mid = -1;
            if (!cr.suffix.empty()) {
                try {
                    fim_pre = tok_.id_of("<|fim_prefix|>");
                    fim_suf = tok_.id_of("<|fim_suffix|>");
                    fim_mid = tok_.id_of("<|fim_middle|>");
                } catch (const Error &) {
                    throw ApiError(400, "'suffix' (fill-in-the-middle) is not supported by this model's tokenizer",
                                   "suffix");
                }
            }
            for (const CompletionPrompt &cp : cr.prompts) {
                std::vector<int32_t> pids;
                if (cp.is_tokens) {
                    for (int32_t tid : cp.tokens)
                        if (tid < 0 || tid >= tok_.size())
                            throw ApiError(400, "token id " + std::to_string(tid) + " out of range", "prompt");
                    pids = cp.tokens;
                    echo_texts.push_back(cr.echo ? utf8_safe_token(tok_.decode(pids)) : std::string());
                } else if (!cr.suffix.empty()) {
                    try {
                        std::vector<int32_t> p_toks = tok_.encode(cp.text);
                        std::vector<int32_t> s_toks = tok_.encode(cr.suffix);
                        pids.push_back(fim_pre);
                        pids.insert(pids.end(), p_toks.begin(), p_toks.end());
                        pids.push_back(fim_suf);
                        pids.insert(pids.end(), s_toks.begin(), s_toks.end());
                        pids.push_back(fim_mid);
                    } catch (const Error &e) {
                        throw ApiError(400, e.what(), "prompt");
                    }
                    echo_texts.push_back(cr.echo ? cp.text : std::string());
                } else {
                    try {
                        pids = tok_.encode(cp.text);
                    } catch (const Error &e) {
                        throw ApiError(400, e.what(), "prompt");
                    }
                    echo_texts.push_back(cr.echo ? cp.text : std::string());
                }
                bool pc = false;
                max_tokens_per_prompt.push_back(
                    clamp_max_tokens(cr.max_tokens, (int64_t)pids.size(), engine_.capacity(), pc));
                clamped = clamped || pc;
                encoded_prompts.push_back(std::move(pids));
            }
        } catch (const ApiError &e) {
            log_error(id, req, e.status, e.what());
            return send_error(res, e.status, e.what(), e.type, e.param, e.code);
        } catch (const std::exception &e) {
            log_error(id, req, 500, e.what());
            return send_error(res, 500, e.what(), "server_error");
        }
        if (log_enabled(LogLevel::Debug)) {  // a raw completion: no chat template
            std::vector<LogField> &d = base_gen.log.detail;
            d = detail_fields(req, cr.model);
            // Each prompt of a batch has its own room (its start line's max=): max_asked when any was clamped.
            add_max_asked(d, cr.max_tokens, *std::min_element(max_tokens_per_prompt.begin(), max_tokens_per_prompt.end()));
            add_sampling(d, cr.sampling, cr.seeded, cr.sampling_asked);
            if (base_gen.logit_bias) d.push_back(log_str("logit_bias", logit_bias_text(*base_gen.logit_bias)));
            add_logprobs(d, cr.logprobs.has_value(), cr.logprobs.value_or(0));
            if (cr.prompts.size() > 1) d.push_back(log_int("batch", (long long)cr.prompts.size()));
            if (cr.n > 1) d.push_back(log_int("n", (long long)cr.n));
            if (cr.best_of > cr.n) d.push_back(log_int("best_of", (long long)cr.best_of));
            if (!cr.suffix.empty()) d.push_back(log_flag("fim", true));  // fill-in-the-middle: prompt + suffix
            if (cr.echo) d.push_back(log_flag("echo", true));
        }
        base_gen.id = id, base_gen.stream = cr.stream;
        base_gen.one_shot = true;
        base_gen.logprobs = cr.logprobs.has_value() || (cr.best_of > cr.n);
        base_gen.top_logprobs = cr.logprobs.value_or(0);
        base_gen.sampling = cr.sampling;
        base_gen.parser.thinking = false;
        base_gen.parser.trim_ws = false;
        base_gen.parser.tools = nullptr;
        base_gen.parser.stop = cr.stop;
        base_gen.parser.id_seed = 0;
        base_gen.thinking_budget = -1;

        const int k_per = std::max(cr.n, cr.best_of);
        const size_t total_jobs = encoded_prompts.size() * (size_t)k_per;
        std::vector<std::shared_ptr<QueueSink>> sinks(total_jobs);
        for (size_t ji = 0; ji < total_jobs; ++ji) sinks[ji] = std::make_shared<QueueSink>();
        const ResponseMeta meta{random_id("cmpl-"), cfg_.model_id, unix_now(), "",
                                fingerprint_of(engine_.backend().state_fingerprint())};
        try {
            for (size_t pi = 0; pi < encoded_prompts.size(); ++pi) {
                for (int ci = 0; ci < k_per; ++ci) {
                    GenerationRequest g = base_gen;
                    g.prompt = encoded_prompts[pi];
                    g.max_tokens = max_tokens_per_prompt[pi];
                    g.sampling.seed = cr.seeded ? (cr.sampling.seed + (uint64_t)(pi * (size_t)k_per + (size_t)ci))
                                                : std::random_device{}();
                    g.parser.id_seed = std::random_device{}();
                    set_start_fields(g, req.method.c_str(), req.path, cr.stream, g.max_tokens, cr.sampling.temperature);
                    set_job_fields(g, pi * (size_t)k_per + (size_t)ci, total_jobs);
                    engine_.submit(std::move(g), sinks[pi * (size_t)k_per + (size_t)ci]);
                }
            }
        } catch (const std::exception &e) {
            for (auto &s : sinks) s->cancel();
            log_error(id, req, 503, e.what());
            return send_error(res, 503, e.what(), "server_error");
        }
        const double keepalive = cfg_.keepalive_s;
        const auto cancel_all = [&sinks]() {
            for (auto &s : sinks) s->cancel();
        };

        if (!cr.stream) {
            std::vector<TextChoiceResult> final_choices;
            final_choices.reserve(encoded_prompts.size() * (size_t)cr.n);
            GenerationResult agg;
            bool agg_init = false;
            for (size_t pi = 0; pi < encoded_prompts.size(); ++pi) {
                struct Cand {
                    TextChoiceResult res;
                    double mean_lp = -1e30;
                };
                std::vector<Cand> cands((size_t)k_per);
                for (int ci = 0; ci < k_per; ++ci) {
                    const size_t ji = pi * (size_t)k_per + (size_t)ci;
                    TextChoiceResult &ch = cands[(size_t)ci].res;
                    if (cr.echo) {
                        ch.text = echo_texts[pi];
                        int64_t cp_cnt = 0;
                        for (uint8_t b : echo_texts[pi])
                            if ((b & 0xC0) != 0x80) ++cp_cnt;
                        ch.initial_offset = cp_cnt;
                    }
                    QueueSink::Item it;
                    for (;;) {
                        if (!sinks[ji]->pop(it, 0.25)) {
                            if (req.is_connection_closed()) cancel_all();
                            continue;
                        }
                        if (it.kind == QueueSink::Item::Kind::Events)
                            for (OutputEvent &e : it.events)
                                if (e.is_text()) {
                                    ch.text += e.text;
                                    if (base_gen.logprobs && !e.logprobs.empty())
                                        ch.logprobs.insert(ch.logprobs.end(),
                                                           std::make_move_iterator(e.logprobs.begin()),
                                                           std::make_move_iterator(e.logprobs.end()));
                                }
                        if (it.kind == QueueSink::Item::Kind::Done) break;
                    }
                    if (it.result.finish_reason == "error") {
                        cancel_all();
                        return send_error(res, engine_error_status(it.result), it.result.error, engine_error_type(it.result));
                    }
                    ch.finish_reason = it.result.finish_reason;
                    if (!ch.logprobs.empty()) {
                        double s = 0.0;
                        for (const auto &lp : ch.logprobs) s += (double)lp.logprob;
                        cands[(size_t)ci].mean_lp = s / (double)ch.logprobs.size();
                    }
                    if (!agg_init) {
                        agg = it.result;
                        agg_init = true;
                    } else {
                        if (ci == 0)
                            agg.prompt_tokens += it.result.prompt_tokens, agg.cached_tokens += it.result.cached_tokens,
                                agg.prompt_ms += it.result.prompt_ms;
                        agg.completion_tokens += it.result.completion_tokens;
                        agg.decode_ms += it.result.decode_ms;
                    }
                }
                if (cr.best_of > cr.n) {
                    std::stable_sort(cands.begin(), cands.end(),
                                     [](const Cand &a, const Cand &b) { return a.mean_lp > b.mean_lp; });
                }
                for (int ci = 0; ci < cr.n; ++ci) {
                    if (!cr.logprobs.has_value()) cands[(size_t)ci].res.logprobs.clear();
                    final_choices.push_back(std::move(cands[(size_t)ci].res));
                }
            }
            res.set_content(text_completion_body_multi(meta, final_choices, agg, clamped, cr.logprobs.has_value(), &tok_),
                            "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream", [this, sinks, meta, clamped, keepalive, rp = cr.return_progress, has_lp = cr.logprobs.has_value(), echo_texts, n_per = cr.n, inc_usage = cr.stream_include_usage](size_t, httplib::DataSink &out) {
            const auto frame = [&](const std::string &f) {
                if (!out.write(f.data(), f.size())) {
                    for (auto &s : sinks) s->cancel();
                    return false;
                }
                return true;
            };
            GenerationResult agg;
            bool aborted = false;
            for (size_t ji = 0; ji < sinks.size() && !aborted; ++ji) {
                const size_t pi = ji / (size_t)n_per;
                const std::string &echo_prompt = echo_texts[pi];
                bool echo_sent = echo_prompt.empty();
                int64_t text_offset = 0;
                for (uint8_t b : echo_prompt)
                    if ((b & 0xC0) != 0x80) ++text_offset;
                QueueSink::Item it;
                std::string progress;
                for (;;) {
                    if (!sinks[ji]->pop(it, keepalive)) {
                        if (!frame(": " + (progress.empty() ? std::string("keep-alive") : progress) + "\n\n")) return false;
                        continue;
                    }
                    bool done_choice = false;
                    switch (it.kind) {
                    case QueueSink::Item::Kind::Start: progress = "started"; break;
                    case QueueSink::Item::Kind::Progress:
                        progress = "prefill " + std::to_string(it.progress.processed) + "/" + std::to_string(it.progress.total);
                        if (!frame(ji == 0 && rp ? "data: " + prompt_progress_chunk_body(meta, true, it.progress) + "\n\n"
                                                 : ": " + progress + "\n\n"))
                            return false;
                        break;
                    case QueueSink::Item::Kind::Events:
                        if (!echo_sent) {
                            echo_sent = true;
                            if (!frame("data: " + text_chunk_body(meta, echo_prompt, nullptr, (int)ji) + "\n\n"))
                                return false;
                        }
                        for (const OutputEvent &e : it.events)
                            if (e.is_text() && !e.text.empty()) {
                                json::Value lp_json;
                                bool attach_lp = false;
                                if (has_lp && !e.logprobs.empty()) {
                                    lp_json = text_logprobs_json(e.logprobs, tok_, text_offset);
                                    attach_lp = true;
                                }
                                if (!frame("data: " +
                                           text_chunk_body(meta, e.text, nullptr, (int)ji, attach_lp ? &lp_json : nullptr) +
                                           "\n\n"))
                                    return false;
                            }
                        break;
                    case QueueSink::Item::Kind::Done: {
                        const GenerationResult &r = it.result;
                        if (r.finish_reason == "error") {
                            for (auto &s : sinks) s->cancel();
                            frame("event: error\ndata: " + error_body(r.error, engine_error_type(r), "") + "\n\n");
                            frame("data: " + text_chunk_body(meta, "", "error", (int)ji) + "\n\n");
                            aborted = true;
                        } else if (r.finish_reason == "cancelled") {
                            for (auto &s : sinks) s->cancel();
                            aborted = true;
                        } else {
                            if (!echo_sent) {
                                echo_sent = true;
                                if (!frame("data: " + text_chunk_body(meta, echo_prompt, nullptr, (int)ji) + "\n\n"))
                                    return false;
                            }
                            if (!frame("data: " + text_chunk_body(meta, "", r.finish_reason.c_str(), (int)ji) + "\n\n"))
                                return false;
                            if (ji == 0) agg = r;
                            else {
                                if (ji % (size_t)n_per == 0)
                                    agg.prompt_tokens += r.prompt_tokens, agg.cached_tokens += r.cached_tokens,
                                        agg.prompt_ms += r.prompt_ms;
                                agg.completion_tokens += r.completion_tokens;
                                agg.decode_ms += r.decode_ms;
                            }
                        }
                        done_choice = true;
                        break;
                    }
                    }
                    if (done_choice) break;
                }
            }
            if (!aborted) {
                if (inc_usage) frame("data: " + text_usage_chunk_body(meta, agg, clamped) + "\n\n");
                frame("data: [DONE]\n\n");
            }
            out.done();
            return true;
        });
    });

    svr_->Get("/v1/models", [this](const httplib::Request &, httplib::Response &res) {
        json::Value data = json::Value::array();
        auto add_model = [&](const std::string &id) {
            json::Value m = json::Value::object();
            m.set("id", json::Value::string(id));
            m.set("object", json::Value::string("model"));
            m.set("created", json::Value::integer(started_));
            m.set("owned_by", json::Value::string("fastasfuck"));
            m.set("context_length", json::Value::integer(engine_.capacity()));
            data.push(std::move(m));
        };
        add_model(cfg_.model_id);
        if (!cfg_.model_aliases.empty()) {
            std::stringstream ss(cfg_.model_aliases);
            std::string item;
            while (std::getline(ss, item, ',')) {
                size_t start = item.find_first_not_of(" \t\r\n");
                size_t end = item.find_last_not_of(" \t\r\n");
                if (start != std::string::npos && end != std::string::npos) {
                    std::string alias = item.substr(start, end - start + 1);
                    if (!alias.empty() && alias != cfg_.model_id) {
                        add_model(alias);
                    }
                }
            }
        }
        json::Value b = json::Value::object();
        b.set("object", json::Value::string("list"));
        b.set("data", std::move(data));
        res.set_content(b.dump(), "application/json");
    });

    svr_->Get(R"(/v1/models/([^/]+))", [this](const httplib::Request &req, httplib::Response &res) {
        const std::string model_id = req.matches[1];
        json::Value m = json::Value::object();
        m.set("id", json::Value::string(model_id));
        m.set("object", json::Value::string("model"));
        m.set("created", json::Value::integer(started_));
        m.set("owned_by", json::Value::string("fastasfuck"));
        m.set("context_length", json::Value::integer(engine_.capacity()));
        res.set_content(m.dump(), "application/json");
    });

    svr_->Get("/health", [this](const httplib::Request &, httplib::Response &res) {
        const EngineStats s = engine_.stats();
        const std::string fatal = engine_.fatal_error();
        json::Value b = json::Value::object();
        // After a GpuFatalError: 503 and the error, until the process exits (strix_server) or forever (no on_fatal).
        if (!fatal.empty()) res.status = 503;
        // The K/V generation budget (kv-generations): what is left of it, and "degraded" (HTTP 200 - the server
        // is up and serves what its slots hold) once a slot's next switch would be refused, the shared parked
        // budget is spent (switches then save copies), or a request was refused. Only a restart reclaims; the
        // gauges in /metrics say the same over time.
        b.set("status", json::Value::string(!fatal.empty() ? "error" : "ok"));
        if (!fatal.empty()) b.set("error", json::Value::string(fatal));
        if (!engine_.degraded().empty()) b.set("degraded", json::Value::string(engine_.degraded()));
        b.set("model", json::Value::string(cfg_.model_id));
        b.set("backend", json::Value::string(engine_.backend().describe()));
        // Vision (Phase D): what the served engine can answer, not what the config asked for.
        json::Value vis = json::Value::object();
        vis.set("enabled", json::Value::boolean(engine_.backend().has_vision()));
        b.set("vision", std::move(vis));
        b.set("context_length", json::Value::integer(engine_.capacity()));
        b.set("busy", json::Value::boolean(s.busy != 0));
        b.set("queued", json::Value::integer(s.queued));
        b.set("idle_seconds", json::Value::number(s.idle_seconds));
        b.set("live_tokens", json::Value::integer(s.live_tokens));
        // Slots (total-slots): each one's running request (0: idle) and the tokens its state holds.
        b.set("slots", json::Value::integer(s.slots));
        b.set("busy_slots", json::Value::integer(s.busy));
        json::Value per = json::Value::array();
        for (size_t k = 0; k < s.slot_request.size(); ++k) {
            json::Value o = json::Value::object();
            o.set("request", json::Value::integer(s.slot_request[k]));
            o.set("live_tokens", json::Value::integer(k < s.slot_live_tokens.size() ? s.slot_live_tokens[k] : 0));
            o.set("snapshot_pos", json::Value::integer(k < s.slot_snapshot_pos.size() ? s.slot_snapshot_pos[k] : -1));
            per.push(std::move(o));
        }
        b.set("slot_states", std::move(per));
        res.set_content(b.dump(), "application/json");
    });

    svr_->Get("/cache", [this](const httplib::Request &, httplib::Response &res) {
        const EngineStats s = engine_.stats();
        json::Value b = json::Value::object();
        int64_t resume_hits = 0;  // everything but a cold prefill
        for (int i = 0; i < kResumeCold; ++i) resume_hits += s.resume_by[i];
        b.set("hits", json::Value::integer(resume_hits));
        b.set("misses", json::Value::integer(s.resume_by[kResumeCold]));
        b.set("prompt_tokens_saved", json::Value::integer(s.cached_tokens));
        b.set("live_tokens", json::Value::integer(s.live_tokens));
        json::Value snaps = json::Value::array();  // per slot (-1: none)
        for (int64_t v : s.slot_snapshot_pos) snaps.push(json::Value::integer(v));
        b.set("snapshot_pos", std::move(snaps));
        b.set("ram_hits", json::Value::integer(s.resume_by[kResumeRam]));
        b.set("disk_hits", json::Value::integer(s.resume_by[kResumeDisk]));
        if (const PromptCache *pc = engine_.prompt_cache()) {
            const PromptCacheStats d = pc->stats();
            json::Value disk = json::Value::object();
            disk.set("dir", json::Value::string(pc->dir()));
            disk.set("entries", json::Value::integer(d.entries));
            disk.set("ram_entries", json::Value::integer(d.ram_entries));
            disk.set("ram_bytes", json::Value::integer(d.ram_bytes));
            disk.set("spare_bytes", json::Value::integer(d.spare_bytes));
            disk.set("ram_hits", json::Value::integer(d.ram_hits));
            disk.set("ram_evicted", json::Value::integer(d.ram_evicted));
            disk.set("ram_only_dropped", json::Value::integer(d.ram_only_dropped));
            json::Value pts = json::Value::object();
            pts.set("held", json::Value::integer(d.points)), pts.set("bytes", json::Value::integer(d.point_bytes));
            pts.set("saved", json::Value::integer(d.point_puts)), pts.set("hits", json::Value::integer(d.point_hits));
            pts.set("dropped", json::Value::integer(d.points_dropped));
            pts.set("evicted", json::Value::integer(d.points_evicted));
            disk.set("resume_points", std::move(pts));
            disk.set("room_refused", json::Value::integer(d.room_refused));
            disk.set("room_waits", json::Value::integer(d.room_waits));
            disk.set("turn_buffers_reused", json::Value::integer(d.turn_buffers_reused));
            disk.set("disk_entries", json::Value::integer(d.disk_entries));
            disk.set("bytes", json::Value::integer(d.bytes));
            disk.set("max_bytes", json::Value::integer(d.max_bytes));
            disk.set("loads", json::Value::integer(d.loads));
            disk.set("writes", json::Value::integer(d.writes));
            disk.set("pending", json::Value::integer(d.pending));
            disk.set("evicted", json::Value::integer(d.evicted));
            disk.set("replaced", json::Value::integer(d.replaced));
            disk.set("bytes_written", json::Value::integer(d.bytes_written));
            disk.set("writes_evict", json::Value::integer(d.writes_evict));
            disk.set("writes_idle", json::Value::integer(d.writes_idle));
            disk.set("writes_shutdown", json::Value::integer(d.writes_shutdown));
            disk.set("rejected_space", json::Value::integer(d.rejected_space));
            disk.set("rejected_budget", json::Value::integer(d.rejected_budget));
            disk.set("rejected_queue", json::Value::integer(d.rejected_queue));
            disk.set("invalid", json::Value::integer(d.invalid));
            disk.set("write_failures", json::Value::integer(d.write_failures));
            b.set("disk", std::move(disk));
        }
        res.set_content(b.dump(), "application/json");
    });

    auto handle_set_mtp = [this](const httplib::Request &req, httplib::Response &res) {
        if (req.has_param("margin")) engine_.set_mtp_margin(std::stof(req.get_param_value("margin")));
        if (req.has_param("draft")) engine_.set_mtp_draft(std::stoll(req.get_param_value("draft")));
        if (req.has_param("escalating_margin")) {
            const std::string v = req.get_param_value("escalating_margin");
            engine_.set_mtp_escalating_margin(v == "1" || v == "on" || v == "true");
        }
        if (req.has_param("margin_slope")) engine_.set_mtp_margin_slope(std::stof(req.get_param_value("margin_slope")));
        if (req.has_param("gate_rule")) engine_.set_mtp_gate_rule(req.get_param_value("gate_rule"));
        if (req.has_param("sampled_gate")) engine_.set_sampled_gate(req.get_param_value("sampled_gate"));
        if (req.has_param("lut_mode")) engine_.set_mtp_lut_mode(req.get_param_value("lut_mode"));
        if (req.has_param("speculative")) engine_.set_mtp_speculative(req.get_param_value("speculative"));
        if (req.has_param("lut_step_penalty")) engine_.set_mtp_lut_step_penalty(std::stof(req.get_param_value("lut_step_penalty")));
        if (req.has_param("ema_decay")) engine_.set_mtp_ema_decay(std::stof(req.get_param_value("ema_decay")));
        json::Value b = json::Value::object();
        b.set("status", json::Value::string("ok"));
        b.set("mtp_margin", json::Value::number(engine_.mtp_margin()));
        b.set("mtp_draft", json::Value::integer(engine_.mtp_draft()));
        b.set("mtp_escalating_margin", json::Value::boolean(engine_.mtp_escalating_margin()));
        b.set("mtp_margin_slope", json::Value::number(engine_.mtp_margin_slope()));
        b.set("mtp_gate_rule", json::Value::string(engine_.mtp_gate_rule_str()));
        b.set("sampled_gate", json::Value::string(engine_.sampled_gate_str()));
        b.set("mtp_lut_mode", json::Value::string(engine_.mtp_lut_mode_str()));
        b.set("mtp_speculative", json::Value::string(engine_.mtp_speculative_str()));
        b.set("mtp_lut_step_penalty", json::Value::number(engine_.mtp_lut_step_penalty()));
        b.set("mtp_ema_decay", json::Value::number(engine_.mtp_ema_decay()));
        res.set_content(b.dump(), "application/json");
    };
    svr_->Get("/set_mtp", handle_set_mtp);
    svr_->Post("/set_mtp", handle_set_mtp);

    svr_->Get("/hw_stats", [this](const httplib::Request &req, httplib::Response &res) {
        if (req.has_param("reset")) {
            engine_.reset_hw_latency_stats();
        }
        const Engine::HwLatencyReport rep = engine_.hw_latency_report();
        json::Value b = json::Value::object();
        b.set("draft_ms", json::Value::number(rep.draft_ms));
        b.set("draft_count", json::Value::integer((int64_t)rep.draft_count));
        json::Value v_ms = json::Value::array();
        json::Value v_cnt = json::Value::array();
        for (int i = 0; i < 16; ++i) {
            v_ms.push(json::Value::number(rep.verify_ms[i]));
            v_cnt.push(json::Value::integer((int64_t)rep.verify_counts[i]));
        }
        b.set("verify_ms", std::move(v_ms));
        b.set("verify_counts", std::move(v_cnt));
        res.set_content(b.dump(), "application/json");
    });

    svr_->Get("/metrics", [this](const httplib::Request &, httplib::Response &res) {
        const EngineStats s = engine_.stats();
        std::string m;
        const auto metric = [&](const char *name, const char *type, const char *help, double v, const char *labels = "") {
            char buf[512];
            std::snprintf(buf, sizeof buf, "# HELP %s %s\n# TYPE %s %s\n%s%s %.17g\n", name, help, name, type, name, labels, v);
            m += buf;
        };
        const auto sample = [&](const char *name, const char *labels, double v) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s%s %.17g\n", name, labels, v);
            m += buf;
        };
        const auto ratio = [](double num, double den) { return den > 0 ? num / den : 0.0; };
        // A Prometheus histogram: cumulative buckets, then _sum and _count.
        const auto hist = [&](const char *name, const char *help, const int64_t *buckets, double sum, int64_t count) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "# HELP %s %s\n# TYPE %s histogram\n", name, help, name);
            m += buf;
            int64_t cum = 0;
            for (int i = 0; i < kHistBuckets - 1; ++i) {
                cum += buckets[i];
                std::snprintf(buf, sizeof buf, "%s_bucket{le=\"%g\"} %lld\n", name, kHistEdges[i], (long long)cum);
                m += buf;
            }
            cum += buckets[kHistBuckets - 1];
            std::snprintf(buf, sizeof buf, "%s_bucket{le=\"+Inf\"} %lld\n%s_sum %.17g\n%s_count %lld\n", name,
                          (long long)cum, name, sum, name, (long long)count);
            m += buf;
        };
        std::vector<BackendStats> slot_bs;
        slot_bs.reserve(s.slot_stats.size());
        for (size_t k = 0; k < s.slot_stats.size(); ++k) slot_bs.push_back(engine_.backend().backend_stats((int)k));

        const auto emit_slots = [&](const char *name, const char *type, const char *help, const auto &fn) {
            if (s.slot_stats.empty()) return;
            for (size_t k = 0; k < s.slot_stats.size(); ++k) {
                const std::string lbl = "{slot=\"" + std::to_string(k) + "\"}";
                const double val = fn(k, s.slot_stats[k]);
                if (k == 0) metric(name, type, help, val, lbl.c_str());
                else sample(name, lbl.c_str(), val);
            }
        };

        // --- wall: server throughput on the clock (union of the slots' active intervals) ---
        metric("strix_wall_prefill_seconds_total", "counter", "Wall-clock seconds with at least one slot prefilling.",
               s.prefill_wall_seconds);
        metric("strix_wall_decode_seconds_total", "counter", "Wall-clock seconds with at least one slot generating.",
               s.decode_wall_seconds);
        metric("strix_wall_turn_seconds_total", "counter",
               "Wall-clock seconds with at least one slot executing a turn (no queue, no post-finish export).",
               s.turn_wall_seconds);
        metric("strix_wall_decode_tokens_per_second", "gauge",
               "Aggregate server generation rate across concurrent slots (generated_tokens / wall_decode_seconds).",
               ratio(s.generated_tokens, s.decode_wall_seconds));
        metric("strix_wall_turn_tokens_per_second", "gauge",
               "Aggregate server turn output rate across concurrent slots (generated_tokens / wall_turn_seconds).",
               ratio(s.generated_tokens, s.turn_wall_seconds));
        metric("strix_wall_decode_tokens_per_second_60s", "gauge",
               "Same over the last 60 seconds (live bins; ticks per decode step, so it reads live mid-decode).",
               ratio(s.win_tokens, s.win_wall_decode_s));
        metric("strix_wall_turn_tokens_per_second_60s", "gauge", "Same over the last 60 seconds.",
               ratio(s.win_tokens, s.win_wall_turn_s));
        metric("strix_wall_decode_concurrency", "gauge",
               "Average number of concurrently generating slots while decoding (decode_seconds / wall_decode_seconds).",
               ratio(s.decode_seconds, s.decode_wall_seconds));
        metric("strix_wall_turn_concurrency", "gauge",
               "Average number of concurrently active slots during turns (turn_seconds / wall_turn_seconds).",
               ratio(s.turn_seconds, s.turn_wall_seconds));

        // --- agg: the whole server as one view (every rate a ratio of sums: idle slots carry zero weight, so
        // wall_tps = agg_tps * wall_concurrency holds exactly) ---
        const BackendStats bs = engine_.backend_stats();
        metric("strix_agg_requests_total", "counter", "Chat completion requests by outcome.", (double)s.requests_ok,
               "{outcome=\"ok\"}");
        sample("strix_agg_requests_total", "{outcome=\"error\"}", (double)s.requests_error);
        sample("strix_agg_requests_total", "{outcome=\"cancelled\"}", (double)s.requests_cancelled);
        metric("strix_agg_prompt_tokens_total", "counter", "Prompt tokens of finished prefills.", (double)s.prompt_tokens);
        metric("strix_agg_prompt_tokens_cached_total", "counter", "Prompt tokens reused (live session or prompt cache).",
               (double)s.cached_tokens);
        metric("strix_agg_prefill_tokens_total", "counter", "Prompt tokens prefilled.", (double)s.prefill_tokens);
        metric("strix_agg_prefill_seconds_total", "counter", "Cumulative prefill seconds (pure: no cache load, no vision).",
               s.prefill_seconds);
        metric("strix_agg_decode_tokens_total", "counter", "Tokens generated.", (double)s.generated_tokens);
        metric("strix_agg_decode_seconds_total", "counter", "Cumulative generation seconds.", s.decode_seconds);
        metric("strix_agg_turn_seconds_total", "counter",
               "Cumulative turn seconds (the slot's active time: no queue, no post-finish export).", s.turn_seconds);
        metric("strix_agg_ttft_seconds_total", "counter", "Cumulative TTFT (measured: enqueue to first token).",
               s.ttft_seconds);
        metric("strix_agg_queue_seconds_total", "counter", "Cumulative queue wait.", s.queue_seconds);
        metric("strix_agg_cache_load_seconds_total", "counter", "Cumulative state-restore time (resume lookup + load).",
               s.cache_load_seconds);
        metric("strix_agg_vision_seconds_total", "counter", "Cumulative vision tower time (it runs inside prefill).",
               s.vision_seconds);
        metric("strix_agg_mtp_drafted_tokens_total", "counter", "MTP candidate tokens drafted.",
               (double)s.mtp_drafted_tokens);
        metric("strix_agg_mtp_accepted_tokens_total", "counter", "MTP candidate tokens accepted.",
               (double)s.mtp_accepted_tokens);
        metric("strix_agg_mtp_verify_steps_total", "counter",
               "MTP verify forwards (decode_tokens / verify_steps = the real commit per round).",
               (double)s.mtp_verify_steps);
        metric("strix_agg_ple_rows_unique_total", "counter", "Distinct PLE n-gram rows per gather, summed.",
               (double)bs.ngram_rows_unique);
        metric("strix_agg_ple_rows_cached_total", "counter", "Distinct rows served from the row cache.",
               (double)bs.ngram_rows_cached);
        metric("strix_agg_ple_rows_read_total", "counter", "Distinct rows read from the table file (SSD / page cache).",
               (double)bs.ngram_rows_read);
        metric("strix_agg_ple_wait_seconds_total", "counter", "Time forwards waited for PLE rows (the GPU idle).",
               bs.ple_wait_seconds);
        metric("strix_agg_think_nudges_total", "counter", "Thinking nudges fed into a think block going in circles.",
               (double)s.think_nudges);
        metric("strix_agg_think_end_blocked_total", "counter",
               "Ends of turn the guard took out inside the think block or a tool call while they were the top token.",
               (double)s.think_end_blocked);
        metric("strix_agg_think_closed_for_call_total", "counter",
               "Think blocks the engine closed ahead of a tool call the model began inside them.",
               (double)s.think_closed_for_call);
        metric("strix_agg_vision_images_total", "counter", "Images through the vision tower (one forward each).",
               (double)bs.vision_images);
        // Lifetime means (since the server started; for live rates use rate() on the counters or the _60s below).
        metric("strix_agg_turn_seconds_avg", "gauge", "Average turn duration across completed requests.",
               ratio(s.turn_seconds, s.completed_requests));
        metric("strix_agg_ttft_seconds_avg", "gauge", "Average TTFT across requests that reached a first token.",
               ratio(s.ttft_seconds, s.ttft_hist_n));
        metric("strix_agg_queue_seconds_avg", "gauge", "Average queue wait across completed requests.",
               ratio(s.queue_seconds, s.completed_requests));
        metric("strix_agg_cache_load_seconds_avg", "gauge", "Average state-restore time across completed requests.",
               ratio(s.cache_load_seconds, s.completed_requests));
        metric("strix_agg_turn_tokens_per_second", "gauge", "Effective turn output rate on one stream (generated / turn_seconds).",
               ratio(s.generated_tokens, s.turn_seconds));
        metric("strix_agg_decode_tokens_per_second", "gauge", "Average generation rate of one stream (generated / decode_seconds).",
               ratio(s.generated_tokens, s.decode_seconds));
        metric("strix_agg_prefill_tokens_per_second", "gauge",
               "Average prefill rate over real prefills only (>= 1024 new tokens; micro-continuations are fixed cost).",
               ratio(s.prefill_tokens_big, s.prefill_seconds_big));
        metric("strix_agg_mtp_acceptance_rate", "gauge", "MTP acceptance rate [0, 1].",
               ratio(s.mtp_accepted_tokens, s.mtp_drafted_tokens));
        metric("strix_agg_mtp_tokens_per_step", "gauge", "Accepted tokens per verify round (decode_tokens / verify_steps).",
               ratio(s.generated_tokens, s.mtp_verify_steps));
        metric("strix_agg_ple_cache_hit_rate", "gauge", "PLE row cache hit rate [0, 1].",
               ratio(bs.ngram_rows_cached, bs.ngram_rows_unique));
        // The live 60-second window (a curl sees the last minute, not the uptime average).
        metric("strix_agg_decode_tokens_per_second_60s", "gauge", "Generation rate of the active streams over the last 60 s.",
               ratio(s.win_tokens, s.win_decode_s));
        metric("strix_agg_turn_tokens_per_second_60s", "gauge", "Turn output rate over the last 60 s.",
               ratio(s.win_tokens, s.win_turn_s));
        metric("strix_agg_ttft_seconds_avg_60s", "gauge", "Average TTFT of requests finished in the last 60 s.",
               ratio(s.win_ttft_s, s.win_reqs));
        metric("strix_agg_turn_seconds_avg_60s", "gauge", "Average turn duration of requests finished in the last 60 s.",
               ratio(s.win_turn_dur_s, s.win_reqs));
        metric("strix_agg_mtp_tokens_per_step_60s", "gauge", "Commit per verify round over the last 60 s.",
               ratio(s.win_tokens, s.win_verify_steps));
        // Occupancy and context.
        metric("strix_agg_active_slots", "gauge", "Requests running now (0..slots_total).", (double)s.busy);
        int64_t populated = 0;
        for (const auto &ss : s.slot_stats)
            if (ss.live_tokens > 0) ++populated;
        metric("strix_agg_populated_slots", "gauge", "Slots holding live state (live_tokens > 0).", (double)populated);
        metric("strix_agg_slots_total", "gauge", "Conversations served at once (total-slots).", (double)s.slots);
        metric("strix_agg_slot_capacity_tokens", "gauge", "Positions one slot's session holds.",
               (double)engine_.capacity());
        metric("strix_agg_queue_depth", "gauge", "Requests waiting.", (double)s.queued);
        metric("strix_agg_idle_seconds", "gauge",
               "Seconds since the last request finished; 0 while one runs or waits. Batch clients: wait for a gap here.",
               s.idle_seconds);
        metric("strix_agg_live_tokens_total", "gauge", "Tokens held across all slots.", (double)s.live_tokens);
        metric("strix_agg_live_tokens_avg", "gauge", "Tokens per populated slot (0 when none).",
               ratio(s.live_tokens, populated));
        // Where requests' state came from (the dispatcher's hit rates; vram_user: the user-turn snapshot).
        static const char *kResumeLabels[kResumeSources] = {"live", "vram_turn", "vram_user", "vram_sys", "ram",
                                                            "disk", "cold"};
        for (int i = 0; i < kResumeSources; ++i) {
            const std::string lbl = std::string("{source=\"") + kResumeLabels[i] + "\"}";
            if (i == 0)
                metric("strix_agg_resume_total", "counter", "Requests by where their state came from.",
                       (double)s.resume_by[i], lbl.c_str());
            else
                sample("strix_agg_resume_total", lbl.c_str(), (double)s.resume_by[i]);
        }
        hist("strix_agg_ttft_seconds", "TTFT per request (seconds): queue + cache load + vision + prefill.",
             s.ttft_hist, s.ttft_hist_sum, s.ttft_hist_n);
        hist("strix_agg_turn_seconds", "Turn duration per request (seconds): no queue, no post-finish export.",
             s.turn_hist, s.turn_hist_sum, s.completed_requests);

        // --- turn: per-slot client view of a turn (the request's own timings) ---
        emit_slots("strix_turn_seconds_total", "counter",
                   "Per-slot cumulative turn seconds (the slot's active time: no queue, no post-finish export).",
                   [](size_t, const EngineStats::SlotStats &ss) { return ss.turn_seconds; });
        emit_slots("strix_turn_requests_total", "counter", "Per-slot completed requests.",
                   [](size_t, const EngineStats::SlotStats &ss) { return (double)ss.turn_requests; });
        emit_slots("strix_turn_seconds_avg", "gauge", "Per-slot average turn duration across completed requests.",
                   [](size_t, const EngineStats::SlotStats &ss) {
                       return ss.turn_requests > 0 ? ss.turn_seconds / (double)ss.turn_requests : 0.0;
                   });
        emit_slots("strix_turn_last_seconds", "gauge", "Per-slot turn duration of the last completed request.",
                   [](size_t, const EngineStats::SlotStats &ss) { return ss.last_turn_seconds; });
        emit_slots("strix_turn_ttft_seconds_total", "counter", "Per-slot cumulative TTFT (enqueue to first token).",
                   [](size_t, const EngineStats::SlotStats &ss) { return ss.ttft_seconds; });
        emit_slots("strix_turn_last_ttft_seconds", "gauge", "Per-slot TTFT of the last completed request.",
                   [](size_t, const EngineStats::SlotStats &ss) { return ss.last_ttft_seconds; });
        emit_slots("strix_turn_queue_seconds_total", "counter", "Per-slot cumulative queue wait.",
                   [](size_t, const EngineStats::SlotStats &ss) { return ss.queue_seconds; });
        emit_slots("strix_turn_cache_load_seconds_total", "counter", "Per-slot cumulative state-restore time.",
                   [](size_t, const EngineStats::SlotStats &ss) { return ss.cache_load_seconds; });
        emit_slots("strix_turn_tokens_per_second", "gauge",
                   "Per-slot average end-to-end turn generation rate (decode_tokens / turn_seconds).",
                   [](size_t, const EngineStats::SlotStats &ss) {
                       return ss.turn_seconds > 0 ? (double)ss.decode_tokens / ss.turn_seconds : 0.0;
                   });
        emit_slots("strix_turn_last_tokens_per_second", "gauge",
                   "Per-slot effective turn generation rate of the last completed request.",
                   [](size_t, const EngineStats::SlotStats &ss) { return ss.last_turn_tps; });

        // --- raw: per-slot hardware phases ---
        emit_slots("strix_raw_prefill_seconds_total", "counter", "Per-slot cumulative prefill seconds.",
                   [](size_t, const EngineStats::SlotStats &ss) { return ss.prefill_seconds; });
        emit_slots("strix_raw_prefill_tokens_total", "counter", "Per-slot prefilled new tokens.",
                   [](size_t, const EngineStats::SlotStats &ss) { return (double)ss.prefill_tokens; });
        emit_slots("strix_raw_prefill_tokens_per_second", "gauge", "Per-slot average prefill rate (prefill_tokens / prefill_seconds).",
                   [](size_t, const EngineStats::SlotStats &ss) {
                       return ss.prefill_seconds > 0 ? (double)ss.prefill_tokens / ss.prefill_seconds : 0.0;
                   });
        emit_slots("strix_raw_prefill_last_tokens_per_second", "gauge",
                   "Per-slot prefill rate of the last request with >= 1024 new tokens (micro-prefills keep the old value).",
                   [](size_t, const EngineStats::SlotStats &ss) { return ss.last_prefill_tps; });
        emit_slots("strix_raw_decode_seconds_total", "counter", "Per-slot cumulative generation seconds.",
                   [](size_t, const EngineStats::SlotStats &ss) { return ss.decode_seconds; });
        emit_slots("strix_raw_decode_tokens_total", "counter", "Per-slot generated tokens.",
                   [](size_t, const EngineStats::SlotStats &ss) { return (double)ss.decode_tokens; });
        emit_slots("strix_raw_decode_tokens_per_second", "gauge", "Per-slot average generation rate (decode_tokens / decode_seconds).",
                   [](size_t, const EngineStats::SlotStats &ss) {
                       return ss.decode_seconds > 0 ? (double)ss.decode_tokens / ss.decode_seconds : 0.0;
                   });
        emit_slots("strix_raw_decode_last_tokens_per_second", "gauge", "Per-slot generation rate of the last completed request.",
                   [](size_t, const EngineStats::SlotStats &ss) { return ss.last_decode_tps; });
        emit_slots("strix_raw_live_tokens", "gauge", "Per-slot live tokens currently held in KV/state.",
                   [](size_t, const EngineStats::SlotStats &ss) { return (double)ss.live_tokens; });
        emit_slots("strix_raw_mtp_drafted_tokens_total", "counter", "Per-slot MTP candidate tokens drafted.",
                   [](size_t, const EngineStats::SlotStats &ss) { return (double)ss.mtp_drafted; });
        emit_slots("strix_raw_mtp_accepted_tokens_total", "counter", "Per-slot MTP candidate tokens accepted.",
                   [](size_t, const EngineStats::SlotStats &ss) { return (double)ss.mtp_accepted; });
        emit_slots("strix_raw_mtp_acceptance_rate", "gauge", "Per-slot MTP acceptance rate [0, 1].",
                   [](size_t, const EngineStats::SlotStats &ss) {
                       return ss.mtp_drafted > 0 ? (double)ss.mtp_accepted / (double)ss.mtp_drafted : 0.0;
                   });
        emit_slots("strix_raw_mtp_verify_steps_total", "counter", "Per-slot MTP verify forwards.",
                   [](size_t, const EngineStats::SlotStats &ss) { return (double)ss.verify_steps; });
        emit_slots("strix_raw_mtp_tokens_per_step", "gauge", "Per-slot accepted tokens per verify round.",
                   [](size_t, const EngineStats::SlotStats &ss) {
                       return ss.verify_steps > 0 ? (double)ss.decode_tokens / (double)ss.verify_steps : 0.0;
                   });
        emit_slots("strix_raw_ple_rows_unique_total", "counter", "Per-slot distinct PLE n-gram rows per gather, summed.",
                   [&](size_t k, const EngineStats::SlotStats &) { return (double)slot_bs[k].ngram_rows_unique; });
        emit_slots("strix_raw_ple_rows_cached_total", "counter", "Per-slot distinct PLE rows served from the RAM row cache.",
                   [&](size_t k, const EngineStats::SlotStats &) { return (double)slot_bs[k].ngram_rows_cached; });
        emit_slots("strix_raw_ple_rows_read_total", "counter", "Per-slot distinct PLE rows read on demand.",
                   [&](size_t k, const EngineStats::SlotStats &) { return (double)slot_bs[k].ngram_rows_read; });
        emit_slots("strix_raw_ple_rows_prefetched_total", "counter", "Per-slot PLE rows prefetched into the RAM row cache.",
                   [&](size_t k, const EngineStats::SlotStats &) { return (double)slot_bs[k].ngram_rows_prefetched; });
        emit_slots("strix_raw_ple_rows_deduped_total", "counter", "Per-slot PLE row lookups deduplicated in-flight.",
                   [&](size_t k, const EngineStats::SlotStats &) { return (double)slot_bs[k].ngram_rows_deduped; });
        emit_slots("strix_raw_ple_wait_seconds_total", "counter", "Per-slot cumulative time forwards waited for PLE rows.",
                   [&](size_t k, const EngineStats::SlotStats &) { return slot_bs[k].ple_wait_seconds; });
        emit_slots("strix_raw_ple_gather_seconds_total", "counter", "Per-slot cumulative PLE gather duration.",
                   [&](size_t k, const EngineStats::SlotStats &) { return slot_bs[k].ple_gather_seconds; });
        emit_slots("strix_raw_ple_prefetch_seconds_total", "counter", "Per-slot cumulative PLE prefetch duration.",
                   [&](size_t k, const EngineStats::SlotStats &) { return slot_bs[k].ple_prefetch_seconds; });

        // --- prompt cache: the compact health block (resume hits live in strix_agg_resume_total) ---
        metric("strix_prompt_cache_hit_rate", "gauge", "Prompt tokens reused from cache or VRAM (cached / prompt tokens).",
               ratio(s.cached_tokens, s.prompt_tokens));
        metric("strix_prompt_cache_export_seconds_total", "counter",
               "Post-turn state export time (after finish(), outside the turn).", s.export_seconds);
        if (const PromptCache *pc = engine_.prompt_cache()) {
            const PromptCacheStats d = pc->stats();
            metric("strix_prompt_cache_ram_entries", "gauge", "Entries in RAM.", (double)d.ram_entries);
            metric("strix_prompt_cache_ram_bytes", "gauge", "Host memory held by RAM entries.", (double)d.ram_bytes);
            metric("strix_prompt_cache_ram_spare_bytes", "gauge", "Host memory held by spare buffers.", (double)d.spare_bytes);
            metric("strix_prompt_cache_ram_evicted_total", "counter", "Entries that left RAM for lack of memory.",
                   (double)d.ram_evicted);
            metric("strix_prompt_cache_disk_entries", "gauge", "Entries on disk.", (double)d.disk_entries);
            metric("strix_prompt_cache_disk_bytes", "gauge", "Bytes on disk.", (double)d.bytes);
            metric("strix_prompt_cache_writes_total", "counter", "Entries written to disk.", (double)d.writes);
            metric("strix_prompt_cache_rejected_total", "counter", "Entries leaving RAM that weren't written, by reason.",
                   (double)d.rejected_space, "{reason=\"space\"}");
            sample("strix_prompt_cache_rejected_total", "{reason=\"budget\"}", (double)d.rejected_budget);
            sample("strix_prompt_cache_rejected_total", "{reason=\"queue\"}", (double)d.rejected_queue);
        }
        res.set_content(m, "text/plain; version=0.0.4");
    });

    // One handler for every error status. 404 gets its JSON body; a 400 whose body never fully arrived gets turned
    // into the retryable 408 the client can act on (upstream #15: httplib answers the abandoned read itself,
    // before any route ran - an empty, unlogged 400, which OpenCode took for its own fault and stopped the
    // session; the OpenAI SDKs retry 408 and x-should-retry, not 400). Errors raised inside a route carry their own JSON and pass
    // through untouched, as do parse failures (which never get a POST's framing).
    svr_->set_error_handler([this](const httplib::Request &req, httplib::Response &res) {
        if (res.status == 404) {
            send_error(res, 404, "no route " + req.method + " " + req.path, "not_found_error");
            return;
        }
        if (res.status != 400 || !res.body.empty() || req.method != "POST" || req.target.empty()) return;
        const std::string content_length = req.get_header_value("Content-Length");
        if (!content_length.empty() && content_length.find_first_not_of("0123456789") != std::string::npos)
            return;  // a malformed Content-Length also reads as this empty 400 - that's the client's framing to fix, not a slow upload
        const std::string arrived = content_length.empty()
            ? std::to_string(req.body.size()) + " bytes arrived"
            : fmt_n((int64_t)req.body.size()) + " of " + content_length + " bytes arrived";
        // No request id (no route ran): one line, the 408 the client gets.
        LogEvent(LogLevel::Warning, "failed")
            .word("method", req.method)
            .word("path", req.path)
            .str("from", req.remote_addr)
            .num("status", 408LL)
            .str("err", "the body stopped arriving (read timeout " + std::to_string(cfg_.request_read_timeout_s) +
                            " s, " + arrived + ") - answered 408 (retryable)")
            .emit();
        send_error(res, 408, "the request body stopped arriving (read timeout " + std::to_string(cfg_.request_read_timeout_s) +
                             " s of silence on the connection" + (content_length.empty() ? "" : ", " + arrived) +
                             ") - the upload may be slow or the connection was lost; safe to retry", "api_error");
        res.set_header("x-should-retry", "true");
    });
}

}  // namespace strix
