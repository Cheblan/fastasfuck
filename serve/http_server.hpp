#pragma once

// The HTTP surface on cpp-httplib: POST /v1/chat/completions (JSON or SSE), POST /v1/messages (Anthropic Messages,
// JSON or SSE - serve/anthropic_api.hpp) and /v1/messages/count_tokens,
// GET /v1/models, /health, /metrics (Prometheus text), /cache (prefix-reuse counters). Requests are
// rendered and tokenized on the HTTP thread, then queued on the Engine; a streaming response relays the engine's
// events as they come, with SSE comment keep-alives while the request waits or prefills; a client that goes away
// cancels its request.

#include "serve/chat_template.hpp"
#include "serve/engine.hpp"
#include "serve/response_store.hpp"
#include "serve/grammar_cache.hpp"
#include "serve/tokenizer.hpp"
#include "serve/vision_request.hpp"

#include <atomic>
#include <memory>
#include <string>

namespace httplib {
class Server;
struct Request;
}

namespace faf {

struct ResponsesRequest;

struct ServerConfig {
    std::string host = "0.0.0.0";
    int port = 5300;
    std::string model_id = "qwen3.8-flash-next";
    std::string model_aliases;
    std::string api_key;
    SamplingParams defaults;  // server config sampling defaults
    // Thinking for requests that don't say (no enable_thinking in any spelling, no reasoning_effort, no budget): false
    // renders them without the think block (config `thinking`).
    bool thinking_default = true;
    // thinking-cap: the cap on thinking tokens for requests that name no budget of their own (0 = off). A request's own
    // budget always wins. thinking-cap-grace: past the cap, at most this many more thinking tokens while the engine
    // waits for a sentence end (GenerationRequest::thinking_budget_grace).
    int64_t thinking_cap = 0, thinking_cap_grace = 0;
    double keepalive_s = 10;  // SSE comment interval while nothing else is sent
    size_t max_body_bytes = 64u << 20;
    // Seconds a connection may go silent while its request body is still arriving before the read is abandoned and
    // the (retryable, x-should-retry) 408 goes out; inactivity per socket read, not total upload time (upstream #15:
    // httplib's 5 s default killed whole-history agent uploads over weak Wi-Fi with an empty, unlogged 400).
    int request_read_timeout_s = 30;
    // Vision: non-null when the server loaded with vision on - the image parts parse, preprocess
    // (on the HTTP thread) and reach the engine; /health reports engine_.backend().has_vision().
    // vision_preprocess_limit (config vision-preprocess-limit): how many image preprocesses may run at once -
    // see vision::PreprocessGate (serve/vision_request.hpp).
    const vision::ServedVision *vision = nullptr;
    int64_t vision_preprocess_limit = 2;
    // chat-template: the template requests render with (default FlashNext; the Qwen4 pack takes Qwen4).
    ChatTemplate chat_template = ChatTemplate::FlashNext;
};

class HttpServer {
public:
    HttpServer(Engine &engine, const Tokenizer &tok, ServerConfig cfg);
    ~HttpServer();
    // Binds (port 0 = any free port; returns the port) - then serve() blocks until stop().
    int bind();
    void serve();
    void stop();

private:
    Engine &engine_;
    const Tokenizer &tok_;
    ServerConfig cfg_;
    int64_t started_;
    std::atomic<int64_t> next_id_{0};  // request ids for the log ("req <id> ...")
    GrammarCache grammars_;            // compiled response formats (structured output), shared across requests
    vision::PreprocessGate vision_gate_;  // image preprocesses in flight (cfg_.vision_preprocess_limit)
    vision::DecodeMemo vision_memo_;      // grids of the images already decoded (their repeats skip the decode)
    ResponseStore response_store_{256, 256ull << 20};
    std::atomic<int> active_ws_conns_{0};
    static constexpr int kMaxActiveWsConns = 16;
    std::unique_ptr<httplib::Server> svr_;
    void routes();
    // A chat completions request on its way to the engine - /v1/chat/completions' and /v1/messages' (its body
    // translated, serve/anthropic_api.hpp), so both render the same prompt for the same conversation. prepare_chat:
    // parse, render, encode, the vision pipeline, max_tokens clamped - throws ApiError before anything reaches the
    // engine; fill_chat_generation: the GenerationRequest's log fields, forced tool prefix, parser, thinking budget.
    struct ChatPrep;
    struct ResponsesPrep;
    void prepare_chat(const json::Value &body, ChatPrep &p);
    void fill_chat_generation(const httplib::Request &req, int64_t id, ChatPrep &p);
    void prepare_responses(const json::Value &body, const char *method, const std::string &path,
                           const std::string &remote_addr, int64_t id, bool stream_override, ResponsesPrep &p);
    void save_responses_entry(const std::string &resp_id, int64_t created_at, const ResponsesRequest &rr,
                              const std::vector<int32_t> &prompt_ids, const std::vector<StoredImage> &session_images,
                              std::vector<int32_t> tokens_to_save, const GenerationResult &r,
                              const json::Value &output_items, bool incomplete, bool resolve_prev);
    void attach_vision_plan(GenerationRequest &gen, std::vector<vision::ServedImage> &served,
                            const vision::VisionPromptPlan &plan, const char *err_param);
    // The /v1/responses vision path (the chat path's vision block, serve/vision_request.hpp): preprocess the
    // stored turn's images and this turn's (memoized grids, gated decodes), build the prompt with the delta's
    // pads expanded, walk it, fill gen's image fields (image_pos3 / cache_key / prefill_images). session_images
    // gets the session's bytes for the store: a continuation must re-attach them when a cold prefill (slot
    // evicted) reaches the stored turn's pad rows. Throws ApiError (400 client, 503 load).
    std::vector<int32_t> responses_vision(GenerationRequest &gen, ResponsesRequest &rr, bool &is_continuation,
                                           int64_t &prefix_len, std::vector<StoredImage> &session_images);
};

}  // namespace faf
