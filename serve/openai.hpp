#pragma once

// The OpenAI Chat Completions surface: request validation into what the
// engine runs, and the response / SSE chunk bodies. Everything the contract doesn't support is refused with a 400
// naming the field (ApiError); fields it doesn't know are ignored.

#include "serve/chat_template.hpp"
#include "serve/engine.hpp"
#include "serve/json.hpp"
#include "serve/vision_request.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix {

// An error the client caused: HTTP status + OpenAI error body.
struct ApiError : std::runtime_error {
    int status;
    std::string type, param, code;
    ApiError(int status, const std::string &msg, std::string param = {}, std::string type = "invalid_request_error", std::string code = {})
        : std::runtime_error(msg), status(status), type(std::move(type)), param(std::move(param)), code(std::move(code)) {}
};
std::string error_body(const std::string &message, const std::string &type, const std::string &param, const std::string &code = {});

struct ChatRequest {
    json::Value messages, tools;  // tools: null unless a non-empty array that will be rendered
    // Image parts (vision, Phase D; stream order, matching the template's single pads): parsed here (data
    // URLs only) when the server has vision - empty for text requests. vision off: image parts stay the
    // today's 400.
    std::vector<vision::ParsedImage> images;
    bool stream = false;
    bool stream_include_usage = true;
    bool return_progress = false;  // streamed: prefill progress as data chunks (prompt_progress_chunk_body)
    std::string model;  // as asked (any name is served: logged, not refused)
    std::optional<int64_t> max_tokens;
    int n = 1;
    bool logprobs = false;
    int top_logprobs = 0;
    SamplingParams sampling;
    bool seeded = false;
    std::vector<std::string> sampling_asked;  // the sampling fields the request set, in order (logged; the rest are defaults)
    std::vector<std::string> stop;
    // logit_bias: token id -> bias in [-100, 100], ids ascending, zero biases dropped; null when absent or all zero.
    // Ids are checked against the tokenizer by the HTTP layer (this parser doesn't know its size).
    std::shared_ptr<const LogitBias> logit_bias;
    ChatTemplateOptions template_options;
    std::optional<int64_t> thinking_budget;  // explicit, from any of the four budget fields
    // response_format: text, json_object (any JSON object), or json_schema with
    // response_schema the schema (json_schema.schema; `strict` false is constrained like true, `name` only logged).
    enum class ResponseFormat { Text, JsonObject, JsonSchema };
    ResponseFormat response_format = ResponseFormat::Text;
    json::Value response_schema;
    std::string response_schema_name;
    bool tool_choice_required = false;
    std::string tool_choice_name;
    bool parallel_tool_calls = true;
};

struct CompletionPrompt {
    std::string text;
    std::vector<int32_t> tokens;
    bool is_tokens = false;
};

// A legacy /v1/completions request: raw text or token-id prompt(s), batching, optional FIM suffix, best_of, logprobs, echo.
struct CompletionRequest {
    std::vector<CompletionPrompt> prompts;
    std::string suffix;
    int best_of = 1;
    bool stream = false;
    bool stream_include_usage = true;
    bool return_progress = false;
    std::string model;
    std::optional<int64_t> max_tokens;
    int n = 1;
    std::optional<int> logprobs;  // nullopt = off, 0..20 top logprobs per token (0 = chosen token only)
    bool echo = false;
    SamplingParams sampling;
    bool seeded = false;
    std::vector<std::string> sampling_asked;  // the sampling fields the request set, in order (logged; the rest are defaults)
    std::vector<std::string> stop;
    // logit_bias: token id -> bias in [-100, 100], ids ascending, zero biases dropped; null when absent or all zero.
    // Ids are checked against the tokenizer by the HTTP layer (this parser doesn't know its size).
    std::shared_ptr<const LogitBias> logit_bias;
};
CompletionRequest parse_completion_request(const json::Value &body, const SamplingParams &defaults);

// The reasoning tokens to allow (GenerationRequest::thinking_budget): -1 with thinking off; the explicit budget if
// the request set one; else the answer room - leave max(1024, 15% of max_tokens) for the answer.
int64_t thinking_budget_for(const ChatRequest &r, int64_t max_tokens);
// True when thinking is on (not switched off), no budget was given, and the answer room leaves it none (max_tokens
// <= 1024): the prompt is then rendered with thinking off. Opening a think block only to force it
// shut spent ~25 completion tokens on Qwen's early-stop text - max_tokens <= 25 came back empty ("length").
bool thinking_left_out(const ChatRequest &r, int64_t max_tokens);
// True when the request asked for thinking in any way (enable_thinking true in any spelling, reasoning_effort, a
// budget): then it is never left out, and the answer room without a budget is kExplicitAnswerRoom, not 1024
// (thinking.type "enabled" at max_tokens 600 used to think 0 tokens).
bool thinking_requested(const ChatRequest &r);
constexpr int64_t kExplicitAnswerRoom = 64;

// Validates body (already parsed JSON) against the contract. defaults: generation_config's sampling
// values. vision_enabled (the server's tower): image_url / image parts are parsed into r.images instead of
// the (unchanged) 400; remote URLs and other media types are 400s either way.
// variant (config chat-template): which template the request's options are read for and rendered with.
ChatRequest parse_chat_request(const json::Value &body, const SamplingParams &defaults,
                               bool vision_enabled = false, ChatTemplate variant = ChatTemplate::FlashNext);

// max_tokens against the room the prompt leaves: returns the tokens to allow and sets clamped when the request
// asked for more (or for nothing, meaning "all the room"). Throws ApiError 400 when the prompt alone fills the
// context.
int64_t clamp_max_tokens(const std::optional<int64_t> &asked, int64_t prompt_tokens, int64_t capacity, bool &clamped);

// Response bodies. model: the id to report; created: unix seconds.
struct ResponseMeta {
    std::string id, model;
    int64_t created = 0;
    std::string thinking;            // strix.thinking: "on" | "off" | "skipped" (thinking_left_out); empty = not reported
    std::string system_fingerprint;  // optional fp_... fingerprint
};
// A streamed call (OutputParser::Config::stream_calls) as OpenAI streams one: the first delta with id, type, name
// and empty arguments, then deltas with only the index and the next piece of the arguments.
json::Value tool_call_start_delta(const ToolCallOut &c, int index);
json::Value tool_call_args_delta(const std::string &piece, int index);
std::string utf8_safe_token(const std::string &s);
json::Value chat_logprobs_json(const std::vector<TokenLogprob> &lps, const Tokenizer &tok);
json::Value text_logprobs_json(const std::vector<TokenLogprob> &lps, const Tokenizer &tok, int64_t &text_offset);
std::string chunk_body(const ResponseMeta &m, const json::Value &delta, const char *finish_reason, int index = 0,
                       const json::Value *logprobs = nullptr);
std::string usage_chunk_body(const ResponseMeta &m, const GenerationResult &r, bool clamped);
struct ChatChoiceResult {
    std::string reasoning, content;
    std::vector<ToolCallOut> calls;
    std::vector<TokenLogprob> logprobs;
    std::string finish_reason;
};
std::string completion_body(const ResponseMeta &m, const std::string &reasoning, const std::string &content,
                            const std::vector<ToolCallOut> &calls, const GenerationResult &r, bool clamped);
std::string completion_body_multi(const ResponseMeta &m, const std::vector<ChatChoiceResult> &choices,
                                  const GenerationResult &r, bool clamped, bool has_logprobs,
                                  const Tokenizer *tok = nullptr);
json::Value tool_call_delta(const ToolCallOut &c, int index);
// A streamed chunk that carries only where the prefill stands, for a request that set return_progress: a choice with
// an empty delta (chat) or empty text (legacy completions), and a top-level "prompt_progress" {total, cache,
// processed, time_ms} - the field llama.cpp's server streams for its return_progress, with the same keys.
std::string prompt_progress_chunk_body(const ResponseMeta &m, bool legacy_completions, const PrefillProgress &p);
// Legacy completions ("text_completion"): the whole response, a streamed text chunk (finish_reason null until the
// last), and the final usage chunk (empty choices, as chat's).
struct TextChoiceResult {
    std::string text;
    std::vector<TokenLogprob> logprobs;
    int64_t initial_offset = 0;
    std::string finish_reason;
};
std::string text_completion_body(const ResponseMeta &m, const std::string &text, const GenerationResult &r, bool clamped);
std::string text_completion_body_multi(const ResponseMeta &m, const std::vector<TextChoiceResult> &choices,
                                       const GenerationResult &r, bool clamped, bool has_logprobs,
                                       const Tokenizer *tok = nullptr);
std::string text_chunk_body(const ResponseMeta &m, const std::string &text, const char *finish_reason, int index = 0,
                            const json::Value *logprobs = nullptr);
std::string text_usage_chunk_body(const ResponseMeta &m, const GenerationResult &r, bool clamped);
json::Value usage_json(const GenerationResult &r);
json::Value timings_json(const GenerationResult &r);

}  // namespace strix
