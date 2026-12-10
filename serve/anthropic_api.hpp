#pragma once

// The Anthropic Messages surface (POST /v1/messages, /v1/messages/count_tokens - Claude Code, opencode's
// @ai-sdk/anthropic): the request translated into the chat completions body the chat path serves (parse_chat_request
// -> render_chat -> the engine), so a conversation renders to the same prompt bytes as its chat equivalent and shares
// its prompt cache; and the engine's OutputEvents translated back into content blocks - a whole message, or the SSE
// event stream. Only the documented events and fields go out: opencode validates every event strictly and drops the
// turn on anything it doesn't know.

#include "serve/engine.hpp"
#include "serve/json.hpp"
#include "serve/output_parser.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strix {

// The Anthropic body as a chat completions body; throws ApiError 400 naming the field. system -> one leading system
// message (text blocks joined by a blank line); a messages[] system turn -> user text (the template takes one system
// message, first); consecutive same-role turns merge (a blank line between their texts); a user turn's tool_result
// blocks -> tool messages ahead of its text, text-only results as a plain string; thinking -> reasoning_content
// (signatures ignored), redacted_thinking dropped; tool_use -> tool_calls; custom tools -> function tools in the order
// an OpenAI client writes them; tool_choice, thinking, output_config, temperature / top_p / top_k, stop_sequences,
// stream mapped; everything else ignored. Refused: typed / server tools and blocks, url / file images, non-text
// documents, a final assistant turn (prefill). count_tokens (/v1/messages/count_tokens): max_tokens isn't required.
json::Value anthropic_to_chat(const json::Value &body, bool count_tokens = false);

// The error body {"type":"error","error":{"type","message"}}, the type from the HTTP status (400
// invalid_request_error, 401 authentication_error, 403 permission_error, 404 not_found_error, 413 request_too_large,
// 429 rate_limit_error, 503 / 529 overloaded_error, other 5xx api_error). A prompt past the context (clamp_max_tokens'
// refusal, recognized by its words: the vision path rethrows it as a plain 400) reads "prompt is too long: N tokens > M
// maximum" - the words Claude Code and opencode match to compact the conversation.
std::string anthropic_error_body(int status, const std::string &message);

// usage: input_tokens without the cached ones (input + cache_read + cache_creation is the prompt, as the clients add
// it up), cache_read_input_tokens the cached ones, cache_creation_input_tokens 0.
json::Value anthropic_usage(const GenerationResult &r);
// stop_reason: tool_calls -> tool_use (end_turn when no tool_use block went out); stop -> end_turn, or stop_sequence when
// a stop string ended it; length -> max_tokens, or model_context_window_exceeded when max_tokens was clamped to the
// room the context leaves.
const char *anthropic_stop_reason(const GenerationResult &r, bool clamped, bool tool_used);

// A non-streamed response: the message with its thinking (signed), text and tool_use blocks.
std::string anthropic_message_body(const std::string &id, const std::string &model, const std::string &reasoning,
                                   const std::string &content, const std::vector<ToolCallOut> &calls,
                                   const GenerationResult &r, bool clamped);

// A streamed response: OutputEvents in, SSE frames out ("event: <type>\ndata: <json>\n\n"). Blocks open and close in
// event order with increasing indexes; a thinking block gets one signature_delta before its stop. A streamed call's
// arguments (ToolCallArgs) go out a whole parameter at a time: the parser sends a string value's closing quote, and a
// typed value, only once the value's end is certain, so a piece that leaves the object's top level outside a string
// ends whole parameters, and one that ends inside a string value waits for it. A call that never closes -
// malformed, or cut off - ends its input with "}" after its last whole parameter: the partial_json pieces always join
// into a JSON object, never one holding a truncated value. A buffered ToolCall is start + one input_json_delta +
// stop. Tool ids: the parser's call_XXXX as toolu_XXXX.
class AnthropicStream {
public:
    AnthropicStream(std::string id, std::string model);
    // message_start: empty content, the prompt's size as input_tokens (the cached share isn't known yet).
    std::string start(int64_t prompt_tokens);
    std::string feed(const OutputEvent &e);
    // The open block closed, then message_delta (stop_reason, stop_sequence, the full usage) and message_stop.
    std::string finish(const GenerationResult &r, bool clamped);
    static std::string ping();
    static std::string error(int status, const std::string &message);

private:
    enum class Block { None, Thinking, Text, ToolUse };
    std::string open(Block kind, json::Value content_block);
    std::string close();
    std::string delta(json::Value d) const;
    std::string args(const std::string &piece);

    std::string id_, model_;
    Block block_ = Block::None;
    int64_t index_ = -1;
    bool tool_used_ = false;
    // The open tool_use block's arguments: the text received, how far it went out, how far it may (args_safe_) and
    // the scan's JSON state over it (args_scan_: the next byte to read).
    std::string args_;
    size_t args_sent_ = 0, args_safe_ = 0, args_scan_ = 0;
    int depth_ = 0;
    bool in_string_ = false, escape_ = false, args_closed_ = false;
};

}  // namespace strix
