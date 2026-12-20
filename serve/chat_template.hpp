#pragma once

// Qwen3.8-Flash-Next's chat template (the checkpoint's chat_template.jinja), rendered by hand in C++ - no Jinja
// engine. Output is byte-identical to transformers' apply_chat_template
// for the same messages / tools / options, including its `trim` (Python str.strip) and `tojson`
// (json.dumps, ensure_ascii=False) semantics. What the template would reject (no messages, a system message not
// first, no user query, an unknown role or content type, a bad reasoning effort) throws faf::Error with the
// template's reason; so do the shapes it would render nonsensically from (non-string role, non-object parts).
//
// Messages are OpenAI-shaped: {role, content (string | null | [{type: "text", text}]), reasoning_content?,
// tool_calls?: [{function: {name, arguments}}]}; `arguments` may be an object or a JSON string holding one (as
// OpenAI clients send it) - an empty string renders no parameters. Image / video parts are refused (vision is
// cut from v1).

#include "serve/json.hpp"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace faf {

// The template's vision triplet: the three control tokens one image renders to (the pad between is expanded
// to the merged-token count by the caller, serve/vision_request.cpp). The chat template emits it for image
// parts; the Responses API's delta builder (serve/responses_api.cpp) appends the same bytes outside its
// plain spans.
inline constexpr const char *kVisionTriplet = "<|vision_start|><|image_pad|><|vision_end|>";

// Which chat template render_chat renders (config chat-template). FlashNext, the default, is the template
// described above. Qwen4 is Qwen4-35B-A3B's own chat_template.jinja (the pack ships it; a GGUF carries it as
// tokenizer.chat_template) - a different template, not a setting of the first: the effort levels are
// xhigh | high | low (default high; "off" = thinking off) and each renders as the one line
// "Reasoning effort is set to <effort>." in a system block of its own, the tools preamble and format block are
// its own (no <IMPORTANT> reminder), a request's system message is a second system block after that first one,
// tool results go on the `tool` channel (no <tool_response> wrapper inside a user turn), and a finished
// assistant turn renders as <think>reasoning</think>content with no newlines of the template's own.
enum class ChatTemplate { FlashNext, Qwen4, Mistral5 };

// "flash-next" | "qwen4" | "mistral5"; any other value fails startup.
ChatTemplate parse_chat_template(const std::string &name);

struct ChatTemplateOptions {
    ChatTemplate variant = ChatTemplate::FlashNext;
    bool add_generation_prompt = true;
    bool allow_no_user = false;
    std::optional<bool> enable_thinking;          // unset = the template's default (thinking on)
    std::optional<bool> preserve_thinking;        // unset = on (earlier assistant turns keep their reasoning)
    std::optional<std::string> reasoning_effort;  // "xhigh" | "medium" | "low" (Qwen4: "xhigh" | "high" | "low"); unset = the template's default (xhigh; Qwen4: high)
};

// tools: nullptr or the request's `tools` array (rendered only when it's a non-empty array).
// plain_spans (optional): set to the byte ranges of the rendered text that came from the request rather than the
// template - system / user / tool message content, tool-call argument values, the tool schemas - for
// Tokenizer::encode(text, spans): a special token's text there is the user's or a file's text, not a control token
// (an opencode tool result holding "<|im_end|>" otherwise ended up as a real end of turn in the prompt). Assistant
// content and reasoning are left out: the model wrote those, and a special token it emitted there must re-encode
// as that token (the session / prompt cache resume on the exact ids).
// vision (default off - the v1 refusal stands): image content parts render as the template's
// vision triplet (vision_start / image_pad / vision_end - server control tokens, kept outside the
// plain spans); the single pad per image is the processor's contract, expanded to the merged-token
// count by the caller (serve/vision_request.cpp). Videos stay refused.
std::string render_chat(const json::Value &messages, const json::Value *tools, const ChatTemplateOptions &opt,
                        std::vector<std::pair<size_t, size_t>> *plain_spans = nullptr, bool vision = false);

}  // namespace faf
