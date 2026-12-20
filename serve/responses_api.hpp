#pragma once

#include "serve/chat_template.hpp"
#include "serve/engine.hpp"
#include "serve/json.hpp"
#include "serve/response_store.hpp"
#include "serve/tokenizer.hpp"
#include "serve/vision_request.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace faf {

struct ResponsesInputItem {
    enum class Kind { Message, FunctionCall, FunctionCallOutput };
    Kind kind = Kind::Message;
    std::string role = "user";  // "user", "assistant", "system", "developer"
    std::string content;        // the text parts, concatenated (a Message)
    std::string call_id;
    std::string name;
    std::string arguments;
    std::string output;         // a FunctionCallOutput's text parts
    // The item's images (input_image parts; a FunctionCallOutput's too), stream order. image_at[k] is the byte
    // offset in content (a Message) or output (a FunctionCallOutput) where image k sits: the prompt builder
    // renders the vision triplet there. The bytes are the decoded data: URL (parse_data_url, vision_request.hpp).
    std::vector<size_t> image_at;
    std::vector<vision::ParsedImage> images;
};

struct ResponsesRequest {
    std::string model;
    std::optional<std::string> instructions;
    std::vector<ResponsesInputItem> input_items;
    std::string previous_response_id;
    json::Value tools;
    std::string tool_choice = "auto";
    bool tool_choice_required = false;
    std::string tool_choice_name;
    bool parallel_tool_calls = true;
    bool stream = false;
    bool generate = true;
    bool store = true;
    std::optional<int64_t> max_output_tokens;
    SamplingParams sampling;
    std::vector<std::string> stop;
    std::shared_ptr<const LogitBias> logit_bias;
    enum class TextFormat { Text, JsonObject, JsonSchema };
    TextFormat text_format = TextFormat::Text;
    json::Value text_schema;
    std::string text_schema_name;
    ChatTemplateOptions template_options;
    std::optional<int64_t> thinking_budget;
};

// Compute hash of instructions and tools
uint64_t compute_responses_config_hash(const std::optional<std::string> &instructions, const json::Value &tools);

// Parses a POST /v1/responses request body. With vision_enabled, input_image parts (a user message's content
// parts, a FunctionCallOutput's output parts) decode into the item's images; without, an image part is a 400
// (the chat path's word). file / file_id parts and remote http(s) URLs are 400s either way - never a silent drop.
ResponsesRequest parse_responses_request(const json::Value &body, const SamplingParams &defaults,
                                          bool vision_enabled = false,
                                          ChatTemplate variant = ChatTemplate::FlashNext);

// Build tokens: either whole prompt (first turn), or spliced delta on top of previous_response_id.
// Inherits instructions and tools from previous response if omitted in the new request.
// Images: the request's items carry their input_image parts; the vision triplet renders where image_at says.
// new_merged_counts (one per new image, stream order) expands the delta's single pads to their merged rows -
// the stored turn's pads are expanded already (they sit in prev->tokens), so a continuation expands only the
// delta, before the splice. Empty counts and no image parts: byte-identical to the text-only path.
std::vector<int32_t> build_responses_prompt(
    ResponsesRequest &req,
    ResponseStore &store,
    const Tokenizer &tok,
    bool &is_continuation,
    int64_t &prefix_len,
    int32_t image_pad_id = 0,
    const std::vector<int64_t> &new_merged_counts = {},
    int32_t image_break_id = -1,
    int32_t image_end_id = -1,
    const std::vector<std::pair<int64_t, int64_t>> &new_hw_toks = {}
);

// Event formatters
std::string response_event_frame(int64_t seq, const std::string &type, json::Value payload);

std::string response_created_event(int64_t seq, const std::string &resp_id, const std::string &model, int64_t created_at);
std::string response_in_progress_event(int64_t seq, const std::string &resp_id, const std::string &model, int64_t created_at);

std::string response_output_item_added_event(int64_t seq, const std::string &resp_id, int output_index, const json::Value &item);
std::string response_output_item_done_event(int64_t seq, const std::string &resp_id, int output_index, const json::Value &item);

std::string response_content_part_added_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, int content_index);
std::string response_output_text_delta_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, int content_index, const std::string &delta);
std::string response_output_text_done_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, int content_index, const std::string &text);
std::string response_content_part_done_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, int content_index, const std::string &text);

std::string response_reasoning_text_delta_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, const std::string &delta);
std::string response_reasoning_text_done_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, const std::string &text);

std::string response_function_call_args_delta_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, const std::string &call_id, const std::string &delta);
std::string response_function_call_args_done_event(int64_t seq, const std::string &resp_id, const std::string &item_id, int output_index, const std::string &call_id, const std::string &arguments);

std::string response_completed_event(
    int64_t seq, const std::string &resp_id, const std::string &model, int64_t created_at,
    const json::Value &output_items, const GenerationResult &res,
    bool incomplete = false
);

std::string response_failed_event(
    int64_t seq, const std::string &resp_id, const std::string &model, int64_t created_at,
    const json::Value &output_items, const GenerationResult &res,
    const std::string &err_type, const std::string &err_code = ""
);

std::string response_ws_error_event(
    int status, const std::string &msg, const std::string &type,
    const std::string &code = "", const std::string &param = ""
);

std::string response_non_stream_body(
    const std::string &resp_id, const std::string &model, int64_t created_at,
    const json::Value &output_items, const GenerationResult &res,
    bool incomplete = false
);

// Shared Responses API streaming event state machine used by both POST /v1/responses (SSE)
// and WS /v1/responses. Handles Reasoning, Content, ToolCallStart/ToolCallArgs, and ToolCall,
// ensuring active items are closed in order before switching item types or finishing.
class ResponsesStreamEmitter {
public:
    using SendFn = std::function<bool(const std::string &event_name, const std::string &json_data)>;

    ResponsesStreamEmitter(std::string resp_id, std::string model, int64_t created_at, SendFn send);

    bool start();
    bool emit_events(const std::vector<OutputEvent> &events);
    bool close_active();
    bool finish(const GenerationResult &res, const std::string &err_type = "server_error",
                const std::string &err_code = "");

    const json::Value &completed_output_items() const { return completed_output_items_; }

private:
    enum class ActiveItem { None, Reasoning, Message, FunctionCall };

    bool send_ev(const std::string &ev_name, const std::string &json_data);

    std::string resp_id_;
    std::string model_;
    int64_t created_at_;
    SendFn send_;

    int64_t seq_ = 0;
    int output_index_ = 0;
    ActiveItem active_ = ActiveItem::None;

    std::string rs_id_;
    std::string msg_id_;
    std::string fc_id_;
    std::string fc_call_id_;
    std::string fc_name_;

    std::string acc_reasoning_;
    std::string acc_content_;
    std::string acc_args_;

    json::Value completed_output_items_ = json::Value::array();
};

}  // namespace faf
