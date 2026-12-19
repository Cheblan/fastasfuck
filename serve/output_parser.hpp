#pragma once

// Generated tokens -> what the API returns, incrementally for streaming.
// The prompt ends inside the think block ("<think>\n"), so generation starts as reasoning until the </think>
// token, then content; a <tool_call> token opens a call that runs to </tool_call> and is parsed from the model's
// XML form (<function=NAME> <parameter=P> value </parameter> ... </function>) into a name and JSON arguments,
// typed from the tool's JSON schema. Markers count only as the single special tokens, never as text the model
// spelled out, only in their phase (a <tool_call> inside reasoning is reasoning text), and only right after a newline
// (Config::literal_tags).
//
// Streamed calls (Config::stream_calls, for streamed chat responses): a call goes out as it is generated instead of
// whole at </tool_call>. ToolCallStart (id, name) as soon as <function=NAME> is complete, then ToolCallArgs pieces
// of the arguments' JSON text: "{", each parameter - a string-typed value piece by piece as its characters arrive,
// any other value whole once the structure after it commits its </parameter> as the value's end (a value may hold
// the call's tags as text, so that end waits, and a value after it waits too) - and "}" at the </tool_call> of a
// call the buffered path parses to the same bytes. Joined, the pieces are its arguments.dump() byte for byte.
// What differs: once the header went out, a call can't be taken back. Where the buffered path shows the call as
// text (a stray tag, text after </function>), the streamed call stays a call whose arguments never get their "}" -
// they don't parse - and malformed_calls() counts it; so too a call that names a parameter twice (the buffered
// path keeps the last value; the stream already sent the first). A call cut off by the end of generation is left
// the same way (dropped_partial_call(), as for a buffered one, and counted malformed).
//
// Text is released in whole UTF-8 characters (a token can end inside one). Like the chat template, which trims
// reasoning and content when the turn is re-rendered, leading and trailing white space of each channel is
// dropped: trailing white space is held back until more text follows. Stop strings apply to content; text that
// could still become a stop string is held back until it can't.

#include "serve/json.hpp"
#include "serve/sampler.hpp"
#include "serve/tokenizer.hpp"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace strix {

struct ToolCallOut {
    std::string id, name;
    json::Value arguments;  // an object
};

struct OutputEvent {
    enum class Kind { Reasoning, Content, ToolCall, ToolCallStart, ToolCallArgs } kind;
    std::string text;  // Reasoning / Content / ToolCallArgs (a piece of the arguments' JSON text)
    ToolCallOut call;  // ToolCall; ToolCallStart (id and name; arguments null)
    std::vector<TokenLogprob> logprobs;  // populated on Content events when req.logprobs is true
    bool is_text() const { return kind == Kind::Reasoning || kind == Kind::Content; }
};

// Parses the text between <tool_call> and </tool_call>. tools: the request's tools (or nullptr), for typing
// parameter values: a parameter whose schema type is "string" (or that isn't in the schema) stays the raw
// string; any other is parsed as JSON, and kept as the raw string if it isn't JSON. Returns false (out
// untouched) if the text isn't a well-formed call.
bool parse_tool_call(const std::string &body, const json::Value *tools, ToolCallOut &out);

class OutputParser {
public:
    struct Config {
        bool thinking = true;           // the prompt left generation inside the think block
        const json::Value *tools = nullptr;
        std::shared_ptr<const json::Value> tools_owner;  // keeps `tools` alive inside Engine workers
        std::vector<std::string> stop;  // non-empty strings
        uint64_t id_seed = 0;           // tool call ids
        // Trim each channel's leading / trailing white space (chat, like the template's re-render). Off for raw
        // /v1/completions, where it's part of the text (code indentation, a continuation's leading space).
        bool trim_ws = true;
        // Literal tags: </think>, <tool_call> and </tool_call> are structure only right after a newline
        // (where the model writes them: all but a dozen of ~10,700 in served requests);
        // anywhere else - `id_of("<tool_call>")` in code it writes, a tag named in a sentence - the model had no other
        // way to spell the tag (it has no text tokens for it), and the token is text of the channel it is in.
        bool literal_tags = true;
        // Stream tool calls as they are generated (ToolCallStart / ToolCallArgs) instead of one ToolCall each.
        bool stream_calls = false;
    };
    OutputParser(const Tokenizer &tok, Config cfg);

    // One generated token (never an end-of-sequence token: the caller stops on those). Returns true when a stop
    // string completed - generation should end; this token's text past the stop string is dropped.
    bool feed(int32_t id, std::vector<OutputEvent> &out);
    // Generation over: releases held text (less trailing white space). A tool call still open is dropped - streamed,
    // left unterminated and counted malformed - and dropped_partial_call() says so.
    void finish(std::vector<OutputEvent> &out);

    int64_t reasoning_tokens() const { return reasoning_tokens_; }
    bool in_reasoning() const { return phase_ == Phase::Reasoning; }
    bool in_call() const { return phase_ == Phase::Call; }  // between <tool_call> and its </tool_call>
    bool in_content() const { return phase_ == Phase::Content; }  // the think block closed and no call open
    // The text channel's last bytes, kept for the engine's end-of-turn guard: it asks whether the message the model
    // is writing could end here, and the answer is in the line it stopped on (serve/engine.cpp::ends_message).
    std::string_view content_tail() const { return content_tail_; }
    // Non-white-space bytes written to the text channel so far: how long the answer is (the guard's floor) and
    // whether it grew since the last veto (the guard's progress test). UTF-8 bytes all count: none is <= ' '.
    int64_t content_chars() const { return content_chars_; }
    // Does the text so far end inside a fenced block? A last line that opens with ``` counts: the answer that ends
    // on its own closing fence is finished, and the one that ends on the opener is not.
    bool in_fence() const { return fence_open_ ^ line_opens_fence(); }
    // Which heading levels (bits 0 to 5) the answer used on a line other than the one it ends on. `#### 18` alone is
    // a GSM8K answer; a `### 7` that follows `### 1.` to `### 6.` is a report the stream stopped in the middle of.
    int heading_levels_above() const;
    // Is a code span left open on the line the answer ends on? The guard's inline-code test, and it cannot come from
    // the tail window: a finished answer's last line measured up to 1855 bytes where the window keeps 512, and the line
    // of a span the model closed properly reads as one it left open once its start fell out of the window (measured on
    // 11 of 632 real finished turns). Runs of backticks are matched by length, the way CommonMark closes them: ``` `` ```
    // is one span left open, not two closed. False inside a block and on a fence line, where the ticks are the block's
    // markup and `in_fence` already judges it. A tail ending on a newline answers for the last line that had text, as
    // ending_heading_level does: a line break does not close an inline span.
    bool content_line_span_open() const {
        return fence_open_ || line_opens_fence() ? false : line_text_ ? line_span_open_ : last_line_span_open_;
    }
    // The level of the heading the answer ends on (0: it ends on something else), from the line the parser is
    // writing and not from the window, for the same reason: a heading longer than the window loses its hashes.
    int ending_heading_level() const {
        return line_head_.find_first_not_of(" \t\r") != std::string::npos ? heading_level(line_head_) : last_line_level_;
    }
    // Does the answer end on a tool call it wrote out as text instead of making? The model still waits for that
    // call's result, so the turn is not over - and no part of the client knows it: the parser saw the tags where a
    // newline was missing and kept them as prose (Config::literal_tags). Only a whole call counts - its open tag,
    // the "<function=" a call must carry, its close tag - and only with nothing written after it, so an answer that
    // named the tags and moved on, or documented them in a block, is left alone.
    bool call_written_as_text() const { return call_text_end_at_ >= 0 && content_chars_ == call_text_end_at_; }
    // Is the text channel inside a ``` block it has not closed? A documented call is written inside one, and a
    // reader of the answer reads it as an example, not as a request - so a marker there stays text (see FeedAt).
    bool content_in_fence() const { return fence_open_; }
    // A call the model wrote out and never closed, whose markup is the last thing the answer wrote: the same wait
    // for a result, cut short (measured live: prose, ":", the open tag, "<function=bash>", a parameter,
    // "</function>", and the end of the turn with no closing tag). The line test is what leaves a report that named
    // the tags and then went back to prose alone.
    bool written_call_open() const { return open_tag_ && fn_tag_ && (line_text_ ? line_markup_ : last_line_markup_); }
    // The level of a "### " heading line, 1 to 6; 0 for anything else (a line of seven '#' is not a heading). Public
    // because serve/engine.cpp::ends_message applies the same rule to the tail, and the two must not disagree: an
    // answer whose heading the parser counted and the guard failed to recognise would veto on the next one.
    static int heading_level(std::string_view line);
    bool after_newline() const { return after_newline_; }  // the last token fed ended in '\n' (or none was fed yet)
    int64_t tool_calls() const { return tool_calls_; }
    bool dropped_partial_call() const { return dropped_call_; }
    int64_t malformed_calls() const { return malformed_calls_; }  // streamed calls that went out but weren't well-formed
    int64_t invalid_bytes() const { return invalid_bytes_; }  // output bytes that weren't UTF-8 (sent as U+FFFD)
    // The stop string feed() stopped at (the first of Config::stop found earliest); empty when none completed.
    const std::string &stop_sequence() const { return stop_hit_; }

private:
    // One text channel: bytes in, whole characters out, leading / trailing white space trimmed, stop strings.
    struct Channel {
        OutputEvent::Kind kind;
        std::string bytes;    // not yet whole characters
        std::string pending;  // whole characters held back (trailing white space, possible stop-string start)
        bool started = false; // a non-white-space character went out
        size_t held_ws = 0;   // leading bytes of pending already checked as trailing white space
    };
    void add(Channel &c, const std::string &bytes, std::vector<OutputEvent> &out, bool *stopped);
    // One finished line of the text channel: fence opener/closer, or a heading of a level.
    void note_line(const std::string &head);
    // One backtick of the run being written, and the end of that run. A run closes a pending run of the same length
    // the moment it reaches it (so the guard's answer is correct mid-run, which is where a cut ends), and a run of
    // three at the head of a line is fence markup rather than a span, which `in_fence` judges instead.
    void note_tick();
    void end_tick_run();
    int find_pending_tick(uint8_t len) const;  // index in open_ticks_, or -1
    // One byte of the text channel, watched for the tags a call is made of: a call the model spelled out instead of
    // making is the one mistake the tail cannot show (it ends on the call's own closing tag, which reads as finished).
    void note_markup(char ch);
    // One byte against one tag spelling: true when the byte completed it. `at` is how far that spelling has got.
    static bool markup_step(size_t &at, std::string_view tag, char ch);
    // Does the line being written start like a fence marker? (Up to three spaces of indent, then three backticks.)
    bool line_opens_fence() const;
    void release(Channel &c, std::vector<OutputEvent> &out, bool drop_trailing_ws);
    // Streamed calls: the bytes of call_body_ from call_at_ on, as far as they can go out yet.
    void advance_call(std::vector<OutputEvent> &out);
    // A streamed value's closing text (up to the </parameter> at v_end, JSON-closed): see advance_call.
    bool close_value_text(std::string &into, size_t v_end);
    std::string new_call_id();
    bool flush_mistral5_call(std::vector<OutputEvent> &out, bool at_finish = false);

    const Tokenizer &tok_;
    Config cfg_;
    bool is_mistral5_ = false;
    int32_t think_begin_ = -1, think_end_, call_begin_, call_end_;
    enum class Phase { Reasoning, Content, Call } phase_;
    Channel reasoning_{OutputEvent::Kind::Reasoning, {}, {}, false}, content_{OutputEvent::Kind::Content, {}, {}, false};
    // The content channel's last bytes, newest last, never trimmed: white space at the end is what a heading or an
    // open code span looks like once it is cut off. kContentTail bytes are more than the guard's last line needs.
    static constexpr size_t kContentTail = 512;
    std::string content_tail_;
    int64_t content_chars_ = 0;
    // What the completed lines of the text said: a ``` line opens or closes a block, a "### " line is a heading of
    // that level. Only the line's start is kept - both rules are decided by its first characters.
    std::string line_head_;
    bool fence_open_ = false;
    int64_t headings_[7] = {};  // completed heading lines by level (1 to 6); [0] is unused
    int last_line_level_ = 0;   // level of the last completed line that had text, 0 if it was not a heading
    int64_t line_ticks_ = 0;       // length of the backtick run being written (CommonMark matches runs by length)
    uint8_t open_ticks_[8] = {};   // lengths of the runs on this line still waiting for one of the same length
    uint8_t n_open_ticks_ = 0;
    bool line_ticks_only_ = true;  // nothing but ticks and white space on the line so far
    bool line_span_open_ = false;  // something on the line being written is unclosed
    bool last_line_span_open_ = false;  // the same, for the last completed line that had text
    bool line_text_ = false;    // the line being written has a character other than white space on it
    bool line_markup_ = false;      // its first character is a '<': the line is markup, not prose
    bool last_line_markup_ = false;  // the same, for the last completed line that had text
    // The markup watch: how far each tag spelling has got, whether the answer is inside a spelled-out call, and
    // where the last complete one ended (-1: none). call_text_end_at_ equal to content_chars_ is "nothing since".
    size_t open_step_ = 0, close_step_ = 0, fn_step_ = 0;
    bool open_tag_ = false, fn_tag_ = false;
    int64_t call_text_end_at_ = -1;
    std::string call_body_;
    // A streamed call: where in call_body_ it is, what it waits for (Header: "<function="; FnName: the function's
    // name; Next: a parameter or "</function>"; Name: a parameter's name; Value: its value; Done: nothing but white
    // space; Broken: not well-formed, the rest is dropped), and the parameter being read. NoHeader: not a call it
    // can stream - the buffered path decides at </tool_call>. Header, FnName and NoHeader have sent nothing.
    enum class CallState { Header, FnName, NoHeader, Next, Name, Value, Done, Broken } call_state_ = CallState::Header;
    size_t call_at_ = 0, value_start_ = 0, value_sent_ = 0;
    size_t name_scan_ = 0, value_scan_ = 0;  // no '>' / newline, no "</parameter>" starts before
    bool value_started_ = false, value_string_ = false, first_param_ = true;
    std::string call_name_, param_name_, streamed_args_;  // streamed_args_: the arguments' JSON text sent so far
    bool pending_close_ = false;  // a shadow close: a value ended at a </parameter> before a </function> that may
    size_t pending_v_end_ = 0;    // be the call's own - text after it means the value held the tags: look on
    std::unordered_set<std::string> params_seen_;
    int64_t malformed_calls_ = 0, invalid_bytes_ = 0;
    int64_t reasoning_tokens_ = 0, tool_calls_ = 0;
    bool dropped_call_ = false, stopped_ = false;
    bool after_newline_ = true;  // the last token fed ended in '\n' (the prompt ends in one)
    size_t max_stop_ = 0;
    std::string stop_hit_;
    std::mt19937_64 rng_;
};

}  // namespace strix
