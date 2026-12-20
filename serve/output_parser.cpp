#include "serve/output_parser.hpp"

#include "common/check.hpp"
#include "serve/log.hpp"
#include "serve/unicode.hpp"

#include <algorithm>

namespace faf {

namespace {

// Length of the longest prefix of s made of whole UTF-8 characters (s is otherwise well-formed).
size_t whole_chars(const std::string &s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= std::min<size_t>(3, n); ++back) {
        const unsigned char c = (unsigned char)s[n - back];
        if ((c & 0xC0) == 0x80) continue;  // continuation byte: keep looking for the lead
        const size_t need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
        return need > back ? n - back : n;
    }
    return n;  // 4+ trailing continuation bytes can't be one character: leave them to fail at decode
}

// Byte offset where s's trailing white space starts (Python isspace), s whole characters.
size_t trailing_ws_start(std::string_view s) {
    while (!s.empty() && static_cast<unsigned char>(s.back()) < 0x80) {
        if (!unicode::python_isspace(s.back())) return s.size();
        s.remove_suffix(1);
    }
    if (s.empty()) return 0;
    const std::vector<uint32_t> cps = unicode::decode_utf8(s, "output text");
    size_t end = 0, at = 0;
    for (uint32_t c : cps) {
        std::string one;
        unicode::append_utf8(one, c);
        at += one.size();
        if (!unicode::python_isspace(c)) end = at;
    }
    return end;
}

void skip_ws(const std::string &s, size_t &i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i;
}

const json::Value *param_schema(const json::Value *tools, const std::string &fn, const std::string &param) {
    if (!tools || !tools->is_array()) return nullptr;
    for (const json::Value &t : tools->as_array("tools")) {
        const json::Value *f = t.find("function");
        const json::Value *name = f ? f->find("name") : nullptr;
        if (!name || !name->is_string() || name->as_string("name") != fn) continue;
        const json::Value *params = f->find("parameters");
        const json::Value *props = params ? params->find("properties") : nullptr;
        return props ? props->find(param) : nullptr;
    }
    return nullptr;
}

bool is_string_typed(const json::Value *schema) {
    if (!schema) return true;  // not in the schema: keep what the model wrote
    const json::Value *type = schema->find("type");
    if (!type) return false;
    if (type->is_string()) return type->as_string("type") == "string";
    if (!type->is_array()) return false;
    // ["string"] or ["string", "null"]: a string; anything else in the list could be JSON.
    bool str = false;
    for (const json::Value &v : type->as_array("type")) {
        if (!v.is_string()) return false;
        const std::string &t = v.as_string("type");
        if (t == "string") str = true;
        else if (t != "null") return false;
    }
    return str;
}

}  // namespace

namespace {

const std::string kFn = "<function=", kParam = "<parameter=", kParamEnd = "</parameter>", kFnEnd = "</function>";

bool starts_with_at(const std::string &s, size_t at, const std::string &prefix) {
    return s.compare(at, prefix.size(), prefix) == 0;
}
// s[at..] is a proper prefix of tag (more bytes could still make it the tag).
bool could_become(const std::string &s, size_t at, const std::string &tag) {
    const size_t n = s.size() - at;
    return n < tag.size() && tag.compare(0, n, s, at, n) == 0;
}
// A JSON string's text without the quotes.
std::string json_escaped(std::string_view s) {
    std::string q;
    json::append_quoted(q, s);
    return q.substr(1, q.size() - 2);
}

// The parameters from body[i] on, then </function> and nothing else. A value ends at a </parameter> followed (white
// space aside) by the next <parameter= or by </function> - and of those, the first that lets the rest parse: a value
// may hold the tags as text (an agent writing a parser test with `"abc\n</parameter>"` in its code cut the value
// there, and the whole call came back as text). budget bounds the backtracking on pathological bodies.
bool parse_params(const std::string &body, size_t i, const json::Value *tools, ToolCallOut &call, int &budget) {
    if (--budget < 0) return false;
    skip_ws(body, i);
    if (body.compare(i, kFnEnd.size(), kFnEnd) == 0) {
        i += kFnEnd.size();
        skip_ws(body, i);
        return i == body.size();
    }
    if (body.compare(i, kParam.size(), kParam) != 0) return false;
    i += kParam.size();
    const size_t pn_end = body.find('>', i);
    if (pn_end == std::string::npos || pn_end == i || body.find('\n', i) < pn_end) return false;
    const std::string pname = body.substr(i, pn_end - i);
    i = pn_end + 1;
    for (size_t v_end = body.find(kParamEnd, i); v_end != std::string::npos; v_end = body.find(kParamEnd, v_end + 1)) {
        size_t next = v_end + kParamEnd.size();
        skip_ws(body, next);
        if (body.compare(next, kParam.size(), kParam) != 0 && body.compare(next, kFnEnd.size(), kFnEnd) != 0) continue;
        std::string value = body.substr(i, v_end - i);
        if (!value.empty() && value.front() == '\n') value.erase(0, 1);  // the format's newline after the tag
        if (!value.empty() && value.back() == '\n') value.pop_back();    // ... and before the closing tag
        json::Value v = json::Value::string(value);
        if (!is_string_typed(param_schema(tools, call.name, pname))) {
            try {
                v = json::Value::parse(value);
            } catch (const Error &) {
                v = json::Value::string(value);
            }
        }
        ToolCallOut rest = call;
        rest.arguments.set(pname, std::move(v));
        if (parse_params(body, v_end + kParamEnd.size(), tools, rest, budget)) {
            call = std::move(rest);
            return true;
        }
        if (budget < 0) return false;
    }
    return false;
}

}  // namespace

bool parse_tool_call(const std::string &body, const json::Value *tools, ToolCallOut &out) {
    size_t i = 0;
    skip_ws(body, i);
    if (body.compare(i, kFn.size(), kFn) != 0) return false;
    i += kFn.size();
    const size_t name_end = body.find('>', i);
    if (name_end == std::string::npos || name_end == i || body.find('\n', i) < name_end) return false;
    ToolCallOut call;
    call.name = body.substr(i, name_end - i);
    call.arguments = json::Value::object();
    int budget = 4096;
    if (!parse_params(body, name_end + 1, tools, call, budget)) return false;
    out = std::move(call);
    return true;
}

bool parse_mistral5_tool_call(const std::string &body, ToolCallOut &out) {
    const size_t args_pos = body.find("[ARGS]");
    if (args_pos == std::string::npos) return false;
    std::string left = body.substr(0, args_pos);
    std::string right = body.substr(args_pos + 6);
    const size_t cid_pos = left.find("[CALL_ID]");
    ToolCallOut call;
    if (cid_pos != std::string::npos) {
        call.name = unicode::python_strip(left.substr(0, cid_pos));
        call.id = unicode::python_strip(left.substr(cid_pos + 9));
    } else {
        call.name = unicode::python_strip(left);
    }
    if (call.name.empty()) return false;
    try {
        json::Value v = json::Value::parse(right);
        if (!v.is_object()) return false;
        call.arguments = std::move(v);
    } catch (...) {
        return false;
    }
    out = std::move(call);
    return true;
}

OutputParser::OutputParser(const Tokenizer &tok, Config cfg)
    : tok_(tok), cfg_(std::move(cfg)), is_mistral5_(tok.is_tekken()),
      think_begin_(is_mistral5_ ? tok.id_of("[THINK]") : -1),
      think_end_(is_mistral5_ ? tok.id_of("[/THINK]") : tok.id_of("</think>")),
      call_begin_(is_mistral5_ ? tok.id_of("[TOOL_CALLS]") : tok.id_of("<tool_call>")),
      call_end_(is_mistral5_ ? -1 : tok.id_of("</tool_call>")),
      phase_((cfg_.thinking && !is_mistral5_) ? Phase::Reasoning : Phase::Content), rng_(cfg_.id_seed) {
    for (const std::string &s : cfg_.stop) {
        FAF_CHECK(!s.empty() && json::valid_utf8(s), "OutputParser: stop strings must be non-empty UTF-8");
        max_stop_ = std::max(max_stop_, s.size());
    }
}

int OutputParser::find_pending_tick(uint8_t len) const {
    for (uint8_t i = 0; i < n_open_ticks_; ++i)
        if (open_ticks_[i] == len) return i;
    return -1;
}

// One more backtick of the run being written. The line counts as open while the run grows (a cut lands here, with no
// closer coming), and stops counting the moment the run reaches a length it was waiting for.
void OutputParser::note_tick() {
    if (line_ticks_ >= 255) return;  // a 255-backtick run is not a span anyone meant to close
    ++line_ticks_;
    const uint8_t len = (uint8_t)line_ticks_;
    if (line_ticks_only_ && len >= 3) {
        line_span_open_ = n_open_ticks_ > 0;  // the head of a fence marker: the block's markup, judged by in_fence
        return;
    }
    line_span_open_ = find_pending_tick(len) >= 0 ? n_open_ticks_ > 1 : true;
}

// The run ended. Its final length decides: the same length pending closes it, anything else opens one of its own.
void OutputParser::end_tick_run() {
    if (!line_ticks_) return;
    const uint8_t len = (uint8_t)line_ticks_;
    if (!(line_ticks_only_ && len >= 3)) {
        if (const int at = find_pending_tick(len); at >= 0)
            open_ticks_[at] = open_ticks_[--n_open_ticks_];
        else if (n_open_ticks_ < sizeof open_ticks_)
            open_ticks_[n_open_ticks_++] = len;
        line_span_open_ = n_open_ticks_ > 0;
    }
    line_ticks_ = 0;
}

void OutputParser::add(Channel &c, const std::string &bytes, std::vector<OutputEvent> &out, bool *stopped) {
    c.bytes += bytes;
    if (c.kind == OutputEvent::Kind::Content) {
        // The whole text is not kept, only what a judge of "is this the end?" reads: one append and, past twice the
        // window, one erase. Every path the text takes (chunked, byte-level, held back by a stop string) comes here.
        content_tail_ += bytes;
        if (content_tail_.size() > kContentTail * 2) content_tail_.erase(0, content_tail_.size() - kContentTail);
        for (const char ch : bytes) {
            if ((unsigned char) ch > ' ') {
                if (!line_text_) line_markup_ = ch == '<';  // a line's first character says prose or markup
                ++content_chars_, line_text_ = true;
            }
            // Not "count the backticks": CommonMark closes a span with a run of the SAME length, so "``" is one span
            // left open and not two closed, and a run of three at the head of a line is fence markup, which in_fence
            // judges instead of the span rule. A run is decided when it ends; while it is still growing it counts as
            // open, because where a cut lands is exactly where nothing more will come to close it.
            if (ch == '`')
                note_tick();
            else {
                end_tick_run();
                if (ch != ' ' && ch != '\t' && ch != '\n') line_ticks_only_ = false;
            }
            if (ch == '\n') {
                // Read the head before note_line, which is what flips the fence state the head is judged in.
                const bool fence = line_opens_fence();
                note_line(line_head_);
                // Keep the verdict of the last line that had text, the way the heading level is kept: a guard reading
                // the answer after its final newline is still reading the line that ended there - a line break does not
                // close a span. A fence marker line's own ticks are the block's markup, so it reports no span.
                if (line_text_) last_line_span_open_ = fence ? false : line_span_open_, last_line_markup_ = line_markup_;
                line_head_.clear();
                line_ticks_ = 0, n_open_ticks_ = 0;
                line_span_open_ = false, line_ticks_only_ = true;
                line_text_ = false;
                line_markup_ = false;
            } else if (line_head_.size() < 16)
                line_head_ += ch;  // fences and headings both live in a line's first characters
            note_markup(ch);  // after the line state above: it decides whether a tag is text or block markup
        }
    }
    const size_t n = whole_chars(c.bytes);
    // Byte tokens sampled out of UTF-8 order (seen at T 1.0: a lead byte, then ASCII) become U+FFFD - as a byte-level
    // tokenizer's decode does - instead of failing the request at the first decode below.
    int64_t bad = 0;
    std::string whole = unicode::replace_invalid_utf8(std::string_view(c.bytes).substr(0, n), &bad);
    c.bytes.erase(0, n);
    if (bad > 0) {
        invalid_bytes_ += bad;
        slog(LogLevel::Warning, "output: %lld byte(s) of the model's output were not UTF-8 - replaced by U+FFFD",
             (long long)bad);
    }
    if (!c.started && cfg_.trim_ws) {
        const std::vector<uint32_t> cps = unicode::decode_utf8(whole, "output text");
        size_t k = 0;
        while (k < cps.size() && unicode::python_isspace(cps[k])) ++k;
        whole = unicode::encode_utf8(cps, k, cps.size());
        if (whole.empty()) return;
        c.started = true;
    }
    const size_t previous = c.pending.size();
    c.pending += whole;
    if (stopped && !cfg_.stop.empty()) {
        size_t hit = std::string::npos;
        for (const std::string &s : cfg_.stop) {
            // No complete match in the previous buffer. A new one can straddle the append.
            const size_t start = previous - std::min(previous, s.size() - 1);
            if (const size_t at = c.pending.find(s, start); at < hit) hit = at, stop_hit_ = s;
        }
        if (hit != std::string::npos) {
            c.pending.erase(hit);
            release(c, out, true);
            *stopped = true;
            return;
        }
    }
    // Hold back the last max_stop - 1 bytes (a stop string may still complete there), and the white space
    // before them (it's trailing if the text ends there).
    size_t cut = c.pending.size();
    if (stopped && max_stop_ > 1) cut -= std::min(cut, max_stop_ - 1);
    while (cut > 0 && cut < c.pending.size() && ((unsigned char)c.pending[cut] & 0xC0) == 0x80) --cut;
    size_t keep = cut;
    if (cfg_.trim_ws) {
        // The stop window only moves forward. Before it, the previous pass left only white space.
        const size_t end = trailing_ws_start(std::string_view(c.pending).substr(c.held_ws, cut - c.held_ws));
        keep = end ? c.held_ws + end : 0;
        c.held_ws = cut - keep;
    }
    if (keep == 0) return;
    out.push_back({c.kind, c.pending.substr(0, keep), {}, {}});
    c.pending.erase(0, keep);
}

void OutputParser::release(Channel &c, std::vector<OutputEvent> &out, bool drop_trailing_ws) {
    c.bytes.clear();  // an incomplete character at the end can't be shown
    if (drop_trailing_ws && cfg_.trim_ws) c.pending.erase(trailing_ws_start(c.pending));
    if (!c.pending.empty()) out.push_back({c.kind, c.pending, {}, {}});
    c.pending.clear();
    c.held_ws = 0;
}

// The level of a "### " heading line, 1 to 6; 0 for anything else (a line of seven '#' is not a heading).
int OutputParser::heading_level(std::string_view line) {
    size_t i = 0;
    while (i < 4 && i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;  // CommonMark allows up to 3 spaces
    int level = 0;
    while (i + level < line.size() && line[i + level] == '#' && level < 7) ++level;
    return level >= 1 && level <= 6 && i + level < line.size() && line[i + level] == ' ' ? level : 0;
}

void OutputParser::note_line(const std::string &head) {
    const std::string_view line(head);
    size_t i = 0;
    while (i < 4 && i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
    if (line.substr(i, 3) == "```") {
        fence_open_ = !fence_open_;
        return;
    }
    // A line inside a block is the block's text, whatever it starts with: a `# count users` comment in a Python
    // snippet is not a heading of level 1, and counting it made any later `# ` heading look like a sibling of one.
    // Blank lines keep the last heading: the guard reads the last line with text on it, and ends_message trims.
    const int level = fence_open_ ? 0 : heading_level(line);
    if (level) ++headings_[level];
    if (line.find_first_not_of(" \t\r") != std::string_view::npos) last_line_level_ = level;
}

bool OutputParser::line_opens_fence() const {
    const std::string_view line(line_head_);
    size_t i = 0;
    while (i < 4 && i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
    return line.substr(i, 3) == "```";
}

// One byte of one tag spelling. A miss starts over, and a '<' starts the next attempt: the answer's text is arbitrary,
// so "<to<tool_call>" must still find the tag at its second '<'.
bool OutputParser::markup_step(size_t &at, std::string_view tag, char ch) {
    if (at < tag.size() && ch == tag[at]) return ++at == tag.size();
    at = ch == tag[0] ? 1 : 0;
    return false;
}

// The call the model wrote instead of making. Its tags reach here only as text: a structural one is consumed by
// feed() and never enters a channel. The shape is the one serve/output_parser.cpp::parse_tool_call demands - open
// tag, "<function=", close tag - because a model that *names* the tags in a sentence ("a turn ends on `<tool_call>`")
// writes one of them, not a call. Measured: 2 of 632 finished turns, both of them a stalled agent turn whose tool
// never ran - the model had asked for a result and the client had been told the answer was complete.
void OutputParser::note_markup(char ch) {
    // Inside a fenced block - or on the line that opens or closes it - a tag is the answer's subject, not its intent.
    if (fence_open_ || line_opens_fence()) {
        open_step_ = close_step_ = fn_step_ = 0;
        open_tag_ = fn_tag_ = false;
        return;
    }
    if (markup_step(fn_step_, "<function=", ch) && open_tag_) fn_tag_ = true;
    if (markup_step(open_step_, "<tool_call>", ch)) {
        open_tag_ = true;
        fn_tag_ = false;  // a call begins in the text here, whatever follows is its body
        return;
    }
    if (markup_step(close_step_, "</tool_call>", ch) && open_tag_ && fn_tag_) {
        open_tag_ = false;
        fn_tag_ = false;
        call_text_end_at_ = content_chars_;  // the whole call is prose now; nothing written since keeps the guard up
    }
}

int OutputParser::heading_levels_above() const {
    // The levels used by a line *other* than the one the answer ends on. The answer ends on the line being written
    // if it has text (not counted in headings_ yet) and on the last line with text otherwise (counted, so it must not
    // be its own sibling): "### 6\n### 7" and "### 6\n### 7\n<|im_end|>" are the same unfinished report, and the
    // model writes the newline far more often than not.
    const bool ends_mid_line = line_head_.find_first_not_of(" \t\r") != std::string::npos;
    int above = 0;
    for (int level = 1; level <= 6; ++level)
        if (headings_[level] - (ends_mid_line || last_line_level_ != level ? 0 : 1) > 0) above |= 1 << (level - 1);
    return above;
}

bool OutputParser::flush_mistral5_call(std::vector<OutputEvent> &out, bool at_finish) {
    if (ToolCallOut call; json::valid_utf8(call_body_) && parse_mistral5_tool_call(call_body_, call)) {
        if (call.id.empty()) call.id = new_call_id();
        release(content_, out, true);
        out.push_back({OutputEvent::Kind::ToolCall, {}, std::move(call), {}});
        ++tool_calls_;
        return true;
    }
    if (at_finish) {
        dropped_call_ = true;
    } else {
        add(content_, "[TOOL_CALLS]" + call_body_, out, &stopped_);
    }
    return false;
}

bool OutputParser::feed(int32_t id, std::vector<OutputEvent> &out) {
    FAF_CHECK(!stopped_, "OutputParser::feed after a stop string ended generation");
    const std::string &bytes = tok_.token_bytes(id);
    // A tag not after a newline is the tag's text (Config::literal_tags): the model naming a control token in prose
    // does not open a call. For Tekken (is_mistral5_), dedicated control tokens are always structural.
    const bool after_nl = after_newline_;
    after_newline_ = !bytes.empty() && bytes.back() == '\n';
    const bool structure = is_mistral5_ || !cfg_.literal_tags || after_nl;
    const bool prose = !is_mistral5_ && structure && cfg_.literal_tags && in_fence();
    switch (phase_) {
    case Phase::Reasoning:
        ++reasoning_tokens_;
        if (id == think_end_ && structure) {
            release(reasoning_, out, true);
            phase_ = Phase::Content;
            // Structural </think> is a tag boundary so </think><tool_call> without a newline is recognized.
            after_newline_ = true;
        } else {
            add(reasoning_, bytes, out, nullptr);
        }
        return false;
    case Phase::Content:
        if (is_mistral5_ && id == think_begin_) {
            release(content_, out, true);
            phase_ = Phase::Reasoning;
            return false;
        }
        if (is_mistral5_ && id == think_end_) return false;
        if (id == call_begin_ && structure && !prose) {  // held content stays held
            phase_ = Phase::Call;
            call_body_.clear();
            call_state_ = CallState::Header, call_at_ = name_scan_ = value_scan_ = value_start_ = value_sent_ = 0;
            pending_close_ = false, streamed_args_.clear();
            return false;
        }
        add(content_, bytes, out, &stopped_);
        return stopped_;
    case Phase::Call:
        if (is_mistral5_) {
            if (id == call_begin_) {
                flush_mistral5_call(out);
                call_body_.clear();
                return stopped_;
            }
            const size_t previous = call_body_.size();
            call_body_ += bytes;
            size_t earliest = std::string::npos;
            for (const auto &s : cfg_.stop) {
                // A new match must include an appended byte, possibly across the token boundary.
                const size_t start = previous - std::min(previous, s.size() - 1);
                const size_t pos = call_body_.find(s, start);
                if (pos < earliest) earliest = pos;
            }
            if (earliest != std::string::npos) {
                call_body_.resize(earliest);
                flush_mistral5_call(out, true);
                call_body_.clear();
                phase_ = Phase::Content;
                stopped_ = true;
                return true;
            }
            return false;
        }
        if (id != call_end_ || !structure) {
            call_body_ += bytes;
            if (cfg_.stream_calls) advance_call(out);
            return false;
        }
        phase_ = Phase::Content;
        // Structural </tool_call> is a tag boundary so </tool_call><tool_call> without a newline is recognized.
        after_newline_ = true;
        if (cfg_.stream_calls && call_state_ != CallState::Header && call_state_ != CallState::FnName &&
            call_state_ != CallState::NoHeader) {  // the call is out already: it closes here or it stays open
            std::string tail;  // the arguments' closing piece, decided first and only ever sent whole
            if (call_state_ == CallState::Done) {
                tail = "}";
                std::string shadow;  // the pending value's close, its own event, if the shadow turns out real
                if (pending_close_) {
                    // the shadow close, if its bytes are right and the buffered call matches
                    tail = close_value_text(shadow, pending_v_end_) ? "}" : "";
                }
                ToolCallOut check;  // the buffered parse decides the last word: same bytes, or the call stays open
                if (tail.empty() || !json::valid_utf8(call_body_) || !parse_tool_call(call_body_, cfg_.tools, check) ||
                    streamed_args_ + shadow + "}" != check.arguments.dump())
                    tail.clear();
                if (!tail.empty() && !shadow.empty()) {
                    streamed_args_ += shadow;
                    out.push_back({OutputEvent::Kind::ToolCallArgs, std::move(shadow), {}, {}});
                }
            }
            if (!tail.empty()) {
                streamed_args_ += tail;
                out.push_back({OutputEvent::Kind::ToolCallArgs, std::move(tail), {}, {}});
                ++tool_calls_;
            } else {
                ++malformed_calls_;
            }
            return false;
        }
        if (ToolCallOut call; json::valid_utf8(call_body_) && parse_tool_call(call_body_, cfg_.tools, call)) {
            call.id = new_call_id();
            release(content_, out, true);
            out.push_back({OutputEvent::Kind::ToolCall, {}, std::move(call), {}});
            ++tool_calls_;
        } else {  // not a call the model formed correctly: show it as the text it is
            add(content_, "<tool_call>" + call_body_ + "</tool_call>", out, &stopped_);
            return stopped_;
        }
        return false;
    }
    return false;
}

std::string OutputParser::new_call_id() {
    static const char *kAlnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string id = "call_";
    for (int k = 0; k < 24; ++k) id += kAlnum[rng_() % 62];
    return id;
}

// The streamed form of parse_tool_call: the same grammar (serve/output_parser.cpp, parse_params), read as far as
// call_body_ goes, each part sent once it can no longer change. A value ends at a </parameter> followed (white space
// aside) by <parameter= with a valid parameter name, or by </function>: until that follower is read whole the
// value's close (and, for a typed value, the value itself) waits - the follower being anything else means the
// tag is text inside the value, as for the buffered parser.
// Streamed calls: everything the value read so far still owes - its last piece and the JSON closing for a string,
// or the whole key and value for a typed one (which went out only at its end). False = the bytes aren't UTF-8.
bool OutputParser::close_value_text(std::string &into, size_t v_end) {
    const std::string &b = call_body_;
    size_t end = v_end;
    if (end > value_start_ && b[end - 1] == '\n') --end;  // the format's newline before the closing tag isn't the value's
    if (value_string_) {
        const std::string rest = b.substr(value_sent_, end - value_sent_);
        if (!json::valid_utf8(rest)) return false;
        into += json_escaped(rest) + "\"";
        return true;
    }
    const std::string raw = b.substr(value_start_, end - value_start_);
    if (!json::valid_utf8(raw)) return false;
    json::Value v = json::Value::string(raw);
    try {
        v = json::Value::parse(raw);
    } catch (const Error &) {
    }
    into += first_param_ ? "" : ",";
    json::append_quoted(into, param_name_);
    into += ":" + v.dump();
    first_param_ = false;
    return true;
}

void OutputParser::advance_call(std::vector<OutputEvent> &out) {
    const std::string &b = call_body_;
    FAF_CHECK(call_at_ <= b.size() && value_scan_ <= b.size() && name_scan_ <= b.size() && value_sent_ <= b.size(),
                "OutputParser::advance_call: scan offsets call_at_", call_at_, " value_scan_", value_scan_, " name_scan_",
                name_scan_, " value_sent_", value_sent_, " past the call body's ", b.size(), " bytes");
    const auto args = [&](std::string piece) {
        streamed_args_ += piece;
        out.push_back({OutputEvent::Kind::ToolCallArgs, std::move(piece), {}, {}});
    };
    // A name between call_at_ and the next '>': its end, npos to wait, or 0 when it can't be one (empty, or a newline
    // before the '>'). name_scan_: where the last look stopped (no '>' or newline before it).
    const auto name_end = [&]() -> size_t {
        const size_t at = std::max(call_at_, name_scan_), e = b.find_first_of(">\n", at);
        if (e == std::string::npos) {
            name_scan_ = b.size();
            return e;
        }
        return b[e] == '\n' || e == call_at_ ? 0 : e;
    };
    // What follows the candidate </parameter>, deciding whether it ends the value.
    enum class Follower { not_value_end,   // something else: the tag is text of the value, look on
                          next_parameter,  // <parameter= with a valid (non-empty, newline-free, UTF-8) name
                          function_end,    // </function> - possibly itself a tag the value holds
                          undecided };     // more bytes could still decide
    const auto follower = [&](size_t after_tag) {
        size_t j = after_tag;
        skip_ws(b, j);
        if (j == b.size()) return Follower::undecided;  // white space so far: it decides with the bytes that follow
        if (starts_with_at(b, j, kParam)) {
            const size_t e = b.find_first_of(">\n", j + kParam.size());
            if (e == std::string::npos) return Follower::undecided;
            if (b[e] == '\n' || e == j + kParam.size()) return Follower::not_value_end;
            return json::valid_utf8(b.substr(j + kParam.size(), e - j - kParam.size())) ? Follower::next_parameter
                                                                                        : Follower::not_value_end;
        }
        if (could_become(b, j, kParam)) return Follower::undecided;
        if (starts_with_at(b, j, kFnEnd)) return Follower::function_end;
        if (could_become(b, j, kFnEnd)) return Follower::undecided;
        return Follower::not_value_end;
    };
    for (;;) {
        switch (call_state_) {
        case CallState::Header: {
            size_t i = call_at_;
            skip_ws(b, i);
            call_at_ = i;
            if (i == b.size() || could_become(b, i, kFn)) return;
            if (!starts_with_at(b, i, kFn)) {
                call_state_ = CallState::NoHeader;
                return;
            }
            call_at_ = name_scan_ = i + kFn.size(), call_state_ = CallState::FnName;
            break;
        }
        case CallState::FnName: {
            const size_t end = name_end();
            if (end == std::string::npos) return;
            const std::string name = end ? b.substr(call_at_, end - call_at_) : std::string();
            if (!end || !json::valid_utf8(name)) {
                call_state_ = CallState::NoHeader;
                return;
            }
            // The call goes out: the content before it is trimmed as when a buffered call parses.
            release(content_, out, true);
            ToolCallOut start;
            start.id = new_call_id(), start.name = call_name_ = name;
            out.push_back({OutputEvent::Kind::ToolCallStart, {}, std::move(start), {}});
            args("{");
            first_param_ = true, params_seen_.clear();
            call_at_ = end + 1, call_state_ = CallState::Next;
            break;
        }
        case CallState::Next: {
            size_t i = call_at_;
            skip_ws(b, i);
            call_at_ = i;
            if (i == b.size() || could_become(b, i, kFnEnd) || could_become(b, i, kParam)) return;
            if (starts_with_at(b, i, kFnEnd)) {  // the closing "}" waits for </tool_call>, as the buffered parse does
                call_at_ = i + kFnEnd.size(), call_state_ = CallState::Done;
            } else if (starts_with_at(b, i, kParam)) {
                call_at_ = name_scan_ = i + kParam.size(), call_state_ = CallState::Name;
            } else {
                call_state_ = CallState::Broken;
            }
            break;
        }
        case CallState::Name: {
            const size_t end = name_end();
            if (end == std::string::npos) return;
            param_name_ = end ? b.substr(call_at_, end - call_at_) : std::string();
            if (!end || !json::valid_utf8(param_name_) || !params_seen_.insert(param_name_).second) {
                call_state_ = CallState::Broken;
                break;
            }
            value_string_ = is_string_typed(param_schema(cfg_.tools, call_name_, param_name_));
            if (value_string_) {  // the key goes out now, the value as it comes
                std::string piece = first_param_ ? "" : ",";
                json::append_quoted(piece, param_name_);
                args(piece + ":\"");
                first_param_ = false;
            }
            call_at_ = value_scan_ = end + 1, value_started_ = false, call_state_ = CallState::Value;
            break;
        }
        case CallState::Value: {
            if (!value_started_) {  // the format's newline after the tag isn't part of the value
                if (call_at_ == b.size()) return;
                value_start_ = value_sent_ = call_at_ + (b[call_at_] == '\n');
                value_started_ = true;
            }
            const size_t v_end = b.find(kParamEnd, value_scan_);
            if (v_end == std::string::npos) {
                value_scan_ = std::max(value_scan_, b.size() - std::min(b.size(), kParamEnd.size() - 1));
            } else {
                const Follower f = follower(v_end + kParamEnd.size());
                if (f == Follower::next_parameter) {  // the next <parameter= confirms it: the value ends here, everything to it goes out
                    std::string txt;
                    if (!close_value_text(txt, v_end)) {
                        call_state_ = CallState::Broken;
                        break;
                    }
                    args(std::move(txt));
                    call_at_ = v_end + kParamEnd.size(), value_scan_ = call_at_, call_state_ = CallState::Next;
                    break;
                }
                if (f == Follower::function_end) {  // </function> follows - but it may be the tags a value holds, and the real end lie
                    // further: nothing goes out yet (a shadow close, taken back without a trace if text follows the
                    // </function> and the buffered path would look on).
                    size_t j = v_end + kParamEnd.size();
                    skip_ws(b, j);  // f == 2 read it: Done starts after the </function> itself
                    pending_close_ = true, pending_v_end_ = v_end;
                    call_at_ = j + kFnEnd.size(), call_state_ = CallState::Done;
                    break;
                }
                if (f == Follower::not_value_end) {  // not a value end: the tag is text of the value - stream past it and look on
                    value_scan_ = v_end + 1;
                    break;
                }
            }
            if (!value_string_) return;  // a typed value goes out whole, at its end
            // Send what can't change any more: nothing from an undecided </parameter> on, no tail that could still
            // become one, no newline that could still be the one before it, no part of a character.
            size_t safe = v_end != std::string::npos && follower(v_end + kParamEnd.size()) == Follower::undecided
                               ? v_end  // a candidate whose follower isn't read yet: nothing past it goes out
                               : b.size();
            for (size_t k = std::min(kParamEnd.size() - 1, safe - value_sent_); k > 0; --k)
                if (kParamEnd.compare(0, k, b, safe - k, k) == 0) {
                    safe -= k;
                    break;
                }
            if (safe > value_sent_ && b[safe - 1] == '\n') --safe;
            safe = value_sent_ + whole_chars(b.substr(value_sent_, safe - value_sent_));
            if (safe == value_sent_) return;
            const std::string piece = b.substr(value_sent_, safe - value_sent_);
            if (!json::valid_utf8(piece)) {
                call_state_ = CallState::Broken;
                break;
            }
            args(json_escaped(piece));
            value_sent_ = safe;
            return;
        }
        case CallState::Done: {
            size_t i = call_at_;
            skip_ws(b, i);
            call_at_ = i;
            if (i == b.size()) return;
            if (pending_close_) {  // text after this </function>: the shadow close was a value's tag - back to the
                pending_close_ = false, call_state_ = CallState::Value, value_scan_ = pending_v_end_ + 1;
                break;             // value, whose close (nothing of it sent) waits for a later </parameter>
            }
            call_state_ = CallState::Broken;  // text after </function>
            break;
        }
        case CallState::NoHeader:
        case CallState::Broken: return;
        }
    }
}

void OutputParser::finish(std::vector<OutputEvent> &out) {
    if (phase_ == Phase::Call) {
        if (is_mistral5_) {
            flush_mistral5_call(out, true);
            phase_ = Phase::Content;
        } else {
            dropped_call_ = true;
            // A streamed one went out: it stays a call, unterminated (finish_reason tool_calls unless it's length).
            if (cfg_.stream_calls && call_state_ != CallState::Header && call_state_ != CallState::FnName &&
                call_state_ != CallState::NoHeader)
                ++malformed_calls_;
        }
    }
    release(reasoning_, out, true);
    release(content_, out, true);
}

}  // namespace faf
