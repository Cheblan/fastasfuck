// The end-of-turn guard, judged by the code that runs it: every case is text, fed through a real OutputParser the
// way generation feeds it (the tokenizer's own split, one byte at a time, and in five-byte pieces), and then the
// guard's own decision (serve/engine.cpp::text_end_guard) is compared with what the case is about. Three feedings of
// one answer must agree: the guard's rules are about the text, not about where its tokens happened to fall.
//
// The cases are the ones the guard was wrong about, in this engine and in the sessions it served:
//  - a finished answer's last line, long and dense with closed code spans: the 512-byte tail window saw a span it
//    had closed as one left open, on 11 of 632 real answers, and judged the same answer twice by how it was cut;
//  - a short answer ending inside a code span, which the 256-character floor used to leave alone (2188 short answers
//    from the logs, one ended on a shape no answer ends on, and it was a cut);
//  - a tool call written out as prose instead of made: the model waits for a result that will never come;
//  - and the tails that look untidy and are finished: `#### 18`, a table row, a closed fence, `free(p);`.
//
// A tool call the model put on a line of its own is structure, not prose, and belongs to the call parser (see
// tools/check_stream_calls.cpp); every case here spells its markers mid-sentence, which is the one way a marker stays
// text and the answer is left holding a call that will never run.
//
//   check_text_end_guard <tokenizer.json>
//
// Host only: no GPU, no weights, no server. It answers in a second, which is the point - the server's own answer
// needs a rebuild and a cold prefill.

#include "serve/engine.hpp"
#include "serve/json.hpp"
#include "serve/output_parser.hpp"
#include "serve/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace faf;

namespace {

enum Want {
    kFinished,  // the guard takes the answer at its word
    kVeto,      // and refuses an end of turn sampled here
    kShort,     // the tail is refused, the answer is too short to spend a veto on it
};

const char *want_name(Want w) { return w == kFinished ? "finished" : w == kVeto ? "veto" : "short"; }

// One answer, and what the guard owes it. The text is a whole turn's text channel: the prose around the shape is
// there because a shape is judged inside a document, and because most of the floor cases need the length.
struct Case {
    const char *name;
    Want want;
    std::string text;  // the whole text channel of the answer
};

// Text -> ids, the specials the text spells out as their own tokens (so a tag after a newline is structure, as in the
// engine, and one mid-sentence stays text - which is the whole of the written-out-call case).
std::vector<int32_t> tokens(const Tokenizer &tok, const std::string &text, int mode) {
    const std::vector<const char *> specials = {"<tool_call>", "</tool_call>", "</think>", "<|im_start|>"};
    std::vector<int32_t> ids;
    const auto plain = [&](const std::string &s) {
        size_t at = 0;
        while (at < s.size()) {
            size_t n = s.size() - at;
            if (mode == 1)
                n = 1;
            else if (mode == 2)
                n = std::min(n, (size_t)5);
            while (at + n < s.size() && ((unsigned char) s[at + n] & 0xC0) == 0x80) ++n;  // never split UTF-8
            const std::string piece = s.substr(at, n);
            if (mode == 1 || !json::valid_utf8(piece)) {
                for (unsigned char c : piece) ids.push_back(tok.byte_token(c));
            } else {
                for (int32_t t : tok.encode(piece)) ids.push_back(t);
            }
            at += n;
        }
    };
    size_t at = 0;
    for (;;) {
        size_t best = std::string::npos;
        const char *which = nullptr;
        for (const char *sp : specials)
            if (const size_t p = text.find(sp, at); p < best) best = p, which = sp;
        if (!which) break;
        plain(text.substr(at, best - at));
        ids.push_back(tok.id_of(which));
        at = best + std::string(which).size();
    }
    plain(text.substr(at));
    return ids;
}

int failures = 0, checked = 0;

// One case, one feeding: the answer through the real parser, and the real guard's decision on its tail.
void judge(const Tokenizer &tok, const Case &c, int mode) {
    OutputParser::Config cfg;
    cfg.thinking = false;  // the prompt did not leave generation inside the think block
    cfg.literal_tags = true;  // as shipped: a tag with no newline before it is the answer's text
    OutputParser parser(tok, cfg);
    std::vector<OutputEvent> events;
    for (const int32_t id : tokens(tok, c.text, mode)) parser.feed(id, events);
    // The channel the answer is in is the decode loop's business (a call in progress is the think guard's); what a
    // case is about is the verdict on the text the parser has, which is decided the same way in either.
    const TailDecision d = text_end_guard(parser, parser.content_chars(), -1, 0);
    const Want got = d.tail.finished ? kFinished : d.vetoable ? kVeto : kShort;
    ++checked;
    if (got != c.want) {
        ++failures;
        std::printf("FAIL  %-34s mode %d: want %s, got %s (rule=%s certain=%d span=%d heading=%d chars=%lld)\n",
                    c.name, mode, want_name(c.want), want_name(got), tail_rule_name(d.tail.rule), (int) d.tail.certain,
                    parser.content_line_span_open() ? 1 : 0, parser.ending_heading_level(), (long long) parser.content_chars());
        const std::string tail = std::string(parser.content_tail());
        std::printf("      tail: [%s]\n", tail.substr(tail.size() > 90 ? tail.size() - 90 : 0).c_str());
        return;
    }
    if (mode == 0 && false) std::printf("ok    %-34s %s\n", c.name, want_name(got));
}

void check(const Tokenizer &tok, const Case &c) {
    for (int mode = 0; mode <= 2; ++mode) judge(tok, c, mode);
}

const Case kCases[] = {
    {"000_ctl_gsm8k_heading", kFinished,
     R"CASE(Solve for x: 3x + 5 = 17.

Subtract 5 from both sides: 3x = 12. Divide by 3.

#### 18
)CASE"},
    {"001_ctl_first_heading_last_line", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. A shape no answer ends on - an open code span, a block never closed, a run of hashes - is refused at any length; a comma, or a heading whose siblings already have bodies, is a bet, and a bet is only worth refusing in an answer long enough to be missing a tail. Everything else is taken at its word, because a veto spends a token the model did not ask for, and the model answers a veto with what it finds next: measured to be a backtick, a brace, a run of semicolons, or its own last line again.

### 2. Open risks
)CASE"},
    {"002_ctl_heading_with_body", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

### 2. Open risks

The veto budget is the risk: four vetoes and the guard stops.
)CASE"},
    {"003_ctl_closed_fence", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The rule lives here:

```cpp
if (options_.text_end_guard && !so)
    ban_tokens(rows, r, end_ids);
```
)CASE"},
    {"004_ctl_code_fence_then_sentence", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

```cpp
int x = 1;
```

That is the whole of it.
)CASE"},
    {"005_ctl_statement_semicolon", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The cleanup is one line:

```c
free(p);
```
)CASE"},
    {"006_ctl_sql_in_prose", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The query to run is SELECT * FROM users;
)CASE"},
    {"007_ctl_bare_semicolon", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

So the last statement is: free(p);
)CASE"},
    {"008_ctl_ends_on_inline_code", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The counter lives in `content_chars_`.
)CASE"},
    {"009_ctl_ends_on_bold", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

which is why **the veto is bounded**.
)CASE"},
    {"010_ctl_table_row", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

| prefill | 4.1 ms | 16k |
)CASE"},
    {"011_ctl_bullet", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

- the tail rule
- the floor
)CASE"},
    {"012_ctl_ends_on_period", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

That is the fix.
)CASE"},
    {"013_ctl_colon_then_period", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

Note: the answer ends with a period.
)CASE"},
    {"014_ctl_json_object", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

{"ok": true}
)CASE"},
    {"015_ctl_tag_in_code_span", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The model writes `<tool_call>` and the parser reads it.
)CASE"},
    {"016_ctl_tool_call_in_fence", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The wire format looks like this:

```
<tool_call>
<function=bash>
<parameter=command>
ls
</parameter>
</function>
</tool_call>
```
)CASE"},
    {"017_ctl_control_token_prose", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

We kept the marker <|im_start|> out of the mask.
)CASE"},
    {"018_ctl_ends_on_closed_tag_prose", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The element closes with </function>.
)CASE"},
    {"019_ctl_fence_closer_no_newline", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

```sh
go test ./... && go build ./...
```)CASE"},
    {"020_ctl_fence_closer_newline", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

```sh
go test ./...
```
)CASE"},
    {"021_ctl_two_blocks_then_prose", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

```sh
go test
```

and that is the whole check.
)CASE"},
    {"022_ctl_ends_on_bold_no_period", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

**VERDICT: VERIFIED GREEN**
)CASE"},
    {"023_ctl_ends_on_closed_quote", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

All of it is in the note "do exactly this and nothing else."
)CASE"},
    {"024_ctl_ends_on_path_in_span", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The log is the one at
`/home/jang/.pi/agent/sessions/x/y.jsonl`
)CASE"},
    {"025_ctl_prompt_echo_close_tag", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

and the file list ends with
/tmp/zchat-q.md
</modified-files>
)CASE"},
    {"026_cut_heading_no_sibling_body", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

### 1. What was measured

### 2. Method

)CASE"},
    {"027_cut_bare_hashes", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

and the notes follow

###)CASE"},
    {"028_cut_open_fence", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The function is:

```python
def guard(tail):
    return tail
)CASE"},
    {"029_cut_comma", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The three rules are the tail, the floor,)CASE"},
    {"030_cut_colon", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

Which leaves two options:)CASE"},
    {"031_cut_open_bracket", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The rule sits in serve/engine.cpp (next to the tail test ()CASE"},
    {"032_cut_inline_code", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The counter lives in `content)CASE"},
    {"033_cut_open_span_newline", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The difference is `in_reasoning or the content flag
)CASE"},
    {"034_cut_open_span_blank_lines", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The difference is `in_reasoning or the content flag


)CASE"},
    {"035_ctl_two_open_spans", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The difference is `in_reasoning or `parser.in_content
)CASE"},
    {"036_ctl_closed_span_newline", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The difference is `in_reasoning` or `parser.in_content()`.

)CASE"},
    {"037_ctl_fence_closer_then_blank", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The rule is short:

```cpp
if (!ends_message(tail, ctx))
    ban_tokens(rows, r, end_ids);
```

)CASE"},
    {"038_cut_inline_code_quote", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The note you quoted is verbatim from `pi-gate/loop-guard/loop-guard.ts::duplicateCallText` (terse style). The "model writes `)CASE"},
    {"039_knows_nothing_bare_word_tail", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

and the reason this matters for the)CASE"},
    {"040_cut_call_unclosed", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

: <tool_call>
<function=bash>
<parameter=command>
node --version
</parameter>
</function>
)CASE"},
    {"042_ctl_call_then_prose", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

: <tool_call>
<function=bash>
<parameter=command>
node --version
</parameter>
</function>
 That is the call it meant, written as text, and the report goes on to say why no result can come back for it here.)CASE"},
    {"043_cut_call_written_as_text", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

let me trace the command through the guard logic:<tool_call>
<function=bash>
<parameter=command>
node --version; grep -n isShellTool inspect.ts
</parameter>
</function>
</tool_call>)CASE"},
    {"044_cut_call_written_as_text_short", kVeto,
     R"CASE(Let me check the loop guard's own test before judging:<tool_call>
<function=bash>
<parameter=command>
node --version; grep -n isShellTool inspect.ts
</parameter>
</function>
</tool_call>)CASE"},
    {"046_ctl_call_then_more_answer", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

 For instance <tool_call> <function=bash> <parameter=command> node --version; grep -n isShellTool inspect.ts </parameter> </function> </tool_call> is what a call looks like on the wire. That is the whole of the format.)CASE"},
    {"047_ctl_tags_named_but_no_call", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The stream opens with <tool_call> and closes it with </tool_call>.
)CASE"},
    {"048_ctl_call_inside_a_fence", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The wire format is:

```
<tool_call>
<function=bash>
<parameter=command>
node --version; grep -n isShellTool inspect.ts
</parameter>
</function>
</tool_call>
```
)CASE"},
    {"049_ctl_call_in_a_closed_span", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The exact bytes are `<tool_call> <function=bash> <parameter=command> node --version; grep -n isShellTool inspect.ts </parameter> </function> </tool_call>`
)CASE"},
    {"050_ctl_long_line_even_ticks", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.


The guard arms only when the line the answer ends on is one no finished report could produce, which is the whole reason it is safe to run on a report as dense as this one, where a single line of prose carries a dozen `code spans` of file names like `serve/output_parser.cpp` and `pi-gate/loop-guard/loop-guard.ts` and every one of them is closed before the line ends, which the tail window of 512 bytes cannot see from its own end of the line, so it counted the ticks it could see and was wrong about a span the model had closed.
)CASE"},
    {"051_cut_long_line_odd_ticks", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.


The guard arms only when the line the answer ends on is one no finished report could produce, which is the whole reason it is safe to run on a report as dense as this one, where a single line of prose carries a dozen `code spans` of file names like `serve/output_parser.cpp` and `pi-gate/loop-guard/loop-guard.ts` and every one of them is closed before the line ends, which the tail window of 512 bytes cannot see from its own end of the line, so it counted the ticks it could see and was wrong about a span the model had closed.`)CASE"},
    {"052_cut_long_heading_sibling", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

### 5. The section heading of a report, long enough to fall out of the tail window entirely, so that the guard reading the window alone cannot tell that this line is a heading at all, which is precisely the mistake the parser's own count of the line it is writing fixes here, and the sibling rule above has to still see it as a heading of level three with nothing written under it.
)CASE"},
    {"053_floor_comma_short", kShort,
     R"CASE(The three rules are the tail, the floor,)CASE"},
    {"054_floor_open_fence_short", kShort,
     R"CASE(def f():
    return (
)CASE"},
    {"055_cut_tick_last_char", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

and the last character the model wrote is a backtick `)CASE"},
    {"056_cut_tick_own_line", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

and the character it kept dropping, on a line of its own:
`
)CASE"},
    {"057_cut_tick_two_on_own_line", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

and the delimiter it kept dropping:
``
)CASE"},
    {"058_cut_tick_after_closed_pair", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The rule lives in `ends_where`, in `text_end_guard`, and in ``)CASE"},
    {"059_cut_tick_odd_three_in_line", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

A `span`, another `span`, and the third one `)CASE"},
    {"060_cut_tick_long_dense_line_odd", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` The spans in this line are `all` `closed` `properly` and the `)CASE"},
    {"061_cut_tick_in_heading", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

### 4. What the `
)CASE"},
    {"062_ctl_tick_closed_pair", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The rule lives in `ends_where` and in `text_end_guard`.
)CASE"},
    {"063_cut_fence_opener_is_the_last_line", kVeto,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The delimiter it drops is a backtick:
```
)CASE"},
    {"064_ctl_tick_closed_pair_own_line", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

The delimiter it drops is a backtick:
```
x
```
)CASE"},
    {"065_ctl_tick_double_and_single_runs", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

Use ``inline code`` and `a span` here
)CASE"},
    {"066_ctl_tick_even_then_period", kFinished,
     R"CASE(The guard is the difference between a turn that ended and a turn that stopped. It reads the last line of the answer when the model reaches for its end of turn, and it has to be right about two things at once: the shape of the line, and the document that line belongs to. Measured against the answers this engine has served, the false positives came from reading a window of bytes instead of the line, and the misses from a rule about prose that a call written out as text never had to satisfy.

### 1. What was measured

Solo prefill on the 16k prompt held at 4.1 ms per token, and the inter-token latency stayed under the budget on all four slots while a 32k cold prefill ran beside them.

It reads the `line`, the `ticks` and the `fence`.
)CASE"},
};

// Which channel the answer's text ended in, as the real parser decided it. A `<tool_call>` at the start of a line is
// a call the model is making; the same tag inside a ``` block the model is showing the reader is an example, and an
// example is not an instruction (serve/output_parser.cpp). Losing the rest of the answer into an argument stream
// nobody can read is how a guard that documents its own tags loses a report.
//
// What the parser has to be asked is the events and the text, not the phase: a call that finished hands the text
// channel back, so the phase at the end is Content whether the tags opened a call or stayed an example. The first
// version of this table asked the phase, and the two rows meant to prove a call was a call passed by failing to be
// a test at all - which is the same trap as a veto counter that cannot say what it stopped.
struct Channel {
    const char *name;
    int calls;          // ToolCall events the answer has to produce
    bool tags_in_text;  // the literal "<tool_call>" survived as text the reader was given
    std::string text;
};

const Channel kChannel[] = {
    {"a_call_at_a_line_start_is_a_call", 1, false,
     R"X(Let me check the file first:
<tool_call>
<function=bash>
<parameter=command>
node --version
</parameter>
</function>
</tool_call>
)X"},
    {"a_documented_call_stays_text", 0, true,
     R"X(Here is the shape, for the record.

```
<tool_call>
<function=bash>

</function>
</tool_call>
```

That is the shape, and this sentence after the block is the part the reader was meant to get.
)X"},
    {"a_documented_call_in_an_open_block_stays_text", 0, true,
     R"X(Here is the shape, for the record.

```
<tool_call>
<function=bash>

</function>
</tool_call>
)X"},
    // The row that says the shelter has a door: an example inside a block, the block closed, and a call after it.
    // Fence state has to be in the fence's state for the example and out of it for the call, or the engine would
    // trade a swallowed report for a swallowed tool call.
    {"a_block_example_then_a_real_call", 1, true,
     R"X(An example, then the real thing.

```
<tool_call>
<function=bash>
</function>
</tool_call>
```

And now the real call:
<tool_call>
<function=bash>
<parameter=command>
node --version
</parameter>
</function>
</tool_call>
)X"},
    {"a_call_after_the_block_is_a_call", 1, false,
     R"X(An example, then the real thing:
```
int x = 1;
```
<tool_call>
<function=bash>
<parameter=command>
node --version
</parameter>
</function>
</tool_call>
)X"}
};

int channel_failures = 0;

// One answer, one verdict: the calls the parser reported, and whether the tags it was shown stayed in the text the
// reader got. Fed whole: whether a block is open or closed by the time the marker arrives is not something another
// feeding can change - the marker's own newline is what the phase looks at.
void check_channel(const Tokenizer &tok, const Channel &c) {
    OutputParser::Config cfg;
    cfg.thinking = false;
    cfg.literal_tags = true;  // as shipped
    OutputParser parser(tok, cfg);
    std::vector<OutputEvent> events;
    for (const int32_t id : tokens(tok, c.text, 0)) parser.feed(id, events);
    int calls = 0;
    std::string text;
    for (const OutputEvent &e : events) {
        if (e.kind == OutputEvent::Kind::ToolCall) ++calls;
        else if (e.is_text()) text += e.text;
    }
    const bool tags = text.find("<tool_call>") != std::string::npos;
    if (calls != c.calls || tags != c.tags_in_text) {
        ++channel_failures;
        std::printf("FAIL  %-44s want %d call(s) %s tags, got %d call(s) %s tags (fence=%d text=...%s)\n", c.name,
                    c.calls, c.tags_in_text ? "with" : "without", calls, tags ? "with" : "without",
                    (int) parser.in_fence(), text.substr(text.size() > 40 ? text.size() - 40 : 0).c_str());
    }
}


}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <tokenizer.json>\n", argv[0]);
        return 2;
    }
    const Tokenizer tok(argv[1]);
    for (const Case &c : kCases) check(tok, c);
    for (const Channel &c : kChannel) check_channel(tok, c);
    std::printf("%s: %d checks over %d cases x 3 feedings, %d channel cases x 1 (%d + %d failures)\n",
                failures || channel_failures ? "FAILURES" : "all agree", checked,
                (int) (sizeof kCases / sizeof *kCases), (int) (sizeof kChannel / sizeof *kChannel),
                failures, channel_failures);
    return failures || channel_failures ? 1 : 0;
}
