// Host-only tests for ThinkWatch boundary deferral, needs_newline(), and real-tokenizer BPE round-trip safety.
// Usage: test_think_nudge [tokenizer.json]

#include "common/check.hpp"
#include "serve/think_nudge.hpp"
#include "serve/tokenizer.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace strix;

ThinkWatch::Policy make_policy(int64_t boundary_wait = 4) {
    ThinkWatch::Policy p;
    p.min_tokens = 16;
    p.window = 16;
    p.rate = 0.25;
    p.min_gap = 16;
    p.boundary_wait = boundary_wait;
    p.ngram = 4;
    p.max_nudges = 2;
    return p;
}

// Feed tokens that trigger self-copy repetition (4-grams repeating from an earlier 8-token cycle).
void feed_repeating(ThinkWatch &w, int64_t count, int32_t base = 100) {
    for (int64_t i = 0; i < count; ++i) {
        const int32_t tok = base + (int32_t)(i % 8);
        w.observe(tok, "tok");
    }
}

void test_paragraph_break_immediate() {
    ThinkWatch w(make_policy(8));
    feed_repeating(w, 16);
    STRIX_CHECK(w.due() == 0, "should wait for paragraph break before boundary_wait");
    w.observe(200, "end.\n");
    STRIX_CHECK(w.due() == 0, "single newline is not a paragraph break");
    w.observe(201, "\n");
    STRIX_CHECK(w.due() == 1, "paragraph break fires immediately");
    STRIX_CHECK(!w.needs_newline(), "paragraph break does not need newline prefix");
    w.fired();
    STRIX_CHECK(!w.needs_newline(), "fired() resets needs_newline() to false");
}

void test_boundary_wait_non_ws() {
    for (const char *tail : {".", "word", ":"}) {
        ThinkWatch w(make_policy(3));
        feed_repeating(w, 16);
        STRIX_CHECK(w.due() == 0, "armed but not yet past boundary_wait");
        w.observe(200, "a");
        w.observe(201, "b");
        STRIX_CHECK(w.due() == 0, "still under boundary_wait");
        w.observe(202, tail);
        STRIX_CHECK(w.due() == 1, "boundary_wait expired on non-ws tail '", tail, "'");
        STRIX_CHECK(w.needs_newline(), "non-ws tail '", tail, "' requires newline prefix");
    }
}

void test_boundary_wait_single_newline() {
    ThinkWatch w(make_policy(3));
    feed_repeating(w, 16);
    w.observe(200, "a");
    w.observe(201, "b");
    w.observe(202, "line\n");
    STRIX_CHECK(w.due() == 1, "boundary_wait expired on single newline");
    STRIX_CHECK(!w.needs_newline(), "single newline does not need newline prefix");
}

void test_defer_horizontal_ws() {
    for (const char *ws : {" ", "\t", "\r"}) {
        // Defer until non-ws token.
        ThinkWatch w1(make_policy(2));
        feed_repeating(w1, 16);
        w1.observe(200, "x");
        w1.observe(201, ws);
        STRIX_CHECK(w1.due() == 0, "must defer on trailing horizontal whitespace");
        w1.observe(202, "y");
        STRIX_CHECK(w1.due() == 1, "fires once non-ws token lands");
        STRIX_CHECK(w1.needs_newline(), "non-ws after ws needs newline prefix");

        // Defer until newline token.
        ThinkWatch w2(make_policy(2));
        feed_repeating(w2, 16);
        w2.observe(200, "x");
        w2.observe(201, ws);
        STRIX_CHECK(w2.due() == 0, "must defer on trailing horizontal whitespace");
        w2.observe(202, "\n");
        STRIX_CHECK(w2.due() == 1, "fires once newline token lands");
        STRIX_CHECK(!w2.needs_newline(), "newline after ws does not need newline prefix");
    }

    // Safety cap: +32 tokens of repeating spaces still fires.
    ThinkWatch w3(make_policy(2));
    feed_repeating(w3, 16);
    w3.observe(200, "x");
    for (int i = 0; i < 32; ++i) {
        w3.observe(201, " ");
        STRIX_CHECK(w3.due() == 0, "must defer before +32 cap (i=", i, ")");
    }
    w3.observe(201, " ");
    STRIX_CHECK(w3.due() == 1, "fires at +32 safety cap even if spaces repeat");
}

void test_defer_mid_utf8() {
    ThinkWatch w(make_policy(2));
    feed_repeating(w, 16);
    w.observe(200, "x");
    w.observe(201, "\xD0");  // lead byte of Cyrillic 'А' (U+0410: D0 90)
    STRIX_CHECK(w.due() == 0, "must defer while UTF-8 sequence is incomplete");
    w.observe(202, "\x90");  // continuation byte completes 'А'
    STRIX_CHECK(w.due() == 1, "fires once UTF-8 character completes");
    STRIX_CHECK(w.needs_newline(), "completed Cyrillic char needs newline prefix");
}

void test_nudge2_progression() {
    ThinkWatch w(make_policy(2));
    feed_repeating(w, 16);
    w.observe(200, "a");
    w.observe(201, "b");
    STRIX_CHECK(w.due() == 1, "first nudge due");
    w.fired();
    STRIX_CHECK(!w.needs_newline(), "needs_newline() false after fired()");
    // Continue repeating past max(2 * first_at, first_at + min_gap).
    feed_repeating(w, 30);
    w.observe(300, "\n");
    w.observe(301, "\n");
    STRIX_CHECK(w.due() == 2, "second nudge due on paragraph break");
    STRIX_CHECK(!w.needs_newline(), "paragraph break does not need newline");
    w.fired();
    feed_repeating(w, 60);
    w.observe(400, "\n\n");
    STRIX_CHECK(w.due() == 0, "no third nudge past max_nudges=2");
}

void test_bpe_roundtrip(const std::string &tok_path) {
    const Tokenizer tok(tok_path);
    const std::vector<std::string> nudges = {kThinkNudge1, kThinkNudgeDecide, kThinkNudge2};
    std::vector<std::string> non_ws;
    for (int c = 33; c <= 126; ++c) non_ws.emplace_back(1, (char)c);
    non_ws.push_back("...");
    non_ws.push_back(").");
    non_ws.push_back("::");
    non_ws.push_back("```");
    non_ws.push_back("\xD1\x84");  // 'ф'

    const std::vector<std::string> nl_endings = {"\n", "\n\n", ".\n", ":\n", " \n"};

    for (size_t ni = 0; ni < nudges.size(); ++ni) {
        const std::string &txt = nudges[ni];
        const std::vector<int32_t> plain = tok.encode(txt);
        const std::vector<int32_t> nl = tok.encode(std::string("\n\n") + txt);

        for (const std::string &s : non_ws) {
            const std::string prev = "hello" + s;
            std::vector<int32_t> expected = tok.encode(prev);
            expected.insert(expected.end(), nl.begin(), nl.end());
            const std::vector<int32_t> actual = tok.encode(prev + "\n\n" + txt);
            STRIX_CHECK(actual == expected, "BPE mismatch (non-ws + \\n\\n) for nudge ", ni, " after '", prev, "'");
        }

        for (const std::string &s : nl_endings) {
            const std::string prev = "hello" + s;
            std::vector<int32_t> expected = tok.encode(prev);
            expected.insert(expected.end(), plain.begin(), plain.end());
            const std::vector<int32_t> actual = tok.encode(prev + txt);
            STRIX_CHECK(actual == expected, "BPE mismatch (newline + plain) for nudge ", ni, " after '", prev, "'");
        }
    }
    std::printf("test_think_nudge: BPE round-trip passed for %s\n", tok_path.c_str());
}

}  // namespace

int main(int argc, char **argv) {
    test_paragraph_break_immediate();
    test_boundary_wait_non_ws();
    test_boundary_wait_single_newline();
    test_defer_horizontal_ws();
    test_defer_mid_utf8();
    test_nudge2_progression();
    std::printf("test_think_nudge: ThinkWatch unit tests passed\n");
    if (argc > 1) test_bpe_roundtrip(argv[1]);
    return 0;
}
