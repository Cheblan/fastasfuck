// Host-only tests for ThinkWatch boundary deferral, needs_newline(), and real-tokenizer BPE round-trip safety.
// Usage: test_think_nudge [tokenizer.json]

#include "common/check.hpp"
#include "serve/engine.hpp"
#include "serve/think_nudge.hpp"
#include "serve/tool_loop_guard.hpp"
#include "serve/tokenizer.hpp"
#include "tools/test_support.hpp"

#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace {

using namespace faf;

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
    FAF_CHECK(w.due() == 0, "should wait for paragraph break before boundary_wait");
    w.observe(200, "end.\n");
    FAF_CHECK(w.due() == 0, "single newline is not a paragraph break");
    w.observe(201, "\n");
    FAF_CHECK(w.due() == 1, "paragraph break fires immediately");
    FAF_CHECK(!w.needs_newline(), "paragraph break does not need newline prefix");
    w.fired();
    FAF_CHECK(!w.needs_newline(), "fired() resets needs_newline() to false");
}

void test_boundary_wait_non_ws() {
    for (const char *tail : {".", "word", ":"}) {
        ThinkWatch w(make_policy(3));
        feed_repeating(w, 16);
        FAF_CHECK(w.due() == 0, "armed but not yet past boundary_wait");
        w.observe(200, "a");
        w.observe(201, "b");
        FAF_CHECK(w.due() == 0, "still under boundary_wait");
        w.observe(202, tail);
        FAF_CHECK(w.due() == 1, "boundary_wait expired on non-ws tail '", tail, "'");
        FAF_CHECK(w.needs_newline(), "non-ws tail '", tail, "' requires newline prefix");
    }
}

void test_boundary_wait_single_newline() {
    ThinkWatch w(make_policy(3));
    feed_repeating(w, 16);
    w.observe(200, "a");
    w.observe(201, "b");
    w.observe(202, "line\n");
    FAF_CHECK(w.due() == 1, "boundary_wait expired on single newline");
    FAF_CHECK(!w.needs_newline(), "single newline does not need newline prefix");
}

void test_defer_horizontal_ws() {
    for (const char *ws : {" ", "\t", "\r"}) {
        // Defer until non-ws token.
        ThinkWatch w1(make_policy(2));
        feed_repeating(w1, 16);
        w1.observe(200, "x");
        w1.observe(201, ws);
        FAF_CHECK(w1.due() == 0, "must defer on trailing horizontal whitespace");
        w1.observe(202, "y");
        FAF_CHECK(w1.due() == 1, "fires once non-ws token lands");
        FAF_CHECK(w1.needs_newline(), "non-ws after ws needs newline prefix");

        // Defer until newline token.
        ThinkWatch w2(make_policy(2));
        feed_repeating(w2, 16);
        w2.observe(200, "x");
        w2.observe(201, ws);
        FAF_CHECK(w2.due() == 0, "must defer on trailing horizontal whitespace");
        w2.observe(202, "\n");
        FAF_CHECK(w2.due() == 1, "fires once newline token lands");
        FAF_CHECK(!w2.needs_newline(), "newline after ws does not need newline prefix");
    }

    // Safety cap: +32 tokens of repeating spaces still fires.
    ThinkWatch w3(make_policy(2));
    feed_repeating(w3, 16);
    w3.observe(200, "x");
    for (int i = 0; i < 32; ++i) {
        w3.observe(201, " ");
        FAF_CHECK(w3.due() == 0, "must defer before +32 cap (i=", i, ")");
    }
    w3.observe(201, " ");
    FAF_CHECK(w3.due() == 1, "fires at +32 safety cap even if spaces repeat");
}

void test_defer_mid_utf8() {
    ThinkWatch w(make_policy(2));
    feed_repeating(w, 16);
    w.observe(200, "x");
    w.observe(201, "\xD0");  // lead byte of Cyrillic 'А' (U+0410: D0 90)
    FAF_CHECK(w.due() == 0, "must defer while UTF-8 sequence is incomplete");
    w.observe(202, "\x90");  // continuation byte completes 'А'
    FAF_CHECK(w.due() == 1, "fires once UTF-8 character completes");
    FAF_CHECK(w.needs_newline(), "completed Cyrillic char needs newline prefix");
}

void test_nudge2_progression() {
    ThinkWatch w(make_policy(2));
    feed_repeating(w, 16);
    w.observe(200, "a");
    w.observe(201, "b");
    FAF_CHECK(w.due() == 1, "first nudge due");
    w.fired();
    FAF_CHECK(!w.needs_newline(), "needs_newline() false after fired()");
    // Continue repeating past max(2 * first_at, first_at + min_gap).
    feed_repeating(w, 30);
    w.observe(300, "\n");
    w.observe(301, "\n");
    FAF_CHECK(w.due() == 2, "second nudge due on paragraph break");
    FAF_CHECK(!w.needs_newline(), "paragraph break does not need newline");
    w.fired();
    feed_repeating(w, 60);
    w.observe(400, "\n\n");
    FAF_CHECK(w.due() == 0, "no third nudge past max_nudges=2");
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
            FAF_CHECK(actual == expected, "BPE mismatch (non-ws + \\n\\n) for nudge ", ni, " after '", prev, "'");
        }

        for (const std::string &s : nl_endings) {
            const std::string prev = "hello" + s;
            std::vector<int32_t> expected = tok.encode(prev);
            expected.insert(expected.end(), plain.begin(), plain.end());
            const std::vector<int32_t> actual = tok.encode(prev + txt);
            FAF_CHECK(actual == expected, "BPE mismatch (newline + plain) for nudge ", ni, " after '", prev, "'");
        }
    }
    std::printf("test_think_nudge: BPE round-trip passed for %s\n", tok_path.c_str());
}

}  // namespace

void test_tool_loop_guard() {
    const int64_t min_run = ToolLoopGuard::Policy{}.min_run;
    // Detects exact periods L = 1, 7, 40, 256, 512 past min_tokens.
    for (int64_t L : {1, 7, 40, 256, 512}) {
        ToolLoopGuard g;
        bool fired = false;
        // Prefix of non-periodic noise so we test detection mid-call too.
        for (int64_t i = 0; i < 300; ++i) {
            FAF_CHECK(!g.observe((int32_t)(100000 + i)), "noise triggered tool loop guard for L=", L);
        }
        const int64_t need = std::max<int64_t>(min_run, 4 * L);
        for (int64_t i = 0; i < 300 + need + 128; ++i) {
            const int32_t tok = (int32_t)(10 + (i % L));
            if (g.observe(tok)) {
                fired = true;
                FAF_CHECK(g.period() == L || L % g.period() == 0, "unexpected period ", g.period(), " for L=", L);
                FAF_CHECK(g.tokens() >= 1536, "fired before min_tokens for L=", L);
                break;
            }
        }
        FAF_CHECK(fired, "ToolLoopGuard failed to detect exact loop for L=", L);
    }

    // Near-periodic boilerplate (e.g. repeated unit tests / JSON objects with 1 varying token per block) must NOT fire.
    {
        ToolLoopGuard g;
        for (int64_t block = 0; block < 200; ++block) {
            for (int64_t j = 0; j < 39; ++j) {
                FAF_CHECK(!g.observe((int32_t)(500 + j)), "boilerplate false positive on constant token");
            }
            FAF_CHECK(!g.observe((int32_t)(90000 + block)), "boilerplate false positive on varying token");
        }
    }

    // Files a model may have to write are as periodic as a loop. Rows and tokens per row from the Qwen4 tokenizer; every
    // prefix length moves the check to another token of the file.
    struct Rows {
        const char *file;
        int64_t rows, row;
    };
    for (const Rows &f : {Rows{"C table of 256 zero bytes", 16, 98}, Rows{"C table of 512 zero bytes", 32, 98},
                          Rows{"200 equal CSV rows", 200, 10}, Rows{"24x24 zeros as JSON, one a line", 24, 173}})
        for (int64_t prefix = 0; prefix < 64; ++prefix) {
            ToolLoopGuard g;
            for (int64_t i = 0; i < prefix; ++i) (void)g.observe((int32_t)(100000 + i));
            for (int64_t i = 0; i < f.rows * f.row; ++i)
                FAF_CHECK(!g.observe((int32_t)(10 + i % f.row)), f.file, ": aborted at token ", g.tokens(), " of ",
                          prefix + f.rows * f.row);
        }

    // reset() clears state cleanly between consecutive tool calls.
    {
        ToolLoopGuard g;
        for (int64_t i = 0; i < min_run - 100; ++i) FAF_CHECK(!g.observe(42), "must not fire before min_run");
        g.reset();
        for (int64_t i = 0; i < min_run - 100; ++i) FAF_CHECK(!g.observe(42), "reset must restart the run");
        bool fired = false;
        for (int64_t i = 0; i < 300; ++i) {
            if (g.observe(42)) {
                fired = true;
                break;
            }
        }
        FAF_CHECK(fired, "must fire once the post-reset call reaches min_run");
    }

    std::printf("test_think_nudge: ToolLoopGuard unit tests passed\n");
}

void test_engine_loop_aborts() {
    test_support::TempDir tmp("think_nudge", "e2e");
    const std::string tok_path = test_support::write_synthetic_tokenizer("think_nudge_e2e");
    const Tokenizer tok(tok_path);
    const int32_t ok_id = tok.encode("ok")[0];
    const int32_t a_id = tok.encode("a")[0];
    const int32_t b_id = tok.encode("b")[0];
    const int32_t think_end = tok.id_of("</think>");
    const int32_t call_begin = tok.id_of("<tool_call>");
    FAF_CHECK(ok_id >= 0 && a_id >= 0 && b_id >= 0 && think_end >= 0 && call_begin >= 0,
              "synthetic tokenizer missing required tokens");

    struct LoopSink final : GenerationSink {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        int tool_calls = 0;
        GenerationResult res;
        void on_start() override {}
        void on_events(std::vector<OutputEvent> &e) override {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto &ev : e)
                if (ev.kind == OutputEvent::Kind::ToolCall || ev.kind == OutputEvent::Kind::ToolCallStart ||
                    ev.kind == OutputEvent::Kind::ToolCallArgs)
                    ++tool_calls;
        }
        void on_done(const GenerationResult &r) override {
            std::lock_guard<std::mutex> lk(mu);
            res = r;
            done = true;
            cv.notify_all();
        }
        bool cancelled() override { return false; }
    };

    class ScriptedBackend final : public test_support::StubLmBackend {
    public:
        ScriptedBackend(int32_t vocab, std::vector<int32_t> prefix, std::vector<int32_t> cycle)
            : vocab_(vocab), prefix_(std::move(prefix)), cycle_(std::move(cycle)) {}
        int64_t capacity() const override { return 8192; }
        int64_t logits_row() const override { return vocab_; }
        std::vector<float> forward(const std::vector<int32_t> &, bool) override {
            std::vector<float> l((size_t)vocab_, -10.0f);
            int32_t pick = (step_ < (int64_t)prefix_.size())
                               ? prefix_[(size_t)step_]
                               : cycle_[(size_t)((step_ - (int64_t)prefix_.size()) % (int64_t)cycle_.size())];
            ++step_;
            l[(size_t)pick] = 5.0f;
            return l;
        }
    private:
        int32_t vocab_;
        std::vector<int32_t> prefix_, cycle_;
        int64_t step_ = 0;
    };

    // 1. Periodic <think> loop: fires nudge 1 + nudge 2, then aborts via think-loop-abort well before max_tokens.
    {
        ScriptedBackend be(tok.size(), {}, {a_id, b_id});
        Engine::Options opts;
        opts.think_nudge = true;
        opts.think_nudge_policy.min_tokens = 256;
        opts.think_nudge_policy.window = 256;
        opts.think_nudge_policy.min_gap = 256;
        opts.think_nudge_policy.boundary_wait = 16;
        opts.think_loop_abort = true;
        opts.think_loop_policy = {256, 256, 64, 4, 32};
        Engine eng(be, tok, opts);
        GenerationRequest req;
        req.prompt = {ok_id};
        req.max_tokens = 5000;
        req.sampling.temperature = 0.0;
        req.parser.thinking = true;
        auto sink = std::make_shared<LoopSink>();
        eng.submit(std::move(req), sink);
        std::unique_lock<std::mutex> lk(sink->mu);
        FAF_CHECK(sink->cv.wait_for(lk, std::chrono::seconds(10), [&] { return sink->done; }),
                  "think loop E2E timed out");
        FAF_CHECK(sink->res.finish_reason == "length" && sink->res.think_nudges == 2 &&
                      sink->res.think_loop_aborts == 1 && sink->res.tool_loop_aborts == 0 &&
                      sink->res.completion_tokens < 2000,
                  "think loop abort mismatch: finish=", sink->res.finish_reason,
                  " nudges=", sink->res.think_nudges,
                  " think_aborts=", sink->res.think_loop_aborts,
                  " tool_aborts=", sink->res.tool_loop_aborts,
                  " comp=", sink->res.completion_tokens);
    }

    // 2. Periodic open <tool_call> loop: aborts via tool-loop-guard and emits 0 broken tool calls.
    {
        ScriptedBackend be(tok.size(), {think_end, call_begin}, {a_id, b_id});
        Engine::Options opts;
        opts.think_nudge = false;
        opts.tool_loop_guard = true;
        opts.tool_loop_policy = {256, 256, 64, 4, 32};
        Engine eng(be, tok, opts);
        GenerationRequest req;
        req.prompt = {ok_id};
        req.max_tokens = 5000;
        req.sampling.temperature = 0.0;
        req.parser.thinking = true;
        auto sink = std::make_shared<LoopSink>();
        eng.submit(std::move(req), sink);
        std::unique_lock<std::mutex> lk(sink->mu);
        FAF_CHECK(sink->cv.wait_for(lk, std::chrono::seconds(10), [&] { return sink->done; }),
                  "tool loop E2E timed out");
        FAF_CHECK(sink->res.finish_reason == "length" && sink->res.tool_loop_aborts == 1 &&
                      sink->res.think_loop_aborts == 0 && sink->tool_calls == 0 &&
                      sink->res.completion_tokens < 1000,
                  "tool loop abort mismatch: finish=", sink->res.finish_reason,
                  " tool_aborts=", sink->res.tool_loop_aborts,
                  " calls=", sink->tool_calls,
                  " comp=", sink->res.completion_tokens);
    }

    // 3. Non-periodic jittered <think> loop (ToolLoopGuard misses it, >=95% post-nudge window_rate catches it).
    {
        std::vector<int32_t> jittered;
        const std::vector<int32_t> base = {a_id, b_id, a_id, b_id, a_id, b_id, a_id, b_id, a_id, b_id,
                                           a_id, b_id, a_id, b_id, a_id, b_id};
        for (int blk = 0; blk < 120; ++blk) {
            jittered.insert(jittered.end(), base.begin(), base.end());
            jittered.push_back(blk % 2 == 0 ? a_id : ok_id);
        }
        // Extra distinct jitter so exact periodicity is broken across the whole sequence.
        for (size_t i = 0; i < jittered.size(); i += 170) jittered[i] = (i / 170 % 2 == 0) ? ok_id : b_id;
        ScriptedBackend be(tok.size(), jittered, {a_id, b_id});
        Engine::Options opts;
        opts.think_nudge = true;
        opts.think_nudge_policy.min_tokens = 128;
        opts.think_nudge_policy.window = 64;
        opts.think_nudge_policy.min_gap = 128;
        opts.think_nudge_policy.boundary_wait = 16;
        opts.think_loop_abort = true;
        // Set exact min_tokens very high so ONLY the >=95% post-nudge window_rate path can fire!
        opts.think_loop_policy = {4000, 1024, 64, 4, 32};
        Engine eng(be, tok, opts);
        GenerationRequest req;
        req.prompt = {ok_id};
        req.max_tokens = 5000;
        req.sampling.temperature = 0.0;
        req.parser.thinking = true;
        auto sink = std::make_shared<LoopSink>();
        eng.submit(std::move(req), sink);
        std::unique_lock<std::mutex> lk(sink->mu);
        FAF_CHECK(sink->cv.wait_for(lk, std::chrono::seconds(10), [&] { return sink->done; }),
                  "rate think loop E2E timed out");
        FAF_CHECK(sink->res.finish_reason == "length" && sink->res.think_nudges == 2 &&
                      sink->res.think_loop_aborts == 1 && sink->res.completion_tokens < 1500,
                  "rate think loop mismatch: finish=", sink->res.finish_reason,
                  " nudges=", sink->res.think_nudges,
                  " think_aborts=", sink->res.think_loop_aborts,
                  " comp=", sink->res.completion_tokens);
    }

    // 4. Recovery after nudge 2: model switches to fresh unique tokens and ends cleanly with NO abort.
    {
        std::vector<int32_t> seq;
        for (int i = 0; i < 340; ++i) seq.push_back((i % 2 == 0) ? a_id : b_id);
        // After nudge 2, emit diverse 8-grams by cycling printable ASCII vocab tokens, then close </think> on a newline.
        std::vector<int32_t> vocab_toks;
        for (int32_t t = 0; t < tok.size(); ++t) {
            if (t == think_end || t == call_begin || t == tok.id_of("<|im_end|>") || t == tok.id_of("<|endoftext|>"))
                continue;
            const std::string s = tok.decode({t});
            if (!s.empty() && s.find('<') == std::string::npos && (unsigned char)s[0] >= 32 &&
                (unsigned char)s[0] < 127)
                vocab_toks.push_back(t);
        }
        FAF_CHECK(vocab_toks.size() >= 16, "need enough normal ASCII vocab tokens for recovery test");
        for (int i = 0; i < 160; ++i) {
            const int v = (i * 7 + (i / 11) * 3 + (i / 31)) % (int)vocab_toks.size();
            seq.push_back(vocab_toks[(size_t)v]);
        }
        const auto nl_ids = tok.encode("\n");
        seq.insert(seq.end(), nl_ids.begin(), nl_ids.end());
        seq.push_back(think_end);
        seq.push_back(ok_id);
        seq.push_back(tok.id_of("<|im_end|>"));
        ScriptedBackend be(tok.size(), seq, {ok_id});
        Engine::Options opts;
        opts.think_nudge = true;
        opts.think_nudge_policy.min_tokens = 128;
        opts.think_nudge_policy.window = 64;
        opts.think_nudge_policy.min_gap = 128;
        opts.think_nudge_policy.boundary_wait = 16;
        opts.think_loop_abort = true;
        opts.think_loop_policy = {256, 256, 64, 4, 32};
        Engine eng(be, tok, opts);
        GenerationRequest req;
        req.prompt = {ok_id};
        req.max_tokens = 2000;
        req.sampling.temperature = 0.0;
        req.parser.thinking = true;
        auto sink = std::make_shared<LoopSink>();
        eng.submit(std::move(req), sink);
        std::unique_lock<std::mutex> lk(sink->mu);
        FAF_CHECK(sink->cv.wait_for(lk, std::chrono::seconds(10), [&] { return sink->done; }),
                  "recovery E2E timed out");
        FAF_CHECK(sink->res.finish_reason == "stop" && sink->res.think_nudges == 2 &&
                      sink->res.think_loop_aborts == 0,
                  "recovery test falsely aborted: finish=", sink->res.finish_reason,
                  " nudges=", sink->res.think_nudges,
                  " think_aborts=", sink->res.think_loop_aborts);
    }

    std::printf("test_think_nudge: Engine E2E loop-abort tests passed\n");
}

int main(int argc, char **argv) {
    test_paragraph_break_immediate();
    test_boundary_wait_non_ws();
    test_boundary_wait_single_newline();
    test_defer_horizontal_ws();
    test_defer_mid_utf8();
    test_nudge2_progression();
    test_tool_loop_guard();
    test_engine_loop_aborts();
    std::printf("test_think_nudge: ThinkWatch unit tests passed\n");
    if (argc > 1) test_bpe_roundtrip(argv[1]);
    return 0;
}
