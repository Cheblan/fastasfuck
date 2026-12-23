// End-to-end check of suffix drafting through Engine's real decode loop, host only (no GPU): a deterministic fake
// target that copies earlier spans of its context (and leaves them at deterministic points), with a fake MTP head
// that is right most of the time. Greedy output must be the same token for token with suffix drafting on and off,
// and suffix rounds must replace forwards. A second target writes a scripted unified diff of a file in the prompt:
// every line starts with a mark of its own, so the chains there are source lines under a line prefix. A third writes a
// scripted tool call after an earlier one, with a head that is always right: short repeats must not take its rounds.
// A fourth rewrites a file with a head that is wrong only inside the edits: the copied runs must stay drafted.
//
// Usage: test_suffix_engine <tokenizer.json>   (any Qwen tokenizer.json: <think>, </think>, <tool_call>, <|im_end|>)

#include "common/check.hpp"
#include "serve/engine.hpp"
#include "serve/tokenizer.hpp"
#include "tools/test_support.hpp"

#include <algorithm>
#include <cstdio>
#include <future>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace faf;

uint64_t mix(uint64_t h) {
    h ^= h >> 33, h *= 0xff51afd7ed558ccdull, h ^= h >> 33, h *= 0xc4ceb9fe1a85ec53ull, h ^= h >> 33;
    return h;
}

constexpr int32_t kPool0 = 1000, kPoolN = 1000;  // the fake model's own tokens: plain vocab ids

// The fake target's next token after ctx: continue the newest earlier occurrence of ctx's longest suffix (1..12
// tokens - it re-syncs to the text it copies right after leaving it), except where the context hash says diverge
// (about 1 in 6); no earlier occurrence: a hashed pool token.
int32_t target_next(const std::vector<int32_t> &ctx) {
    const int64_t n = (int64_t)ctx.size();
    uint64_t h = 0;
    for (int64_t i = std::max<int64_t>(0, n - 4); i < n; ++i) h = mix(h ^ (uint64_t)ctx[(size_t)i]);
    int64_t best_len = 0, best_next = -1;
    for (int64_t p = n - 2; p >= 0 && best_len < 12; --p) {
        int64_t len = 0;
        while (len < 12 && p - len >= 0 && ctx[(size_t)(p - len)] == ctx[(size_t)(n - 1 - len)]) ++len;
        if (len >= 1 && len > best_len) best_len = len, best_next = p + 1;
    }
    if (best_next >= 0 && mix(h + (uint64_t)n) % 6 != 0) return ctx[(size_t)best_next];  // diverge: by position
    return kPool0 + (int32_t)(mix(h + 17) % kPoolN);
}

class FakeBackend : public test_support::StubLmBackend {
public:
    // script: the whole session (prompt + answer) the target writes out, token for token; empty: the copying target.
    // exact_head: the head is wrong only at the session positions in head_misses.
    explicit FakeBackend(int64_t vocab, std::vector<int32_t> script = {}, bool exact_head = false,
                         std::set<size_t> head_misses = {})
        : vocab_(vocab), script_(std::move(script)), exact_head_(exact_head), head_misses_(std::move(head_misses)) {}
    int64_t capacity() const override { return 1 << 16; }
    int64_t logits_row() const override { return vocab_; }
    int64_t pos() const override { return (int64_t)ctx_.size(); }
    void reset() override { ctx_.clear(), snaps_.clear(); }
    std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
        return forward(ids, (int64_t)(want_logits ? 1 : 0));
    }
    std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits) override {
        ++forwards;
        std::vector<float> out((size_t)(n_logits * vocab_), 0.0f);
        for (size_t i = 0; i < ids.size(); ++i) {
            FAF_CHECK(ids[i] >= 0 && ids[i] < vocab_, "FakeBackend: id ", ids[i], " outside the vocabulary");
            ctx_.push_back(ids[i]);
            const int64_t row = (int64_t)i - ((int64_t)ids.size() - n_logits);
            if (row >= 0) put(out.data() + row * vocab_, next(ctx_));
        }
        return out;
    }
    bool has_mtp() const override { return true; }
    // The head: the target's next token on the draft chain, wrong where the chain's hash says so (about 1 in 4).
    std::vector<float> forward_mtp(int32_t token_id, int64_t step) override {
        if (step == 0) chain_ = ctx_;
        chain_.push_back(token_id);
        int32_t t = next(chain_);
        if (exact_head_ ? head_misses_.count(chain_.size()) != 0
                        : mix((uint64_t)chain_.size() * 31 + (uint64_t)t) % 4 == 0)
            t = kPool0 + (int32_t)((uint32_t)(t + 7) % kPoolN);
        std::vector<float> row((size_t)vocab_, 0.0f);
        put(row.data(), t);
        return row;
    }
    void save_snapshot(int slot) override { snaps_[slot] = ctx_; }
    int64_t snapshot_pos(int slot) const override {
        auto it = snaps_.find(slot);
        return it == snaps_.end() ? -1 : (int64_t)it->second.size();
    }
    bool can_restore_snapshot(int slot) const override { return snaps_.count(slot) != 0; }
    void restore_snapshot(int slot) override { ctx_ = snaps_.at(slot); }
    void export_snapshot(int, HostBuffer &, int64_t) override { FAF_FAIL("FakeBackend: no export"); }
    void import_state(const HostBuffer &, int64_t, int64_t) override { FAF_FAIL("FakeBackend: no import"); }
    std::string state_fingerprint() const override { return "fake"; }
    std::string describe() const override { return "fake copy model"; }

    int64_t forwards = 0;

private:
    static void put(float *row, int32_t best) {
        row[best] = 8.0f;
        row[kPool0 + (best + 1 - kPool0 + kPoolN) % kPoolN] = 5.0f;  // margin 3: past the MTP margin gate
    }
    // The target's next token after ctx (scripted: the script's, while ctx is the script so far).
    int32_t next(const std::vector<int32_t> &ctx) const {
        if (script_.empty()) return target_next(ctx);
        return ctx.size() < script_.size() && std::equal(ctx.begin(), ctx.end(), script_.begin()) ? script_[ctx.size()]
                                                                                                  : kPool0;
    }
    int64_t vocab_;
    std::vector<int32_t> script_;
    bool exact_head_;
    std::set<size_t> head_misses_;
    std::vector<int32_t> ctx_, chain_;
    std::map<int, std::vector<int32_t>> snaps_;
};

class Sink : public GenerationSink {
public:
    void on_start() override {}
    void on_events(std::vector<OutputEvent> &events) override {
        for (const OutputEvent &e : events) text += std::to_string((int)e.kind) + ":" + e.text + "|";
    }
    void on_done(const GenerationResult &r) override { done.set_value(r); }
    bool cancelled() override { return false; }
    std::promise<GenerationResult> done;
    std::string text;  // every event, in order
};

struct Run {
    std::vector<int32_t> tokens;
    std::string text;
    GenerationResult res;
    int64_t forwards = 0;
};

Run generate(const Tokenizer &tok, bool suffix, const std::vector<int32_t> &prompt, int64_t max_tokens,
             const std::vector<int32_t> &script = {}, bool exact_head = false,
             const std::set<size_t> &head_misses = {}) {
    FakeBackend be(tok.size(), script, exact_head, head_misses);
    Engine::Options o;
    o.mtp_draft = 7;
    o.suffix_draft = suffix;
    o.suffix_draft_max = 10;
    o.think_nudge = false;
    // The auto gate prices rounds by wall clock, and these forwards take none: the back-off needs the cost table.
    if (!head_misses.empty()) o.mtp_lut_mode = Engine::Options::MtpLutMode::Static;
    Run out;
    {
        Engine engine(be, tok, o);
        GenerationRequest req;
        req.prompt = prompt;
        req.max_tokens = max_tokens;
        req.sampling.temperature = 0.0, req.sampling.top_k = 1, req.sampling.top_p = 1.0;
        req.parser.thinking = script.empty();  // the scripted answer is plain content
        req.capture_tokens = true;
        auto sink = std::make_shared<Sink>();
        std::future<GenerationResult> f = sink->done.get_future();
        engine.submit(req, sink);
        out.res = f.get();
        out.text = sink->text;
    }
    FAF_CHECK(out.res.error.empty(), "generate: ", out.res.error);
    out.tokens = out.res.tokens;
    out.forwards = be.forwards;
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    FAF_CHECK(argc == 2, "usage: test_suffix_engine <tokenizer.json>");
    const Tokenizer tok(argv[1]);
    // A prompt holding a "file" (pool tokens) twice with edits between: what the fake model copies from.
    std::vector<int32_t> prompt = tok.encode("<|im_start|>user\nRewrite this file:\n");
    std::vector<int32_t> file;
    for (int i = 0; i < 600; ++i) file.push_back(kPool0 + (int32_t)(mix(i * 7919ull) % kPoolN));
    prompt.insert(prompt.end(), file.begin(), file.end());
    const std::vector<int32_t> tail = tok.encode("<|im_end|>\n<|im_start|>assistant\n");
    prompt.insert(prompt.end(), tail.begin(), tail.end());
    prompt.insert(prompt.end(), file.begin(), file.begin() + 8);  // the answer has started copying

    const int64_t max_tokens = 1500;
    const Run off = generate(tok, false, prompt, max_tokens);
    const Run on = generate(tok, true, prompt, max_tokens);
    FAF_CHECK(off.res.completion_tokens == max_tokens && on.res.completion_tokens == max_tokens,
                "both runs generate max_tokens (", off.res.completion_tokens, ", ", on.res.completion_tokens, ")");
    // The session's tokens (res.tokens = what was forwarded): the same up to the shorter one - the last emitted token
    // is forwarded only when it came as an accepted draft - and covering every emitted token but at most the last.
    const size_t common = std::min(off.tokens.size(), on.tokens.size());
    FAF_CHECK(common + 1 >= prompt.size() + (size_t)max_tokens &&
                    std::equal(off.tokens.begin(), off.tokens.begin() + (std::ptrdiff_t)common, on.tokens.begin()),
                "suffix drafting changed the greedy output (tokens)");
    FAF_CHECK(off.text == on.text && !on.text.empty(), "suffix drafting changed the greedy output (events)");
    FAF_CHECK(off.res.suffix_rounds == 0 && on.res.suffix_rounds > 0, "suffix rounds: off ", off.res.suffix_rounds,
                ", on ", on.res.suffix_rounds);
    std::printf("greedy output identical (%zu tokens)\n", on.tokens.size());
    std::printf("suffix off: %lld decode forwards, %lld/%lld drafts accepted\n", (long long)off.res.decode_forwards,
                (long long)off.res.mtp_accepted_tokens, (long long)off.res.mtp_drafted_tokens);
    std::printf("suffix on:  %lld decode forwards, %lld/%lld drafts accepted, %lld suffix rounds (%lld/%lld)\n",
                (long long)on.res.decode_forwards, (long long)on.res.mtp_accepted_tokens,
                (long long)on.res.mtp_drafted_tokens, (long long)on.res.suffix_rounds,
                (long long)on.res.suffix_accepted_tokens, (long long)on.res.suffix_drafted_tokens);
    FAF_CHECK(on.res.decode_forwards < off.res.decode_forwards, "suffix drafting saves forwards");
    FAF_CHECK(on.res.suffix_accepted_tokens < on.res.suffix_drafted_tokens, "rejected suffix drafts were exercised");

    // A unified diff of a file in the prompt: context lines (' ' + the line), and every seventh line removed and
    // written again with a change ('-' + the line, '+' + the changed line).
    std::string source, diff = "--- a/demo.cpp\n+++ b/demo.cpp\n@@ -1,60 +1,60 @@\n";
    for (int i = 0; i < 60; ++i) {
        const std::string n = std::to_string(i * 37 % 101);
        const std::string line = "    result_" + n + " = combine(left_" + n + ", right_" + n + ") + offset_" + n + ";\n";
        source += line;
        if (i % 7 == 3) diff += "-" + line + "+" + line.substr(0, line.size() - 2) + " * scale;\n";
        else diff += " " + line;
    }
    const std::vector<int32_t> d_prompt =
        tok.encode("<|im_start|>user\nPatch this file:\n" + source + "<|im_end|>\n<|im_start|>assistant\n");
    std::vector<int32_t> script = d_prompt, d_answer = tok.encode(diff + "<|im_end|>");
    script.insert(script.end(), d_answer.begin(), d_answer.end());
    const int64_t d_max = (int64_t)d_answer.size() + 8;
    const Run d_off = generate(tok, false, d_prompt, d_max, script);
    const Run d_on = generate(tok, true, d_prompt, d_max, script);
    FAF_CHECK(d_off.res.finish_reason == "stop" && d_on.res.finish_reason == "stop" &&
                    d_off.res.completion_tokens == (int64_t)d_answer.size() &&
                    d_on.res.completion_tokens == (int64_t)d_answer.size(),
                "diff: both runs write the whole answer (", d_off.res.completion_tokens, ", ", d_on.res.completion_tokens,
                " of ", d_answer.size(), " tokens)");
    const size_t d_common = std::min(d_off.tokens.size(), d_on.tokens.size());
    FAF_CHECK(d_common + 1 >= script.size() - 1 &&
                    std::equal(d_off.tokens.begin(), d_off.tokens.begin() + (std::ptrdiff_t)d_common, d_on.tokens.begin()) &&
                    std::equal(d_on.tokens.begin(), d_on.tokens.begin() + (std::ptrdiff_t)d_common, script.begin()),
                "diff: suffix drafting changed the greedy output (tokens)");
    FAF_CHECK(d_off.text == d_on.text && !d_on.text.empty(), "diff: suffix drafting changed the greedy output (events)");
    std::printf("diff: output identical (%lld tokens); decode forwards %lld -> %lld, %lld suffix rounds (%lld/%lld), "
                "%lld under a line prefix\n",
                (long long)d_on.res.completion_tokens, (long long)d_off.res.decode_forwards,
                (long long)d_on.res.decode_forwards, (long long)d_on.res.suffix_rounds,
                (long long)d_on.res.suffix_accepted_tokens, (long long)d_on.res.suffix_drafted_tokens,
                (long long)d_on.res.suffix_line_rounds);
    FAF_CHECK(d_on.res.suffix_line_rounds >= 20, "diff: chains under a line prefix (", d_on.res.suffix_line_rounds, ")");
    FAF_CHECK(d_on.res.decode_forwards < d_off.res.decode_forwards, "diff: suffix drafting saves forwards");

    // A tool call after an earlier one on the same file: it repeats the earlier call's start and a line of the file,
    // a few tokens each time, and leaves both. A head that is always right writes 8 tokens a forward there; a chain
    // of such a repeat promises less (SuffixAcceptance's priors), so it must not take the head's round.
    const std::string path = "<parameter=filePath>\nsrc/demo.cpp\n</parameter>\n";
    const std::string old_line = "    result_74 = combine(left_74, right_74) + offset_74;\n";
    const std::vector<int32_t> c_prompt = tok.encode(
        "<|im_start|>user\nScale result_74 in src/demo.cpp.<|im_end|>\n<|im_start|>assistant\n<tool_call>\n"
        "<function=read_file>\n" + path + "</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n" +
        source + "</tool_response><|im_end|>\n<|im_start|>assistant\n");
    std::vector<int32_t> c_script = c_prompt;
    const std::vector<int32_t> c_answer = tok.encode(
        "<tool_call>\n<function=edit>\n" + path + "<parameter=oldString>\n" + old_line + "</parameter>\n"
        "<parameter=newString>\n" + old_line.substr(0, old_line.size() - 2) + " * scale;\n</parameter>\n</function>\n"
        "</tool_call><|im_end|>");
    c_script.insert(c_script.end(), c_answer.begin(), c_answer.end());
    const int64_t c_max = (int64_t)c_answer.size() + 8;
    const Run c_off = generate(tok, false, c_prompt, c_max, c_script, true);
    const Run c_on = generate(tok, true, c_prompt, c_max, c_script, true);
    FAF_CHECK(c_off.res.finish_reason == "tool_calls" && c_on.res.finish_reason == "tool_calls" &&
                    c_off.res.completion_tokens == (int64_t)c_answer.size() &&
                    c_on.res.completion_tokens == (int64_t)c_answer.size(),
                "call: both runs write the whole call (", c_off.res.completion_tokens, ", ", c_on.res.completion_tokens,
                " of ", c_answer.size(), " tokens)");
    const size_t c_common = std::min(c_off.tokens.size(), c_on.tokens.size());
    FAF_CHECK(c_common + 1 >= c_script.size() - 1 &&
                    std::equal(c_on.tokens.begin(), c_on.tokens.begin() + (std::ptrdiff_t)c_common, c_script.begin()) &&
                    std::equal(c_off.tokens.begin(), c_off.tokens.begin() + (std::ptrdiff_t)c_common, c_script.begin()) &&
                    c_off.text == c_on.text && !c_on.text.empty(),
                "call: suffix drafting changed the greedy output");
    std::printf("call: output identical (%lld tokens); decode forwards %lld -> %lld, %lld suffix rounds\n",
                (long long)c_on.res.completion_tokens, (long long)c_off.res.decode_forwards,
                (long long)c_on.res.decode_forwards, (long long)c_on.res.suffix_rounds);
    FAF_CHECK(c_on.res.decode_forwards <= c_off.res.decode_forwards,
                "call: short repeats took rounds from a head that is always right (", c_off.res.decode_forwards, " -> ",
                c_on.res.decode_forwards, " forwards, ", c_on.res.suffix_rounds, " suffix rounds)");

    // A rewrite: 40 new tokens, which the head misses, before every 200 copied ones, which it gets right. The misses
    // turn drafting off but for a probe now and then. In a copied run the probe's draft agrees with the copy, so it
    // becomes a suffix round: the back-off must count that hit, or drafting stays off to the end of the run.
    std::vector<int32_t> w_prompt = tok.encode("<|im_start|>user\nRewrite this file:\n");
    w_prompt.insert(w_prompt.end(), file.begin(), file.end());
    w_prompt.insert(w_prompt.end(), tail.begin(), tail.end());
    std::vector<int32_t> w_script = w_prompt;
    std::set<size_t> w_misses;
    for (size_t i = 0; i < file.size(); ++i) {
        if (i % 200 == 0)
            for (int e = 0; e < 40; ++e) {
                w_misses.insert(w_script.size());
                w_script.push_back(kPool0 + kPoolN + (int32_t)(mix(i * 64 + (uint64_t)e) % kPoolN));
            }
        w_script.push_back(file[i]);
    }
    const int64_t w_answer = (int64_t)(w_script.size() - w_prompt.size());
    const Run w_off = generate(tok, false, w_prompt, w_answer, w_script, true, w_misses);
    const Run w_on = generate(tok, true, w_prompt, w_answer, w_script, true, w_misses);
    const size_t w_common = std::min(w_off.tokens.size(), w_on.tokens.size());
    FAF_CHECK(w_common + 1 >= w_script.size() &&
                    std::equal(w_on.tokens.begin(), w_on.tokens.begin() + (std::ptrdiff_t)w_common, w_script.begin()) &&
                    std::equal(w_off.tokens.begin(), w_off.tokens.begin() + (std::ptrdiff_t)w_common, w_script.begin()) &&
                    w_off.text == w_on.text && !w_on.text.empty(),
                "rewrite: suffix drafting changed the greedy output");
    std::printf("rewrite: output identical (%lld tokens); decode forwards %lld -> %lld, %lld suffix rounds\n",
                (long long)w_on.res.completion_tokens, (long long)w_off.res.decode_forwards,
                (long long)w_on.res.decode_forwards, (long long)w_on.res.suffix_rounds);
    // 120 forwards for the new tokens and about 20 for each copied run at full length, plus the wait for a probe.
    FAF_CHECK(w_on.res.decode_forwards < 120 + 3 * 80, "rewrite: the back-off stopped drafting copied runs (",
                w_on.res.decode_forwards, " forwards for ", w_answer, " tokens)");
    std::printf("test_suffix_engine: all tests passed\n");
    return 0;
}
