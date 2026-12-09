// CPU-only replay of the decode loop's drafting on recorded agent turns: no GPU, no weights.
//
// A turn's answer is known (tools/make_suffix_replay_corpus.py cuts turns out of a git history), so a fake target
// can "generate" it: the replay backend's trunk rows pick the recorded next token, and its MTP head is a seeded
// model of a real one - right with a probability by draft step, confident mostly when right, and when wrong mostly
// continuing the copy the context suggests. Engine::run then does what it does in service (head drafts, suffix
// chains, verifies, rollbacks) and the backend counts the verify forwards by rows and the draft steps. A verify cost
// curve (a calibrated solo profile) turns the counts into the decode time a policy would take.
//
// For: comparing drafting policies on copy-with-edits turns, token-exact and in seconds. Every run also checks that
// the emitted tokens are the recorded answer (a draft never changes the output) and that a second pass repeats the
// first one's verify shapes (the policy is a function of the request alone).
// Not: a measurement. The head is a model and the costs are a table; the gfx1151 A/B decides.
//
// Usage: bench_suffix_replay <tokenizer.json> <corpus.jsonl> [--profile 35b|125b] [--head preset,k=v,...] [--seed N]
//            [--variant name:k=v,...]... [--kinds a,b] [--limit N] [--threads N] [--json out.json]
//            [--cases 1] [--trace <id substring>] [--clock decode|stream]
//   variant keys: suffix=on|off  max=<suffix-draft-max>  min=<suffix-min-match>  draft=<mtp-draft>
//   --head: a preset (weak | mid | strong) and / or fields, e.g. --head strong,follow=0.3
//   --cases 1: one line per turn as well; --trace: the decode forwards of the turns whose id holds the substring
//   --clock: what a turn's time is - decode (default): all its decode forwards; stream: those between its first and
//            its last streamed chunk, which is what a client times (tools/bench_agentic_tools.py: tok/s = completion
//            tokens over that time). A tool call's first chunk is its name, its last the arguments' close: the
//            forward that reaches the name is not in the time, its tokens are in the count.

#include "common/check.hpp"
#include "common/log.hpp"
#include "serve/engine.hpp"
#include "serve/json.hpp"
#include "serve/suffix_draft.hpp"
#include "serve/tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace strix;

uint64_t mix(uint64_t h) {
    h ^= h >> 33, h *= 0xff51afd7ed558ccdull, h ^= h >> 33, h *= 0xc4ceb9fe1a85ec53ull, h ^= h >> 33;
    return h;
}
// Uniform in [0, 1), a function of (seed, position, stream) alone: every policy meets the same head.
double unit(uint64_t seed, uint64_t pos, uint64_t stream) {
    return (double)(mix(mix(seed + 0x9E3779B97F4A7C15ull * pos) + stream) >> 11) * (1.0 / 9007199254740992.0);
}

// The head model. Step 0 is right with right_copy where the answer continues the copy its context suggests (the
// token after the newest earlier occurrence of the last three) or is call syntax (an output part that is not plain),
// and right_new elsewhere; later steps with chain_*.
// A wrong draft continues that copy with probability `follow` (the head expects the copy to go on where the trunk
// leaves it). A draft's margin passes the gate with sure_* (right / wrong, step 0 / later).
struct Head {
    double right_copy = 0.97, right_new = 0.82, chain_copy = 0.62, chain_new = 0.42, follow = 0.5;
    double sure_right0 = 0.97, sure_wrong0 = 0.50, sure_right = 0.75, sure_wrong = 0.35;
};

// Presets, set to the tokens per decode forward of the published suffix-off runs (docs/benchmarks/<version>/<model>/
// benchmark_agentic_e1_e11_suffix_off.json: completion_tokens / (completion_tokens - mtp_accepted)):
//   weak    Qwen4-35B-A3B up to 1.7.0: 2.4 on an edit call (E2), 2.7 on a file written out again (E5); the replay
//           gives 2.5 and 2.7.
//   strong  Qwen 3.8 Flash Next, and Qwen4-35B-A3B from 1.7.1: 7.1 on E2, 7.3 on E5, 2.9 on prose (E11), and few
//           wrong drafts that pass the margin (the gate stops the chain instead); the replay gives 6.4, 6.3 and 2.9.
//   mid     in between (what this bench took for the 125B before those runs were published).
bool head_preset(const std::string &name, Head &h) {
    if (name == "weak") h = Head{};
    else if (name == "mid") h = Head{0.97, 0.82, 0.90, 0.84, 0.5, 0.97, 0.50, 0.92, 0.45};
    else if (name == "strong") h = Head{0.99, 0.75, 0.99, 0.62, 0.5, 0.985, 0.25, 0.985, 0.25};
    else return false;
    return true;
}

struct Profile {
    std::vector<float> verify_ms;  // [rows]: the solo verify curve, 0 at rows = 0
    float draft_ms = 0;
    Head head;
    // Past the measured rows: the curve's mean slope, as MtpHardwareProfile::get_verify_cost (serve/mtp_calib.hpp).
    float cost(int64_t rows) const {
        const int64_t n = (int64_t)verify_ms.size();
        if (rows < n) return verify_ms[(size_t)rows];
        return verify_ms.back() + (float)(rows - (n - 1)) * (verify_ms.back() - verify_ms[1]) / (float)(n - 2);
    }
};

// The solo verify curves measured on gfx1151 at 1.7.0 (1f64e77; discussion #40's raw JSON: one verify of T rows under
// rocprofv3, wall clock, the first of three samples - they agree within 0.6% - for T = 1..12, the rows the server's
// own calibration covers) and a draft step's wall time (5c8d14f, hipEvent; the same discussion).
Profile profile_of(const std::string &name) {
    Profile p;
    if (name == "35b") {  // Qwen4-35B-A3B
        p.verify_ms = {0.0f, 15.26f, 18.06f, 21.17f, 24.18f, 27.30f, 32.47f, 35.36f, 37.79f, 39.20f, 41.17f, 43.21f, 45.08f};
        p.draft_ms = 0.73f;
    } else if (name == "125b") {  // Qwen 3.8 Flash Next
        p.verify_ms = {0.0f, 23.61f, 28.84f, 34.37f, 40.51f, 46.66f, 49.22f, 54.71f, 58.34f, 62.50f, 65.62f, 70.38f, 72.85f};
        p.draft_ms = 0.85f;
    } else {
        STRIX_FAIL("--profile ", name, ": expected 35b or 125b");
    }
    head_preset("strong", p.head);
    return p;
}

struct Case {
    std::string id, kind;
    std::vector<int32_t> prompt, answer, lookup;
    std::vector<char> syntax;  // [answer]: the token is call syntax (it starts in an output part that is not plain)
};

const json::Value &need(const json::Value &v, const char *key) {
    const json::Value *f = v.find(key);
    STRIX_CHECK(f != nullptr, "a corpus line has no \"", key, "\"");
    return *f;
}

std::vector<int32_t> encode_parts(const Tokenizer &tok, const json::Value &parts, const std::string &what,
                                  std::vector<char> *not_plain = nullptr) {
    std::string text;
    std::vector<std::pair<size_t, size_t>> plain;
    for (const json::Value &p : parts.as_array(what)) {
        const auto &pair = p.as_array(what);
        STRIX_CHECK(pair.size() == 2, what, ": expected [plain, text] pairs");
        const std::string &s = pair[1].as_string(what);
        if (pair[0].as_int(what) != 0 && !s.empty()) plain.emplace_back(text.size(), text.size() + s.size());
        text += s;
    }
    std::vector<int32_t> ids = tok.encode(text, plain);
    if (not_plain) {  // per token: it starts outside the plain parts
        size_t at = 0, r = 0;
        for (const int32_t id : ids) {
            while (r < plain.size() && plain[r].second <= at) ++r;
            not_plain->push_back(!(r < plain.size() && plain[r].first <= at));
            at += tok.token_bytes(id).size();
        }
    }
    return ids;
}

std::vector<Case> load(const Tokenizer &tok, const std::string &path, const std::vector<std::string> &kinds,
                       int64_t limit) {
    std::ifstream in(path);
    STRIX_CHECK(in.good(), "cannot read the corpus ", path);
    const int32_t im_end = tok.id_of("<|im_end|>");
    std::vector<Case> out;
    std::map<std::string, int64_t> taken;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        const json::Value v = json::Value::parse(line);
        Case c;
        c.id = need(v, "id").as_string("id"), c.kind = need(v, "kind").as_string("kind");
        if (!kinds.empty() && std::find(kinds.begin(), kinds.end(), c.kind) == kinds.end()) continue;
        if (limit > 0 && taken[c.kind] >= limit) continue;
        c.prompt = encode_parts(tok, need(v, "prompt"), "prompt");
        c.answer = encode_parts(tok, need(v, "output"), "output", &c.syntax);
        STRIX_CHECK(c.answer.size() >= 2 && c.answer.back() == im_end, c.id, ": the answer must end in <|im_end|>");
        if (const json::Value *lk = v.find("lookup")) {  // as serve/http_server.cpp collect_suffix_lookup_tokens
            for (const json::Value &t : lk->as_array("lookup")) {
                const auto stripped = strip_line_numbers(t.as_string("lookup"));
                if (!stripped) continue;
                if (!c.lookup.empty()) c.lookup.push_back(-1);
                const std::vector<int32_t> toks = tok.encode(*stripped, {{0, stripped->size()}});
                c.lookup.insert(c.lookup.end(), toks.begin(), toks.end());
            }
        }
        ++taken[c.kind];
        out.push_back(std::move(c));
    }
    return out;
}

constexpr int64_t kRowsMax = 32;

struct Counts {
    int64_t verifies[kRowsMax + 1] = {};  // decode forwards by rows (the last bucket: that many or more)
    int64_t draft_steps = 0;
    bool operator==(const Counts &o) const {
        return std::equal(verifies, verifies + kRowsMax + 1, o.verifies) && draft_steps == o.draft_steps;
    }
};

// One decode forward, for --trace: where it starts, its rows, the rows the engine kept (-1: all - not a verify), the
// draft steps that built it.
struct Forward {
    int64_t at = 0, rows = 0, kept = -1, drafts = 0;
};

class ReplayBackend : public LmBackend {
public:
    ReplayBackend(const Case &c, const Head &head, uint64_t seed, const Tokenizer &tok)
        : head_(head), seed_(seed), vocab_(tok.size()), prompt_n_((int64_t)c.prompt.size()), truth_(c.prompt),
          syntax_(c.prompt.size(), 0) {
        truth_.insert(truth_.end(), c.answer.begin(), c.answer.end());
        syntax_.insert(syntax_.end(), c.syntax.begin(), c.syntax.end());
        for (int b = 1; b <= kFill; ++b) fill_[b - 1] = tok.byte_token((uint8_t)b);
        // copy_[p]: the token after the newest earlier occurrence of truth_[p - 3, p), or -1.
        copy_.assign(truth_.size(), -1);
        std::unordered_map<uint64_t, int64_t> last;
        for (size_t p = 3; p < truth_.size(); ++p) {
            const uint64_t key = mix(mix(mix((uint64_t)truth_[p - 3]) + (uint64_t)truth_[p - 2]) + (uint64_t)truth_[p - 1]);
            const auto it = last.find(key);
            if (it != last.end()) copy_[p] = truth_[(size_t)it->second];
            last[key] = (int64_t)p;
        }
    }
    int64_t capacity() const override { return 1 << 22; }
    int64_t max_chunk() const override { return 4096; }
    int64_t logits_row() const override { return vocab_; }
    int64_t pos() const override { return (int64_t)ctx_.size(); }
    void reset() override { ctx_.clear(), good_ = 0, snaps_.clear(); }
    std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
        return forward(ids, (int64_t)(want_logits ? 1 : 0));
    }
    std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits) override {
        const int64_t at = run(ids);
        std::vector<float> out((size_t)(n_logits * vocab_), 0.0f);
        for (int64_t r = 0; r < n_logits; ++r) out[(size_t)(r * vocab_ + next(at + (int64_t)ids.size() - n_logits + r + 1))] = 8.0f;
        return out;
    }
    LogitRows forward_rows(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                           const LogitMasks *masks = nullptr) override {
        if (!cands || masks != nullptr) return LmBackend::forward_rows(ids, n_logits, cands, n_valid, masks);
        const int64_t at = run(ids);
        LogitRows l;  // each row: the recorded token far ahead of the fill
        l.rows = n_logits, l.row = vocab_, l.cands = Sampler::kCandidates;
        l.cand_v.resize((size_t)(l.rows * l.cands)), l.cand_id.resize(l.cand_v.size()), l.nan.assign((size_t)l.rows, 0);
        for (int64_t r = 0; r < n_logits; ++r) {
            const int32_t best = next(at + (int64_t)ids.size() - n_logits + r + 1);
            float *v = l.cand_v.data() + r * l.cands;
            int32_t *id = l.cand_id.data() + r * l.cands;
            v[0] = 8.0f, id[0] = best;
            for (int64_t i = 1, f = 0; i < l.cands; ++f) {
                if (fill_[f] != best) v[i] = -(float)i, id[i] = fill_[f], ++i;
            }
        }
        return l;
    }
    LogitRows forward_verify_rows(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                                  const LogitMasks *masks = nullptr) override {
        verify_at_ = (int64_t)ctx_.size();
        return forward_rows(ids, n_logits, cands, n_valid, masks);
    }
    void keep_verify() override { kept(forwards.empty() ? 0 : forwards.back().rows); }
    void drop_verify() override { cut(verify_at_), kept(0); }
    void keep_verify_prefix(const std::vector<int32_t> &, int64_t rows) override { cut(verify_at_ + rows), kept(rows); }

    bool has_mtp() const override { return true; }
    Top2 forward_mtp_top2(int32_t token_id, int64_t step, float) override {
        ++counts.draft_steps, ++drafts_;
        const int64_t at = (int64_t)ctx_.size() + step;  // token_id's position; the draft is the token after it
        if (step == 0) chain_good_ = good_ == (int64_t)ctx_.size();
        chain_good_ = chain_good_ && at < (int64_t)truth_.size() && truth_[(size_t)at] == token_id;
        const uint64_t p = (uint64_t)at + 1;
        Top2 t;
        bool right = false;
        t.best = fill_[kFill - 1];
        if (chain_good_ && p < truth_.size()) {
            const int32_t want = truth_[p], copy = copy_[p];
            const bool copying = copy == want, easy = copying || syntax_[p] != 0;
            right = unit(seed_, p, 2 * (uint64_t)step) < (step == 0 ? (easy ? head_.right_copy : head_.right_new)
                                                                    : (easy ? head_.chain_copy : head_.chain_new));
            if (right) t.best = want;
            else if (copy >= 0 && !copying && unit(seed_, p, 1001) < head_.follow) t.best = copy;
            else if (t.best == want) t.best = fill_[kFill - 2];
        }
        const bool sure = unit(seed_, p, 2 * (uint64_t)step + 1) <
                          (right ? (step == 0 ? head_.sure_right0 : head_.sure_right)
                                 : (step == 0 ? head_.sure_wrong0 : head_.sure_wrong));
        t.best_v = 8.0f, t.second_v = sure ? 4.0f : 7.5f, t.p_top1 = sure ? 0.98f : 0.6f;
        return t;
    }
    void save_snapshot(int slot) override { snaps_[slot] = {ctx_, good_}; }
    int64_t snapshot_pos(int slot) const override {
        const auto it = snaps_.find(slot);
        return it == snaps_.end() ? -1 : (int64_t)it->second.first.size();
    }
    bool can_restore_snapshot(int slot) const override { return snaps_.count(slot) != 0; }
    void restore_snapshot(int slot) override { ctx_ = snaps_.at(slot).first, good_ = snaps_.at(slot).second; }
    void export_snapshot(int, HostBuffer &, int64_t) override { STRIX_FAIL("ReplayBackend: no export"); }
    uint64_t snapshot_bytes(int, int64_t) const override { return 0; }
    void import_state(const HostBuffer &, int64_t, int64_t) override { STRIX_FAIL("ReplayBackend: no import"); }
    std::string state_fingerprint() const override { return "replay"; }
    std::string describe() const override { return "replay"; }

    Counts counts;
    std::vector<Forward> forwards;  // the decode forwards, in order

private:
    static constexpr int kFill = 24;  // > Sampler::kCandidates: a row's fill skips the recorded token
    // Feeds ids; returns the position of ids[0]. A decode forward (past the prompt) is counted by its rows.
    int64_t run(const std::vector<int32_t> &ids) {
        const int64_t at = (int64_t)ctx_.size();
        if (at >= prompt_n_) {
            ++counts.verifies[std::min<int64_t>((int64_t)ids.size(), kRowsMax)];
            forwards.push_back({at - prompt_n_, (int64_t)ids.size(), -1, drafts_});
        }
        drafts_ = 0;
        for (int32_t id : ids) {
            STRIX_CHECK(id >= 0 && id < vocab_, "ReplayBackend: id ", id, " outside the vocabulary");
            if (good_ == (int64_t)ctx_.size() && good_ < (int64_t)truth_.size() && truth_[(size_t)good_] == id) ++good_;
            ctx_.push_back(id);
        }
        return at;
    }
    void cut(int64_t n) { ctx_.resize((size_t)n), good_ = std::min(good_, n); }
    void kept(int64_t rows) {
        if (!forwards.empty()) forwards.back().kept = rows;
    }
    // The trunk's pick after the first n tokens of the context: the recorded one while the context is the record.
    int32_t next(int64_t n) const {
        return good_ >= n && n < (int64_t)truth_.size() ? truth_[(size_t)n] : fill_[kFill - 1];
    }

    Head head_;
    uint64_t seed_;
    int64_t vocab_, prompt_n_, good_ = 0, verify_at_ = 0, drafts_ = 0;
    bool chain_good_ = false;
    std::vector<int32_t> truth_, copy_, ctx_;
    std::vector<char> syntax_;  // [truth_]: call syntax (the answer's; 0 through the prompt)
    int32_t fill_[kFill];
    std::map<int, std::pair<std::vector<int32_t>, int64_t>> snaps_;
};

// Notes the decode forwards done when the turn's first and last chunks go out (a streamed response's deltas: text
// that is not empty, a tool call's name, pieces of its arguments).
class Sink : public GenerationSink {
public:
    explicit Sink(const std::vector<Forward> &forwards) : forwards_(forwards) {}
    void on_start() override {}
    void on_events(std::vector<OutputEvent> &events) override {
        for (const OutputEvent &e : events) {
            if (e.is_text() && e.text.empty()) continue;
            if (first < 0) first = (int64_t)forwards_.size();
            last = (int64_t)forwards_.size();
        }
    }
    void on_done(const GenerationResult &r) override { done.set_value(r); }
    bool cancelled() override { return false; }
    std::promise<GenerationResult> done;
    int64_t first = -1, last = -1;  // -1: no chunk

private:
    const std::vector<Forward> &forwards_;  // the backend's, appended on the thread that calls on_events
};

struct Variant {
    std::string name;
    std::vector<std::pair<std::string, std::string>> set;
};

Variant parse_variant(const std::string &s) {
    Variant v;
    const size_t colon = s.find(':');
    v.name = s.substr(0, colon);
    for (size_t at = colon == std::string::npos ? s.size() : colon + 1; at < s.size();) {
        const size_t end = std::min(s.find(',', at), s.size()), eq = s.find('=', at);
        STRIX_CHECK(eq != std::string::npos && eq < end, "--variant ", s, ": expected key=value");
        v.set.emplace_back(s.substr(at, eq - at), s.substr(eq + 1, end - eq - 1));
        at = end + 1;
    }
    return v;
}

Engine::Options options_of(const Variant &v, const Profile &p) {
    Engine::Options o;
    o.mtp_draft = 7, o.think_nudge = false;
    o.mtp_hw_profile.draft_step_ms = p.draft_ms;
    o.mtp_hw_profile.solo_verify_latencies = p.verify_ms;
    for (const auto &[k, val] : v.set) {
        if (k == "suffix") o.suffix_draft = val == "on";
        else if (k == "max") o.suffix_draft_max = std::atoll(val.c_str());
        else if (k == "min") o.suffix_min_match = std::atoi(val.c_str());
        else if (k == "draft") o.mtp_draft = std::atoll(val.c_str());
        else STRIX_FAIL("--variant ", v.name, ": unknown key ", k);
    }
    return o;
}

struct Outcome {
    int64_t tokens = 0, forwards = 0, rows = 0, suffix_rounds = 0, suffix_drafted = 0, suffix_accepted = 0;
    double ms = 0;  // by --clock
    int64_t first_chunk = 0, last_chunk = 0;  // decode forwards done at the turn's first / last streamed chunk
    std::vector<Forward> trace;  // --trace: the first pass's decode forwards
    void operator+=(const Outcome &o) {
        tokens += o.tokens, forwards += o.forwards, rows += o.rows, suffix_rounds += o.suffix_rounds;
        suffix_drafted += o.suffix_drafted, suffix_accepted += o.suffix_accepted, ms += o.ms;
    }
};

Outcome replay(const Tokenizer &tok, const Case &c, const Variant &v, const Profile &p, uint64_t seed, bool trace,
               bool stream_clock) {
    ReplayBackend be(c, p.head, seed, tok);
    const Engine::Options opts = options_of(v, p);
    Counts first;
    Outcome out;
    Engine engine(be, tok, opts);
    // Two passes on one slot (the second over the first one's session): the same request, the same verify shapes.
    for (int pass = 0; pass < 2; ++pass) {
        be.counts = Counts{}, be.forwards.clear();
        GenerationRequest req;
        req.prompt = c.prompt, req.suffix_lookup_tokens = c.lookup;
        req.max_tokens = (int64_t)c.answer.size() + 8;
        req.sampling.temperature = 0.0, req.sampling.top_k = 1, req.sampling.top_p = 1.0;
        req.parser.thinking = false, req.parser.stream_calls = true;  // a streamed chat request with thinking off
        req.capture_tokens = true;
        auto sink = std::make_shared<Sink>(be.forwards);
        std::future<GenerationResult> f = sink->done.get_future();
        engine.submit(req, sink);
        const GenerationResult res = f.get();
        STRIX_CHECK(res.error.empty(), c.id, " [", v.name, "]: ", res.error);
        // Emitted = the recorded answer (the closing <|im_end|> is sampled, never forwarded).
        const size_t want = c.prompt.size() + c.answer.size() - 1;
        STRIX_CHECK(res.completion_tokens == (int64_t)c.answer.size() && res.tokens.size() == want &&
                        std::equal(c.prompt.begin(), c.prompt.end(), res.tokens.begin()) &&
                        std::equal(c.answer.begin(), c.answer.end() - 1, res.tokens.begin() + (std::ptrdiff_t)c.prompt.size()),
                    c.id, " [", v.name, "]: the output is not the recorded answer (", res.completion_tokens, " of ",
                    c.answer.size(), " tokens, finish ", res.finish_reason, ")");
        if (pass == 0) {
            first = be.counts;
            out.tokens = res.completion_tokens;
            out.suffix_rounds = res.suffix_rounds, out.suffix_drafted = res.suffix_drafted_tokens;
            out.suffix_accepted = res.suffix_accepted_tokens;
            if (trace) out.trace = be.forwards;
            for (int64_t rows = 1; rows <= kRowsMax; ++rows) {
                out.forwards += first.verifies[rows], out.rows += first.verifies[rows] * rows;
                out.ms += (double)first.verifies[rows] * (double)p.cost(rows);
            }
            out.ms += (double)first.draft_steps * (double)p.draft_ms;
            out.first_chunk = std::max<int64_t>(sink->first, 0), out.last_chunk = std::max<int64_t>(sink->last, 0);
            if (stream_clock) {
                out.ms = 0;
                for (int64_t i = out.first_chunk; i < out.last_chunk; ++i) {
                    const Forward &fw = be.forwards[(size_t)i];
                    out.ms += (double)p.cost(std::min(fw.rows, kRowsMax)) + (double)fw.drafts * (double)p.draft_ms;
                }
            }
        } else {
            STRIX_CHECK(first == be.counts, c.id, " [", v.name, "]: the second pass verified in different shapes");
        }
    }
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    STRIX_CHECK(argc >= 3, "usage: bench_suffix_replay <tokenizer.json> <corpus.jsonl> [options] (see the file's head)");
    std::string profile_name = "35b", head_set, json_out, trace_id;
    bool per_case = false, stream_clock = false;
    std::vector<Variant> variants;
    std::vector<std::string> kinds;
    int64_t limit = 0;
    uint64_t seed = 1;
    int threads = 8;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        STRIX_CHECK(i + 1 < argc, a, ": expected a value");
        const std::string val = argv[++i];
        if (a == "--profile") profile_name = val;
        else if (a == "--head") head_set = val;
        else if (a == "--seed") seed = std::strtoull(val.c_str(), nullptr, 10);
        else if (a == "--variant") variants.push_back(parse_variant(val));
        else if (a == "--limit") limit = std::atoll(val.c_str());
        else if (a == "--threads") threads = std::max(1, std::atoi(val.c_str()));
        else if (a == "--json") json_out = val;
        else if (a == "--cases") per_case = val != "0";
        else if (a == "--trace") trace_id = val;
        else if (a == "--clock") {
            STRIX_CHECK(val == "decode" || val == "stream", "--clock ", val, ": expected decode or stream");
            stream_clock = val == "stream";
        }
        else if (a == "--kinds") {
            for (size_t at = 0; at < val.size();) {
                const size_t end = std::min(val.find(',', at), val.size());
                kinds.push_back(val.substr(at, end - at)), at = end + 1;
            }
        } else STRIX_FAIL("unknown option ", a);
    }
    if (variants.empty()) variants = {parse_variant("mtp:suffix=off"), parse_variant("suffix:suffix=on")};
    Profile profile = profile_of(profile_name);
    for (size_t at = 0; at < head_set.size();) {  // a preset's name, or field=value
        const size_t end = std::min(head_set.find(',', at), head_set.size()), eq = head_set.find('=', at);
        const std::string k = head_set.substr(at, std::min(eq, end) - at);
        at = end + 1;
        Head &h = profile.head;
        if (eq >= end) {
            STRIX_CHECK(head_preset(k, h), "--head: unknown preset ", k, " (weak, mid, strong)");
            continue;
        }
        double *f = k == "right_copy" ? &h.right_copy : k == "right_new" ? &h.right_new : k == "chain_copy" ? &h.chain_copy
                  : k == "chain_new" ? &h.chain_new : k == "follow" ? &h.follow : k == "sure_right0" ? &h.sure_right0
                  : k == "sure_wrong0" ? &h.sure_wrong0 : k == "sure_right" ? &h.sure_right
                  : k == "sure_wrong" ? &h.sure_wrong : nullptr;
        STRIX_CHECK(f != nullptr, "--head: unknown key ", k);
        *f = std::atof(head_set.substr(eq + 1, end - eq - 1).c_str());
    }

    set_log_level(LogLevel::Warning);  // no request blocks: thousands of them
    const Tokenizer tok(argv[1]);
    const std::vector<Case> cases = load(tok, argv[2], kinds, limit);
    STRIX_CHECK(!cases.empty(), "no turns in ", argv[2]);

    // [variant][case], cases shared out over the threads.
    std::vector<std::vector<Outcome>> got(variants.size(), std::vector<Outcome>(cases.size()));
    std::atomic<size_t> next{0};
    std::vector<std::string> errors(cases.size() * variants.size());
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            for (size_t job; (job = next.fetch_add(1)) < cases.size() * variants.size();) {
                const size_t vi = job % variants.size(), ci = job / variants.size();
                try {
                    const bool trace = !trace_id.empty() && cases[ci].id.find(trace_id) != std::string::npos;
                    got[vi][ci] = replay(tok, cases[ci], variants[vi], profile, seed, trace, stream_clock);
                } catch (const std::exception &e) {
                    errors[job] = e.what();
                }
            }
        });
    }
    for (std::thread &t : pool) t.join();
    for (const std::string &e : errors) STRIX_CHECK(e.empty(), e);

    // --trace: per forward, "+<answer position> <rows>r <drafts>d kept <rows kept>", then the forward's tokens (the
    // first is the one sampled before it; "|" where the kept rows end).
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        for (size_t vi = 0; vi < variants.size(); ++vi) {
            const Outcome &o = got[vi][ci];
            if (o.trace.empty()) continue;
            const Case &c = cases[ci];
            std::printf("trace %s [%s]: %lld tokens, %lld forwards, %.1f ms; the first chunk after forward %lld, the "
                        "last after %lld\n",
                        c.id.c_str(), variants[vi].name.c_str(), (long long)o.tokens, (long long)o.forwards, o.ms,
                        (long long)o.first_chunk, (long long)o.last_chunk);
            for (const Forward &f : o.trace) {
                std::string text;
                for (int64_t r = 0; r < f.rows; ++r) {
                    const int64_t q = f.at + r;  // the forward's row r holds answer token q (a rejected draft: not it)
                    if (r == f.kept) text += " |";
                    std::string b = q < (int64_t)c.answer.size() && (f.kept < 0 || r < f.kept)
                                        ? tok.token_bytes(c.answer[(size_t)q]) : std::string("?");
                    for (size_t i = 0; i < b.size(); ++i) {
                        if (b[i] == '\n') b.replace(i, 1, "\\n"), ++i;
                    }
                    text += " [" + b + "]";
                }
                std::printf("  +%-5lld %2lldr %lldd kept %2lld %s\n", (long long)f.at, (long long)f.rows, (long long)f.drafts,
                            (long long)(f.kept < 0 ? f.rows : f.kept), text.c_str());
            }
        }
    }
    if (per_case) {
        std::printf("%-40s %-8s %6s", "turn", "kind", "tokens");
        for (const Variant &v : variants) std::printf(" %14s", v.name.c_str());
        std::printf("   (tok/s, forwards)\n");
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            std::printf("%-40s %-8s %6lld", cases[ci].id.c_str(), cases[ci].kind.c_str(), (long long)got[0][ci].tokens);
            for (size_t vi = 0; vi < variants.size(); ++vi)
                std::printf(" %9.1f %4lld", 1000.0 * (double)got[vi][ci].tokens / std::max(got[vi][ci].ms, 1e-3),
                            (long long)got[vi][ci].forwards);  // --clock stream: one chunk is no time, as for a client
            std::printf("\n");
        }
    }

    std::vector<std::string> order;
    for (const Case &c : cases) {
        if (std::find(order.begin(), order.end(), c.kind) == order.end()) order.push_back(c.kind);
    }
    order.push_back("all");
    const Head &h = profile.head;
    std::printf("profile %s (verify %.1f ms + %.2f a row, draft %.2f ms), seed %llu, head: step 0 right %.2f copy / "
                "%.2f new, chain %.2f / %.2f, follow %.2f\n",
                profile_name.c_str(), profile.cost(1), profile.cost(2) - profile.cost(1), profile.draft_ms,
                (unsigned long long)seed, h.right_copy, h.right_new, h.chain_copy, h.chain_new, h.follow);
    std::printf("%-8s %5s %8s  %-22s %8s %8s %7s %8s %8s\n", "kind", "turns", "tokens", "variant", "tok/s", "vs first",
                "tok/vfy", "suffix%", "accept%");
    json::Value report = json::Value::array();
    for (const std::string &kind : order) {
        double base = 0;
        for (size_t vi = 0; vi < variants.size(); ++vi) {
            Outcome sum;
            int64_t turns = 0;
            for (size_t ci = 0; ci < cases.size(); ++ci) {
                if (kind == "all" || cases[ci].kind == kind) sum += got[vi][ci], ++turns;
            }
            const double tps = 1000.0 * (double)sum.tokens / std::max(sum.ms, 1e-3);
            if (vi == 0) base = tps;
            char head_cols[64] = "", delta[32] = "-", acc[32] = "-";
            if (vi == 0) std::snprintf(head_cols, sizeof head_cols, "%-8s %5lld %8lld", kind.c_str(), (long long)turns, (long long)sum.tokens);
            else std::snprintf(delta, sizeof delta, "%+.1f%%", 100.0 * (tps / base - 1.0));
            if (sum.suffix_drafted > 0) std::snprintf(acc, sizeof acc, "%.1f", 100.0 * (double)sum.suffix_accepted / (double)sum.suffix_drafted);
            std::printf("%-23s  %-22s %8.1f %8s %7.2f %8.1f %8s\n", head_cols, variants[vi].name.c_str(), tps, delta,
                        (double)sum.tokens / (double)sum.forwards, 100.0 * (double)sum.suffix_accepted / (double)sum.tokens, acc);
            json::Value row = json::Value::object();
            row.set("kind", json::Value::string(kind)), row.set("variant", json::Value::string(variants[vi].name));
            row.set("turns", json::Value::integer(turns)), row.set("tokens", json::Value::integer(sum.tokens));
            row.set("ms", json::Value::number(sum.ms)), row.set("forwards", json::Value::integer(sum.forwards));
            row.set("rows", json::Value::integer(sum.rows)), row.set("suffix_rounds", json::Value::integer(sum.suffix_rounds));
            row.set("suffix_drafted", json::Value::integer(sum.suffix_drafted));
            row.set("suffix_accepted", json::Value::integer(sum.suffix_accepted));
            report.push(std::move(row));
        }
    }
    if (!json_out.empty()) std::ofstream(json_out) << report.dump() << "\n";
    return 0;
}
