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
// Usage: bench_suffix_replay <tokenizer.json> <corpus.jsonl> [--profile 35b|125b] [--head k=v,...] [--seed N]
//            [--variant name:k=v,...]... [--kinds a,b] [--limit N] [--threads N] [--json out.json]
//   variant keys: suffix=on|off  max=<suffix-draft-max>  min=<suffix-min-match>  draft=<mtp-draft>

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
// token after the newest earlier occurrence of the last three) and right_new elsewhere; later steps with chain_*.
// A wrong draft continues that copy with probability `follow` (the head expects the copy to go on where the trunk
// leaves it). A draft's margin passes the gate with sure_* (right / wrong, step 0 / later).
struct Head {
    double right_copy = 0.97, right_new = 0.82, chain_copy = 0.62, chain_new = 0.42, follow = 0.5;
    double sure_right0 = 0.97, sure_wrong0 = 0.50, sure_right = 0.75, sure_wrong = 0.35;
};

struct Profile {
    std::vector<float> verify_ms;  // [rows]: the solo verify curve, 0 at rows = 0
    float draft_ms = 0;
    Head head;
    float cost(int64_t rows) const {
        const int64_t n = (int64_t)verify_ms.size();
        if (rows < n) return verify_ms[(size_t)rows];
        return verify_ms.back() + (float)(rows - (n - 1)) * (verify_ms.back() - verify_ms[1]) / (float)(n - 2);
    }
};

Profile profile_of(const std::string &name) {
    Profile p;
    if (name == "35b") {
        // Qwen4-35B-A3B: a bare verify 14.9 ms (README), 56.1 ms at 12 rows (runtime/qwen4moe.hpp's sweep) - a line
        // through both; a 2-stage draft step ~0.9 ms (docs/CONFIGURATION.md section 6).
        p.verify_ms.push_back(0.0f);
        for (int rows = 1; rows <= 12; ++rows) p.verify_ms.push_back(14.9f + 3.745f * (float)(rows - 1));
        p.draft_ms = 0.9f;
    } else if (name == "125b") {
        // Qwen 3.8 Flash Next: serve/engine.cpp kVerifyLatencyMs; draft step 0.88 ms (docs/CONFIGURATION.md 5.1).
        p.verify_ms = {0.0f, 26.28f, 31.30f, 35.91f, 40.70f, 45.87f, 47.06f, 51.30f, 55.34f};
        p.draft_ms = 0.88f;
        p.head.chain_copy = 0.90, p.head.chain_new = 0.84, p.head.sure_right = 0.92, p.head.sure_wrong = 0.45;
    } else {
        STRIX_FAIL("--profile ", name, ": expected 35b or 125b");
    }
    return p;
}

struct Case {
    std::string id, kind;
    std::vector<int32_t> prompt, answer, lookup;
};

const json::Value &need(const json::Value &v, const char *key) {
    const json::Value *f = v.find(key);
    STRIX_CHECK(f != nullptr, "a corpus line has no \"", key, "\"");
    return *f;
}

std::vector<int32_t> encode_parts(const Tokenizer &tok, const json::Value &parts, const std::string &what) {
    std::string text;
    std::vector<std::pair<size_t, size_t>> plain;
    for (const json::Value &p : parts.as_array(what)) {
        const auto &pair = p.as_array(what);
        STRIX_CHECK(pair.size() == 2, what, ": expected [plain, text] pairs");
        const std::string &s = pair[1].as_string(what);
        if (pair[0].as_int(what) != 0 && !s.empty()) plain.emplace_back(text.size(), text.size() + s.size());
        text += s;
    }
    return tok.encode(text, plain);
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
        c.answer = encode_parts(tok, need(v, "output"), "output");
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

class ReplayBackend : public LmBackend {
public:
    ReplayBackend(const Case &c, const Head &head, uint64_t seed, const Tokenizer &tok)
        : head_(head), seed_(seed), vocab_(tok.size()), prompt_n_((int64_t)c.prompt.size()), truth_(c.prompt) {
        truth_.insert(truth_.end(), c.answer.begin(), c.answer.end());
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
    void keep_verify() override {}
    void drop_verify() override { cut(verify_at_); }
    void keep_verify_prefix(const std::vector<int32_t> &, int64_t rows) override { cut(verify_at_ + rows); }

    bool has_mtp() const override { return true; }
    Top2 forward_mtp_top2(int32_t token_id, int64_t step, float) override {
        ++counts.draft_steps;
        const int64_t at = (int64_t)ctx_.size() + step;  // token_id's position; the draft is the token after it
        if (step == 0) chain_good_ = good_ == (int64_t)ctx_.size();
        chain_good_ = chain_good_ && at < (int64_t)truth_.size() && truth_[(size_t)at] == token_id;
        const uint64_t p = (uint64_t)at + 1;
        Top2 t;
        bool right = false;
        t.best = fill_[kFill - 1];
        if (chain_good_ && p < truth_.size()) {
            const int32_t want = truth_[p], copy = copy_[p];
            const bool copying = copy == want;
            right = unit(seed_, p, 2 * (uint64_t)step) < (step == 0 ? (copying ? head_.right_copy : head_.right_new)
                                                                    : (copying ? head_.chain_copy : head_.chain_new));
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

private:
    static constexpr int kFill = 24;  // > Sampler::kCandidates: a row's fill skips the recorded token
    // Feeds ids; returns the position of ids[0]. A decode forward (past the prompt) is counted by its rows.
    int64_t run(const std::vector<int32_t> &ids) {
        const int64_t at = (int64_t)ctx_.size();
        if (at >= prompt_n_) ++counts.verifies[std::min<int64_t>((int64_t)ids.size(), kRowsMax)];
        for (int32_t id : ids) {
            STRIX_CHECK(id >= 0 && id < vocab_, "ReplayBackend: id ", id, " outside the vocabulary");
            if (good_ == (int64_t)ctx_.size() && good_ < (int64_t)truth_.size() && truth_[(size_t)good_] == id) ++good_;
            ctx_.push_back(id);
        }
        return at;
    }
    void cut(int64_t n) { ctx_.resize((size_t)n), good_ = std::min(good_, n); }
    // The trunk's pick after the first n tokens of the context: the recorded one while the context is the record.
    int32_t next(int64_t n) const {
        return good_ >= n && n < (int64_t)truth_.size() ? truth_[(size_t)n] : fill_[kFill - 1];
    }

    Head head_;
    uint64_t seed_;
    int64_t vocab_, prompt_n_, good_ = 0, verify_at_ = 0;
    bool chain_good_ = false;
    std::vector<int32_t> truth_, copy_, ctx_;
    int32_t fill_[kFill];
    std::map<int, std::pair<std::vector<int32_t>, int64_t>> snaps_;
};

class Sink : public GenerationSink {
public:
    void on_start() override {}
    void on_events(std::vector<OutputEvent> &) override {}
    void on_done(const GenerationResult &r) override { done.set_value(r); }
    bool cancelled() override { return false; }
    std::promise<GenerationResult> done;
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
    double ms = 0;
    void operator+=(const Outcome &o) {
        tokens += o.tokens, forwards += o.forwards, rows += o.rows, suffix_rounds += o.suffix_rounds;
        suffix_drafted += o.suffix_drafted, suffix_accepted += o.suffix_accepted, ms += o.ms;
    }
};

Outcome replay(const Tokenizer &tok, const Case &c, const Variant &v, const Profile &p, uint64_t seed) {
    ReplayBackend be(c, p.head, seed, tok);
    const Engine::Options opts = options_of(v, p);
    Counts first;
    Outcome out;
    Engine engine(be, tok, opts);
    // Two passes on one slot (the second over the first one's session): the same request, the same verify shapes.
    for (int pass = 0; pass < 2; ++pass) {
        be.counts = Counts{};
        GenerationRequest req;
        req.prompt = c.prompt, req.suffix_lookup_tokens = c.lookup;
        req.max_tokens = (int64_t)c.answer.size() + 8;
        req.sampling.temperature = 0.0, req.sampling.top_k = 1, req.sampling.top_p = 1.0;
        req.parser.thinking = false;
        req.capture_tokens = true;
        auto sink = std::make_shared<Sink>();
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
            for (int64_t rows = 1; rows <= kRowsMax; ++rows) {
                out.forwards += first.verifies[rows], out.rows += first.verifies[rows] * rows;
                out.ms += (double)first.verifies[rows] * (double)p.cost(rows);
            }
            out.ms += (double)first.draft_steps * (double)p.draft_ms;
        } else {
            STRIX_CHECK(first == be.counts, c.id, " [", v.name, "]: the second pass verified in different shapes");
        }
    }
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    STRIX_CHECK(argc >= 3, "usage: bench_suffix_replay <tokenizer.json> <corpus.jsonl> [options] (see the file's head)");
    std::string profile_name = "35b", head_set, json_out;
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
        else if (a == "--kinds") {
            for (size_t at = 0; at < val.size();) {
                const size_t end = std::min(val.find(',', at), val.size());
                kinds.push_back(val.substr(at, end - at)), at = end + 1;
            }
        } else STRIX_FAIL("unknown option ", a);
    }
    if (variants.empty()) variants = {parse_variant("mtp:suffix=off"), parse_variant("suffix:suffix=on")};
    Profile profile = profile_of(profile_name);
    for (const auto &[k, val] : parse_variant("head:" + head_set).set) {
        const double x = std::atof(val.c_str());
        Head &h = profile.head;
        double *f = k == "right_copy" ? &h.right_copy : k == "right_new" ? &h.right_new : k == "chain_copy" ? &h.chain_copy
                  : k == "chain_new" ? &h.chain_new : k == "follow" ? &h.follow : k == "sure_right0" ? &h.sure_right0
                  : k == "sure_wrong0" ? &h.sure_wrong0 : k == "sure_right" ? &h.sure_right
                  : k == "sure_wrong" ? &h.sure_wrong : nullptr;
        STRIX_CHECK(f != nullptr, "--head: unknown key ", k);
        *f = x;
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
                    got[vi][ci] = replay(tok, cases[ci], variants[vi], profile, seed);
                } catch (const std::exception &e) {
                    errors[job] = e.what();
                }
            }
        });
    }
    for (std::thread &t : pool) t.join();
    for (const std::string &e : errors) STRIX_CHECK(e.empty(), e);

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
            const double tps = 1000.0 * (double)sum.tokens / sum.ms;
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
