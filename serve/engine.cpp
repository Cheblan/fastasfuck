#include "serve/engine.hpp"

#include "common/kv_pool_error.hpp"
#include "serve/seq_backend.hpp"
#include "serve/think_nudge.hpp"
#include "serve/token_prefix.hpp"

#include "serve/capture.hpp"
#include "serve/log.hpp"
#include "serve/resume_loss.hpp"

#include "common/check.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <cmath>
#include <cstdio>
#include <limits>

namespace faf {

namespace {
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct HwLatencyStats {
    std::atomic<uint64_t> verify_count[Engine::HwLatencyReport::kRows]{};
    std::atomic<uint64_t> verify_time_ns[Engine::HwLatencyReport::kRows]{};
    std::atomic<uint64_t> draft_count{0};
    std::atomic<uint64_t> draft_time_ns{0};
    std::atomic<uint64_t> rb_draft_count{0};
    std::atomic<uint64_t> rb_draft_time_ns{0};
};
static HwLatencyStats g_hw_stats;


static constexpr float kDefaultMtpDraftStepMs = 1.64f;
}  // namespace



bool ends_sentence(std::string_view tail) {
    if (tail.empty()) return false;
    if (tail.back() == '\n') return true;
    const size_t line = tail.rfind('\n');
    const std::string_view cur = line == std::string_view::npos ? tail : tail.substr(line + 1);
    if (std::count(cur.begin(), cur.end(), '`') % 2 != 0) return false;  // inside inline code
    size_t n = cur.size();
    while (n > 0 && std::string_view(")]\"'*").find(cur[n - 1]) != std::string_view::npos) --n;  // closing marks
    if (n < 2 || std::string_view(".!?").find(cur[n - 1]) == std::string_view::npos) return false;
    const unsigned char before = (unsigned char)cur[n - 2];
    return std::isalpha(before) || before == ')' || before == '`' || before == '"' || before == '\'' || before >= 0x80;
}

// Is a code span left open on this line? `span_open_at` is what the parser says when it holds the line (-1: it was
// not asked, or the answer ended on a line break and the window is all there is). The parser is the authority, and
// the reason it exists: the window keeps 512 bytes, a finished answer's last line was measured at up to 1855, and
// cutting that line in half counted a closed span as an open one - 11 false vetoes in 632 real finished turns.
//
// CommonMark closes a span with a backtick run of the SAME length, so a line is not balanced because it has an even
// number of backticks: "``" is one span left open, "`a` `` " is one left open too. Runs are matched by length.
bool span_left_open(std::string_view line, int known) {
    if (known >= 0) return known != 0;
    uint8_t open[8] = {};  // the run lengths waiting for a run of the same length (cap: see the comment below)
    size_t n = 0;
    size_t run = 0;
    bool head = true;  // nothing but ticks and white space so far: a run here of three or more is a fence marker
    const auto close_one = [&](uint8_t len) {
        for (size_t i = 0; i < n; ++i)
            if (open[i] == len) {
                open[i] = open[--n];
                return true;
            }
        return false;
    };
    const auto flush = [&]() {
        if (!run) return;
        const uint8_t len = (uint8_t) std::min<size_t>(run, 255);
        if (!(head && len >= 3) && !close_one(len) && n < sizeof open) open[n++] = len;  // full: an odd line stays odd
        run = 0;
    };
    for (const char ch : line) {
        if (ch == '`') {
            ++run;
            continue;
        }
        flush();
        if (ch != ' ' && ch != '\t') head = false;
    }
    flush();
    return n > 0 || run > 0;  // a run the line ended inside is exactly the cut this rule is for
}

TailVerdict ends_where(std::string_view tail, TailContext ctx) {
    size_t b = tail.size();
    while (b > 0 && (unsigned char)tail[b - 1] <= ' ') --b;  // white space is not part of the last line
    if (b == 0) return {true, false};  // nothing written yet: there is no half a sentence here to keep open
    if (ctx.inside_fence) return {false, true, TailRule::Fence};  // an answer does not end inside a block it left open
    // it ends on a call the model wrote out: it waits for a result, not a period
    if (ctx.call_as_text) return {false, true, TailRule::Call};
    const size_t nl = tail.rfind('\n', b - 1);
    const std::string_view line = nl == std::string_view::npos ? tail.substr(0, b) : tail.substr(nl + 1, b - nl - 1);
    switch (line[line.size() - 1]) {
        // No ';': a finished answer can be one statement (`free(p);`, `SELECT * FROM users;`), and a tail that ends on
        // one is code, not a sentence the stream cut short. A ':' is not certain either: 1598 of the 2165 short
        // answers in the local logs ended on one before a tool call ("Fixing them:"), which is a finished intent.
        case ',': case ':': case '(': case '[': case '{': return {false, false, TailRule::Punctuation};  // it ran on
        default: break;
    }
    // A code span the stream stopped inside. The parser's count of the line is the one to trust: the window keeps 512
    // bytes, a finished answer's last line was measured at up to 1855, and cutting that line in half counted the ticks
    // of a span the model had closed as one it left open - 11 false vetoes in 632 real finished turns. Without parser
    // state the window has to do it, where a line of nothing but ticks is fence markup rather than a span.
    if (span_left_open(line, ctx.span_open)) return {false, true, TailRule::Span};  // a span nobody closed
    // A run of hashes with nothing after it is a heading the stream stopped writing ("### 13. Open Risks" cut after
    // its first token, which a capped veto run reached). No answer ends on hashes alone, and unlike the sibling test
    // this needs no context: it is unfinished whatever came before.
    size_t i = 0;
    while (i < 4 && i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;  // CommonMark allows up to 3 spaces
    size_t hashes = 0;
    while (i + hashes < line.size() && line[i + hashes] == '#') ++hashes;
    if (hashes >= 1 && hashes <= 6 && i + hashes == line.size()) return {false, true, TailRule::Hashes};
    // One rule, shared with the parser that counts the lines (OutputParser::heading_level): the guard would
    // otherwise disagree with the counter it reads about what a heading is. The level comes from the parser where it
    // was asked - the window's line can be the tail of a heading longer than 512 bytes, whose hashes are gone.
    const int level = ctx.heading_level >= 0 ? ctx.heading_level : OutputParser::heading_level(line);
    if (level == 0) return {true, false};  // not a heading: a finished answer
    // A heading with nothing under it is unfinished only in a document that already has a sibling at its level:
    // "#### 18" is how every GSM8K answer ends, and guarding that shape is how another engine lost its maths scores
    // (Halogen 0.18.16). The first heading of a level may legitimately be the last line of the answer, and a short
    // answer that ends on one is a table of contents, not a report the stream abandoned.
    const bool first_of_level = (ctx.heading_levels_above & (1 << (level - 1))) == 0;
    return {first_of_level, false, first_of_level ? TailRule::Finished : TailRule::Heading};
}

bool ends_message(std::string_view tail, TailContext ctx) { return ends_where(tail, ctx).finished; }

// How many times the text guard may veto one turn, and how much text must be there before the first. A veto is not a
// free "keep going": denied its end of turn at an answer it meant to finish, this model writes the next best token,
// which was measured to be a stray ``` `, a stray `}`, a run of `;`, or its last line again - so the guard waits
// until the answer is long enough that a missing tail is worth that risk, and stops early when vetoing stops buying
// anything (see the progress test in the decode loop's guard).
constexpr int64_t kTextEndBlocks = 4;
constexpr int64_t kTextEndMinChars = 256;
// How much text a *certain* shape waits for: enough that there is an answer to keep open at all. The floor above is
// what let a 29-character answer end on an unclosed code span (`... the final `) with the model meaning to name a
// control token in it: the shape was known, the length was not enough to spend a veto on it.
constexpr int64_t kTextEndCertainChars = 16;

TailDecision text_end_guard(const OutputParser &parser, int64_t chars, int64_t veto_at, int64_t vetoes) {
    TailDecision d;
    d.tail = ends_where(parser.content_tail(), tail_context_of(parser));
    d.floor = d.tail.certain ? kTextEndCertainChars : kTextEndMinChars;
    // A veto is spent on text written since the last one: a model that answers with its end of turn again has said
    // its piece, and the cap on vetoes per turn bounds the rest (the decode loop's `text_veto_at`).
    d.vetoable = !d.tail.finished && chars >= d.floor && chars > veto_at && vetoes < kTextEndBlocks;
    return d;
}

TailContext tail_context_of(const OutputParser &parser) {
    return {parser.in_fence(), parser.heading_levels_above(), parser.content_line_span_open() ? 1 : 0,
            parser.ending_heading_level(), parser.call_written_as_text() || parser.written_call_open()};
}

// The same verdict for the caller that finishes a turn and has to say what its last line was. Two answers end on
// "span": the one the guard rescued, and the one whose budget ran out first - and a client can only ask about the
// second if the response carries it.
const char *tail_rule_name(TailRule rule) {
    switch (rule) {
        case TailRule::Span: return "span";
        case TailRule::Fence: return "fence";
        case TailRule::Hashes: return "hashes";
        case TailRule::Call: return "call";
        case TailRule::Punctuation: return "punctuation";
        case TailRule::Heading: return "heading";
        case TailRule::Finished: break;
    }
    return "";
}


Engine::Engine(LmBackend &backend, const Tokenizer &tok, const Options &options)
    : be_(backend),
      tok_(tok),
      options_(options),
      cache_(options.cache),
      capacity_(backend.capacity()),
      im_start_(tok.is_tekken() ? tok.id_of("[INST]") : tok.id_of("<|im_start|>")),
      im_end_(tok.is_tekken() ? tok.id_of("</s>") : tok.id_of("<|im_end|>")),
      eot_(tok.is_tekken() ? tok.id_of("</s>") : tok.id_of("<|endoftext|>")),
      think_start_(tok.is_tekken() ? tok.id_of("[THINK]") : -1),
      think_end_(tok.is_tekken() ? tok.id_of("[/THINK]") : tok.id_of("</think>")),
      masker_(tok, backend.logits_row()),
      thinking_stop_(tok.is_tekken()
                         ? tok.encode("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n[/THINK]\n\n")
                         : tok.encode(kThinkingStop)),
      nudge_{tok.encode(think_nudge1_text(options.think_nudge_wording)), tok.encode(kThinkNudge2)},
      nudge_nl_{tok.encode(std::string("\n\n") + think_nudge1_text(options.think_nudge_wording)),
                tok.encode(std::string("\n\n") + kThinkNudge2)},
      think_close_(tok.is_tekken() ? tok.encode("[/THINK]\n") : tok.encode(kThinkCloseBeforeCall)),
      call_begin_(tok.is_tekken() ? tok.id_of("[TOOL_CALLS]") : tok.id_of("<tool_call>")) {
    FAF_CHECK(backend.logits_row() >= tok.size(), "Engine: logits rows of ", backend.logits_row(),
                " are shorter than the tokenizer's ", tok.size(), " tokens");
    FAF_CHECK(options.shared_chunk >= 0, "Engine: shared_chunk ", options.shared_chunk, ", expected >= 0 (0 = off)");
    FAF_CHECK(options.prefill_yield_batches >= 1 && options.prefill_yield_batches <= 16,
                "Engine: prefill_yield_batches ", options.prefill_yield_batches, ", expected 1..16");
    FAF_CHECK(backend.max_chunk() >= (int64_t)thinking_stop_.size() && backend.capacity() >= 2, "Engine: backend chunk ",
                backend.max_chunk(), " (the thinking stop is ", thinking_stop_.size(), " tokens), capacity ", backend.capacity());
    FAF_CHECK(std::count(thinking_stop_.begin(), thinking_stop_.end(), think_end_) == 1,
                "Engine: the thinking stop text doesn't tokenize to exactly one </think>");
    for (const auto *arr : {nudge_, nudge_nl_})
        for (int i = 0; i < 2; ++i) {
            const auto &n = arr[i];
            FAF_CHECK(!n.empty() && (int64_t)n.size() <= backend.max_chunk() &&
                            std::count(n.begin(), n.end(), think_end_) == 0,
                        "Engine: a thinking nudge tokenizes to ", n.size(), " tokens (backend chunk ", backend.max_chunk(),
                        ") or contains </think> - it must leave the think block open");
        }
    FAF_CHECK(!think_close_.empty() && think_close_.front() == think_end_ &&
                    std::count(think_close_.begin(), think_close_.end(), think_end_) == 1 &&
                    (int64_t)think_close_.size() + 1 <= backend.max_chunk(),
                "Engine: kThinkCloseBeforeCall tokenizes to ", think_close_.size(),
                " tokens, expected </think> first and only once, and room for it + <tool_call> in a backend chunk of ",
                backend.max_chunk());
    FAF_CHECK(options_.mtp_margin >= 0.0f, "Engine: mtp_margin ", options_.mtp_margin, ", expected >= 0");
    FAF_CHECK(options_.mtp_draft >= 1 && options_.mtp_draft <= 15, "Engine: mtp_draft ", options_.mtp_draft,
                ", expected 1..15");
    FAF_CHECK(options_.mtp_margin_slope >= 0.0f, "Engine: mtp_margin_slope must be >= 0");
    if (options_.suffix_draft) {
        ends_line_.resize((size_t)tok_.size());
        for (int32_t t = 0; t < tok_.size(); ++t) {
            const std::string &b = tok_.token_bytes(t);
            ends_line_[(size_t)t] = !b.empty() && b.back() == '\n';
        }
    }
    FAF_CHECK(options_.suffix_draft_max >= 1 && options_.suffix_draft_max <= 23, "Engine: suffix_draft_max ",
                options_.suffix_draft_max, ", expected 1..23");
    FAF_CHECK(options_.suffix_min_match >= SuffixIndex::kMinMatch && options_.suffix_min_match <= 16,
                "Engine: suffix_min_match ", options_.suffix_min_match, ", expected 3..16");
    FAF_CHECK(options_.capture_dir.empty() || std::filesystem::is_directory(options_.capture_dir),
                "Engine: capture_dir '", options_.capture_dir, "' is not a directory");
    (void)ThinkWatch{options_.think_nudge_policy};  // a bad nudge policy fails here, at startup, not on a request
    be_.reset();
    idle_since_ = now_s();
    const int n = be_.n_seqs();
    FAF_CHECK(n >= 1 && n <= 8, "Engine: the backend holds ", n, " conversations, expected 1..8");
    arbiter_ = std::make_unique<GpuArbiter>(be_);
    arbiter_->set_hw_profile(&options_.mtp_hw_profile);
    arbiter_->set_prefill_yield_batches(options_.prefill_yield_batches);
    for (int k = 0; k < n; ++k) {
        auto sl = std::make_unique<Slot>();
        sl->index = k;
        sl->proxy = std::make_unique<SeqBackend>(*arbiter_, k), sl->be = sl->proxy.get();
        slots_.push_back(std::move(sl));
    }
    stats_.slots = n, stats_.slot_request.assign((size_t)n, 0), stats_.slot_live_tokens.assign((size_t)n, 0);
    stats_.slot_snapshot_pos.assign((size_t)n, -1);
    for (auto &sl : slots_) sl->thread = std::thread([this, s = sl.get()] { worker(*s); });
}

Engine::Engine(LmBackend &backend, const Tokenizer &tok, PromptCache *cache, float mtp_margin)
    : Engine(backend, tok, [&] {
          Options o;
          o.cache = cache, o.mtp_margin = mtp_margin;
          return o;
      }()) {}

Engine::~Engine() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto &sl : slots_)
        if (sl->thread.joinable()) sl->thread.join();
    for (Job &j : queue_) {
        GenerationResult r;
        r.finish_reason = "error", r.error = "server shutting down";
        deliver(j, r);  // never through a destructor, whatever the sink does
    }
}

void Engine::submit(GenerationRequest req, std::shared_ptr<GenerationSink> sink) {
    FAF_CHECK(sink != nullptr, "Engine::submit: null sink");
    FAF_CHECK(!req.prompt.empty(), "Engine::submit: empty prompt");
    FAF_CHECK(req.thinking_budget >= -1, "Engine::submit: thinking budget ", req.thinking_budget, " (-1 = none)");
    FAF_CHECK(req.thinking_budget_grace >= 0 && (req.thinking_budget_grace == 0 || req.thinking_budget >= 0),
                "Engine::submit: thinking budget grace ", req.thinking_budget_grace, " (expected >= 0, and 0 without a budget: ",
                req.thinking_budget, ")");
    FAF_CHECK((req.prefill_only ? req.max_tokens == 0 : req.max_tokens >= 1) &&
                    (int64_t)req.prompt.size() + req.max_tokens <= capacity_,
                "Engine::submit: prompt ", req.prompt.size(), " + max_tokens ", req.max_tokens, " exceed the capacity ",
                capacity_, " (the API layer clamps)");
    for (int32_t id : req.prompt)
        FAF_CHECK(id >= 0 && id < tok_.size(), "Engine::submit: prompt token ", id, " outside [0, ", tok_.size(), ")");
    if (req.logit_bias) req.logit_bias->check(tok_.size(), "Engine::submit");
    {
        std::lock_guard<std::mutex> lock(mu_);
        FAF_CHECK(!stop_, "Engine::submit: shutting down");
        FAF_CHECK(fatal_.empty(), "Engine::submit: the GPU failed on an earlier request (", fatal_,
                    "); nothing runs until the server restarts");
        // One line from the HTTP thread for a request that waits (no slot yet); its start line prints when it runs.
        if ((stats_.busy >= stats_.slots || !queue_.empty()) && log_enabled(LogLevel::Info)) {
            std::string running;
            for (const auto &sl : slots_)
                if (sl->running_id) running += (running.empty() ? "" : ",") + std::to_string(sl->running_id);
            LogEvent(LogLevel::Info, "queued", req.id, -1)
                .num("ahead", (long long)queue_.size() + stats_.busy)
                .str("running", running.empty() ? "-" : running)
                .emit();
        }
        queue_.push_back({std::move(req), std::move(sink), now_s(), "", false, ""});
        ++stats_.queued;
        dispatch_locked();
    }
    cv_.notify_all();
}

void Engine::dispatch_locked() {
    while (!queue_.empty() && fatal_.empty()) {
        const GenerationRequest &req = queue_.front().req;
        const std::vector<int32_t> &key = req.image_pos3.empty() ? req.prompt : req.cache_key;
        // The slot, among the idle ones: the one whose
        // state the prompt continues (its tokens a prefix of the prompt - the same conversation, longest first), else
        // an empty one, else the least recently used (its conversation goes back to the prompt cache). A shared
        // prefix alone (a system prompt and tool list every conversation of a client has) doesn't pick a slot: it
        // would evict another live conversation while a slot sits empty.
        // A prompt that continues a busy slot's running request (its whole prompt a prefix: the client's next turn,
        // sent as soon as the reply streamed while the slot still saves its cache) waits for that slot - on another
        // slot it would re-prefill from the prompt cache at best.
        // A rewrite of an old message: re-attach to the busy slot still holding/exporting its user_pos snapshot.
        if (slots_.size() > 1) {
            const Slot *mine = nullptr;
            bool mine_user = false;
            for (const auto &sl : slots_) {
                const std::vector<int32_t> &rk = sl->running_key;
                if (sl->busy && !rk.empty() && rk.size() < key.size() && std::equal(rk.begin(), rk.end(), key.begin()))
                    mine = sl.get();
            }
            if (mine == nullptr)
                for (const auto &sl : slots_) {
                    const std::vector<int32_t> &rk = sl->running_key;
                    if (!sl->busy || !sl->exporting || sl->user_pos <= 0 || rk.empty()) continue;
                    const int64_t c = common_token_prefix(rk, key);
                    if (c >= sl->user_pos && c < (int64_t)rk.size()) { mine = sl.get(), mine_user = true; break; }
                }
            if (mine != nullptr) {
                if (held_logged_ != req.id) {
                    held_logged_ = req.id;
                    LogEvent(LogLevel::Info, "wait", req.id, -1)
                        .num("for_slot", (long long)mine->index)
                        .num("behind", (long long)mine->running_id)
                        .word("why", mine_user ? "rewrite-user" : "continues")
                        .num("at", mine_user ? mine->user_pos : (long long)mine->running_key.size())
                        .emit();
                }
                return;  // FIFO: the requests behind it wait too
            }
        }
        const double now = now_s();
        Slot *cont = nullptr, *empty = nullptr, *lru = nullptr;
        int64_t cont_common = 0;
        double lru_score = 0.0, lru_idle = 0.0, lru_heat_now = 0.0;
        const double bonus_scale = (cache_ && cache_->options().disk) ? 0.2 : 1.0;
        for (auto &sl : slots_) {
            if (sl->busy || sl->evict_requested) continue;
            const size_t n = sl->seq.size();  // an idle slot's tokens don't change (its worker waits for a job)
            if (n == 0) {
                if (!empty) empty = sl.get();
                continue;
            }
            const int64_t c = common_token_prefix(sl->seq, key);
            const bool same = (c == (int64_t)n && n < key.size()) || (sl->turn_pos > 0 && c >= sl->turn_pos) ||
                              (sl->user_pos > 0 && c >= sl->user_pos);
            if (same && (!cont || c > cont_common)) cont = sl.get(), cont_common = c;
            const double sl_idle = std::max(0.0, now - sl->last_used);
            double sl_heat_now = 0.0;
            const double sl_score = slot_evict_effective_idle(sl_idle, (int64_t)n, sl->heat, &sl_heat_now, bonus_scale);
            if (!lru || sl_score > lru_score || (sl_score == lru_score && sl->last_used < lru->last_used)) {
                lru = sl.get();
                lru_score = sl_score;
                lru_idle = sl_idle;
                lru_heat_now = sl_heat_now;
            }
        }
        Slot *best = cont ? cont : empty ? empty : lru;
        if (best == nullptr) return;  // FIFO: the oldest request waits for a slot, the ones behind it too
        std::string why;  // the debug "slot" line's text: built only when it prints
        if (slots_.size() > 1 && log_enabled(LogLevel::Debug)) {
            std::string idle;  // the other idle slots and what they hold
            for (const auto &sl : slots_)
                if (sl.get() != best && !sl->busy)
                    idle += (idle.empty() ? "" : ", ") + std::to_string(sl->index) + " (" + fmt_n((long long)sl->seq.size()) + ")";
            const char *evict_dest = !cache_ ? "dropped (prompt cache off)"
                                     : !cache_->options().disk ? "goes back to the RAM cache"
                                                               : "goes back to the prompt cache";
            why = best == cont   ? "continues its live conversation (" + fmt_n(cont_common) + " of " + fmt_n((long long)best->seq.size()) +
                                       " tokens match)"
                  : best == empty ? std::string("an empty slot")
                                  : "size-aware LRU (idle " + fmt_rate(lru_idle, 0) + " s, heat " +
                                        fmt_rate(lru_heat_now, 1) + ", eff " + fmt_rate(lru_score, 0) + " s): its " +
                                        fmt_n((long long)best->seq.size()) + "-token conversation " + evict_dest;
            why += idle.empty() ? "; no other slot idle" : "; idle too: " + idle + " tokens";
        }
        best->running_key = key;  // before the move: key refers into the queued request
        best->job = std::make_unique<Job>(std::move(queue_.front()));
        queue_.pop_front();
        best->job->slot_why = std::move(why);
        if (best == cont)
            best->heat = std::min(kSlotLruHeatCap, slot_heat_decay(best->heat, std::max(0.0, now - best->last_used)) + 1.0);
        else
            best->heat = 1.0;
        best->busy = true, best->running_id = best->job->req.id, best->last_used = now;
        --stats_.queued, ++stats_.busy;
        stats_.slot_request[(size_t)best->index] = best->running_id;
    }
}

Engine::HwLatencyReport Engine::hw_latency_report() const {
    HwLatencyReport rep;
    for (int i = 0; i < HwLatencyReport::kRows; ++i) {
        rep.verify_counts[i] = g_hw_stats.verify_count[i].load(std::memory_order_relaxed);
        const uint64_t ns = g_hw_stats.verify_time_ns[i].load(std::memory_order_relaxed);
        rep.verify_ms[i] = rep.verify_counts[i] > 0 ? ((double)ns / 1e6 / (double)rep.verify_counts[i]) : 0.0;
    }
    rep.draft_count = g_hw_stats.draft_count.load(std::memory_order_relaxed);
    const uint64_t d_ns = g_hw_stats.draft_time_ns.load(std::memory_order_relaxed);
    rep.draft_ms = rep.draft_count > 0 ? ((double)d_ns / 1e6 / (double)rep.draft_count) : 0.0;
    return rep;
}

void Engine::reset_hw_latency_stats() {
    for (int i = 0; i < HwLatencyReport::kRows; ++i) {
        g_hw_stats.verify_count[i].store(0, std::memory_order_relaxed);
        g_hw_stats.verify_time_ns[i].store(0, std::memory_order_relaxed);
    }
    g_hw_stats.draft_count.store(0, std::memory_order_relaxed);
    g_hw_stats.draft_time_ns.store(0, std::memory_order_relaxed);
    g_hw_stats.rb_draft_count.store(0, std::memory_order_relaxed);
    g_hw_stats.rb_draft_time_ns.store(0, std::memory_order_relaxed);
}

EngineStats Engine::stats() const {
    EngineStats s;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const double now = now_s();
        s = stats_;
        s.slot_stats.reserve(slots_.size());
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot &sp = *slots_[i];
            EngineStats::SlotStats ss;
            ss.live_tokens = i < s.slot_live_tokens.size() ? s.slot_live_tokens[i] : 0;
            ss.turn_requests = sp.turn_requests;
            ss.turn_seconds = sp.turn_seconds + (sp.in_turn ? std::max(0.0, now - sp.turn_start) : 0.0);
            ss.last_turn_seconds = sp.last_turn_seconds;
            ss.last_turn_tps = sp.last_turn_tps;
            ss.prefill_seconds =
                sp.prefill_seconds + (sp.in_turn && !sp.in_decode ? std::max(0.0, now - sp.turn_start) : 0.0);
            ss.decode_seconds = sp.decode_seconds + (sp.in_decode ? std::max(0.0, now - sp.decode_start) : 0.0);
            ss.prefill_tokens = sp.prefill_tokens;
            ss.decode_tokens = sp.decode_tokens;
            ss.last_prefill_tps = sp.last_prefill_tps;
            ss.last_decode_tps = sp.last_decode_tps;
            ss.mtp_drafted = sp.mtp_drafted;
            ss.mtp_accepted = sp.mtp_accepted;
            ss.ttft_seconds = sp.ttft_seconds;
            ss.last_ttft_seconds = sp.last_ttft_seconds;
            ss.queue_seconds = sp.queue_seconds;
            ss.cache_load_seconds = sp.cache_load_seconds;
            ss.verify_steps = sp.verify_steps;
            s.slot_stats.push_back(ss);
            if (sp.in_turn) s.turn_seconds += std::max(0.0, now - sp.turn_start);
            if (sp.in_turn && !sp.in_decode) s.prefill_seconds += std::max(0.0, now - sp.turn_start);
            if (sp.in_decode) s.decode_seconds += std::max(0.0, now - sp.decode_start);
        }
        if (active_turns_ > 0) s.turn_wall_seconds += std::max(0.0, now - turn_busy_since_);
        if (active_decodes_ > 0) s.decode_wall_seconds += std::max(0.0, now - decode_busy_since_);
        if (active_prefills_ > 0) s.prefill_wall_seconds += std::max(0.0, now - prefill_busy_since_);
        s.idle_seconds = s.busy || s.queued ? 0.0 : std::max(0.0, now - idle_since_);
        // The 60-second window: fold the wall up to now, then sum the live bins.
        wall_fold(now);
        for (int64_t sec = win_sec_ - 59; sec <= win_sec_; ++sec) {
            const WinBin &b = win_bins_[((sec % 60) + 60) % 60];
            s.win_decode_s += b.decode_s, s.win_turn_s += b.turn_s;
            s.win_wall_decode_s += b.wall_decode_s, s.win_wall_turn_s += b.wall_turn_s;
            s.win_tokens += b.tokens, s.win_ttft_s += b.ttft_s, s.win_turn_dur_s += b.turn_dur_s;
            s.win_verify_steps += b.verify_steps, s.win_reqs += b.reqs;
        }
    }
    {
        const GpuArbiter::Stats as = arbiter_->stats();
        s.arbiter_verify_batches = as.verify_batches;
        s.arbiter_verify_runs = as.verify_runs;
    }
    return s;
}

void Engine::deliver(Job &job, const GenerationResult &r) {
    // result_sent first: a sink that throws from on_done loses that response and must not get a second
    // delivery attempt (GenerationSink's contract, serve/engine.hpp).
    job.result_sent = true;
    job.finish_reason = r.finish_reason;
    try {
        job.sink->on_done(r);
    } catch (const std::exception &ex) {
        slog(LogLevel::Error, "a request's sink threw from on_done: %s - the client's response is lost "
                              "(sinks must not throw)",
             ex.what());
    } catch (...) {
        slog(LogLevel::Error, "a request's sink threw a non-standard error from on_done - the client's response "
                              "is lost (sinks must not throw)");
    }
}

void Engine::worker(Slot &sl) {
    log_context().slot = sl.index;  // this thread's log lines carry the slot (and req=<id> while a request runs)
    for (;;) {
        std::unique_ptr<Job> job;
        bool do_evict = false;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [&] {
                return stop_ || sl.job != nullptr || sl.evict_requested;
            });
            if (sl.evict_requested && sl.job == nullptr) {
                do_evict = true;
            } else {
                if (sl.job == nullptr) return;  // stopping: an assigned job still runs
                job = std::move(sl.job);
            }
        }
        if (do_evict) {
            const LogScope log_scope(0, sl.index);
            sl.be->reset();
            sl.seq.clear();
            sl.suffix_acc.reset();
            {
                std::lock_guard<std::mutex> lock(mu_);
                sl.turn_pos = -1;
                sl.user_pos = -1;
                sl.evict_requested = false;
                stats_.slot_live_tokens[(size_t)sl.index] = 0;
                stats_.live_tokens = 0;
                for (int64_t v : stats_.slot_live_tokens) stats_.live_tokens += v;
                dispatch_locked();
            }
            cv_.notify_all();
            continue;
        }
        const LogScope log_scope(job->req.id, sl.index);  // every line until the next job: req=<id> slot=<n>
        bool released = false;  // the slot's busy bookkeeping ran (normal path, fatal path, or the guard)
        // The per-job bookkeeping under mu_ (the slot goes idle, stats move, the queue gets its chance).
        const auto release_slot = [&](int64_t snap, int64_t user_snap, bool reset_heat) {
            if (released) return;
            released = true;
            std::lock_guard<std::mutex> lock(mu_);
            sl.busy = false, sl.running_id = 0, sl.running_key.clear(), --stats_.busy;
            const double t_idle = now_s();
            sl.last_used = t_idle;
            idle_since_ = t_idle;
            if (reset_heat) sl.heat = 0.0;
            sl.turn_pos = snap;
            // The dispatcher may keep routing by the user-turn snapshot only while a fresh kUserSlot snapshot
            // still sits at that position (user_snap was checked outside the lock, like snap).
            if (sl.user_pos <= 0 || user_snap != sl.user_pos) sl.user_pos = -1;
            sl.exporting = false;
            stats_.slot_request[(size_t)sl.index] = 0,
                stats_.slot_live_tokens[(size_t)sl.index] = (int64_t)sl.seq.size();
            stats_.slot_snapshot_pos[(size_t)sl.index] = snap;
            stats_.live_tokens = 0;
            for (int64_t v : stats_.slot_live_tokens) stats_.live_tokens += v;
            dispatch_locked();
        };
        // The last line: an exception must never escape a slot's worker. The
        // production abort: one slot's by-design K/V growth refusal poisoned the arbiter, and another slot's
        // post-run advisory snapshot_pos threw into this loop uncaught -> std::terminate -> the whole server
        // died with every live conversation. Advisory calls are now non-throwing (GpuArbiter::run, Kind::Hint),
        // so escaping here needs a genuinely unexpected error - and still must not take the process down:
        // fail the request exactly once, mark the slot for reset, keep serving the rest.
        const auto escape = [&](const std::string &what) {
            slog_event(LogLevel::Error, "error", "the worker caught an error outside the request path: %s - the "
                                                  "request is failed, the slot resets before its next job",
                       what.c_str());
            if (job && !job->result_sent) {
                GenerationResult r;
                r.total_ms = (now_s() - job->enqueued) * 1e3;
                r.finish_reason = "error", r.error = "engine: unexpected error while this request ran: " + what;
                deliver(*job, r);
                std::lock_guard<std::mutex> lock(mu_);
                ++stats_.requests_error;
            }
            sl.seq.clear();
            sl.needs_reset = true;  // its state is suspect: reset before anything runs on it again
            release_slot(-1, -1, /*reset_heat=*/true);    // no trustworthy snapshot position after an escape (clears user_pos too)
            cv_.notify_all();
        };
        try {
            if (sl.needs_reset || (sl.proxy && sl.proxy->stale())) {  // another slot's call failed midway while this
                                                                       // one sat idle, or the guard escaped above
                sl.needs_reset = false;
                try {
                    sl.be->reset();
                } catch (const std::exception &ex) {
                    slog(LogLevel::Error, "slot %d: the reset after another slot's failure failed: %s", sl.index,
                         ex.what());
                }
                sl.seq.clear();
                std::lock_guard<std::mutex> lock(mu_);  // under mu_ like every dispatcher-read field
                sl.user_pos = -1, sl.exporting = false;
            }
            run(*job, sl);
            if (!sl.fatal_pending.empty()) {
                std::deque<Job> failed;
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    fatal_ = sl.fatal_pending;
                    failed.swap(queue_);
                    stats_.queued = 0, --stats_.busy;
                    sl.busy = false, sl.running_id = 0, sl.running_key.clear(), stats_.slot_request[(size_t)sl.index] = 0;
                    sl.user_pos = -1, sl.exporting = false;  // nothing of this slot's state is trustworthy now
                }
                released = true;  // that was this slot's idle bookkeeping; the guard must not redo it
                for (Job &j : failed) {
                    GenerationResult r;
                    r.finish_reason = "error", r.error = "the GPU failed on an earlier request (" + sl.fatal_pending +
                                                         "); the server is restarting";
                    deliver(j, r);
                }
                if (options_.on_fatal) options_.on_fatal(sl.fatal_pending);
                return;  // nothing runs on this context again
            }
            const int64_t snap = sl.be->snapshot_pos(LmBackend::kTurnSlot);  // -1 when poisoned (a Hint): turn_pos
                                                                             // "none", never a save against it
            // A stale position is not -1 after a reset/import: can_restore is the freshness check (runtime/
            // qwen4exp.cpp), snapshot_pos only names the position; both from the worker, outside mu_.
            const int64_t user_snap = sl.be->can_restore_snapshot(LmBackend::kUserSlot)
                                          ? sl.be->snapshot_pos(LmBackend::kUserSlot)
                                          : -1;
            const bool reset_heat = job->finish_reason == "stop" || job->finish_reason == "cancelled";
            release_slot(snap, user_snap, reset_heat);
            cv_.notify_all();
        } catch (const std::exception &ex) {
            escape(ex.what());
        } catch (...) {
            escape("a non-standard exception (no message)");
        }
    }
}

std::string Engine::fatal_error() const {
    std::lock_guard<std::mutex> lock(mu_);
    return fatal_;
}

bool Engine::ensure_kv_pages_for(Slot &sl, int64_t target_tokens, bool replace_slot) {
    if (sl.be->kv_pool_total_pages() <= 0 || target_tokens <= 0) return true;
    const int64_t cur_pages = ((int64_t)sl.seq.size() + runtime::kKvPageSize - 1) / runtime::kKvPageSize;
    const int64_t want_pages = (target_tokens + runtime::kKvPageSize - 1) / runtime::kKvPageSize;
    auto compute_need = [&]() -> int64_t {
        if (replace_slot) {
            // import_state(..., from = 0) frees this slot's private pages first, while shared pages (refcount > 1)
            // stay pinned by other slots or the prefix index and do not return to free_pages.
            const int64_t freed_if_reset = sl.be->kv_private_pages();
            return std::max<int64_t>(0, want_pages - freed_if_reset);
        }
        int64_t n = std::max<int64_t>(0, want_pages - cur_pages);
        // Appending or branching onto an incomplete shared tail page CoW-allocates 1 new page.
        if (target_tokens > (int64_t)sl.seq.size() && sl.be->kv_tail_page_shared()) n += 1;
        return n;
    };
    int64_t need_new = compute_need();
    if (need_new <= 0) return true;

    std::unique_lock<std::mutex> lock(mu_);
    const double deadline = now_s() + 2.0;
    const double bonus_scale = (cache_ && cache_->options().disk) ? 0.2 : 1.0;
    while (sl.be->kv_pool_free_pages() < need_new) {
        if (stop_) return false;
        const double now = now_s();
        Slot *evict = nullptr;
        double evict_score = 0.0;
        for (auto &s : slots_) {
            if (s.get() == &sl || s->busy || s->evict_requested || s->seq.empty()) continue;
            const double idle = std::max(0.0, now - s->last_used);
            const double score = slot_evict_effective_idle(idle, (int64_t)s->seq.size(), s->heat, nullptr, bonus_scale);
            if (!evict || score > evict_score) evict = s.get(), evict_score = score;
        }
        if (evict != nullptr) {
            slog_event(LogLevel::Info, "kv_pool", "evicting idle slot %d (%s tokens) to free KV pages (free %lld < need %lld)",
                       evict->index, fmt_n((long long)evict->seq.size()).c_str(),
                       (long long)sl.be->kv_pool_free_pages(), (long long)need_new);
            evict->evict_requested = true;
            cv_.notify_all();
            cv_.wait(lock, [&] { return stop_ || !evict->evict_requested; });
            // Recompute outside mu_: evicting a sibling slot may drop refcount on sl's shared pages to 1.
            lock.unlock();
            need_new = compute_need();
            lock.lock();
            if (need_new <= 0) return true;
            continue;
        }
        if (stats_.busy <= 1 || now >= deadline) return false;
        cv_.wait_for(lock, std::chrono::milliseconds(100));
    }
    return true;
}

int64_t Engine::resume_point(Slot &sl, const std::vector<int32_t> &prompt, int64_t lcp, int &src, bool allow_shared) {
    src = kResumeCold;
    const int64_t P = (int64_t)prompt.size();
    // In memory: the live state if the prompt extends it, else the better of the snapshots.
    int64_t best = 0, how = -2;  // -1 = live, >= 0 = slot
    if (lcp == (int64_t)sl.seq.size() && lcp < P && sl.be->pos() == lcp) best = lcp, how = -1;
    for (int slot : {LmBackend::kTurnSlot, LmBackend::kSystemSlot, LmBackend::kUserSlot}) {
        const int64_t sp = sl.be->snapshot_pos(slot);
        if (sp > best && sp <= lcp && sp < P && sl.be->can_restore_snapshot(slot)) best = sp, how = slot;
    }
    const int64_t dn_shared = allow_shared ? sl.be->probe_shared_prefix(prompt, P - 1) : 0;
    const int64_t dn_cache = cache_ ? cache_->best(prompt, P - 1) : 0;
    if (dn_shared > best && dn_shared >= dn_cache) {
        if (sl.be->restore_shared_prefix(prompt, dn_shared / runtime::kKvPageSize)) {
            if (log_enabled(LogLevel::Debug)) {
                slog_event(LogLevel::Debug, "resume", "%s of %s tokens from the shared GPU page pool",
                           fmt_n(dn_shared).c_str(), fmt_n(P).c_str());
            }
            sl.seq.assign(prompt.begin(), prompt.begin() + dn_shared);
            src = kResumeVramSys;
            return dn_shared;
        }
    }
    // In the prompt cache (RAM, else disk), if it covers more.
    if (cache_) {
        const int64_t dn = dn_cache;
        if (dn > best && ensure_kv_pages_for(sl, dn, /*replace_slot=*/true)) {
            const double t0 = now_s();
            size_t bytes = 0;
            bool ram = false;
            int64_t delta_from = 0;
            const bool loaded = cache_->with_state(prompt, dn, [&](const HostBuffer &state, int64_t from,
                                                                   int64_t to) {
                sl.be->import_state(state, to, from);  // a delta entry: its base (0, base), then the delta (base, dn)
                bytes += state.size();
                if (from > 0) delta_from = from;
            }, &ram);
            if (loaded) {
                if (log_enabled(LogLevel::Debug)) {
                    const std::string what =
                        delta_from > 0 ? "the entry of " + fmt_n(delta_from) + " tokens + a delta"
                                       : std::string("a whole entry");
                    slog_event(LogLevel::Debug, "resume", "%s of %s tokens from the prompt cache's %s: %s, %s MB loaded "
                               "in %s ms", fmt_n(dn).c_str(), fmt_n(P).c_str(), ram ? "RAM" : "disk", what.c_str(),
                               fmt_rate(bytes / 1e6, 0).c_str(), fmt_rate((now_s() - t0) * 1e3, 0).c_str());
                }
                sl.seq.assign(prompt.begin(), prompt.begin() + dn);
                src = ram ? kResumeRam : kResumeDisk;
                return dn;
            }
        }
    }
    const auto none = [&] {
        if (log_enabled(LogLevel::Debug))
            slog_event(LogLevel::Debug, "resume", "none: no saved state is a prefix of this prompt - all %s tokens "
                       "prefilled", fmt_n(P).c_str());
    };
    if (how == -1 && best > 0) {
        if (log_enabled(LogLevel::Debug))
            slog_event(LogLevel::Debug, "resume", "%s of %s tokens from the live session (where the last request ended)",
                       fmt_n(best).c_str(), fmt_n(P).c_str());
        src = kResumeLive;
        return best;
    }
    if (how == -1) {  // the live session, but nothing of it matches
        none();
        return 0;
    }
    if (how >= 0) {
        sl.be->restore_snapshot((int)how);
        sl.seq.resize((size_t)best);
        if (log_enabled(LogLevel::Debug))
            slog_event(LogLevel::Debug, "resume", "%s of %s tokens from the GPU snapshot at %s", fmt_n(best).c_str(),
                       fmt_n(P).c_str(),
                       how == LmBackend::kTurnSlot     ? "the previous prompt's end"
                       : how == LmBackend::kSystemSlot ? "the system prompt's end"
                                                       : "the start of the previous prompt's last user message");
        src = how == LmBackend::kTurnSlot ? kResumeVramTurn : how == LmBackend::kSystemSlot ? kResumeVramSys
                                                                                             : kResumeVramUser;
        return best;
    }
    sl.be->reset();
    sl.seq.clear();
    sl.suffix_acc.reset();
    none();
    return 0;
}

void Engine::capture(Slot &sl, const GenerationRequest &req, const std::vector<CaptureStep> &steps, const std::string &reason) {
    // A side channel: a failure here is logged as an error and never touches the session or the response.
    try {
        const int64_t P = (int64_t)req.prompt.size();
        FAF_CHECK((int64_t)sl.seq.size() >= P && std::equal(req.prompt.begin(), req.prompt.end(), sl.seq.begin()),
                    "Engine::capture: the session (", sl.seq.size(), " tokens) doesn't start with the ", P, "-token prompt");
        CaptureRecord rec;
        rec.id = req.id, rec.prompt_n = P, rec.tokens = sl.seq, rec.steps = steps;
        rec.tools = req.parser.tools && req.parser.tools->is_array() ? (int64_t)req.parser.tools->as_array("tools").size() : 0;
        rec.one_shot = req.one_shot, rec.user_turn = req.user_turn, rec.finish = reason;
        rec.mtp_draft = options_.mtp_draft, rec.mtp_margin = options_.mtp_margin;
        const int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch()).count();
        write_capture(options_.capture_dir, rec, ms);
    } catch (const std::exception &e) {
        slog_event(LogLevel::Error, "capture", "failed: %s", e.what());
    }
}

void Engine::report_resume_loss(const std::vector<int32_t> &prompt, int64_t start, int64_t live_common, int64_t live_n,
                                int64_t id) {
    const int64_t P = (int64_t)prompt.size();
    if (P - 1 - start < kResumeLossReportTokens) return;  // nothing big enough to lose: skip the cache scan
    int64_t common = live_common, their_n = live_n;
    std::string what = "the live session";
    if (cache_) {
        const PromptCache::Nearest n = cache_->nearest(prompt);
        if (n.common > common) {
            common = n.common, their_n = n.tokens;
            what = std::string("the prompt cache's ") +
                   (n.kind == PromptCache::Kind::System ? "system-prefix" : n.kind == PromptCache::Kind::Checkpoint ? "user-turn" : "turn") +
                   " entry (" + (n.in_ram ? "RAM" : "disk") + ")";
        }
    }
    const std::string text = resume_loss_text(prompt, start, common, their_n, what, im_start_);
    if (text.empty()) return;
    const int64_t lost = std::min(common, P - 1) - start;
    const bool warn = lost >= kResumeLossWarnTokens;
    // "resume lost N tokens: why" - the event says "resume". A big loss is a warning, a small one resume detail.
    slog_event(warn ? LogLevel::Warning : LogLevel::Debug, "resume", "%s",
               text.rfind("resume ", 0) == 0 ? text.c_str() + 7 : text.c_str());
    (void)id;
}

bool Engine::save_state(Slot &sl, const int32_t *tokens, int slot, int64_t n, PromptCache::Kind kind, const char *what,
                        bool one_shot, int64_t req_id) {
    FAF_CHECK(cache_ != nullptr, "Engine::save_state: no prompt cache");
    FAF_CHECK(tokens != nullptr || n <= 0, "Engine::save_state: null tokens for a ", n, "-token ", what);
    // Already cached first: a request resumed exactly at its turn entry has no snapshot there, and needs none.
    const char *skip = n <= 0                                 ? "no such point in the prompt"
                       : cache_->contains(tokens, n)          ? nullptr
                       : sl.be->snapshot_pos(slot) != n       ? "no snapshot there"
                       : !sl.be->can_restore_snapshot(slot)   ? "snapshot no longer valid"
                                                              : "";
    if (skip == nullptr) return false;  // already cached
    if (*skip) {
        if (log_enabled(LogLevel::Debug))
            slog_event(LogLevel::Debug, "cache", "%s, %s tokens: not saved - %s (snapshot at %s)", what,
                       fmt_n(n).c_str(), skip, fmt_n(sl.be->snapshot_pos(slot)).c_str());
        return false;
    }
    const double t_e = now_s();
    // A deep conversation's Turn goes as a delta on the whole entry it extends (PromptCache "Delta entries"); the
    // same call picks the base a parked whole entry could not be.
    const int64_t base_n = cache_->delta_base(tokens, n, kind);
    HostBuffer state = kind == PromptCache::Kind::System ? HostBuffer() : cache_->take_replaced_buffer(tokens, n, base_n);
    if (state.capacity() == 0) state = cache_->take_buffer();
    const uint64_t want = sl.be->snapshot_bytes(slot, base_n);
    PromptCache::RoomGrant room;
    if (want > state.capacity()) {
        room = cache_->make_room_for(want - state.capacity());
        if (!room) {
            if (log_enabled(LogLevel::Warning))
                slog_event(LogLevel::Warning, "cache",
                           "%s, %s tokens: not saved - no room in RAM (needs %s GB more; MemAvailable %s GiB, margin %s "
                           "GiB); %s", what, fmt_n(n).c_str(), fmt_rate((want - state.capacity()) / 1e9, 1).c_str(),
                           fmt_rate(cache_->mem_available_now() / (double)(1ull << 30), 1).c_str(),
                           fmt_rate(cache_->options().ram_margin / (double)(1ull << 30), 0).c_str(),
                           cache_->ram_summary().c_str());
            cache_->give_back(std::move(state));
            return false;
        }
    }
    sl.be->export_snapshot(slot, state, base_n);
    room.release();  // state's physical pages have landed in MemAvailable
    const double ms = (now_s() - t_e) * 1e3;  // > 0.5 s: the request path waited - worth seeing
    const LogLevel level = ms > 500 ? LogLevel::Warning : LogLevel::Debug;
    // To the RAM tier only: the disk gets an entry later (idle, RAM pressure, shutdown), if at all.
    if (log_enabled(level)) {
        const std::string shape =
            base_n > 0 ? "+" + fmt_n(n - base_n) + " tokens on the " + fmt_n(base_n) + "-token entry" : std::string("whole");
        slog_event(level, "cache", "%s, %s tokens -> RAM%s: %s%s, %s MB, export %s ms", what, fmt_n(n).c_str(),
                   one_shot ? " only (a one-shot request: never written to disk)" : "",
                   ms > 500 ? "slow export - " : "", shape.c_str(), fmt_rate(state.size() / 1e6, 0).c_str(),
                   fmt_rate(ms, 0).c_str());
    }
    return cache_->put(std::vector<int32_t>(tokens, tokens + n), kind, std::move(state), one_shot, base_n, req_id);
}

namespace {
// A finished request's detail lines, before its cache saves: MTP / suffix and PLE (debug; PLE a warning when forwards
// waited long on it), a dropped tool call (warning).
void log_detail(const GenerationResult &r) {
    if ((r.mtp_drafted_tokens > 0 || r.mtp_draft_calls > 0) && log_enabled(LogLevel::Debug)) {
        char per_forward[48] = "";
        if (r.decode_forwards > 0)
            std::snprintf(per_forward, sizeof per_forward, ", %.2f tokens per forward",
                          (double)(r.completion_tokens - r.fed_tokens) / (double)r.decode_forwards);
        const double avg_draft_ms = r.mtp_draft_calls > 0 ? r.mtp_draft_ms / (double)r.mtp_draft_calls : 0.0;
        char rb_info[96] = "";
        if (r.mtp_rb_draft_calls > 0)
            std::snprintf(rb_info, sizeof rb_info, ", rb+d0 %.3f ms (%lld calls)",
                          r.mtp_rb_draft_ms / (double)r.mtp_rb_draft_calls, (long long)r.mtp_rb_draft_calls);
        slog_event(LogLevel::Debug, "mtp", "%s/%s drafts accepted (%.1f%%)%s, avg draft %.3f ms (%lld calls%s); %s "
                   "rollbacks, accepted before the reject 0/1/2/3+: %s/%s/%s/%s",
                   fmt_n(r.mtp_accepted_tokens).c_str(), fmt_n(r.mtp_drafted_tokens).c_str(),
                   r.mtp_drafted_tokens > 0 ? 100.0 * (double)r.mtp_accepted_tokens / (double)r.mtp_drafted_tokens : 0.0,
                   per_forward, avg_draft_ms, (long long)r.mtp_draft_calls, rb_info, fmt_n(r.mtp_rollbacks).c_str(),
                   fmt_n(r.mtp_reject_at[0]).c_str(), fmt_n(r.mtp_reject_at[1]).c_str(),
                   fmt_n(r.mtp_reject_at[2]).c_str(), fmt_n(r.mtp_reject_at[3]).c_str());
        if (r.suffix_rounds > 0)
            slog_event(LogLevel::Debug, "suffix",
                       "%s/%s suffix drafts accepted (%.1f%%) in %s rounds, %s of them under a line prefix",
                       fmt_n(r.suffix_accepted_tokens).c_str(), fmt_n(r.suffix_drafted_tokens).c_str(),
                       r.suffix_drafted_tokens > 0
                           ? 100.0 * (double)r.suffix_accepted_tokens / (double)r.suffix_drafted_tokens
                           : 0.0,
                       fmt_n(r.suffix_rounds).c_str(), fmt_n(r.suffix_line_rounds).c_str());
    }
    const BackendStats &b = r.backend;
    // The n-gram (PLE) table's rows: from the RAM row cache, else read from the table file - on demand inside a
    // forward, or ahead of it by a prefetch. A forward that reached the PLE layer before its rows waited.
    const LogLevel ple_level = b.ple_wait_seconds > 1.0 ? LogLevel::Warning : LogLevel::Debug;
    if (b.ple_gathers > 0 && log_enabled(ple_level))
        slog_event(ple_level, "ple", "%s/%s distinct cached (%.1f%%), %s read, %s prefetched, %s deduped; forwards "
                   "waited %sx, %s s (max %s s); gather %s s, prefetch %s s (%s skipped)",
                   fmt_n(b.ngram_rows_cached).c_str(), fmt_n(b.ngram_rows_unique).c_str(),
                   b.ngram_rows_unique > 0 ? 100.0 * (double)b.ngram_rows_cached / (double)b.ngram_rows_unique : 0.0,
                   fmt_n(b.ngram_rows_read).c_str(), fmt_n(b.ngram_rows_prefetched).c_str(),
                   fmt_n(b.ngram_rows_deduped).c_str(), fmt_n(b.ple_waits).c_str(),
                   fmt_rate(b.ple_wait_seconds, 3).c_str(), fmt_rate(b.ple_wait_max_seconds, 3).c_str(),
                   fmt_rate(b.ple_gather_seconds, 3).c_str(), fmt_rate(b.ple_prefetch_seconds, 3).c_str(),
                   fmt_n(b.ple_prefetch_skipped).c_str());
    if (r.dropped_partial_call)
        slog_event(LogLevel::Warning, "tools", "a tool call was still open when the generation ended (%s)",
                   r.finish_reason.c_str());
}

// A request's last line, after its cache saves: how it ended and the times and rates a client sees -
// "done    stop total=6.68s ttft=1.27s prefill=2669t/s gen=464tok@85.5t/s mtp=78.4%". An error is an error line
// (err= says why), a cancel a warning.
void log_done(const GenerationResult &r) {
    const LogLevel level = r.finish_reason == "error"       ? LogLevel::Error
                           : r.finish_reason == "cancelled" ? LogLevel::Warning
                                                            : LogLevel::Info;
    LogEvent ev(level, "done");
    if (!ev.on()) return;
    ev.word("finish", r.finish_reason.empty() ? "-" : r.finish_reason).num("total", r.total_ms / 1e3, 2, "s");
    if (r.queue_ms >= 10) ev.num("queue", r.queue_ms / 1e3, 2, "s");
    if (r.first_token_ms > 0) ev.num("ttft", r.first_token_ms / 1e3, 2, "s");
    // The prefill rate only for a real prefill: below ~1k new tokens the time is mostly fixed cost and the rate
    // misleads (the same gate as /metrics' prefill_tokens_big).
    const int64_t fresh = r.prompt_tokens - r.cached_tokens;
    if (fresh >= 1024 && r.prompt_ms > 0) ev.num("prefill", (double)fresh / (r.prompt_ms / 1e3), 0, "t/s");
    // The decode rate counts the tokens after the first; one token (or no decode time) has none: gen=1tok@-t/s.
    if (r.completion_tokens > 0)
        ev.rate("gen", r.completion_tokens,
                r.decode_ms > 0 && r.completion_tokens > 1 ? (r.completion_tokens - 1) / (r.decode_ms / 1e3)
                                                           : std::numeric_limits<double>::quiet_NaN(),
                1);
    if (r.reasoning_tokens > 0) ev.num("think", (long long)r.reasoning_tokens);
    if (r.mtp_drafted_tokens > 0)
        ev.num("mtp", 100.0 * (double)r.mtp_accepted_tokens / (double)r.mtp_drafted_tokens, 1, "%");
    if (r.tool_calls > 0) ev.num("calls", (long long)r.tool_calls);
    if (!r.concurrent_peers.empty()) ev.add(log_peers_field(r.concurrent_peers));
    if (!r.error.empty()) ev.str("err", r.error);
    ev.emit();
}

}  // namespace

namespace {
// Bins a sample into a histogram: the first bucket whose edge reaches it; the last bucket is the +Inf overflow.
void hist_add(int64_t *h, double v) {
    int i = 0;
    while (i < (int)(sizeof kHistEdges / sizeof *kHistEdges) && v > kHistEdges[i]) ++i;
    ++h[i];
}
}  // namespace

// The 60-second ring. A bin holds one second; win_sec_ is the second of the last rotation, and a rotation clears
// every bin the clock passed (a silent minute leaves nothing behind). All under mu_.
void Engine::win_rotate(double t) const {
    const int64_t sec = (int64_t)std::floor(t);
    if (win_sec_ < 0) {  // the first touch: nothing to clear, start folding from here
        win_sec_ = sec, wall_flush_t_ = t;
        return;
    }
    for (int64_t s = std::max(win_sec_ + 1, sec - 59); s <= sec; ++s) win_bins_[((s % 60) + 60) % 60] = WinBin{};
    if (sec > win_sec_) win_sec_ = sec;
}

// Folds [wall_flush_t_, t] into the bins' wall_* with the current active counts - so callers fold before changing
// the counts, and the union of the slots' intervals lands in the bins exactly (ticks at >= 25 Hz keep any
// within-tick change of state invisible at this resolution).
void Engine::wall_fold(double t) const {
    win_rotate(t);
    if (t <= wall_flush_t_) return;  // a cross-thread now_s() race must never roll the flush point back
    for (double a = std::max(wall_flush_t_, (double)(win_sec_ - 59)); a < t;) {
        const double b = std::min(std::floor(a) + 1.0, t);
        const int64_t sec = (int64_t)std::floor(a);
        WinBin &bin = win_bins_[((sec % 60) + 60) % 60];
        if (active_decodes_ > 0) bin.wall_decode_s += b - a;
        if (active_turns_ > 0) bin.wall_turn_s += b - a;
        a = b;
    }
    wall_flush_t_ = t;
}

void Engine::win_step(Slot &sl, double t, int64_t tokens, int64_t steps) {
    wall_fold(t);
    const double dt = std::max(0.0, t - sl.last_step_t);
    sl.last_step_t = t;
    WinBin &bin = win_bins_[((win_sec_ % 60) + 60) % 60];
    bin.decode_s += dt, bin.turn_s += dt, bin.tokens += tokens, bin.verify_steps += steps;
}

void Engine::win_finish(double t, double ttft_s, double turn_dur_s, double decode_dur_s, int64_t steps,
                        bool has_ttft) {
    wall_fold(t);
    WinBin &bin = win_bins_[((win_sec_ % 60) + 60) % 60];
    bin.turn_s += std::max(0.0, turn_dur_s - decode_dur_s);  // the prefill part: decode's was ticked per step
    bin.verify_steps += steps;
    bin.turn_dur_s += turn_dur_s, bin.reqs += 1;
    if (has_ttft) bin.ttft_s += ttft_s;
}

void Engine::begin_turn(Slot &sl, double t) {
    std::lock_guard<std::mutex> lock(mu_);
    if (sl.in_turn) return;
    wall_fold(t);  // before the counts change: [flush, t] belongs to the old state
    sl.in_turn = true;
    sl.in_prefill = true;
    sl.peers.clear();
    sl.turn_start = t;
    for (const auto &o : slots_) {
        if (o.get() != &sl && o->in_turn && o->running_id > 0 && (o->in_prefill || o->in_decode)) {
            record_peer(sl.peers, o->running_id, o->index, o->in_prefill, o->in_decode);
            record_peer(o->peers, sl.running_id, sl.index, /*prefill=*/true, /*decode=*/false);
        }
    }
    if (active_prefills_++ == 0) prefill_busy_since_ = t;
    if (active_turns_++ == 0) turn_busy_since_ = t;
}

void Engine::end_turn(Slot &sl, double t, std::vector<PeerOverlap> *peers_out) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!sl.in_turn) return;
    wall_fold(t);
    if (peers_out) *peers_out = std::move(sl.peers);
    sl.peers.clear();
    sl.in_turn = false;
    sl.in_prefill = false;
    const double dt = std::max(0.0, t - sl.turn_start);
    stats_.turn_seconds += dt;
    sl.turn_seconds += dt;
    sl.last_turn_seconds = dt;
    if (!sl.in_decode && --active_prefills_ == 0) stats_.prefill_wall_seconds += std::max(0.0, t - prefill_busy_since_);
    if (--active_turns_ == 0) stats_.turn_wall_seconds += std::max(0.0, t - turn_busy_since_);
}

void Engine::begin_decode(Slot &sl, double t) {
    std::lock_guard<std::mutex> lock(mu_);
    if (sl.in_decode) return;
    wall_fold(t);
    sl.in_prefill = false;
    sl.in_decode = true;
    sl.decode_start = t;
    sl.last_step_t = t;  // the ring's first tick measures from here
    for (const auto &o : slots_) {
        if (o.get() != &sl && o->in_turn && o->running_id > 0 && (o->in_prefill || o->in_decode)) {
            record_peer(sl.peers, o->running_id, o->index, o->in_prefill, o->in_decode);
            record_peer(o->peers, sl.running_id, sl.index, /*prefill=*/false, /*decode=*/true);
        }
    }
    if (sl.in_turn && --active_prefills_ == 0) stats_.prefill_wall_seconds += std::max(0.0, t - prefill_busy_since_);
    if (active_decodes_++ == 0) decode_busy_since_ = t;
}

void Engine::end_decode(Slot &sl, double t) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!sl.in_decode) return;
    wall_fold(t);
    sl.in_decode = false;
    const double dt = std::max(0.0, t - sl.decode_start);
    stats_.decode_seconds += dt;
    sl.decode_seconds += dt;
    // The ring's decode tail: the time since the last step tick (its forwards land at finish).
    {
        const double sdt = std::max(0.0, t - sl.last_step_t);
        sl.last_step_t = t;
        WinBin &bin = win_bins_[((win_sec_ % 60) + 60) % 60];
        bin.decode_s += sdt, bin.turn_s += sdt;
    }
    if (sl.in_turn && active_prefills_++ == 0) prefill_busy_since_ = t;  // the turn ends right after; momentary, never folded
    if (--active_decodes_ == 0) stats_.decode_wall_seconds += std::max(0.0, t - decode_busy_since_);
}

std::vector<PeerOverlap> Engine::snapshot_active_peers(const Slot &sl) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<PeerOverlap> active;
    for (const auto &o : slots_) {
        if (o.get() != &sl && o->in_turn && o->running_id > 0 && (o->in_prefill || o->in_decode))
            active.push_back({o->running_id, o->index, o->in_prefill, o->in_decode});
    }
    return active;
}

void Engine::run(Job &job, Slot &sl) {
    GenerationRequest &req = job.req;
    const bool is_greedy = (req.sampling.temperature == 0.0);
    const MtpRuntimeConfig mtp_cfg = get_mtp_config(is_greedy);
    const Options::MtpGateRule active_gate = mtp_cfg.gate_rule;
    GenerationSink &sink = *job.sink;
    GenerationResult res;
    int64_t generated_counted = 0;  // of res.completion_tokens, already in stats_.generated_tokens (per decode step)
    int64_t forwards_counted = 0;   // of res.decode_forwards, already in stats_.mtp_verify_steps (per decode step)
    const double t_start = now_s();
    struct TurnGuard {
        Engine &e;
        Slot &sl;
        GenerationResult &res;
        bool open = true;
        explicit TurnGuard(Engine &e, Slot &sl, GenerationResult &res, double t) : e(e), sl(sl), res(res) {
            e.begin_turn(sl, t);
        }
        void end(double t) {
            if (!open) return;
            open = false;
            e.end_decode(sl, t);
            e.end_turn(sl, t, &res.concurrent_peers);
        }
        ~TurnGuard() {
            if (open) end(now_s());
        }
    } turn_guard{*this, sl, res, t_start};
    res.queue_ms = (t_start - job.enqueued) * 1e3;
    res.prompt_tokens = (int64_t)req.prompt.size();
    sl.be->reset_ple_wait_max();
    if (sl.proxy) sl.proxy->begin_request();  // however the last one ended, its prefill rows are not this one's
    const BackendStats b0 = sl.be->backend_stats();
    // The request's log lines (common/log.hpp; this thread's lines carry req=<id> slot=<n>): the debug detail now -
    // the HTTP layer's "request" fields, why this slot - the info "start" line once the resume point is known
    // (cached=), and the "done" line after the saves, whichever way run() returns (a request that failed before
    // its resume gets its start line there, without cached=).
    if (log_enabled(LogLevel::Debug)) {
        LogEvent(LogLevel::Debug, "request").add(req.log.detail).emit();
        if (!job.slot_why.empty()) slog_event(LogLevel::Debug, "slot", "%s", job.slot_why.c_str());
        if (!options_.degraded.empty())
            slog_event(LogLevel::Debug, "degraded", "performance degraded - %s (the startup warnings say what each "
                       "costs)", options_.degraded.c_str());
    }
    bool start_logged = false;
    const auto log_start = [&](int64_t cached) {
        if (start_logged) return;
        start_logged = true;
        LogEvent ev(LogLevel::Info, "start");
        if (!ev.on()) return;
        ev.add(req.log.route).num("prompt", (long long)req.prompt.size());
        if (cached >= 0) ev.num("cached", (long long)cached);
        ev.add(req.log.start);
        const auto active = snapshot_active_peers(sl);
        if (!active.empty()) ev.add(log_peers_field(active));
        ev.emit();
    };
    struct BlockEnd {
        const GenerationResult &r;
        const decltype(log_start) &start;
        TurnGuard &tg;
        ~BlockEnd() {
            tg.end(now_s());
            start(-1);
            log_done(r);
        }
    } block_end{res, log_start, turn_guard};
    bool finished = false;  // finish() ran once: the stats counted, the result delivered (or its delivery was
                            // attempted) - it is never re-counted and never re-delivered
    double cache_load_s = 0;  // the state-restore phase (measured around resume_point); finish() books it
    int resume_src = kResumeCold;  // where resume_point found the state (faf_agg_resume_total{source})
    const auto finish = [&](const std::string &reason) {
        if (finished) {  // the catch reached finish a second time: the first one's delivery happened (or threw in
                         // the sink - result_sent then says) - keep the first result, log the second trouble
            slog_event(LogLevel::Error, "error", "after the result was already delivered (reason '%s'): the failure "
                       "handling itself failed - keeping the first result", reason.c_str());
            return;
        }
        finished = true;
        res.finish_reason = reason;
        if (req.capture_tokens) {
            res.tokens = sl.seq;
        }
        const double t_done = now_s();
        res.total_ms = (t_done - job.enqueued) * 1e3;
        turn_guard.end(t_done);
        const BackendStats b = sl.be->backend_stats();
        res.backend.ngram_rows_requested = b.ngram_rows_requested - b0.ngram_rows_requested;
        res.backend.ngram_rows_unique = b.ngram_rows_unique - b0.ngram_rows_unique;
        res.backend.ngram_rows_cached = b.ngram_rows_cached - b0.ngram_rows_cached;
        res.backend.ngram_rows_read = b.ngram_rows_read - b0.ngram_rows_read;
        res.backend.ngram_rows_prefetched = b.ngram_rows_prefetched - b0.ngram_rows_prefetched;
        res.backend.ngram_rows_deduped = b.ngram_rows_deduped - b0.ngram_rows_deduped;
        res.backend.ple_prefetches = b.ple_prefetches - b0.ple_prefetches;
        res.backend.ple_prefetch_skipped = b.ple_prefetch_skipped - b0.ple_prefetch_skipped;
        res.backend.ple_prefetch_seconds = b.ple_prefetch_seconds - b0.ple_prefetch_seconds;
        res.backend.ple_gathers = b.ple_gathers - b0.ple_gathers, res.backend.ple_waits = b.ple_waits - b0.ple_waits;
        res.backend.ple_gather_seconds = b.ple_gather_seconds - b0.ple_gather_seconds;
        res.backend.ple_wait_seconds = b.ple_wait_seconds - b0.ple_wait_seconds;
        res.backend.ple_wait_max_seconds = b.ple_wait_max_seconds;
        {
            std::lock_guard<std::mutex> lock(mu_);
            (reason == "error" ? stats_.requests_error : reason == "cancelled" ? stats_.requests_cancelled : stats_.requests_ok)++;
            const int64_t rem_gen = res.completion_tokens - generated_counted;
            stats_.generated_tokens += rem_gen;  // the rest of the per-step count
            sl.decode_tokens += rem_gen;
            stats_.mtp_drafted_tokens += res.mtp_drafted_tokens;
            sl.mtp_drafted += res.mtp_drafted_tokens;
            stats_.think_nudges += res.think_nudges;
            stats_.think_end_blocked += res.think_end_blocked;
            stats_.text_end_blocked += res.text_end_blocked;
            stats_.written_tool_calls += res.ends_on_written_call ? 1 : 0;
            switch (res.cut_tail) {
                case TailRule::Span: ++stats_.cut_tail_span; break;
                case TailRule::Fence: ++stats_.cut_tail_fence; break;
                case TailRule::Hashes: ++stats_.cut_tail_hashes; break;
                case TailRule::Call: ++stats_.cut_tail_call; break;
                case TailRule::Punctuation: ++stats_.cut_tail_punctuation; break;
                case TailRule::Heading: ++stats_.cut_tail_heading; break;
                case TailRule::Finished: break;
            }
            stats_.think_closed_for_call += res.think_closed_for_call;
            stats_.mtp_accepted_tokens += res.mtp_accepted_tokens;
            sl.mtp_accepted += res.mtp_accepted_tokens;
            ++stats_.completed_requests;
            ++sl.turn_requests;
            if (sl.last_turn_seconds > 0) sl.last_turn_tps = (double)res.completion_tokens / sl.last_turn_seconds;
            if (res.decode_ms > 0 && res.completion_tokens > 1)
                sl.last_decode_tps = (double)(res.completion_tokens - 1) / (res.decode_ms / 1e3);
            // The time contract (serve/engine.hpp EngineStats): ttft is measured (first token - enqueue), the
            // components beside it were measured at their sites; the forwards after the last step tick close the
            // verify count; the ring gets the request's ttft and turn duration.
            const double q_s = res.queue_ms / 1e3, ttft_s = res.first_token_ms / 1e3;
            stats_.queue_seconds += q_s, sl.queue_seconds += q_s;
            if (ttft_s > 0) {
                stats_.ttft_seconds += ttft_s, sl.ttft_seconds += ttft_s, sl.last_ttft_seconds = ttft_s;
                hist_add(stats_.ttft_hist, ttft_s), stats_.ttft_hist_sum += ttft_s, ++stats_.ttft_hist_n;
            }
            hist_add(stats_.turn_hist, sl.last_turn_seconds), stats_.turn_hist_sum += sl.last_turn_seconds;
            ++stats_.resume_by[resume_src];
            const int64_t fwd = res.decode_forwards - forwards_counted;
            forwards_counted = res.decode_forwards;
            stats_.mtp_verify_steps += fwd, sl.verify_steps += fwd;
            win_finish(t_done, ttft_s, sl.last_turn_seconds, res.decode_ms / 1e3, fwd, ttft_s > 0);
        }
        log_detail(res);
        job.result_sent = true;  // the worker's guard leaves the one-delivery duty to this call
        job.finish_reason = res.finish_reason;
        sink.on_done(res);       // sinks must not throw (GenerationSink's contract, serve/engine.hpp)
    };
    // A failed forward leaves the session unusable until reset: start clean for the next request.
    const auto fail_clean = [&](const std::exception &e) {
        slog_event(LogLevel::Error, "error", "%s", e.what());
        try {
            sl.be->reset();
        } catch (const std::exception &e2) {
            slog_event(LogLevel::Error, "error", "the reset after it failed too: %s", e2.what());
        }
        sl.seq.clear();
        res.error = e.what();
        finish("error");
    };
    try {
        sink.on_start();
        {  // this request decides user_pos (before its finish): nothing of the previous one carries over
            std::lock_guard<std::mutex> lock(mu_);
            sl.user_pos = -1;
        }
        // Image prompt: resume / cache matching and sl.seq run on the key stream (image_pad
        // runs replaced by content-derived pseudo ids, serve/vision_request.cpp), the forwards on the real
        // ids. Text prompts: both are req.prompt - the path is bit-identical and allocation-free.
        const bool has_images = !req.image_pos3.empty();
        FAF_CHECK(has_images == !req.prefill_images.empty(),
                    "Engine::run: ", req.prefill_images.size(), " prefill images with ",
                    req.image_pos3.size() / 3, " triple rows - an image prompt carries both");
        if (has_images) {
            FAF_CHECK(sl.be->has_vision(), "Engine::run: an image prompt on a backend without a vision tower");
            FAF_CHECK(req.image_pos3.size() == 3 * req.prompt.size(),
                        "Engine::run: ", req.image_pos3.size() / 3, " walk rows for a prompt of ",
                        req.prompt.size());
            FAF_CHECK(!req.cache_key.empty() && req.cache_key.size() == req.prompt.size(),
                        "Engine::run: an image prompt must carry its cache-key stream (",
                        req.cache_key.size(), " ids for a prompt of ", req.prompt.size(), ")");
            for (const PrefillImage &im : req.prefill_images)
                FAF_CHECK(im.row_start >= 0 && im.rows >= 1 && im.row_start + im.rows <= (int64_t)req.prompt.size() &&
                                im.prefill.grid_t == 1 && im.prefill.grid_h >= 2 && im.prefill.grid_w >= 2,
                            "Engine::run: image block rows [", im.row_start, ", ", im.row_start + im.rows,
                            ") outside the prompt of ", req.prompt.size(), " (grid ", im.prefill.grid_h, "x",
                            im.prefill.grid_w, ")");
        }
        const std::vector<int32_t> &prompt = has_images ? req.cache_key : req.prompt;
        const int64_t P = (int64_t)prompt.size();
        const int64_t live_common = common_token_prefix(sl.seq, prompt);  // before resume_point moves the live session
        const int64_t live_n = (int64_t)sl.seq.size();
        const double t_resume0 = now_s();
        int64_t start = resume_point(sl, prompt, live_common, resume_src, !has_images);
        cache_load_s = now_s() - t_resume0;  // the state-restore phase (lookup + load; nothing for a live resume)
        if (has_images && start > 0) {  // a state saved mid-image (or a key collision): the image rows would
            bool mid_image = false;     // not be in it - prefill the whole prompt instead
            for (const PrefillImage &im : req.prefill_images)
                mid_image |= start > im.row_start && start < im.row_start + im.rows;
            if (mid_image) {
                sl.be->reset();
                sl.seq.clear();
                resume_src = kResumeCold;  // the booked resume source must match what actually runs: a full prefill
                if (log_enabled(LogLevel::Debug))
                    slog_event(LogLevel::Debug, "resume", "lost: a saved state ends inside an image block - all %s "
                               "tokens prefilled", fmt_n(P).c_str());
                start = 0;
            }
        }
        report_resume_loss(prompt, start, live_common, live_n, req.id);
        res.cached_tokens = start;
        log_start(start);
        // Snapshot points: the prompt's last <|im_start|> (where the generation prompt begins; the next turn resumes
        // there), its second-to-last <|im_start|> (the start of the last user message - the user-turn
        // checkpoint: a client rewriting that message, e.g. dropping a reminder it appended, still matches everything
        // before it), and - for the disk cache - the second <|im_start|> overall (the end of the system
        // prompt, shared by every conversation that has it), unless the disk already holds that prefix.
        int64_t cut = -1, ustart = -1, sys = -1;
        if (tok_.is_tekken()) {
            // Tekken v15 has no <|im_start|> before assistant replies (only [INST] on user turns and
            // [TOOL_RESULTS] on tool turns). The reply starts at P - or P - 2 when non-thinking appended
            // [THINK][/THINK], which render_chat_mistral5 omits in history when reasoning is empty.
            cut = (P > 2 && prompt[(size_t)(P - 2)] == think_start_ && prompt[(size_t)(P - 1)] == think_end_)
                      ? P - 2
                      : P;
            // First [INST] (k > 0) ends the shared system/tools/settings prefix; last [INST] starts the
            // last user message (equal to sys on turn 1, so ust > sys holds from turn 2 on).
            for (int64_t k = P - 1; k > 0; --k)
                if (prompt[(size_t)k] == im_start_) {
                    if (ustart < 0) ustart = k;
                    sys = k;
                }
        } else {
            for (int64_t k = P - 1; k > 0; --k)
                if (prompt[(size_t)k] == im_start_) {
                    if (cut < 0) cut = k;
                    else if (ustart < 0) ustart = k;
                    sys = k;
                }
            // A prompt without <|im_start|> (a raw /v1/completions prompt): the turn point is the prompt's end, so a
            // next request that extends it - a benchmark priming a context, then adding to it - resumes there instead of
            // prefilling the primed part again. Chat prompts always have one; nothing changes for them.
            if (cut < 0) cut = P;
        }
        const bool save_sys = cache_ && sys > start && sys < cut && !cache_->contains(prompt.data(), sys);
        // The user-turn checkpoint: only for user turns, only past the system prefix (the first user message's
        // start is the system entry) and not behind the resume point (then it was saved by an earlier request).
        const int64_t ust = cache_ && req.user_turn && ustart > sys && ustart >= start ? ustart : -1;
        // Logits rows as the sampler takes them: for greedy / top_k 1..20 (the served defaults) each row's top 20
        // candidates, reduced where the logits are (kernels/logits_topk on the real model) - ~160 bytes a row to the
        // host instead of ~1 MB and a full-row scan; same tokens either way.
        // Other truncations (top_k off with min_p - Mistral 5's card) keep the 2-stage head too where the backend can
        // hand back its exact shortlist: shortlist rows where they cover the params, full rows where they do not.
        const Sampler probe_sampler(req.sampling, tok_.size());
        const bool top_cands = probe_sampler.takes_candidates() && !req.logprobs;
        const bool shortlist = !top_cands && !req.logprobs && sl.be->supports_shortlist() &&
                               probe_sampler.shortlist_may_cover();
        const bool cands = top_cands || shortlist;
        const auto shortlist_spec = shortlist ? std::make_shared<const SamplingParams>(req.sampling) : nullptr;
        const int64_t n_valid = tok_.size();
        LogitRows logits;
        // Structured output (response_format / tool_choice): every logits row from the prompt's last one on is masked
        // to what the grammar allows there (serve/structured_output.hpp); `so` follows each generated or fed token.
        std::unique_ptr<StructuredOutput> so;
        if (req.grammar)
            so = std::make_unique<StructuredOutput>(req.grammar, masker_, tok_, think_end_, std::vector<int32_t>{im_end_, eot_},
                                                    !req.parser.thinking);
        LogitMasks row_masks;  // the masks of the forward being made (kept alive across the call)
        // The request's logit bias rides along on every sampled forward (LogitMasks::bias), with or without masks.
        const bool biased = req.logit_bias != nullptr && !req.logit_bias->empty();
        const Sampler *live_sampler = &probe_sampler;
        const auto masks_for = [&](const std::vector<int32_t> &pending) -> const LogitMasks * {
            if (!so && !biased && !shortlist) return nullptr;
            row_masks = so ? so->masks_for(pending) : LogitMasks{};
            if (biased) row_masks.bias = req.logit_bias;
            row_masks.shortlist = shortlist_spec;
            row_masks.shortlist_sampler = shortlist ? live_sampler : nullptr;
            return &row_masks;
        };
        // A chunk ends at the backend's max chunk, and at the turn / user-start / system snapshot points.
        // An image prompt also ends at the image block edges: one forward carries one whole block
        // (the one-image-per-forward contract), and a block ends at a max-chunk multiple before any
        // forward can start inside it - so every image forward is exactly the block, the text before it in
        // the forward it follows.
        auto block_for = [&](int64_t pos) -> const PrefillImage * {
            for (const PrefillImage &im : req.prefill_images)
                if (im.row_start <= pos && pos < im.row_start + im.rows) return &im;
            return nullptr;
        };
        auto chunk_end = [&](int64_t pos, bool *was_clamped = nullptr) {
            int64_t step = sl.be->max_chunk();
            bool clamped = false;
            if (options_.shared_chunk > 0 && arbiter_->others_decoding(sl.index) && options_.shared_chunk < step) {
                step = options_.shared_chunk;
                clamped = true;
            }
            if (has_images) {
                if (const PrefillImage *im = block_for(pos)) {
                    step = std::max(step, im->rows);
                    clamped = false;
                }
            }
            int64_t end = std::min(P, pos + step);
            if (cut > pos && cut < end) end = cut;
            if (ust > pos && ust < end) end = ust;
            if (save_sys && sys > pos && sys < end) end = sys;
            if (has_images) {
                if (const PrefillImage *im = block_for(pos)) {
                    const int64_t blk_end = im->row_start + im->rows;
                    FAF_CHECK(blk_end <= end, "Engine::run: the image block at row ", im->row_start,
                                " ends at ", blk_end, ", past the forward end ", end, " (max chunk ",
                                sl.be->max_chunk(), ") - the block must fit one forward");
                    end = blk_end;
                }
                for (const PrefillImage &im : req.prefill_images)
                    if (im.row_start > pos && im.row_start < end) end = im.row_start;
            }
            if (was_clamped) *was_clamped = clamped && end < P && end == pos + step;
            return end;
        };
        const double t_prefill = now_s();
        const auto progress = [&](int64_t pos) { sink.on_prefill({P, start, pos, (now_s() - t_prefill) * 1e3}); };
        progress(start);
        if (start == cut)  // resumed exactly at the reply start (e.g. Tekken non-thinking P - 2): keep kTurnSlot pinned
            sl.be->save_snapshot(LmBackend::kTurnSlot);
        if (start == ust)  // resumed exactly at the user turn: its start state is the live state right now
            sl.be->save_snapshot(LmBackend::kUserSlot);
        for (int64_t pos = start; pos < P;) {
            bool chunk_shared = false;
            const int64_t end = chunk_end(pos, &chunk_shared);
            if (chunk_shared) ++res.shared_prefill_chunks;
            if (end < P)  // the real ids: the lookahead feeds ple_ngram_ids, and the negative cache-key ids
                sl.be->set_lookahead(std::vector<int32_t>(req.prompt.begin() + end,  // are matchers, never model
                                  req.prompt.begin() + chunk_end(end)));          // inputs (vision)
            if (!ensure_kv_pages_for(sl, end)) throw runtime::KvPoolExhaustedError("KV page pool exhausted");
            if (const PrefillImage *im = block_for(pos)) {  // the whole block (chunk_end checked), in one forward
                FAF_CHECK(pos == im->row_start && end == im->row_start + im->rows,
                            "Engine::run: the image forward covers rows [", pos, ", ", end, "), the block is [",
                            im->row_start, ", ", im->row_start + im->rows, ")");
                PrefillImage decoded;  // an image the HTTP layer knew (no pixels) that the resume didn't cover
                if (im->prefill.pixel_values.empty()) {
                    FAF_CHECK(static_cast<bool>(im->prefill.decode), "Engine::run: the image block at row ",
                                im->row_start, " (grid ", im->prefill.grid_h, "x", im->prefill.grid_w,
                                ") carries neither pixel_values nor a decode - the request layer must give one");
                    const double t_dec = now_s();
                    decoded.prefill.pixel_values = im->prefill.decode();
                    decoded.prefill.grid_t = im->prefill.grid_t;
                    decoded.prefill.grid_h = im->prefill.grid_h, decoded.prefill.grid_w = im->prefill.grid_w;
                    decoded.row_start = im->row_start, decoded.rows = im->rows;
                    if (log_enabled(LogLevel::Debug))
                        slog_event(LogLevel::Debug, "vision", "image at row %s decoded at prefill (%lldx%lld grid, "
                                   "%.0f ms): the resume stopped before it", fmt_n(im->row_start).c_str(),
                                   (long long)im->prefill.grid_h, (long long)im->prefill.grid_w, (now_s() - t_dec) * 1e3);
                    im = &decoded;
                }
                logits = sl.be->forward_image_prefill(
                    std::vector<int32_t>(req.prompt.begin() + pos, req.prompt.begin() + end), *im,
                    std::vector<int64_t>(req.image_pos3.begin() + 3 * pos, req.image_pos3.begin() + 3 * end),
                    (end == P && !req.prefill_only) ? 1 : 0, cands, n_valid,
                    (end == P && !req.prefill_only) ? masks_for({}) : nullptr);
            } else {
                const std::vector<int32_t> ids(req.prompt.begin() + pos, req.prompt.begin() + end);
                const int64_t n_logits = (end == P && !req.prefill_only) ? 1 : 0;
                const auto *masks = n_logits ? masks_for({}) : nullptr;
                if (sl.proxy) {
                    // Another slot can start decoding after chunk_end() but before we acquire the GPU.
                    if (!sl.proxy->try_prefill(ids, n_logits, cands, n_valid, masks, options_.shared_chunk, logits))
                        continue;
                } else {
                    logits = sl.be->forward_rows(ids, n_logits, cands, n_valid, masks);
                }
            }
            sl.seq.insert(sl.seq.end(), prompt.begin() + pos, prompt.begin() + end);
            {  // per chunk, so /metrics' prefill counter moves during a long prefill
                std::lock_guard<std::mutex> lock(mu_);
                stats_.prefill_tokens += end - pos;
                sl.prefill_tokens += end - pos;
            }
            pos = end;
            if (!has_images && pos >= runtime::kKvPageSize && (pos & runtime::kKvPageMask) == 0)
                sl.be->publish_shared_prefix(prompt, pos);
            if (pos == cut) sl.be->save_snapshot(LmBackend::kTurnSlot);
            if (pos == ust) sl.be->save_snapshot(LmBackend::kUserSlot);
            if (save_sys && pos == sys) sl.be->save_snapshot(LmBackend::kSystemSlot);
            progress(pos);
            if (pos < P && sink.cancelled()) {
                res.prompt_ms = (now_s() - t_start) * 1e3;
                return finish("cancelled");
            }
        }
        const double t_first = now_s();
        res.prompt_ms = (t_first - t_start) * 1e3;
        res.first_token_ms = (t_first - job.enqueued) * 1e3;
        // The prefill as it ends (debug: the done line carries the rate). The rate only for a real prefill: below ~1k
        // tokens the time is mostly fixed cost and the rate misleads.
        {
            LogEvent ev(LogLevel::Debug, "prefill");
            if (ev.on()) {
                ev.num("new", (long long)(P - start)).num("time", res.prompt_ms / 1e3, 2, "s");
                if (P - start >= 1024 && res.prompt_ms > 0) ev.num("rate", (double)(P - start) / (res.prompt_ms / 1e3), 0, "t/s");
                if (res.shared_prefill_chunks > 0) ev.num("shared_chunks", (long long)res.shared_prefill_chunks);
                ev.emit();
            }
        }
        {
            // prompt_ms spans cache_load + prefill (vision runs inside the prefill forwards): the contract
            // (EngineStats) splits it into cache_load + vision + prefill, all measured, summing to ttft - queue.
            const double v_s = std::max(0.0, sl.be->backend_stats().vision_tower_seconds - b0.vision_tower_seconds);
            const double prefill_s = std::max(0.0, res.prompt_ms / 1e3 - cache_load_s - v_s);
            std::lock_guard<std::mutex> lock(mu_);
            stats_.prompt_tokens += P, stats_.cached_tokens += start;  // prefill_tokens: per chunk above
            stats_.cache_load_seconds += cache_load_s, sl.cache_load_seconds += cache_load_s;
            stats_.vision_seconds += v_s;
            stats_.prefill_seconds += prefill_s, sl.prefill_seconds += prefill_s;
            if (P - start >= 1024 && prefill_s > 0) {  // the log's "-" gate: below it the rate is fixed cost
                stats_.prefill_tokens_big += P - start, stats_.prefill_seconds_big += prefill_s;
                sl.last_prefill_tps = (double)(P - start) / prefill_s;
            }
        }
        if (req.prefill_only) {
            finish("stop");
            if (cache_) {
                const double t0 = now_s();
                const auto save = [&](int slot, int64_t n, PromptCache::Kind kind, const char *what) {
                    save_state(sl, prompt.data(), slot, n, kind, what, req.one_shot, req.id);
                };
                if (save_sys) save(LmBackend::kSystemSlot, sys, PromptCache::Kind::System, "the system prompt's end");
                if (ust >= 0) save(LmBackend::kUserSlot, ust, PromptCache::Kind::Checkpoint, "the last user message's start");
                save(LmBackend::kTurnSlot, cut, PromptCache::Kind::Turn, "the prewarmed prompt");
                std::lock_guard<std::mutex> lock(mu_);
                stats_.export_seconds += now_s() - t0;
            }
            return;
        }
        // Decoding from here: with several slots the arbiter waits for this slot's verifies to batch them. Ended
        // when the decode loop ends - not held through the response write and the prompt cache's export, where
        // the other slots would still defer to it (shared prefill chunks) with the GPU free.
        struct Decoding {
            Engine &e;
            Slot &sl;
            SeqBackend *p;
            explicit Decoding(Engine &e, Slot &sl, SeqBackend *q, double t) : e(e), sl(sl), p(q) {
                if (p) p->set_decoding(true);
                e.begin_decode(sl, t);
            }
            void end(double t) {
                if (p) p->set_decoding(false);
                p = nullptr;
                e.end_decode(sl, t);
            }
            ~Decoding() { end(now_s()); }
        } decoding{*this, sl, sl.proxy.get(), t_first};

        Sampler sampler(req.sampling, tok_.size());
        live_sampler = &sampler;
        OutputParser::Config parser_cfg = req.parser;
        // Literal tags (config literal-tags) - not under a response_format grammar, whose think-block end is the token.
        parser_cfg.literal_tags = options_.literal_tags && !so;
        OutputParser parser(tok_, parser_cfg);
        ThinkWatch watch{options_.think_nudge_policy};
        // The think-block guard: no end of turn while the think block or a tool call is open - the model reaches for
        // <|im_end|> when it means to name a tag in inline code (`</tool_call>`) or in code it writes into a call
        // (`id_of("<|im_end|>")`), ending the turn mid thought or mid call.
        const std::vector<int32_t> end_ids{im_end_, eot_};
        // Where the text stood at the last veto (-1: none yet): the guard spends another only on text written since.
        int64_t text_veto_at = -1;
        const auto guard = [&](LogitRows &rows, int64_t r) {
            if (options_.think_end_guard && (parser.in_reasoning() || (!tok_.is_tekken() && parser.in_call())) &&
                ban_tokens(rows, r, end_ids))
                ++res.think_end_blocked;
            // The same mistake in the channel the answer is written in: the turn ends because an end of turn was the
            // top token after `### 7`, and the client reads six missing sections as a finished answer. Never while a
            // call is open (the guard above owns that), never once one went out (a turn that called something is
            // over, however its last sentence looked), never under a response_format grammar (which owns the
            // structure - and whose end-of-generation mask llama.cpp refuses to combine with a ban, see
            // common/sampling.cpp), never in an answer too short for a missing tail to be worth a stray token, and
            // never twice in a row on the same text: a model that answers a veto with white space or nothing at all
            // has said its piece, so the next one is refused and the cap bounds the rest.
            // A call written out instead of made is a tail no rule about prose recognises, and the model is waiting
            // for a result that nothing will send. It is vetoed like any other armed tail - measured: denied its end
            // of turn, it wrote nothing new - and the turn is labelled as well, which is the part a client can act on
            // (res.ends_on_written_call, serve/openai.cpp).
            if (options_.text_end_guard && !req.raw_completion && !so && parser.in_content() &&
                parser.tool_calls() == 0 && parser.malformed_calls() == 0) {
                const TailDecision d = text_end_guard(parser, parser.content_chars(), text_veto_at,
                                                       res.text_end_blocked);
                if (d.vetoable && ban_tokens(rows, r, end_ids)) {
                    ++res.text_end_blocked;
                    text_veto_at = parser.content_chars();
                }
            }
            if (!req.parallel_tool_calls && (parser.tool_calls() + parser.malformed_calls()) >= 1 && !parser.in_call())
                ban_tokens(rows, r, {call_begin_});
        };
        // A sampled token just fed to the parser: the nudge watch follows the reasoning ones.
        // think_tail: the reasoning text's last bytes, for the budget's sentence-end wait (ends_sentence).
        std::string think_tail;
        std::vector<TokenLogprob> pending_lps;
        bool tool_prefix_fed = req.force_tool_prefix.empty();
        const auto watch_tok = [&](int32_t t) {
            sampler.observe(t);
            if (!parser.in_reasoning()) return;
            const std::string piece = tok_.decode({t});
            if (options_.think_nudge) watch.observe(t, piece);
            if (req.thinking_budget_grace > 0) {
                think_tail += piece;
                if (think_tail.size() > 512) think_tail.erase(0, think_tail.size() - 256);
            }
        };
        // The thinking budget's stop is due: the budget spent and - with a grace - the reasoning at a sentence end, or
        // the grace spent too.
        const auto stop_due = [&] {
            if (req.thinking_budget < 0 || res.thinking_budget_hit || !parser.in_reasoning()) return false;
            const int64_t n = parser.reasoning_tokens();
            if (n < req.thinking_budget) return false;
            return req.thinking_budget_grace == 0 || n >= req.thinking_budget + req.thinking_budget_grace ||
                   ends_sentence(think_tail);
        };
        std::vector<OutputEvent> events;
        const auto feed_with_logprob = [&](int32_t tok_id, const LogitRows &lr, int64_t row_idx) -> bool {
            std::optional<TokenLogprob> lp;
            if (req.logprobs) lp = sampler.compute_logprob(lr, row_idx, tok_id, req.top_logprobs);
            const bool was_content = !parser.in_reasoning() && !parser.in_call();
            const size_t ev0 = events.size();
            const bool st = parser.feed(tok_id, events);
            watch_tok(tok_id);
            if (lp.has_value()) {
                OutputEvent *content_ev = nullptr;
                for (size_t ei = ev0; ei < events.size(); ++ei) {
                    if (events[ei].kind == OutputEvent::Kind::Content) {
                        content_ev = &events[ei];
                        break;
                    }
                }
                const bool now_content = !parser.in_reasoning() && !parser.in_call();
                if (st) {
                    if (content_ev && !pending_lps.empty()) {
                        content_ev->logprobs.insert(content_ev->logprobs.end(),
                                                    std::make_move_iterator(pending_lps.begin()),
                                                    std::make_move_iterator(pending_lps.end()));
                    }
                    pending_lps.clear();
                } else if (content_ev) {
                    if (!pending_lps.empty()) {
                        content_ev->logprobs.insert(content_ev->logprobs.end(),
                                                    std::make_move_iterator(pending_lps.begin()),
                                                    std::make_move_iterator(pending_lps.end()));
                        pending_lps.clear();
                    }
                    if (was_content && now_content) content_ev->logprobs.push_back(std::move(*lp));
                } else if (was_content && now_content) {
                    pending_lps.push_back(std::move(*lp));
                }
            }
            return st;
        };
        std::string reason;
        std::vector<CaptureStep> steps;  // what each decode step did, for --capture-dir
        auto step = [&](int64_t drafted, int64_t accepted, int64_t emitted) {
            if (!options_.capture_dir.empty())
                steps.push_back({(uint8_t)drafted, (uint8_t)accepted, (uint8_t)emitted});
        };
        // A tool call begun inside the think block (Options::think_close_on_call): a sampled <tool_call> right after
        // a newline while the think block is open. Not under a response_format grammar, which owns the structure.
        const auto misplaced_call = [&](int32_t t) {
            return options_.think_close_on_call && !so && t == call_begin_ && parser.in_reasoning() && parser.after_newline();
        };
        // Feeds kThinkCloseBeforeCall, then the sampled <tool_call> (counted already, not yet fed or forwarded), in one
        // forward: the call then parses as one. False: no room left for it under max_tokens (the caller ends, length).
        const auto close_think_before_call = [&](int32_t call_tok) {
            FAF_CHECK(call_tok == call_begin_ && parser.in_reasoning(), "Engine: closing the think block before token ",
                        call_tok, " (expected <tool_call> ", call_begin_, ") with the think block ",
                        parser.in_reasoning() ? "open" : "closed");
            const int64_t n = (int64_t)think_close_.size();
            if (res.completion_tokens + n >= req.max_tokens) return false;
            std::vector<int32_t> fed = think_close_;
            fed.push_back(call_tok);
            for (int32_t t : fed) parser.feed(t, events);  // no stop string can complete: none of it is content
            FAF_CHECK(parser.in_call(), "Engine: the think block closed before a tool call, but the parser isn't in the call");
            if (!events.empty()) sink.on_events(events), events.clear();
            res.completion_tokens += n, res.fed_tokens += n;
            ++res.think_closed_for_call;
            ++res.decode_forwards;
            logits = sl.be->forward_rows(fed, 1, cands, n_valid, masks_for({}));
            sl.seq.insert(sl.seq.end(), fed.begin(), fed.end());
            step(kThinkingStopStep, 0, n);  // the fed close, then the sampled <tool_call> as a step of its own
            step(0, 0, 1);
            return true;
        };
        // A token sampled at a rejected draft's position - already counted, fed to the parser and the response format,
        // but not yet forwarded: the next step starts from it (drafts from it, then verifies it as row 0) instead of a
        // forward of its own (upstream PR #1).
        int32_t carry = -1;
        float ema_T = 48.0f;
        float ema_E = 3.2f;
        const bool is_auto_lut = (mtp_cfg.lut_mode == Options::MtpLutMode::Auto);
        const int mtp_regime = OnlineMtpLut::regime_for_temp(req.sampling.temperature);
        const float mtp_inv_T = (req.sampling.temperature > 1e-6) ? static_cast<float>(1.0 / req.sampling.temperature) : 1.0f;
        // Leviathan speculative sampling (Leviathan et al. 2023) at T > 0: the draft is sampled from the head's own
        // truncated distribution q (at a cooler T_draft - on flat <think> forks an argmax draft the sampler would not
        // pick is rejected ~60% of the time, a q-drawn one accepts at 1 - TVD(p, q)), and the verify accepts each
        // draft with probability min(1, p/q), resampling from norm(max(0, p - q)) on a reject - exact to the
        // request's sampler for any q (serve/sampler.hpp verify_leviathan). Greedy (T = 0) never enters it: the
        // bit-identity path is untouched. Any sampling params: top_k 1..20 (no penalties) verifies on candidate rows,
        // everything else (top_k off or larger, top_p / min_p alone, penalties, logprobs) on full rows - p is exact
        // either way; the draft side only needs the head's candidates.
        const bool leviathan = !is_greedy && options_.drafter == Options::DrafterKind::Mtp &&
                               sl.be->supports_draft_cands() &&
                               mtp_cfg.speculative != Options::MtpSpec::Off;
        OnlineMtpLut &active_lut = leviathan ? mtp_lut_leviathan_ : mtp_lut_;
        // Draft temperature per step: tuned online from counterfactual TVD overlap sum(min(p, q_scale)) over
        // verified positions; falls back to 1.15 - 0.45*T until a (regime, step_group) bucket finishes warmup.
        // Suffix drafting (serve/suffix_draft.hpp): the slot's index follows sl.seq (synced here, appended per step -
        // sl.seq only grows inside this loop).
        const bool suffix_on = options_.suffix_draft && options_.drafter == Options::DrafterKind::Mtp && sl.be->has_mtp();
        const int suffix_regime = is_greedy ? 0 : 1;
        // Persists per slot/regime across turns so short tool-call turns inherit the model's observed head rate.
        HeadRate &head_rate = sl.suffix_head_rate[suffix_regime];
        const bool has_lookup_view = suffix_on && !req.suffix_lookup_tokens.empty();
        if (suffix_on) {
            sl.suffix.sync(sl.seq);
            if (has_lookup_view) sl.suffix_lookup.sync(req.suffix_lookup_tokens);
            sl.suffix_acc.reset();
        }
        std::vector<int32_t> sfx;  // a step's suffix chain
        // The source line the copy is due to go on with (its first token), known once an output line ended like a
        // source line: a line that starts with other bytes than its source (a diff's ' ' / '-', a quote's '> ', a
        // deeper indent) shares no token with it at its start, so no repeat is found until the line is half written.
        struct {
            int64_t src = -1;
            bool lookup = false;
        } sfx_line;
        const int64_t sfx_gen_start = (int64_t)sl.seq.size();  // source tokens below it are the prompt's
        int64_t sfx_line_seen = sfx_gen_start;                  // output positions below it were scanned for line ends
        bool prev_round_rollback = false;
        float mtp_step0_ema = 0.65f;     // rolling hit rate of step 0 (binary acc>=1 per round, immune to 0/7 burst)
        int mtp_step0_hit_streak = 0;    // consecutive rounds with acc>=1 for fast asymmetric recovery
        int mtp_backoff_tier = 0;        // 0: full, 1: <=3, 2: <=1, 3: off (with exponential probe 12->24->48)
        int mtp_backoff_off_tokens = 0;
        int mtp_backoff_probe_interval = 12;
        int mtp_backoff_obs_rounds = 0;
        int mtp_backoff_cooldown = 0;
        const auto ends_line = [&](int32_t t) {
            return t >= 0 && (size_t)t < ends_line_.size() && ends_line_[(size_t)t] != 0;
        };
        // The bytes of the source line that token q0 starts, through its newline (empty: no line starts there, or
        // it runs past kLineTokens tokens); *q_end: the token holding the newline.
        constexpr int64_t kLineTokens = 64;
        const auto source_line = [&](bool lookup, int64_t q0, int64_t *q_end) {
            const SuffixIndex &ix = lookup ? sl.suffix_lookup : sl.suffix;
            const int64_t end = lookup ? ix.size() : std::min(ix.size(), sfx_gen_start);
            std::string line;
            if (q0 < 0 || q0 >= end || (ix.token(q0 - 1) >= 0 && !ends_line(ix.token(q0 - 1)))) return line;
            for (int64_t q = q0; q < end && q < q0 + kLineTokens; ++q) {
                const int32_t t = ix.token(q);
                if (t < 0 || t >= n_valid || t == im_start_ || t == im_end_ || t == eot_) break;
                const std::string &b = tok_.token_bytes(t);
                const size_t nl = b.find('\n');
                if (nl != std::string::npos) {
                    line.append(b, 0, nl + 1), *q_end = q;
                    return line;
                }
                line += b;
            }
            return std::string();
        };
        const int64_t spec_max =
            std::max<int64_t>(1, std::max<int64_t>(mtp_cfg.draft, suffix_on ? options_.suffix_draft_max : 0));
        std::vector<Sampler::TruncDist> q_store((size_t)spec_max);
        std::vector<LmBackend::MtpDraftCands> draft_cands_store;
        if (leviathan) draft_cands_store.resize((size_t)spec_max);
        for (;;) {
            if (sink.cancelled()) {
                reason = "cancelled";
                break;
            }
            if (((int64_t)sl.seq.size() & runtime::kKvPageMask) >= (runtime::kKvPageSize - spec_max - 2)) {
                if (!ensure_kv_pages_for(sl, (int64_t)sl.seq.size() + spec_max + 2))
                    throw runtime::KvPoolExhaustedError("KV page pool exhausted");
            }
            // An injection due (the budget's stop or a nudge, below) while a token is carried: forward the carried token
            // alone first - the old rollback path, for this step only - so the injection lands after it. Waiting for a
            // step without a carry instead could wait for ever: with every draft rejected, every step carries one.
            if (carry >= 0) {
                const bool budget_due = stop_due();
                const bool nudge_due = options_.think_nudge && parser.in_reasoning() && watch.due() != 0;
                if (budget_due || nudge_due) {
                    ++res.decode_forwards;
                    logits = sl.be->forward_rows({carry}, 1, cands, n_valid, masks_for({}));
                    sl.seq.push_back(carry);
                    step(0, 0, 1);
                    carry = -1;
                }
            }
            const auto inject_tokens = [&](const std::vector<int32_t> &ids) {
                const int64_t n = (int64_t)ids.size();
                for (int32_t id : ids) {
                    parser.feed(id, events);
                    if (so) so->feed(id);
                }
                if (!events.empty()) sink.on_events(events), events.clear();
                res.completion_tokens += n;
                res.fed_tokens += n;
                logits = sl.be->forward_rows(ids, 1, cands, n_valid, masks_for({}));
                sl.seq.insert(sl.seq.end(), ids.begin(), ids.end());
                step(kThinkingStopStep, 0, n);
            };
            // Thinking budget spent: the engine closes the think block itself (fed, not sampled), then goes on sampling. Never
            // while a carried token waits (flushed just above when due): the injection would be forwarded ahead of it.
            if (carry < 0 && stop_due()) {
                const int64_t n = (int64_t)thinking_stop_.size();
                if (res.completion_tokens + n >= req.max_tokens) {  // no room left for it and an answer
                    reason = "length";
                    break;
                }
                res.thinking_budget_hit = true;
                inject_tokens(thinking_stop_);
                continue;
            }
            // Thinking going in circles: feed a nudge into the think block (never a </think>), then go on sampling.
            // Not while a carried token waits (as above).
            if (carry < 0 && options_.think_nudge && parser.in_reasoning()) {
                if (const int d = watch.due()) {
                    const std::vector<int32_t> &nt = watch.needs_newline() ? nudge_nl_[d - 1] : nudge_[d - 1];
                    const int64_t n = (int64_t)nt.size();
                    if (res.completion_tokens + n < req.max_tokens) {
                        LogEvent(LogLevel::Info, "nudge")
                            .num("n", (long long)d)
                            .num("at", (long long)watch.thinking_tokens())
                            .num("repeat", 100.0 * watch.window_rate(), 0, "%")
                            .num("window", (long long)options_.think_nudge_policy.window)
                            .emit();
                        ++res.think_nudges;
                        inject_tokens(nt);
                        watch.fired();
                        continue;
                    }
                }
            }
            if (!tool_prefix_fed && !parser.in_reasoning()) {
                if (parser.in_call()) {
                    tool_prefix_fed = true;
                } else {
                    std::vector<int32_t> prefix;
                    if (!parser.after_newline()) {
                        std::vector<int32_t> nl = tok_.encode("\n");
                        prefix.insert(prefix.end(), nl.begin(), nl.end());
                    }
                    prefix.insert(prefix.end(), req.force_tool_prefix.begin(), req.force_tool_prefix.end());
                    const int64_t n_pref = (int64_t)prefix.size();
                    if (res.completion_tokens + n_pref >= req.max_tokens) {
                        reason = "length";
                        break;
                    }
                    std::vector<int32_t> fed;
                    if (carry >= 0) {
                        fed.push_back(carry);
                        carry = -1;
                    }
                    fed.insert(fed.end(), prefix.begin(), prefix.end());
                    bool stopped_in_prefix = false;
                    for (int32_t t : prefix) {
                        if (so) so->feed(t);
                        const bool st = parser.feed(t, events);
                        watch_tok(t);
                        if (st) {
                            stopped_in_prefix = true;
                            break;
                        }
                    }
                    if (!events.empty()) sink.on_events(events), events.clear();
                    tool_prefix_fed = true;
                    if (stopped_in_prefix) {
                        reason = "stop";
                        break;
                    }
                    res.completion_tokens += n_pref;
                    res.fed_tokens += n_pref;
                    ++res.decode_forwards;
                    logits = sl.be->forward_rows(fed, 1, cands, n_valid, masks_for({}));
                    sl.seq.insert(sl.seq.end(), fed.begin(), fed.end());
                    step(kThinkingStopStep, 0, (int64_t)fed.size());
                    continue;
                }
            }
            int32_t id;
            if (carry >= 0) {  // sampled, counted and fed at the rejected position: straight to drafting
                id = carry;
                carry = -1;
            } else {
                guard(logits, 0);
                id = sampler.sample(logits, 0);
                ++res.completion_tokens;
                if (id == im_end_ || id == eot_) {
                    if (req.raw_completion && req.logprobs)
                        pending_lps.push_back(sampler.compute_logprob(logits, 0, id, req.top_logprobs));
                    reason = "stop";
                    break;
                }
                if (misplaced_call(id)) {
                    if (!close_think_before_call(id)) {
                        reason = "length";
                        break;
                    }
                    continue;
                }
                if (so) so->feed(id);
                const bool stopped = feed_with_logprob(id, logits, 0);
                if (!events.empty()) sink.on_events(events), events.clear();
                if (stopped) {
                    reason = "stop";
                    break;
                }
                if (res.completion_tokens >= req.max_tokens) {
                    reason = "length";
                    break;
                }
            }

            // MTP: up to mtp_draft greedy drafts from the head (chained), each while its top-1 margin reaches
            // mtp_margin (and no end-of-turn); one verify forward of id + the drafts. Each position's token is still
            // sampled from the trunk's own logits (row j) - a draft only saves the forward when it matches. No drafts
            // when id brought the budget's stop due: the stop follows id directly.
            if (res.completion_tokens > generated_counted) {  // /metrics' generated counter moves per step
                std::lock_guard<std::mutex> lock(mu_);
                const int64_t step_gen = res.completion_tokens - generated_counted;
                const int64_t steps = res.decode_forwards - forwards_counted;  // verify forwards since the last tick
                forwards_counted = res.decode_forwards;
                win_step(sl, now_s(), step_gen, steps);
                stats_.mtp_verify_steps += steps, sl.verify_steps += steps;  // counted here, not re-counted at finish
                stats_.generated_tokens += step_gen;
                sl.decode_tokens += step_gen;
                generated_counted = res.completion_tokens;
            }
            bool ple_prefetched = false;
            bool sfx_declined = false;  // a suffix chain agreed with the head's first draft and was not taken
            if (options_.drafter == Options::DrafterKind::DFlash2 && sl.be->has_dflash2() && !stop_due()) {
                const int64_t room = req.max_tokens - res.completion_tokens;
                int64_t block = options_.dflash2_block;
                if (arbiter_) {
                    const int64_t n = std::max<int64_t>(1, arbiter_->decoding_count());
                    block = std::min(block, std::max<int64_t>(2, arbiter_->backend().max_verify_rows() / n));
                }
                const int64_t steps = std::min(block - 1, room);
                std::vector<int32_t> ids{id};
                OnlineMtpLut::DraftObs df_lut_obs[OnlineMtpLut::kMaxK]{};
                size_t df_lut_obs_n = 0;
                double df_round_d_ms = 0.0;
                const auto df_verify_cost = [&](int64_t rows) -> float {
                    if (rows >= 1 && rows < HwLatencyReport::kRows) {
                        const uint64_t cnt = g_hw_stats.verify_count[rows].load(std::memory_order_relaxed);
                        if (cnt >= 2) {
                            return (float)((double)g_hw_stats.verify_time_ns[rows].load(std::memory_order_relaxed) /
                                           1e6 / (double)cnt);
                        }
                        // Linear interpolation/extrapolation from nearest two measured verify lengths
                        int64_t lo = -1, hi = -1;
                        for (int64_t r = rows - 1; r >= 1; --r) {
                            if (g_hw_stats.verify_count[r].load(std::memory_order_relaxed) >= 2) { lo = r; break; }
                        }
                        for (int64_t r = rows + 1; r < HwLatencyReport::kRows; ++r) {
                            if (g_hw_stats.verify_count[r].load(std::memory_order_relaxed) >= 2) { hi = r; break; }
                        }
                        if (lo > 0 && hi > 0) {
                            const float vlo = (float)((double)g_hw_stats.verify_time_ns[lo].load(std::memory_order_relaxed) /
                                                      1e6 / (double)g_hw_stats.verify_count[lo].load(std::memory_order_relaxed));
                            const float vhi = (float)((double)g_hw_stats.verify_time_ns[hi].load(std::memory_order_relaxed) /
                                                      1e6 / (double)g_hw_stats.verify_count[hi].load(std::memory_order_relaxed));
                            return vlo + (vhi - vlo) * ((float)(rows - lo) / (float)(hi - lo));
                        }
                        if (lo > 0) {
                            const float vlo = (float)((double)g_hw_stats.verify_time_ns[lo].load(std::memory_order_relaxed) /
                                                      1e6 / (double)g_hw_stats.verify_count[lo].load(std::memory_order_relaxed));
                            return vlo + 2.2f * (float)(rows - lo);
                        }
                        if (hi > 0) {
                            const float vhi = (float)((double)g_hw_stats.verify_time_ns[hi].load(std::memory_order_relaxed) /
                                                      1e6 / (double)g_hw_stats.verify_count[hi].load(std::memory_order_relaxed));
                            return std::max(1.0f, vhi - 2.2f * (float)(hi - rows));
                        }
                    }
                    const float p_v = mtp_cfg.hw_profile.get_verify_cost(rows, true);
                    return p_v > 1.0f ? p_v : (15.0f + 2.2f * (float)std::max<int64_t>(0, rows - 1));
                };
                if (steps > 0) {
                    const auto t_draft_start = std::chrono::steady_clock::now();
                    LmBackend::DFlash2Draft df = sl.be->forward_dflash2(id, steps + 1);
                    const auto t_draft_end = std::chrono::steady_clock::now();
                    const uint64_t ns_d =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(t_draft_end - t_draft_start).count();
                    const double ms_d = std::chrono::duration<double, std::milli>(t_draft_end - t_draft_start).count();
                    df_round_d_ms = ms_d;
                    if (prev_round_rollback) {
                        prev_round_rollback = false;
                        g_hw_stats.rb_draft_time_ns.fetch_add(ns_d, std::memory_order_relaxed);
                        g_hw_stats.rb_draft_count.fetch_add(1, std::memory_order_relaxed);
                        res.mtp_rb_draft_ms += ms_d;
                        ++res.mtp_rb_draft_calls;
                    } else {
                        g_hw_stats.draft_time_ns.fetch_add(ns_d, std::memory_order_relaxed);
                        g_hw_stats.draft_count.fetch_add(1, std::memory_order_relaxed);
                        res.mtp_draft_ms += ms_d;
                        ++res.mtp_draft_calls;
                    }
                    StructuredOutput::Cursor draft_at = so ? so->cursor() : StructuredOutput::Cursor{};
                    size_t valid_n = 0;
                    for (size_t i = 0; i < df.tokens.size(); ++i) {
                        const int32_t d = df.tokens[i];
                        if (d < 0 || d >= n_valid) break;
                        if (d == im_end_ || d == eot_) break;
                        if (d == call_begin_ && options_.think_close_on_call && parser.in_reasoning()) break;
                        if (so) {
                            if (!so->allows(draft_at, d)) break;
                            draft_at = so->after(draft_at, d);
                        }
                        ++valid_n;
                    }
                    const float df_tau = ema_T / std::max(1.0f, ema_E);
                    if (options_.dflash2_gate == Options::DFlash2Gate::Cost) {
                        // Observe unbiased seen distribution across all generated positions (sunk cost).
                        for (size_t i = 0; i < valid_n && i < df.probs.size(); ++i) {
                            const int bin = OnlineMtpLut::bin_for_prob(df.probs[i]);
                            dflash2_lut_.observe_seen(0, (int64_t)i, bin);
                        }
                        float P_cum = 1.0f;
                        for (size_t i = 0; i < valid_n; ++i) {
                            const float prob = (i < df.probs.size()) ? df.probs[i] : 0.5f;
                            const int bin = OnlineMtpLut::bin_for_prob(prob);
                            const float p_i = dflash2_lut_.cond_prob(0, (int64_t)i, bin);
                            const float P_cum_next = P_cum * p_i;
                            const float dv = std::max(0.1f, df_verify_cost((int64_t)i + 2) - df_verify_cost((int64_t)i + 1));
                            if (P_cum_next * df_tau <= dv) break;
                            ids.push_back(df.tokens[i]);
                            if (df_lut_obs_n < (size_t)OnlineMtpLut::kMaxK) {
                                df_lut_obs[df_lut_obs_n++] = {(int)i, bin};
                            }
                            P_cum = P_cum_next;
                        }
                    } else if (options_.dflash2_gate == Options::DFlash2Gate::Margin) {
                        for (size_t i = 0; i < valid_n; ++i) {
                            const float mg = (i < df.margins.size()) ? df.margins[i] : 100.0f;
                            if (mg < options_.dflash2_margin) break;
                            ids.push_back(df.tokens[i]);
                        }
                    } else {
                        for (size_t i = 0; i < valid_n; ++i) {
                            ids.push_back(df.tokens[i]);
                        }
                    }
                    if (ids.size() > 1) {
                        sl.be->prefetch_ple(ids, 0);
                        ple_prefetched = true;
                    }
                }
                const int64_t k = (int64_t)ids.size() - 1;
                if (k > 0) {
                    res.mtp_drafted_tokens += k;
                    ++res.decode_forwards;
                    const auto t_v0 = std::chrono::steady_clock::now();
                    LogitRows ml = sl.be->forward_verify_rows(
                        ids, k + 1, cands, n_valid, masks_for(std::vector<int32_t>(ids.begin() + 1, ids.end())));
                    const auto t_v1 = std::chrono::steady_clock::now();
                    const uint64_t ns_v = std::chrono::duration_cast<std::chrono::nanoseconds>(t_v1 - t_v0).count();
                    if (k + 1 < HwLatencyReport::kRows) {
                        g_hw_stats.verify_time_ns[k + 1].fetch_add(ns_v, std::memory_order_relaxed);
                        g_hw_stats.verify_count[k + 1].fetch_add(1, std::memory_order_relaxed);
                    }
                    FAF_CHECK(ml.rows == k + 1, "Engine: DFlash2 verify of ", k + 1, " tokens returned ", ml.rows,
                              " logits rows");
                    int64_t j = 0;
                    int32_t v = -1;
                    bool ended = false, cut = false;
                    for (; j < k; ++j) {
                        guard(ml, j);
                        v = sampler.sample(ml, j);
                        if (v != ids[(size_t)j + 1]) break;
                        ++res.mtp_accepted_tokens, ++res.completion_tokens;
                        if (so) so->feed(v);
                        const bool st = feed_with_logprob(v, ml, j);
                        if (!events.empty()) sink.on_events(events), events.clear();
                        if (st || res.completion_tokens >= req.max_tokens) {
                            reason = st ? "stop" : "length";
                            ended = true;
                            ++j;
                            break;
                        }
                        if (j + 1 < k && stop_due()) {
                            ++j;
                            cut = true;
                            break;
                        }
                    }
                    if (df_lut_obs_n > 0) {
                        dflash2_lut_.update(0, df_lut_obs, df_lut_obs_n, (int)j, ended || cut);
                    }
                    {
                        const float decay = mtp_cfg.ema_decay;
                        const float round_T = (float)((double)ns_v / 1e6 + df_round_d_ms);
                        const float round_E = 1.0f + (float)j;
                        ema_T = (1.0f - decay) * ema_T + decay * round_T;
                        ema_E = (1.0f - decay) * ema_E + decay * round_E;
                    }
                    arbiter_->report_slot_acceptance(sl.index, 1 + (int)j);
                    if (cut) {
                        sl.be->keep_verify_prefix(ids, j + 1);
                        prev_round_rollback = true;
                        sl.seq.insert(sl.seq.end(), ids.begin(), ids.begin() + j + 1);
                        step(k, j, j + 1);
                        logits = ml.row_of(j);
                        continue;
                    }
                    if (ended) {
                        if (j < k) { sl.be->keep_verify_prefix(ids, j + 1); prev_round_rollback = true; }
                        else { sl.be->keep_verify(); prev_round_rollback = false; }
                        sl.seq.insert(sl.seq.end(), ids.begin(), ids.begin() + j + 1);
                        step(k, j, j + 1);
                        break;
                    }
                    if (j == k) {
                        sl.be->keep_verify();
                        prev_round_rollback = false;
                        sl.seq.insert(sl.seq.end(), ids.begin(), ids.end());
                        step(k, k, k + 1);
                        logits = ml.row_of(k);
                        continue;
                    }
                    ++res.mtp_rollbacks, ++res.completion_tokens, ++res.mtp_reject_at[std::min<int64_t>(j, kMtpMaxDraft - 1)];
                    {
                        std::vector<int32_t> next(ids.begin(), ids.begin() + j + 1);
                        next.push_back(v);
                        sl.be->prefetch_ple(next, j + 1);
                    }
                    sl.be->keep_verify_prefix(ids, j + 1);
                    prev_round_rollback = true;
                    sl.seq.insert(sl.seq.end(), ids.begin(), ids.begin() + j + 1);
                    if (v == im_end_ || v == eot_) {
                        if (req.raw_completion && req.logprobs)
                            pending_lps.push_back(sampler.compute_logprob(ml, j, v, req.top_logprobs));
                        step(k, j, j + 1);
                        reason = "stop";
                        break;
                    }
                    if (misplaced_call(v)) {
                        step(k, j, j + 1);
                        if (!close_think_before_call(v)) {
                            reason = "length";
                            break;
                        }
                        continue;
                    }
                    if (so) so->feed(v);
                    const bool st = feed_with_logprob(v, ml, j);
                    if (!events.empty()) sink.on_events(events), events.clear();
                    step(k, j, j + 1);
                    if (st || res.completion_tokens >= req.max_tokens) {
                        reason = st ? "stop" : "length";
                        break;
                    }
                    carry = v;
                    continue;
                }
            } else if (options_.drafter == Options::DrafterKind::Mtp && sl.be->has_mtp() && !stop_due() && (tool_prefix_fed || parser.in_reasoning())) {
                const int64_t room = req.max_tokens - res.completion_tokens;  // >= 1 here
                // Several slots decoding: at most as many drafts as let every slot's verify run fit one batched
                // forward (max_verify_rows / decoding slots - 1: 2 slots 7, 3 slots 4, 4 slots 3). Past the budget the
                // arbiter splits the batch in two forwards, and each slot's longer chain runs alone on the GPU.
                const int64_t n = std::max<int64_t>(1, arbiter_->decoding_count());
                int64_t draft_max =
                    std::min(mtp_cfg.draft, std::max<int64_t>(1, arbiter_->backend().max_verify_rows() / n - 1));
                if (active_gate == Options::MtpGateRule::Cost && mtp_backoff_obs_rounds >= 3) {
                    if (mtp_backoff_tier == 1) {
                        draft_max = std::min<int64_t>(draft_max, 3);
                    } else if (mtp_backoff_tier == 2) {
                        draft_max = std::min<int64_t>(draft_max, 1);
                    } else if (mtp_backoff_tier == 3) {
                        if (mtp_backoff_off_tokens >= mtp_backoff_probe_interval) {
                            draft_max = 1;
                            mtp_backoff_off_tokens = 0;
                        } else {
                            draft_max = 0;
                            ++mtp_backoff_off_tokens;
                        }
                    }
                }
                const int64_t steps = std::min(draft_max, room);
                std::vector<int32_t> ids{id};
                // Each token's PLE rows start loading as soon as it is known, while the next draft runs - so the
                // verify (or id's own forward, when no draft passes) finds them in the row cache.
                sl.be->prefetch_ple(ids, 0);
                ple_prefetched = true;
                StructuredOutput::Cursor draft_at = so ? so->cursor() : StructuredOutput::Cursor{};

                // Under Renewal-Reward theory, each slot evaluates its marginal throughput trade-off:
                // Auto mode unifies solo & multi-slot via GpuArbiter bucketed by active n_dec;
                // Static mode keeps legacy solo static EMA for clean A/B comparison.
                const int n_dec = arbiter_->decoding_count();
                const bool is_solo = (n_dec <= 1);
                const bool use_arbiter_timing = (is_auto_lut || n_dec > 1);
                const float tau_global = use_arbiter_timing ? arbiter_->cluster_tau()
                                                            : (ema_T / std::max(1.0f, ema_E));
                const float sv = use_arbiter_timing ? arbiter_->scale_verify() : 1.0f;
                const float sd = use_arbiter_timing ? arbiter_->scale_draft() : 1.0f;
                const float draft_step_ms = (mtp_cfg.hw_profile.draft_step_ms > 0.0f) ? mtp_cfg.hw_profile.draft_step_ms : (sl.be ? sl.be->mtp_draft_step_ms() : kDefaultMtpDraftStepMs);
                const int64_t cur_pos = sl.be ? sl.be->pos() : 0;
                const float pos_draft_extra = sl.be ? sl.be->mtp_draft_extra_ms(cur_pos) : 0.0f;
                const float eff_draft_step_ms = draft_step_ms + pos_draft_extra;
                const auto verify_cost_at = [&](int64_t rows, bool solo) {
                    return mtp_cfg.hw_profile.get_verify_cost(rows, solo) +
                           (sl.be ? sl.be->mtp_verify_extra_ms(cur_pos, rows) : 0.0f);
                };

                // Suffix draft (SuffixDecoding's hybrid, arXiv 2411.04975): the continuation of the context's longest
                // earlier repeat. Verified instead of the head's chain when the head's first draft agrees with its first
                // token and its best length's expected tokens per ms (the verify cost curve, SuffixAcceptance) beat the
                // head's rate in this request (HeadRate: its full chain, then what its rounds against a chain give).
                // The head's step-0 draft is the agreement check, so a suffix round costs one draft step and one verify.
                if (suffix_on && !head_rate.started())
                    head_rate.start(0.85 * (double)(draft_max + 1),
                                    (double)verify_cost_at(draft_max + 1, true) +
                                        (double)draft_max * (double)eff_draft_step_ms);
                int64_t sfx_k = 0;  // suffix tokens to verify on agreement (0: no suffix draft this step)
                int sfx_cls = 0;        // what proposed the chain (SuffixAcceptance's classes)
                uint32_t sfx_lines = 0;  // bit i: chain position i starts a line
                bool sfx_worth = false, suffix_round = false, sfx_cf = false;
                // A line-prefix chain: it runs to its source line's end / the head's draft alone is that line; the
                // source line after it.
                bool sfx_line_whole = false, sfx_line_single = false;
                int64_t sfx_line_next = -1;
                sfx.clear();
                int64_t sfx_cap = suffix_on ? std::min<int64_t>(options_.suffix_draft_max, room) : 0;
                if (suffix_on)
                    sfx_cap = std::min(sfx_cap, std::max<int64_t>(1, arbiter_->backend().max_verify_rows() /
                                                                             std::max(1, n_dec) - 1));
                // sfx holds a proposed chain: cut it at what a draft never carries, choose its length.
                const auto sfx_choose = [&](int cls) {
                    // Ids outside the vocabulary (image keys), the end of turn, a <tool_call> inside the think block
                    // (the head's chain stops at the same tokens).
                    size_t ok = 0;
                    while (ok < sfx.size() && sfx[ok] >= 0 && sfx[ok] < n_valid && sfx[ok] != im_end_ &&
                           sfx[ok] != eot_ &&
                           !(sfx[ok] == call_begin_ && options_.think_close_on_call && parser.in_reasoning()))
                        ++ok;
                    sfx.resize(ok);
                    sfx_k = 0, sfx_worth = false, sfx_cls = cls, sfx_lines = 0;
                    if (sfx.empty()) return;
                    for (size_t i = 0; i < sfx.size(); ++i) {
                        if (ends_line(i == 0 ? id : sfx[i - 1])) sfx_lines |= 1u << i;
                    }
                    double p[SuffixAcceptance::kMaxLen], r_sfx = 0.0;
                    sl.suffix_acc.steps(suffix_regime, cls, sfx_lines, (int64_t)sfx.size(), p);
                    sfx_k = SuffixAcceptance::best_len(
                        p, (int64_t)sfx.size(),
                        [&](int64_t rows) {
                            return verify_cost_at(rows, true) + eff_draft_step_ms;
                        },
                        &r_sfx);
                    sfx_worth = r_sfx > head_rate.rate();
                };
                if (suffix_on) {
                    sl.suffix.append(sl.seq);
                    const int64_t n_seq = (int64_t)sl.seq.size();
                    SuffixIndex::Match m = sl.suffix.find(id, options_.suffix_min_match);
                    bool lookup = false;
                    if (has_lookup_view) {
                        const SuffixIndex::Match m_lv =
                            sl.suffix_lookup.find_against(sl.seq, id, options_.suffix_min_match);
                        if (m_lv.len > m.len) m = m_lv, lookup = true;
                    }
                    // The line cursor: the newest line end among the tokens since the last step. Where it ends like
                    // a source line - the lookup view's, else one the prompt holds (this turn's own lines are the
                    // copies) -, the source line after that one is due.
                    {
                        int64_t e = n_seq;  // the position of the line's last token (n_seq: id)
                        while (e >= sfx_line_seen && !ends_line(e == n_seq ? id : sl.seq[(size_t)e])) --e;
                        if (e >= sfx_line_seen) {
                            const int32_t last = e == n_seq ? id : sl.seq[(size_t)e];
                            bool lk = has_lookup_view;
                            SuffixIndex::Match ml;
                            if (lk) ml = sl.suffix_lookup.find_against(sl.seq, last, options_.suffix_min_match, e);
                            if (ml.len == 0) {
                                ml = sl.suffix.find(last, options_.suffix_min_match, e), lk = false;
                            }
                            if (ml.len > 0 && ml.next < (lk ? sl.suffix_lookup.size() : sfx_gen_start))
                                sfx_line = {ml.next, lk};
                        }
                        sfx_line_seen = std::max(sfx_line_seen, n_seq + 1);
                    }
                    if (m.len > 0 && sfx_cap > 0) {
                        // The slot's own history runs on into id; the lookup view just ends.
                        (lookup ? sl.suffix_lookup : sl.suffix).continuation(m, lookup ? -1 : id, sfx_cap, sfx);
                        sfx_choose(SuffixAcceptance::match_class(m.len));
                    }
                }

                float P_cum = 1.0f;
                // The observation array covers the whole draft range the LUT models (kMaxK = 15, matching
                // mtp-draft 1..15), not kMtpMaxDraft (4): that constant only buckets mtp_reject_at. A shorter array
                // silently stopped crediting steps >= 4, leaving their cells on the cold prior and decaying P_cum
                // far faster than the real acceptance, which walled every chain at k = 5.
                OnlineMtpLut::DraftObs lut_obs[OnlineMtpLut::kMaxK]{};
                size_t lut_obs_n = 0;

                const uint64_t rb_cnt_hw = g_hw_stats.rb_draft_count.load(std::memory_order_relaxed);
                const uint64_t d_cnt_hw = g_hw_stats.draft_count.load(std::memory_order_relaxed);
                float avg_rb_only_ms = 0.0f;
                if (rb_cnt_hw >= 2 && d_cnt_hw >= 4) {
                    const double avg_rb_ms =
                        (double)g_hw_stats.rb_draft_time_ns.load(std::memory_order_relaxed) / 1e6 / (double)rb_cnt_hw;
                    const double avg_d_ms =
                        (double)g_hw_stats.draft_time_ns.load(std::memory_order_relaxed) / 1e6 / (double)d_cnt_hw;
                    avg_rb_only_ms = (float)std::clamp(avg_rb_ms - avg_d_ms, 0.0, 3.0);
                }

                for (int64_t step = 0; step < steps; ++step) {
                    const int64_t k_curr = step;
                    const int m = (n_dec > 1) ? arbiter_->active_drafting_count() : 1;
                    const int64_t pending_rows = (n_dec > 1) ? arbiter_->pending_verify_rows() : 0;
                    const int64_t M_curr = pending_rows + (int64_t)m * (k_curr + 1);
                    const float v_curr = verify_cost_at(M_curr, is_solo);
                    const float v_next = verify_cost_at(M_curr + m, is_solo);
                    const float delta_verify = ((v_next - v_curr) / (float)m) * sv;
                    const float c_draft = (mtp_cfg.hw_profile.get_draft_cost(m, (int)slots_.size()) + pos_draft_extra) * sd;
                    const float delta_T = (c_draft / (float)m) + delta_verify;

                    // Stage 1: Pre-draft check (Cost mode only)
                    // Under Renewal-Reward Bellman option value, Auto LUT tests expected net benefit over the
                    // unbiased seen_bins distribution against draft step cost; Static keeps optimistic p=1.0 check.
                    // (A suffix candidate keeps step 0: the head's first draft is its agreement check.)
                    if (active_gate == Options::MtpGateRule::Cost && !(step == 0 && sfx_k > 0)) {
                        if (is_auto_lut) {
                            const float draft_cost_eff = c_draft / (float)m;
                            if (active_lut.expected_option_value(mtp_regime, step, P_cum, tau_global, delta_verify,
                                                                 avg_rb_only_ms) <= draft_cost_eff) {
                                break;
                            }
                        } else if (P_cum * tau_global <= delta_T) {
                            break;
                        }
                    }

                    const auto t_draft_start = std::chrono::steady_clock::now();
                    Top2 t;
                    LmBackend::MtpDraftCands draft_cands;
                    if (leviathan) {
                        draft_cands = sl.be->forward_mtp_cands(ids.back(), step, mtp_inv_T, n_valid);
                        t.best = draft_cands.best, t.best_v = draft_cands.best_v, t.second_v = draft_cands.second_v,
                        t.nan = draft_cands.nan, t.p_top1 = draft_cands.p_top1;
                    } else {
                        t = sl.be->forward_mtp_top2(ids.back(), step, mtp_inv_T);
                    }
                    const auto t_draft_end = std::chrono::steady_clock::now();
                    const uint64_t ns_d = std::chrono::duration_cast<std::chrono::nanoseconds>(t_draft_end - t_draft_start).count();
                    const double ms_d = std::chrono::duration<double, std::milli>(t_draft_end - t_draft_start).count();
                    // step == 0 right after keep_verify_prefix() waits on the async GDN/GDP rollback replay
                    // queued in the same stream: keep it out of pure draft_time_ns so online calibration stays clean.
                    if (step == 0 && prev_round_rollback) {
                        prev_round_rollback = false;
                        g_hw_stats.rb_draft_time_ns.fetch_add(ns_d, std::memory_order_relaxed);
                        g_hw_stats.rb_draft_count.fetch_add(1, std::memory_order_relaxed);
                        res.mtp_rb_draft_ms += ms_d;
                        ++res.mtp_rb_draft_calls;
                    } else {
                        if (step == 0) prev_round_rollback = false;
                        g_hw_stats.draft_time_ns.fetch_add(ns_d, std::memory_order_relaxed);
                        g_hw_stats.draft_count.fetch_add(1, std::memory_order_relaxed);
                        res.mtp_draft_ms += ms_d;
                        ++res.mtp_draft_calls;
                    }
                    FAF_CHECK(!t.nan, "Engine: NaN in the MTP draft logits (step ", step, ")");

                    const float delta_logits = t.best_v - t.second_v;
                    const float draft_conf = leviathan
                        ? sampler.draft_entropy_confidence(draft_cands.v, draft_cands.id,
                                                           LmBackend::MtpDraftCands::kCands, draft_cands.nan)
                        : 1.0f;
                    const int lut_bin = leviathan
                        ? OnlineMtpLut::bin_for_prob(draft_conf)
                        : ((t.p_top1 > 0.0f) ? OnlineMtpLut::bin_for_prob(t.p_top1)
                                             : OnlineMtpLut::bin_for_delta_logits(delta_logits));
                    if (is_auto_lut && active_gate == Options::MtpGateRule::Cost) {
                        active_lut.observe_seen(mtp_regime, step, lut_bin);
                    }

                    int32_t d = t.best;
                    if (leviathan) {
                        const double t_draft_step =
                            req.sampling.temperature *
                            static_cast<double>(draft_temp_tuner_.scale_for(req.sampling.temperature, step));
                        d = sampler.sample_draft_cands(draft_cands.v, draft_cands.id,
                                                       LmBackend::MtpDraftCands::kCands,
                                                       draft_cands.nan, t_draft_step, &q_store[(size_t)step]);
                        draft_cands_store[(size_t)step] = draft_cands;
                    }
                    if (step == 0 && suffix_on && sfx_cap > 0 && sfx_line.src >= 0 && !(sfx_k > 0 && d == sfx[0]) &&
                        d >= 0 && d < n_valid) {
                        // No repeat's chain starts with the head's draft, and a source line is due. A line prefix:
                        // the output line so far - its first tokens, then the head's draft - reads as inserted
                        // bytes (the fewest that fit) + the first bytes of a source line: the line due, else the
                        // one before it (a diff's '+' line rewrites the line its '-' line just copied). That line
                        // retokenized behind the inserted bytes is the chain, the head's draft its first token -
                        // one that confirms a byte of the source line that is not blank (an indent agrees with any
                        // line).
                        constexpr size_t kLineHead = 4;     // the output line's tokens before the draft, at most
                        constexpr size_t kPrefixBytes = 8;  // inserted bytes, at most
                        sfx.clear(), sfx_k = 0;
                        std::vector<int32_t> head;  // the output line's tokens so far (id the last)
                        if (!ends_line(id)) {
                            head.push_back(id);
                            for (size_t q = sl.seq.size();
                                 q > 0 && head.size() <= kLineHead && !ends_line(sl.seq[q - 1]); --q)
                                head.push_back(sl.seq[q - 1]);
                            std::reverse(head.begin(), head.end());
                        }
                        bool usable = head.size() <= kLineHead;
                        std::string b;
                        for (size_t i = 0; usable && i < head.size(); ++i) {
                            usable = head[i] >= 0 && head[i] < n_valid;
                            if (usable) b += tok_.token_bytes(head[i]);
                        }
                        const size_t d_bytes = tok_.token_bytes(d).size();
                        b += tok_.token_bytes(d);
                        for (int cand = 0; cand < 2 && usable && sfx.empty() && !sfx_line_single; ++cand) {
                            int64_t q0 = sfx_line.src, q_end = 0;
                            if (cand == 1) {  // the source line before the due one
                                const SuffixIndex &ix = sfx_line.lookup ? sl.suffix_lookup : sl.suffix;
                                for (--q0; q0 > 0 && q0 > sfx_line.src - kLineTokens && ix.token(q0 - 1) >= 0 &&
                                           !ends_line(ix.token(q0 - 1));)
                                    --q0;
                                if (q0 < 0) break;
                            }
                            const std::string line = source_line(sfx_line.lookup, q0, &q_end);
                            // j: the bytes of b that are the line's first ones; nx: the inserted bytes before them.
                            size_t j = line.empty() ? 0 : std::min(b.size() - 1, line.size());
                            while (j > 0 && b.compare(b.size() - j, j, line, 0, j) != 0) --j;
                            const size_t nx = b.size() - j;
                            bool fits = j >= 1 && nx <= kPrefixBytes;
                            for (size_t i = 0; fits && i < nx; ++i) fits = (unsigned char)b[i] < 0x80;
                            if (fits && j < line.size()) {  // (a draft that ends the line confirms it whole)
                                fits = false;
                                for (size_t i = j - std::min(j, d_bytes); i < j; ++i)
                                    fits = fits || (line[i] != ' ' && line[i] != '\t');
                            }
                            if (!fits) continue;
                            const std::string text = b.substr(0, nx) + line;
                            std::vector<int32_t> toks;
                            try {
                                toks = tok_.encode(text, {{0, text.size()}});
                            } catch (const std::exception &) {
                                continue;  // bytes that are no UTF-8: no draft
                            }
                            // The line must tokenize into what was written: the head, then the draft.
                            if (toks.size() <= head.size() || toks[head.size()] != d ||
                                !std::equal(head.begin(), head.end(), toks.begin()))
                                continue;
                            sfx_line_next = cand == 0 ? q_end + 1 : sfx_line.src;
                            const size_t n_left = toks.size() - head.size();  // the draft and what follows it
                            if (n_left == 1) {
                                sfx_line_single = true;
                                continue;
                            }
                            const auto from = toks.begin() + (std::ptrdiff_t)head.size();
                            sfx.assign(from, from + (std::ptrdiff_t)std::min<size_t>((size_t)sfx_cap, n_left));
                            sfx_choose(SuffixAcceptance::kPrefix);
                            sfx_line_whole = sfx.size() == n_left;
                        }
                    }
                    if (step == 0 && sfx_k > 0 && d == sfx[0]) {
                        if (sfx_worth) {  // the suffix continuation becomes the chain (d is its first token)
                            for (int64_t i = 0; i < sfx_k; ++i) {
                                const int32_t s = sfx[(size_t)i];
                                if (so) {
                                    if (!so->allows(draft_at, s)) break;
                                    draft_at = so->after(draft_at, s);
                                }
                                if (leviathan && i > 0) {  // a deterministic draft: q is a point mass on it
                                    q_store[(size_t)i] = Sampler::TruncDist{{s}, {1.0}};
                                    draft_cands_store[(size_t)i].nan = true;  // no head distribution to tune against
                                }
                                ids.push_back(s);
                            }
                            suffix_round = ids.size() > 1;
                            if (suffix_round) sl.be->prefetch_ple(ids, 1);
                            break;
                        }
                        // Agreed but not taken: greedy scores it against the verified tokens anyway (full-information
                        // drafter selection, HedgeSpec arXiv 2510.20064), so a bucket whose estimate is low still learns.
                        sfx_cf = !leviathan;
                        sfx_declined = true;
                    }
                    if (d == im_end_ || d == eot_) break;
                    // A <tool_call> drafted inside the think block might need the think close fed ahead of it: no draft.
                    if (d == call_begin_ && options_.think_close_on_call && parser.in_reasoning()) break;
                    // A draft the response format refuses would be rejected anyway: don't verify it.
                    if (so) {
                        if (!so->allows(draft_at, d)) break;
                        draft_at = so->after(draft_at, d);
                    }

                    if (active_gate == Options::MtpGateRule::Cost) {
                        // Stage 2: Post-draft commit check (sunk-cost fix for Auto LUT: c_draft is already spent,
                        // so keeping `d` only pays incremental delta_verify)
                        float p_next = 0.5f;
                        if (is_auto_lut) {
                            p_next = active_lut.cond_prob(mtp_regime, step, lut_bin);
                        } else {
                            const float p_calib = 1.0f / (1.0f + std::exp(-(mtp_cfg.alpha * delta_logits + mtp_cfg.beta * (float)step + mtp_cfg.bias)));
                            p_next = std::clamp(p_calib, 0.01f, 0.995f);
                        }
                        const float P_cum_next = P_cum * p_next;

                        if (P_cum_next * tau_global <= (is_auto_lut ? delta_verify : delta_T)) {
                            // Marginal addition does not improve global throughput (Renewal-Reward criterion)
                            break;
                        }

                        ids.push_back(d);
                        if (lut_obs_n < (size_t)OnlineMtpLut::kMaxK) {
                            lut_obs[lut_obs_n++] = {static_cast<int>(step), lut_bin};
                        }
                        P_cum = P_cum_next;
                    } else {
                        // Margin mode
                        float required_margin = mtp_cfg.margin;
                        if (mtp_cfg.escalating_margin) {
                            required_margin += (float)step * mtp_cfg.margin_slope;
                        }
                        if (delta_logits < required_margin) break;
                        ids.push_back(d);
                        if (is_auto_lut && lut_obs_n < (size_t)OnlineMtpLut::kMaxK) {
                            lut_obs[lut_obs_n++] = {static_cast<int>(step), lut_bin};
                        }
                    }

                    // Verify's batch wait and GPU forward provide ample window to hide the final draft token's PLE lookup.
                    sl.be->prefetch_ple(ids, (int64_t)ids.size() - 1);
                }
                const int64_t k = (int64_t)ids.size() - 1;
                if (k > 0) {
                    res.mtp_drafted_tokens += k;
                    ++res.decode_forwards;
                    const auto t_v0 = std::chrono::steady_clock::now();
                    LogitRows ml = sl.be->forward_verify_rows(
                        ids, k + 1, cands, n_valid, masks_for(std::vector<int32_t>(ids.begin() + 1, ids.end())));
                    const auto t_v1 = std::chrono::steady_clock::now();
                    const uint64_t ns_v = std::chrono::duration_cast<std::chrono::nanoseconds>(t_v1 - t_v0).count();
                    if (k + 1 < HwLatencyReport::kRows) {
                        g_hw_stats.verify_time_ns[k + 1].fetch_add(ns_v, std::memory_order_relaxed);
                        g_hw_stats.verify_count[k + 1].fetch_add(1, std::memory_order_relaxed);
                    }
                    FAF_CHECK(ml.rows == k + 1, "Engine: verify of ", k + 1, " tokens returned ", ml.rows,
                                " logits rows");
                    // Accept drafts while the sampled token is the draft.
                    int64_t j = 0;
                    int32_t v = -1;
                    bool ended = false, cut = false;
                    for (; j < k; ++j) {
                        guard(ml, j);
                        Sampler::TruncDist p_row;
                        v = leviathan ? sampler.verify_leviathan(ml, j, ids[(size_t)j + 1], q_store[(size_t)j], &p_row)
                                      : sampler.sample(ml, j);
                        if (leviathan && !draft_cands_store[(size_t)j].nan) {
                            float overlaps[OnlineDraftTempTuner::kScales];
                            for (int s = 0; s < OnlineDraftTempTuner::kScales; ++s) {
                                const double td_cf = req.sampling.temperature *
                                                     static_cast<double>(OnlineDraftTempTuner::kScaleGrid[s]);
                                overlaps[s] = static_cast<float>(sampler.overlap_with_draft_at_temp(
                                    p_row, draft_cands_store[(size_t)j].v, draft_cands_store[(size_t)j].id,
                                    LmBackend::MtpDraftCands::kCands, td_cf));
                            }
                            draft_temp_tuner_.update(mtp_regime, j, overlaps);
                        }
                        if (v != ids[(size_t)j + 1]) break;
                        ++res.mtp_accepted_tokens, ++res.completion_tokens;
                        if (so) so->feed(v);
                        const bool st = feed_with_logprob(v, ml, j);
                        if (!events.empty()) sink.on_events(events), events.clear();
                        if (st || res.completion_tokens >= req.max_tokens) {
                            reason = st ? "stop" : "length";
                            ended = true;
                            ++j;
                            break;
                        }
                        if (j + 1 < k && !tool_prefix_fed && !parser.in_reasoning()) {
                            ++j;
                            cut = true;
                            break;
                        }
                        // The budget's stop due after this draft, with drafts after it still unchecked: keep id and the
                        // j + 1 accepted drafts and stop accepting, so the stop lands right here (at a sentence end)
                        // rather than after the rest of the chain. Row j + 1 is the logits after the last kept draft.
                        if (j + 1 < k && stop_due()) {
                            ++j;
                            cut = true;
                            break;
                        }
                    }

                    // Renewal-Reward EMA & OnlineMtpLut update after MTP verify round:
                    const int64_t acc = j;
                    if (is_auto_lut && lut_obs_n > 0) {
                        active_lut.update(mtp_regime, lut_obs, lut_obs_n, static_cast<int>(acc), ended || cut);
                    }
                    if (suffix_round) {  // the head's rate stays the head's: it is what a suffix draft must beat
                        sl.suffix_acc.observe(suffix_regime, sfx_cls, sfx_lines, k, acc, ended || cut);
                        ++res.suffix_rounds, res.suffix_drafted_tokens += k, res.suffix_accepted_tokens += acc;
                        if (sfx_cls == SuffixAcceptance::kPrefix) ++res.suffix_line_rounds;
                        // A line-prefix chain accepted to its line's end: the source line after it is due.
                        if (sfx_line_whole && acc == k) {
                            sfx_line.src = sfx_line_next;
                            sfx_line_seen = (int64_t)sl.seq.size() + acc + 1;
                        }
                    } else {
                        if (sfx_line_single && acc >= 1) {
                            sfx_line.src = sfx_line_next;
                            sfx_line_seen = (int64_t)sl.seq.size() + 2;
                        }
                        if (sfx_cf) {  // the declined suffix draft vs the target's tokens: ids[1..j], then v on a reject
                            const bool rejected = j < k && !ended && !cut;
                            const int64_t known = j + (rejected ? 1 : 0);
                            int64_t match = 0;
                            while (match < sfx_k && match < known &&
                                   sfx[(size_t)match] == (match < j ? ids[(size_t)match + 1] : v))
                                ++match;
                            sl.suffix_acc.observe(suffix_regime, sfx_cls, sfx_lines, sfx_k, match,
                                                  match == known && match < sfx_k);
                        }
                        const float decay = mtp_cfg.ema_decay;
                        const float round_T =
                            verify_cost_at(k + 1, true) + (float)k * eff_draft_step_ms;
                        const float round_E = 1.0f + (float)acc;
                        ema_T = (1.0f - decay) * ema_T + decay * round_T;
                        ema_E = (1.0f - decay) * ema_E + decay * round_E;
                        if (sfx_declined) head_rate.observe((double)round_E, (double)round_T, (double)decay);
                    }
                    arbiter_->report_slot_acceptance(sl.index, 1 + (int)acc);
                    if (!suffix_round && active_gate == Options::MtpGateRule::Cost) {
                        const bool hit0 = (acc >= 1);
                        mtp_step0_ema = 0.80f * mtp_step0_ema + 0.20f * (hit0 ? 1.0f : 0.0f);
                        mtp_step0_hit_streak = hit0 ? (mtp_step0_hit_streak + 1) : 0;
                        ++mtp_backoff_obs_rounds;
                        if (mtp_backoff_cooldown > 0) --mtp_backoff_cooldown;
                        if (mtp_backoff_tier == 3) {
                            if (hit0) {
                                // Clear stale Cyrillic zeros and climb fast on recovery (off -> <=3 -> full).
                                mtp_backoff_tier = 1;
                                mtp_step0_ema = 0.55f;
                                mtp_backoff_probe_interval = 12;
                                mtp_backoff_off_tokens = 0;
                                mtp_backoff_cooldown = 2;
                            } else {
                                mtp_backoff_probe_interval = std::min(48, mtp_backoff_probe_interval * 2);
                            }
                        } else if (mtp_backoff_obs_rounds >= 3) {
                            if (mtp_backoff_cooldown == 0) {
                                if (mtp_backoff_tier == 0 && mtp_step0_ema < 0.35f) {
                                    mtp_backoff_tier = 1;
                                    mtp_backoff_cooldown = 3;
                                } else if (mtp_backoff_tier == 1 && mtp_step0_ema < 0.28f) {
                                    mtp_backoff_tier = 2;
                                    mtp_backoff_cooldown = 2;
                                } else if (mtp_backoff_tier == 2 && mtp_step0_ema < 0.22f) {
                                    mtp_backoff_tier = 3;
                                    mtp_backoff_off_tokens = 0;
                                    mtp_backoff_probe_interval = 12;
                                    mtp_backoff_cooldown = 2;
                                }
                            }
                            if (mtp_backoff_tier == 2 && (mtp_step0_ema > 0.38f || mtp_step0_hit_streak >= 2)) {
                                mtp_backoff_tier = 1;
                                mtp_backoff_cooldown = 2;
                            } else if (mtp_backoff_tier == 1 && (mtp_step0_ema > 0.45f || mtp_step0_hit_streak >= 2)) {
                                mtp_backoff_tier = 0;
                                mtp_backoff_cooldown = 3;
                            }
                        }
                    }

                    if (cut) {  // at the budget's stop (above): id and j accepted drafts kept
                        sl.be->keep_verify_prefix(ids, j + 1);
                        prev_round_rollback = true;
                        sl.seq.insert(sl.seq.end(), ids.begin(), ids.begin() + j + 1);
                        step(k, j, j + 1);
                        logits = ml.row_of(j);
                        continue;
                    }
                    if (ended) {  // keep id + the j accepted drafts in the session, drop the rest
                        if (j < k) { sl.be->keep_verify_prefix(ids, j + 1); prev_round_rollback = true; }
                        else { sl.be->keep_verify(); prev_round_rollback = false; }
                        sl.seq.insert(sl.seq.end(), ids.begin(), ids.begin() + j + 1);
                        step(k, j, j + 1);
                        break;
                    }
                    if (j == k) {  // all accepted: the last row is the next token's logits
                        sl.be->keep_verify();
                        prev_round_rollback = false;
                        sl.seq.insert(sl.seq.end(), ids.begin(), ids.end());
                        step(k, k, k + 1);
                        logits = ml.row_of(k);
                        continue;
                    }
                    // Draft j rejected; v is this position's sampled token. Keep id and the j accepted drafts from the
                    // verify (the backend doesn't run them again - keep_verify_prefix). The session is then "after
                    // ids[j]" - what a step's drafting starts from - so v carries into the next step instead of a
                    // forward of its own (upstream PR #1): one forward less per rollback.
                    ++res.mtp_rollbacks, ++res.completion_tokens, ++res.mtp_reject_at[std::min<int64_t>(j, kMtpMaxDraft - 1)];
                    {  // v's PLE rows load while the prefix is kept (its forward - the next verify's row 0 - comes soon)
                        std::vector<int32_t> next(ids.begin(), ids.begin() + j + 1);
                        next.push_back(v);
                        sl.be->prefetch_ple(next, j + 1);
                    }
                    sl.be->keep_verify_prefix(ids, j + 1);
                    prev_round_rollback = true;
                    sl.seq.insert(sl.seq.end(), ids.begin(), ids.begin() + j + 1);
                    if (v == im_end_ || v == eot_) {
                        if (req.raw_completion && req.logprobs)
                            pending_lps.push_back(sampler.compute_logprob(ml, j, v, req.top_logprobs));
                        step(k, j, j + 1);
                        reason = "stop";
                        break;
                    }
                    if (misplaced_call(v)) {  // fed with the close in a forward of its own, not carried
                        step(k, j, j + 1);
                        if (!close_think_before_call(v)) {
                            reason = "length";
                            break;
                        }
                        continue;
                    }
                    if (so) so->feed(v);
                    const bool st = feed_with_logprob(v, ml, j);
                    if (!events.empty()) sink.on_events(events), events.clear();
                    step(k, j, j + 1);  // v is emitted by the next step
                    if (st || res.completion_tokens >= req.max_tokens) {
                        reason = st ? "stop" : "length";
                        break;
                    }
                    carry = v;
                    continue;
                }
            }
            ++res.decode_forwards;
            if (!ple_prefetched) sl.be->prefetch_ple({id}, 0);
            // Step with no draft (or --mtp off AR) is a 1-token verify: joins batched verify across active slots,
            // increments verify_batches for DRR prefill yield, and uses fused GDN decode consistently with MTP.
            const auto t_v0 = std::chrono::steady_clock::now();
            LogitRows ml = sl.be->forward_verify_rows({id}, 1, cands, n_valid, masks_for({}));
            const auto t_v1 = std::chrono::steady_clock::now();
            const uint64_t ns_v = std::chrono::duration_cast<std::chrono::nanoseconds>(t_v1 - t_v0).count();
            if (!prev_round_rollback) {
                g_hw_stats.verify_time_ns[1].fetch_add(ns_v, std::memory_order_relaxed);
                g_hw_stats.verify_count[1].fetch_add(1, std::memory_order_relaxed);
            } else {
                // Skip one calibration sample when d=0 follows a rollback so async replay doesn't skew verify(M=1).
                prev_round_rollback = false;
            }
            FAF_CHECK(ml.rows == 1, "Engine: verify of 1 token (no draft) returned ", ml.rows, " logits rows");
            sl.be->keep_verify();
            logits = ml.row_of(0);
            sl.seq.push_back(id);
            step(0, 0, 1);
            const float decay = mtp_cfg.ema_decay;
            ema_T = (1.0f - decay) * ema_T + decay * mtp_cfg.hw_profile.get_verify_cost(1, true);
            ema_E = (1.0f - decay) * ema_E + decay * 1.0f;
            if (sfx_declined) head_rate.observe(1.0, (double)mtp_cfg.hw_profile.get_verify_cost(1, true), (double)decay);
            arbiter_->report_slot_acceptance(sl.index, 1);
        }
        const double t_dec_end = now_s();
        decoding.end(t_dec_end);
        parser.finish(events);
        if (req.logprobs && !pending_lps.empty()) {
            OutputEvent *target = nullptr;
            for (auto it = events.rbegin(); it != events.rend(); ++it) {
                if (it->kind == OutputEvent::Kind::Content) {
                    target = &(*it);
                    break;
                }
            }
            if (target) {
                target->logprobs.insert(target->logprobs.end(), std::make_move_iterator(pending_lps.begin()),
                                        std::make_move_iterator(pending_lps.end()));
            } else if (req.raw_completion) {
                events.push_back({OutputEvent::Kind::Content, {}, {}, std::move(pending_lps)});
            }
            pending_lps.clear();
        }
        if (!events.empty()) sink.on_events(events);
        res.reasoning_tokens = parser.reasoning_tokens();
        res.dropped_partial_call = parser.dropped_partial_call();
        // The call the model wrote as prose instead of making, if its answer ends on it: the tool did not run and the
        // model is still waiting for its result. Rescued from the parser's markup watch, which saw the tags where a
        // newline was missing (Config::literal_tags) and kept them as text.
        const bool any_call = parser.tool_calls() > 0 || parser.malformed_calls() > 0;
        res.ends_on_written_call = !any_call && (parser.call_written_as_text() || parser.written_call_open());
        // How the answer stands as it is handed over, whether or not the guard was allowed to act on it: the same
        // verdict the veto would have used, read once at the end. A turn that spent its budget never samples an end
        // of turn to refuse, so this label is the only thing that tells a client the text has a hole in it.
        if (!any_call) {
            const TailVerdict end = ends_where(parser.content_tail(), tail_context_of(parser));
            res.cut_tail = end.finished ? TailRule::Finished : end.rule;
            res.cut_tail_certain = !end.finished && end.certain;
            if (res.cut_tail_certain && reason != "stop")
                slog_event(LogLevel::Warning, "guard", "the answer was handed over on a tail no answer ends on (%s), "
                           "and the turn did not end where it could be refused (%s)",
                           tail_rule_name(res.cut_tail), reason.c_str());
        }
        if (res.ends_on_written_call)
            slog_event(LogLevel::Warning, "tools", "the answer ends on a tool call it wrote out as text: no call was "
                       "sent, and the model is waiting for a result that cannot come (a tag with no newline before "
                       "it is text - Config::literal_tags)");
        res.malformed_tool_calls = parser.malformed_calls();
        res.stop_sequence = parser.stop_sequence();
        res.decode_ms = (t_dec_end - t_first) * 1e3;
        res.tool_calls = parser.tool_calls();
        // A streamed call that went out malformed is still a call the client received.
        if (reason == "stop" && parser.tool_calls() + parser.malformed_calls() > 0) reason = "tool_calls";
        // The generation's count and rate are on the done line; the guards' interventions are detail.
        if (res.think_closed_for_call > 0 && log_enabled(LogLevel::Debug))
            slog_event(LogLevel::Debug, "guard", "think block closed ahead of a tool call begun inside it %s time%s "
                       "(</think> fed)", fmt_n(res.think_closed_for_call).c_str(), res.think_closed_for_call == 1 ? "" : "s");
        if (res.think_end_blocked > 0 && log_enabled(LogLevel::Debug))
            slog_event(LogLevel::Debug, "guard", "end of turn blocked inside the think block or a tool call %s time%s "
                       "(it was the top token)", fmt_n(res.think_end_blocked).c_str(), res.think_end_blocked == 1 ? "" : "s");
        if (res.text_end_blocked > 0 && log_enabled(LogLevel::Debug))
            slog_event(LogLevel::Debug, "guard", "end of turn blocked in the text %s time%s (the message could not "
                       "have ended there: a heading, an open code span, or a sentence cut at a comma)",
                       fmt_n(res.text_end_blocked).c_str(), res.text_end_blocked == 1 ? "" : "s");
        // The dispatcher's user-turn routing, set before the response goes out: a client rewriting the last user
        // message sends its next turn while the export below still runs, and waits for this slot (exporting) or
        // resumes on it after (user_pos). Only a fresh kUserSlot snapshot at this turn's ust counts: can_restore
        // rules out a stale position (a reset/import leaves it set but dead), snapshot_pos == ust pins the turn.
        // A cancel before pos == ust never gets here: no unreachable position is ever advertised.
        const int64_t upos = ust > 0 && sl.be->can_restore_snapshot(LmBackend::kUserSlot) &&
                                     sl.be->snapshot_pos(LmBackend::kUserSlot) == ust
                                 ? ust
                                 : -1;
        {
            std::lock_guard<std::mutex> lock(mu_);
            sl.exporting = true, sl.user_pos = upos;
        }
        finish(reason);
        // Captures replay token streams - an image prompt's stream carries image_pad rows without their
        // pixels, so image requests are not captured.
        if (!options_.capture_dir.empty() && reason != "cancelled" && !has_images) capture(sl, req, steps, reason);
        // After the response: the new prefixes go to the prompt cache's RAM tier (the disk only later, if at all).
        if (cache_ && reason != "cancelled") {
            const double t0 = now_s();
            const auto save = [&](int slot, int64_t n, PromptCache::Kind kind, const char *what) {
                save_state(sl, prompt.data(), slot, n, kind, what, req.one_shot, req.id);
            };
            if (save_sys) save(LmBackend::kSystemSlot, sys, PromptCache::Kind::System, "the system prompt's end");
            // The checkpoint is the start of the user message, not its end: clients rewrite the latest user message
            // on the next one (opencode's plan mode appends a reminder to it and strips it later), so an entry that
            // includes it never matches again. The turn itself is a plain Turn, replaced by the tool loop's next.
            if (ust >= 0) save(LmBackend::kUserSlot, ust, PromptCache::Kind::Checkpoint, "the last user message's start");
            save(LmBackend::kTurnSlot, cut, PromptCache::Kind::Turn, "the reply's start");
            std::lock_guard<std::mutex> lock(mu_);
            stats_.export_seconds += now_s() - t0;
        }
    } catch (const GpuFatalError &e) {
        // The GPU context is gone (upstream issue #6: an aperture violation, then hipErrorIllegalAddress on every
        // request until a restart): no reset - it would fail too. The worker fails the queue and calls on_fatal.
        slog_event(LogLevel::Error, "error", "FATAL: %s - no request can run on this GPU context: failing the queued "
                   "ones, refusing new ones%s", e.what(),
                   options_.on_fatal ? ", the server exits for its supervisor to restart it" : "");
        sl.fatal_pending = e.what();
        sl.seq.clear();
        res.error = e.what();
        finish("error");
    } catch (const runtime::KvPoolExhaustedError &e) {
        slog_event(LogLevel::Warning, "kv_pool", "KV page pool exhausted: %s - resetting slot", e.what());
        sl.be->reset();
        sl.seq.clear();
        res.error = e.what();
        res.error_type = kErrorKvBudget;
        finish("error");
    } catch (const std::exception &e) {
        fail_clean(e);
    }
}

}  // namespace faf
