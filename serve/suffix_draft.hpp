#pragma once

// Model-free suffix drafting over a slot's own token history (prompt + everything generated so far): when the text
// being written repeats an earlier span - code re-emitted from a file in the prompt, tool-call arguments, paths, a
// diff's context lines, a quoted passage - the tokens that followed the earlier occurrence are a draft that costs no
// forward. Prompt Lookup Decoding (Saxena 2023) / SuffixDecoding (Oliaro et al., arXiv 2411.04975) / REST (He et al.,
// arXiv 2311.08252); here as a chain (the verify is a chain), next to the MTP head rather than instead of it.
//
// SuffixIndex: LZ77-style hash chains (zlib's deflate). Every position p >= kMinMatch - 1 is filed under the hash of
// the kMinMatch-gram ending at p: head_[h] is the newest such position, prev_[p] the one before it with the same
// hash. A query walks the chain of the history's last kMinMatch-gram (newest first, at most kMaxChain candidates),
// measures each candidate's true backward match length (hash collisions measure 0) and keeps the longest - the most
// recent among equals. Append is O(1); truncation undoes appends newest first (head_[h] = prev_[p]), O(removed).
// Memory: 8 bytes per indexed token + the 4 MiB head table.
//
// SuffixAcceptance: per-slot Beta-smoothed acceptance of suffix drafts, by regime (greedy / sampled), exponentially
// decayed so it follows the request. A chain is not accepted evenly along its length, so the model is by position:
// the first token is the MTP head's own draft, the second is the entry (does the copy follow at all - the weakest
// point of a short repeat), the rest is the run (a copy under way), each by what proposed the chain; a position that
// starts a line carries one more factor, learned per request (a file written out copies across line ends, a diff
// starts every line with a mark of its own). SuffixAcceptance::best_len picks the draft length maximizing expected
// emitted tokens per verify millisecond: E(k) = 1 + p0 + p0 p1 + ... + p0 .. p(k-1) tokens for a verify of k + 1
// rows costing cost(k + 1) ms - the MoE verify cost grows with the rows (the union of the routed experts), so a
// longer chain only pays while its positions stay likely (SpecDec++, arXiv 2405.19715; MoESD, arXiv 2505.19645).
//
// Drafts never change what is emitted: every drafted token is checked against the target's own logits by the verify
// (greedy: equal to the argmax; T > 0: Leviathan with q = a point mass on the draft). Only the speed depends on them.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strix {

// Strip line-number prefixes (e.g. `00042| `, `   42\t`, `   42→`, `42: `) from tool outputs (read_file, grep -n,
// nl -ba) so SuffixIndex can match multi-line code spans without line numbers breaking every newline.
// Returns std::nullopt unless >= 3 lines and >= 50% of non-empty lines carry a line-number prefix.
inline std::optional<std::string> strip_line_numbers(std::string_view text) {
    auto match_prefix = [](std::string_view line) -> size_t {
        size_t p = 0;
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
        const size_t d0 = p;
        while (p < line.size() && line[p] >= '0' && line[p] <= '9') ++p;
        if (p == d0 || p - d0 > 7) return 0;  // 1..7 digits
        if (p >= line.size()) return 0;
        if (line[p] == '|') {
            ++p;
            if (p < line.size() && line[p] == ' ') ++p;
            return p;
        }
        if (line[p] == '\t') return p + 1;
        if (line.size() - p >= 3 && (unsigned char)line[p] == 0xE2 && (unsigned char)line[p + 1] == 0x86 &&
            (unsigned char)line[p + 2] == 0x92) {  // UTF-8 '→'
            p += 3;
            if (p < line.size() && line[p] == ' ') ++p;
            return p;
        }
        if (line[p] == ':' && p + 1 < line.size() && (line[p + 1] == ' ' || line[p + 1] == '\t')) {
            return p + 2;
        }
        return 0;
    };

    size_t non_empty = 0, matched = 0, total_stripped = 0;
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        const std::string_view line = (nl == std::string_view::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
        if (!line.empty()) {
            ++non_empty;
            if (const size_t cut = match_prefix(line); cut > 0) {
                ++matched;
                total_stripped += cut;
            }
        }
        if (nl == std::string_view::npos) break;
        pos = nl + 1;
    }
    if (matched < 3 || matched * 2 < non_empty) return std::nullopt;

    std::string out;
    out.reserve(text.size() - total_stripped);
    pos = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        const std::string_view line = (nl == std::string_view::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
        const size_t cut = line.empty() ? 0 : match_prefix(line);
        out.append(line.substr(cut));
        if (nl == std::string_view::npos) break;
        out.push_back('\n');
        pos = nl + 1;
    }
    return out;
}

class SuffixIndex {
public:
    static constexpr int kMinMatch = 3;   // n-gram order of the chains: the shortest match drafted from
    static constexpr int kMaxMatch = 64;  // backward match lengths are counted up to this
    static constexpr int kMaxChain = 48;  // candidates examined per query (newest first)
    static constexpr int kHashBits = 20;

    struct Match {
        int64_t len = 0;   // tokens matched backward (0: no earlier occurrence of >= kMinMatch tokens)
        int64_t next = 0;  // index in the history of the first continuation token
    };

    SuffixIndex() : head_((size_t)1 << kHashBits, -1) {}

    int64_t size() const { return (int64_t)tok_.size(); }
    int32_t token(int64_t q) const { return q >= 0 && q < size() ? tok_[(size_t)q] : -1; }  // -1: outside, a separator

    // Make the index cover exactly `seq`: keeps the common prefix, undoes the rest, appends seq's tail. O(common
    // prefix) to find it plus O(changed tokens).
    void sync(const std::vector<int32_t> &seq) {
        const size_t n = std::min(tok_.size(), seq.size());
        size_t same = 0;
        while (same < n && tok_[same] == seq[same]) ++same;
        truncate((int64_t)same);
        append(seq);
    }

    // Append seq[size() ..] (seq must extend the indexed tokens - the decode loop's sl.seq only grows).
    void append(const std::vector<int32_t> &seq) {
        for (size_t i = tok_.size(); i < seq.size(); ++i) push(seq[i]);
    }

    void push(int32_t t) {
        const int64_t p = (int64_t)tok_.size();
        tok_.push_back(t);
        prev_.push_back(-1);
        if (t < 0 || p + 1 < kMinMatch) return;
        for (int i = 1; i < kMinMatch; ++i) {
            if (tok_[(size_t)(p - i)] < 0) return;  // never index across a negative sentinel
        }
        const uint32_t h = hash(&tok_[(size_t)(p + 1 - kMinMatch)]);
        prev_[(size_t)p] = head_[h];
        head_[h] = (int32_t)p;
    }

    void truncate(int64_t n) {
        n = std::max<int64_t>(0, n);
        for (int64_t p = (int64_t)tok_.size() - 1; p >= n; --p) {
            if (tok_[(size_t)p] >= 0 && p + 1 >= kMinMatch) {
                bool ok = true;
                for (int i = 1; i < kMinMatch; ++i)
                    if (tok_[(size_t)(p - i)] < 0) {
                        ok = false;
                        break;
                    }
                if (ok) head_[hash(&tok_[(size_t)(p + 1 - kMinMatch)])] = prev_[(size_t)p];
            }
            tok_.pop_back();
            prev_.pop_back();
        }
    }

    // The longest earlier occurrence of the suffix of H = `query_seq` + `extra` inside this index's `tok_`.
    // qn >= 0: H = the first qn tokens of `query_seq` + `extra` (a query that ends before the sequence does).
    Match find_against(const std::vector<int32_t> &query_seq, int32_t extra, int min_match = kMinMatch,
                       int64_t qn = -1) const {
        Match best;
        const int req_len = std::max(kMinMatch, min_match);
        if (qn < 0) qn = (int64_t)query_seq.size();
        if (qn + 1 < req_len || tok_.empty()) return best;
        int32_t gram[kMinMatch];
        for (int i = 0; i < kMinMatch - 1; ++i) gram[i] = query_seq[(size_t)(qn - (kMinMatch - 1) + i)];
        gram[kMinMatch - 1] = extra;
        int64_t p = head_[hash(gram)];
        const bool same_buf = (&query_seq == &tok_);
        for (int c = 0; p >= 0 && c < kMaxChain; ++c, p = prev_[(size_t)p]) {
            int64_t len = 0;
            while (len < kMaxMatch && p - len >= 0 && qn - len >= 0 && tok_[(size_t)(p - len)] >= 0 &&
                   tok_[(size_t)(p - len)] == (len == 0 ? extra : query_seq[(size_t)(qn - len)]))
                ++len;
            if (len >= req_len && len > best.len && (!same_buf || p + 1 <= qn)) best = {len, p + 1};
            if (best.len >= kMaxMatch) break;
        }
        return best;
    }

    // The longest earlier occurrence of the suffix of H = the indexed tokens + `extra` (the token about to be
    // verified - not indexed yet). Its continuation starts at H[next], next <= size() (H[size()] is `extra`).
    Match find(int32_t extra, int min_match = kMinMatch, int64_t qn = -1) const {
        return find_against(tok_, extra, min_match, qn);
    }

    // Up to `max` continuation tokens of m into out (H = the indexed tokens + extra, as in find).
    int64_t continuation(const Match &m, int32_t extra, int64_t max, std::vector<int32_t> &out) const {
        out.clear();
        if (m.len == 0) return 0;
        const int64_t n = (int64_t)tok_.size();
        for (int64_t q = m.next; q <= n && (int64_t)out.size() < max; ++q) {
            const int32_t tok = q < n ? tok_[(size_t)q] : extra;
            if (tok < 0) break;
            out.push_back(tok);
        }
        return (int64_t)out.size();
    }

private:
    static uint32_t hash(const int32_t *g) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < kMinMatch; ++i) h = (h ^ (uint32_t)g[i]) * 0xBF58476D1CE4E5B9ull, h ^= h >> 29;
        return (uint32_t)(h >> (64 - kHashBits));
    }

    std::vector<int32_t> tok_;   // the indexed history
    std::vector<int32_t> prev_;  // per position: the previous position filed under the same hash (-1: none)
    std::vector<int32_t> head_;  // per hash: the newest position filed under it (-1: none)
};

class SuffixAcceptance {
public:
    // What proposed a chain: a repeat, by its length (3, 4-5, 6-9, 10-17, 18-33, 34+ tokens), or a source line
    // under a line prefix (serve/engine.cpp).
    static constexpr int kPrefix = 6, kClasses = 7;
    static constexpr int kRegimes = 2;      // greedy, sampled
    static constexpr int kMaxLen = 23;      // the longest chain (config suffix-draft-max)
    static constexpr double kDecay = 0.97;  // per observed round, in the cells it touched

    static int match_class(int64_t match_len) {
        if (match_len <= 3) return 0;
        if (match_len <= 5) return 1;
        if (match_len <= 9) return 2;
        if (match_len <= 17) return 3;
        if (match_len <= 33) return 4;
        return 5;
    }

    void reset() { *this = SuffixAcceptance{}; }

    // p[i], i < n: the chance that chain position i is accepted given the ones before it were. Position 0 is the
    // MTP head's own draft (a chain is taken when it starts with it), position 1 the entry - does the copy follow
    // -, later ones the run. Bit i of line_starts: position i starts a line (the token before it ends one) - such
    // a position is accepted `line` times as often as it would be inside a line (1 where a file is written out, 0
    // where each line starts with a mark of its own: a diff).
    void steps(int regime, int cls, uint32_t line_starts, int64_t n, double *p) const {
        const double first = first_[regime].rate(kFirstPrior, kFirstWeight);
        const double entry = entry_[regime][cls].rate(kPrior[cls][0], kEntryWeight);
        const double run = run_[regime][cls].rate(kPrior[cls][1], kRunWeight);
        const double line = std::min(1.0, line_[regime].rate(1.0, kLineWeight));
        for (int64_t i = 0; i < n; ++i) {
            p[i] = i == 0 ? first : (i == 1 ? entry : run) * ((line_starts >> i) & 1u ? line : 1.0);
        }
    }

    // A chain scored against the target's tokens - a verified suffix round, or a declined chain against what the
    // head's round revealed: of `drafted` positions the first `accepted` matched; the next one did not unless
    // accepted == drafted or `censored` (the scoring stopped for another reason: end of turn, budget, no more known
    // tokens) - then no rejection is recorded.
    void observe(int regime, int cls, uint32_t line_starts, int64_t drafted, int64_t accepted, bool censored) {
        // The positions with an outcome.
        const int64_t judged = std::min<int64_t>(accepted + (accepted < drafted && !censored ? 1 : 0), kMaxLen);
        if (judged <= 0) return;
        double inside[kMaxLen];  // the chances inside a line: what the line factor is measured against
        steps(regime, cls, 0, judged, inside);
        Cell *touched[4] = {nullptr, nullptr, nullptr, nullptr};
        const auto add = [&](int slot, Cell &c, double hit, double trial) {
            if (touched[slot] == nullptr) c.hits *= kDecay, c.trials *= kDecay, touched[slot] = &c;
            c.hits += hit, c.trials += trial;
        };
        for (int64_t i = 0; i < judged; ++i) {
            const double hit = i < accepted ? 1.0 : 0.0;
            if (i == 0) add(0, first_[regime], hit, 1.0);
            else if ((line_starts >> i) & 1u) add(1, line_[regime], hit, inside[i]);  // accepted against expected
            else if (i == 1) add(2, entry_[regime][cls], hit, 1.0);
            else add(3, run_[regime][cls], hit, 1.0);
        }
    }

    // The draft length in [1, max_len] maximizing E(k) / cost(k + 1), E(k) = 1 + p0 + p0 p1 + ... + p0 .. p(k-1)
    // tokens for a verify of k + 1 rows; writes the rate (tokens per cost unit) it achieves. cost: verify rows ->
    // ms, increasing.
    template <typename Cost>
    static int64_t best_len(const double *p, int64_t max_len, Cost &&cost, double *best_rate = nullptr) {
        int64_t best_k = 0;
        double best = 0.0, e = 1.0, s = 1.0;
        for (int64_t k = 1; k <= max_len; ++k) {
            s *= std::clamp(p[k - 1], 0.0, 0.999);
            e += s;
            const double c = (double)cost(k + 1);
            const double r = c > 0.0 ? e / c : 0.0;
            if (r > best) best = r, best_k = k;
        }
        if (best_rate) *best_rate = best;
        return best_k;
    }

private:
    struct Cell {
        double hits = 0, trials = 0;
        double rate(double prior, double weight) const { return (hits + prior * weight) / (trials + weight); }
    };
    // Priors, each worth `weight` observations. {entry, run} by class: below what replayed edits of four
    // repositories show (tools/bench_suffix_replay), since a request that copies less than those costs rows until
    // its own counts take over.
    static constexpr double kPrior[kClasses][2] = {{0.55, 0.72}, {0.64, 0.74}, {0.72, 0.78}, {0.82, 0.86},
                                                   {0.90, 0.91}, {0.95, 0.96}, {0.85, 0.95}};
    static constexpr double kFirstPrior = 0.97, kFirstWeight = 12.0, kEntryWeight = 4.0, kRunWeight = 12.0,
                            kLineWeight = 3.0;
    Cell first_[kRegimes]{}, line_[kRegimes]{};
    Cell entry_[kRegimes][kClasses]{}, run_[kRegimes][kClasses]{};
};

// The MTP head's rate a suffix chain's rate must beat (SuffixAcceptance::best_len): tokens per ms over the rounds
// of one request in which a chain agreed with the head's first draft and was declined - the rounds the two compete
// for (a head round with no chain on offer, prose, says nothing about the head where one is). Only such a round
// measures the head, while the declined chain is scored on it as well: so the estimate starts at the most the head
// can do, its full chain, and a request opens with head rounds that bring it down to what the head does - a low
// start would hand the rounds to the chains and never be corrected. The start counts as one round; the mean of the
// rounds becomes an EMA once `decay` outweighs a round's share.
class HeadRate {
public:
    bool started() const { return ms_ > 0.0; }
    void start(double tokens, double ms) { tokens_ = tokens, ms_ = ms, rounds_ = 0; }
    // A head round's tokens and ms (ignored before start()).
    void observe(double tokens, double ms, double decay) {
        if (!started()) return;
        const double a = std::max(decay, 1.0 / (double)(++rounds_ + 1));
        tokens_ += a * (tokens - tokens_), ms_ += a * (ms - ms_);
    }
    double rate() const { return ms_ > 0.0 ? tokens_ / ms_ : 0.0; }

private:
    double tokens_ = 0, ms_ = 0;
    int64_t rounds_ = 0;
};

}  // namespace strix
