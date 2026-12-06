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
// SuffixAcceptance: per-slot Beta-smoothed per-token acceptance of suffix drafts, by match-length bucket and by
// regime (greedy / sampled), exponentially decayed so it follows the request mix. SuffixAcceptance::best_len picks
// the draft length maximizing expected emitted tokens per verify millisecond under a geometric acceptance model:
// E(k) = (1 - a^(k+1)) / (1 - a) tokens for a verify of k + 1 rows costing cost(k + 1) ms - the MoE verify cost grows
// with the rows (the union of the routed experts), so a longer chain only pays while a stays high
// (SpecDec++, arXiv 2405.19715; MoESD, arXiv 2505.19645).
//
// Drafts never change what is emitted: every drafted token is checked against the target's own logits by the verify
// (greedy: equal to the argmax; T > 0: Leviathan with q = a point mass on the draft). Only the speed depends on them.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strix {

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
        if (p + 1 < kMinMatch) return;
        const uint32_t h = hash(&tok_[(size_t)(p + 1 - kMinMatch)]);
        prev_[(size_t)p] = head_[h];
        head_[h] = (int32_t)p;
    }

    void truncate(int64_t n) {
        n = std::max<int64_t>(0, n);
        for (int64_t p = (int64_t)tok_.size() - 1; p >= n; --p) {
            if (p + 1 >= kMinMatch) head_[hash(&tok_[(size_t)(p + 1 - kMinMatch)])] = prev_[(size_t)p];
            tok_.pop_back();
            prev_.pop_back();
        }
    }

    // The longest earlier occurrence of the suffix of H = the indexed tokens + `extra` (the token about to be
    // verified - not indexed yet). Its continuation starts at H[next], next <= size() (H[size()] is `extra`).
    Match find(int32_t extra, int min_match = kMinMatch) const {
        Match best;
        const int req_len = std::max(kMinMatch, min_match);
        const int64_t n = (int64_t)tok_.size();  // H has n + 1 tokens, H[n] = extra
        if (n + 1 < req_len) return best;
        int32_t gram[kMinMatch];
        for (int i = 0; i < kMinMatch - 1; ++i) gram[i] = tok_[(size_t)(n - (kMinMatch - 1) + i)];
        gram[kMinMatch - 1] = extra;
        int64_t p = head_[hash(gram)];
        for (int c = 0; p >= 0 && c < kMaxChain; ++c, p = prev_[(size_t)p]) {
            // H[p - t] vs H[n - t]: H[n] = extra, the rest is tok_ (p < n always: only tok_ is indexed)
            int64_t len = 0;
            while (len < kMaxMatch && p - len >= 0 &&
                   tok_[(size_t)(p - len)] == (len == 0 ? extra : tok_[(size_t)(n - len)]))
                ++len;
            if (len >= req_len && len > best.len) best = {len, p + 1};
            if (best.len >= kMaxMatch) break;
        }
        return best;
    }

    // Up to `max` continuation tokens of m into out (H = the indexed tokens + extra, as in find).
    int64_t continuation(const Match &m, int32_t extra, int64_t max, std::vector<int32_t> &out) const {
        out.clear();
        if (m.len == 0) return 0;
        const int64_t n = (int64_t)tok_.size();
        for (int64_t q = m.next; q <= n && (int64_t)out.size() < max; ++q) out.push_back(q < n ? tok_[(size_t)q] : extra);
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
    static constexpr int kBuckets = 6;  // match length 3, 4-5, 6-9, 10-17, 18-33, 34+
    static constexpr int kRegimes = 2;  // greedy, sampled
    static constexpr double kPriorWeight = 6.0;
    static constexpr double kDecay = 0.97;  // per observed round, in its bucket

    static int bucket(int64_t match_len) {
        if (match_len <= 3) return 0;
        if (match_len <= 5) return 1;
        if (match_len <= 9) return 2;
        if (match_len <= 17) return 3;
        if (match_len <= 33) return 4;
        return 5;
    }

    void reset() { *this = SuffixAcceptance{}; }

    // Per-token acceptance estimate (posterior mean).
    double rate(int regime, int b) const {
        const Cell &c = cells_[regime][b];
        return (c.hits + kPrior[b] * kPriorWeight) / (c.trials + kPriorWeight);
    }

    // A verified suffix round: `drafted` tokens drafted, the first `accepted` of them accepted (a chain: the token
    // after the last accepted one was rejected unless accepted == drafted). `censored`: the round stopped accepting
    // for another reason (end of turn, budget) - no rejection is recorded.
    void observe(int regime, int b, int64_t drafted, int64_t accepted, bool censored) {
        Cell &c = cells_[regime][b];
        c.hits *= kDecay, c.trials *= kDecay;
        c.hits += (double)accepted;
        c.trials += (double)accepted + (accepted < drafted && !censored ? 1.0 : 0.0);
    }

    // The draft length in [1, max_len] maximizing E(k) / cost(k + 1) with per-token acceptance a; writes the rate
    // (tokens per cost unit) it achieves. cost: verify rows -> ms, increasing.
    template <typename Cost>
    static int64_t best_len(double a, int64_t max_len, Cost &&cost, double *best_rate = nullptr) {
        a = std::clamp(a, 0.0, 0.999);
        int64_t best_k = 0;
        double best = 0.0, e = 1.0, ak = 1.0;
        for (int64_t k = 1; k <= max_len; ++k) {
            ak *= a;
            e += ak;  // E(k) = 1 + a + ... + a^k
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
    };
    static constexpr double kPrior[kBuckets] = {0.45, 0.55, 0.65, 0.75, 0.82, 0.88};
    Cell cells_[kRegimes][kBuckets]{};
};

}  // namespace strix
