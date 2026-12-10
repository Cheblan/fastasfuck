// Unit tests for serve/suffix_draft.hpp (SuffixIndex, SuffixAcceptance, HeadRate). Host-only; no GPU.
//
// Usage: test_suffix_draft

#include "common/check.hpp"
#include "serve/suffix_draft.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using strix::HeadRate;
using strix::SuffixAcceptance;
using strix::SuffixIndex;
using strix::strip_line_numbers;

// Brute force: the longest earlier occurrence (ending at p < n) of H's suffix, H = seq + extra, the most recent among
// equals, lengths capped at kMaxMatch, at least kMinMatch.
SuffixIndex::Match brute(const std::vector<int32_t> &seq, int32_t extra) {
    std::vector<int32_t> h = seq;
    h.push_back(extra);
    const int64_t n = (int64_t)seq.size();
    SuffixIndex::Match best;
    for (int64_t p = n - 1; p >= 0; --p) {
        int64_t len = 0;
        while (len < SuffixIndex::kMaxMatch && p - len >= 0 && h[(size_t)(p - len)] == h[(size_t)(n - len)]) ++len;
        if (len >= SuffixIndex::kMinMatch && len > best.len) best = {len, p + 1};
    }
    return best;
}

void test_planted_copy() {
    // 0..99, then 10..19 again: after "... 16 17" + extra 18 the match is 10..18 (9 tokens), continuation 19, 20, ...
    std::vector<int32_t> seq;
    for (int i = 0; i < 100; ++i) seq.push_back(i);
    for (int i = 10; i < 18; ++i) seq.push_back(i);
    SuffixIndex idx;
    idx.sync(seq);
    const SuffixIndex::Match m = idx.find(18);
    STRIX_CHECK(m.len == 9 && m.next == 19, "planted copy: len ", m.len, " next ", m.next);
    std::vector<int32_t> cont;
    STRIX_CHECK(idx.continuation(m, 18, 5, cont) == 5, "planted copy: 5 continuation tokens");
    for (int i = 0; i < 5; ++i) STRIX_CHECK(cont[(size_t)i] == 19 + i, "planted copy: continuation ", i);
    STRIX_CHECK(idx.find(77).len == 0, "no match for a fresh 3-gram");
}

void test_self_overlap() {
    // a a a a + extra a: the newest occurrence overlaps the query; the continuation runs into `extra` itself.
    std::vector<int32_t> seq{5, 5, 5, 5};
    SuffixIndex idx;
    idx.sync(seq);
    const SuffixIndex::Match m = idx.find(5);
    STRIX_CHECK(m.len == 4 && m.next == 4, "self overlap: len ", m.len, " next ", m.next);
    std::vector<int32_t> cont;
    STRIX_CHECK(idx.continuation(m, 5, 8, cont) == 1 && cont[0] == 5, "self overlap: continuation is extra");
}

void test_against_brute_force() {
    std::mt19937 rng(1234);
    for (int trial = 0; trial < 40; ++trial) {
        const int vocab = 30 + trial * 5;
        std::vector<int32_t> seq;
        SuffixIndex idx;
        for (int i = 0; i < 1500; ++i) {
            // Mostly random, with copies of earlier spans (the case the drafter is for).
            if (seq.size() > 20 && rng() % 8 == 0) {
                const size_t from = rng() % (seq.size() - 10), len = 3 + rng() % 12;
                for (size_t k = 0; k < len && from + k < seq.size(); ++k) seq.push_back(seq[from + k]);
            } else {
                seq.push_back((int32_t)(rng() % vocab));
            }
            idx.append(seq);
            if (i % 7 == 0) {
                const int32_t extra = rng() % 2 ? seq[rng() % seq.size()] : (int32_t)(rng() % vocab);
                const SuffixIndex::Match a = idx.find(extra), b = brute(seq, extra);
                STRIX_CHECK(a.len == b.len && (a.len == 0 || a.next == b.next), "brute force mismatch at trial ", trial,
                            " i ", i, ": index (", a.len, ", ", a.next, ") vs brute (", b.len, ", ", b.next, ")");
            }
        }
    }
}

void test_sync_truncates() {
    std::mt19937 rng(99);
    std::vector<int32_t> a, b;
    for (int i = 0; i < 3000; ++i) a.push_back((int32_t)(rng() % 40));
    b.assign(a.begin(), a.begin() + 1700);  // a shared prefix, then a different tail
    for (int i = 0; i < 900; ++i) b.push_back((int32_t)(rng() % 40));
    SuffixIndex synced, fresh;
    synced.sync(a);
    synced.sync(b);
    fresh.sync(b);
    STRIX_CHECK(synced.size() == fresh.size(), "sync: size");
    for (int32_t extra = 0; extra < 40; ++extra) {
        const SuffixIndex::Match x = synced.find(extra), y = fresh.find(extra);
        STRIX_CHECK(x.len == y.len && x.next == y.next, "sync: synced index differs from a fresh one (extra ", extra, ")");
    }
    synced.sync({});
    STRIX_CHECK(synced.size() == 0 && synced.find(1).len == 0, "sync to empty");
}

void test_acceptance_and_length() {
    {
        using A = SuffixAcceptance;
        // best_len over the positions' chances. Flat cost: the longest chain for any chance > 0; a steep cost and
        // unlikely positions: one draft.
        auto flat = [](int64_t) { return 10.0; };
        auto steep = [](int64_t rows) { return 25.0 + 4.4 * (double)(rows - 1); };  // the 125B solo verify curve
        double p[A::kMaxLen];
        auto fill = [&](double first, double entry, double run) {
            for (int i = 0; i < A::kMaxLen; ++i) p[i] = i == 0 ? first : i == 1 ? entry : run;
        };
        fill(0.9, 0.9, 0.9);
        STRIX_CHECK(A::best_len(p, 10, flat) == 10, "flat cost: longest chain");
        double r1 = 0, r2 = 0;
        A::best_len(p, 10, steep, &r2);
        fill(0.3, 0.3, 0.3);
        STRIX_CHECK(A::best_len(p, 10, steep) == 1, "steep cost, unlikely positions: 1 draft");
        fill(0.6, 0.6, 0.6);
        A::best_len(p, 10, steep, &r1);
        STRIX_CHECK(r2 > r1, "likelier positions, higher rate");
        fill(0.95, 0.95, 0.95);
        const int64_t k_hi = A::best_len(p, 10, steep);
        STRIX_CHECK(k_hi >= 8, "steep cost, likely positions: a long chain (", k_hi, ")");
        // A doubtful entry before a sure run still pays for the whole chain; an unlikely position ends it before itself.
        fill(0.97, 0.5, 0.99);
        STRIX_CHECK(A::best_len(p, 10, steep) == 10, "a weak entry, a sure run: the whole chain");
        fill(0.97, 0.95, 0.97);
        p[4] = 0.05;
        STRIX_CHECK(A::best_len(p, 10, steep) == 4, "the chain ends before an unlikely position");

        // The model by position: the head's draft, the entry, the run.
        A acc;
        double q0[4], q[4], other[4];
        acc.steps(0, 2, 0, 4, q0);
        STRIX_CHECK(q0[0] > q0[1] && q0[1] < q0[2] && q0[2] == q0[3], "priors: the entry is the weakest position");
        for (int i = 0; i < 50; ++i) acc.observe(0, 2, 0, 8, 8, false);
        acc.steps(0, 2, 0, 4, q);
        STRIX_CHECK(q[1] > q0[1] && q[1] > 0.95 && q[2] > 0.95, "all accepted: entry and run up (", q[1], ", ", q[2], ")");
        for (int i = 0; i < 200; ++i) acc.observe(0, 2, 0, 8, 1, false);  // the head's draft accepted, the entry not
        acc.steps(0, 2, 0, 4, q);
        STRIX_CHECK(q[1] < 0.15 && q[2] > 0.95 && q[0] > 0.95, "rejected at the entry: the entry alone falls (", q[0],
                    ", ", q[1], ", ", q[2], ")");
        acc.steps(1, 2, 0, 4, other);
        STRIX_CHECK(std::equal(q0, q0 + 4, other), "regimes are separate");
        acc.steps(0, 3, 0, 4, other);
        double fresh3[4];
        A().steps(0, 3, 0, 4, fresh3);
        STRIX_CHECK(other[1] == fresh3[1] && other[2] == fresh3[2], "classes are separate");
        double c0[4];
        acc.steps(0, 4, 0, 4, c0);
        acc.observe(0, 4, 0, 8, 3, true);
        acc.steps(0, 4, 0, 4, q);
        STRIX_CHECK(q[1] > c0[1] && q[2] > c0[2], "a censored round records no rejection");
        acc.steps(0, 5, 0, 4, other);
        acc.observe(0, 5, 0, 8, 0, true);  // nothing judged
        acc.steps(0, 5, 0, 4, q);
        STRIX_CHECK(std::equal(q, q + 4, other), "a censored round with nothing accepted records nothing");
        STRIX_CHECK(A::match_class(3) == 0 && A::match_class(4) == 1 && A::match_class(64) == A::kPrefix - 1 &&
                        A::kPrefix == A::kClasses - 1,
                    "classes");
        acc.reset();
        acc.steps(0, 2, 0, 4, q);
        STRIX_CHECK(std::equal(q, q + 4, q0), "reset restores the priors");

        // Line starts. A request whose chains are rejected at every line start (a diff): such a position's chance falls,
        // the positions inside a line keep theirs. Accepted there (a file written out): no penalty.
        const uint32_t at3 = 1u << 3;
        A diff, file;
        for (int i = 0; i < 30; ++i) diff.observe(0, 3, at3, 8, 3, false), file.observe(0, 3, at3, 8, 8, false);
        double in[5], ln[5];
        diff.steps(0, 3, 0, 5, in), diff.steps(0, 3, at3, 5, ln);
        STRIX_CHECK(ln[3] < 0.2 * in[3] && ln[2] == in[2] && ln[4] == in[4], "rejected line starts: ", ln[3], " of ", in[3]);
        STRIX_CHECK(in[3] > fresh3[2], "a rejection at a line start is not the run's (", in[3], ")");
        file.steps(0, 3, 0, 5, in), file.steps(0, 3, at3, 5, ln);
        STRIX_CHECK(std::equal(in, in + 5, ln), "accepted line starts: no penalty");
    }
    {
        // A query that ends before the sequence does (the line cursor asks where an output line ended): H = the first qn
        // tokens + extra; the query's own position and later ones are no earlier occurrence.
        const std::vector<int32_t> seq{1, 2, 3, 4, 9, 1, 2, 3, 4, 7, 5, 5};
        SuffixIndex own;
        own.append(seq);
        const SuffixIndex::Match mq = own.find(4, 3, 8);
        STRIX_CHECK(mq.len == 4 && mq.next == 4, "find with qn: len ", mq.len, ", next ", mq.next);
        STRIX_CHECK(own.find(4, 3, 3).len == 0, "find with qn: nothing before the first occurrence");
        STRIX_CHECK(own.token(4) == 9 && own.token(-1) == -1 && own.token(own.size()) == -1, "token()");
        // Another index (the lookup view) under the same query; its continuation stops where the view ends.
        SuffixIndex view;
        view.append({1, 2, 3, 4});
        const SuffixIndex::Match mv = view.find_against(seq, 4, 3, 8);
        std::vector<int32_t> cont{42};
        STRIX_CHECK(mv.len == 4 && mv.next == 4 && view.continuation(mv, -1, 5, cont) == 0 && cont.empty(),
                    "a match at the view's end has no continuation");
    }

    SuffixIndex mm;
    for (int32_t t : {10, 20, 30, 99, 10, 20}) mm.push(t);
    STRIX_CHECK(mm.find(30, 3).len == 3, "min_match=3 finds 3-gram");
    STRIX_CHECK(mm.find(30, 4).len == 0, "min_match=4 skips 3-gram");

    // Line-number stripping (opencode, nl, zcode, grep -n) & negative controls
    const auto s_oc = strip_line_numbers("00001| int a = 1;\n00002| int b = 2;\n00003| return a + b;");
    STRIX_CHECK(s_oc && *s_oc == "int a = 1;\nint b = 2;\nreturn a + b;", "opencode | format stripped");
    const auto s_nl = strip_line_numbers("     1\tfoo();\n     2\tbar();\n\n     3\tbaz();");
    STRIX_CHECK(s_nl && *s_nl == "foo();\nbar();\n\nbaz();", "nl tab format stripped");
    const auto s_zc = strip_line_numbers("  10→x = 1\n  11→y = 2\n  12→z = 3");
    STRIX_CHECK(s_zc && *s_zc == "x = 1\ny = 2\nz = 3", "zcode arrow format stripped");
    const auto s_gp = strip_line_numbers("42: int x;\n43: int y;\n44: int z;");
    STRIX_CHECK(s_gp && *s_gp == "int x;\nint y;\nint z;", "grep -n colon-space format stripped");
    STRIX_CHECK(!strip_line_numbers("1. First item\n2. Second item\n3. Third item"), "numbered list untouched");
    STRIX_CHECK(!strip_line_numbers("{\"port\": 5300,\n \"host\": \"0.0.0.0\"}"), "JSON untouched");
    STRIX_CHECK(!strip_line_numbers("switch (k) {\n  case 42: return 1;\n  default: return 0;\n}"), "C++ switch untouched");

    // find_against across -1 sentinel
    SuffixIndex lv;
    lv.sync({1, 2, 3, 4, 5, -1, 6, 7, 8, 9});
    const std::vector<int32_t> q = {100, 1, 2, 3};
    const SuffixIndex::Match lm = lv.find_against(q, 4, 4);
    STRIX_CHECK(lm.len == 4 && lm.next == 4, "find_against matches stripped span");
    std::vector<int32_t> cont;
    lv.continuation(lm, 4, 4, cont);
    STRIX_CHECK(cont.size() == 1 && cont[0] == 5, "continuation stops at sentinel");
}

// The head's rate a suffix chain must beat: its full chain, then the mean of its rounds, then their EMA.
void test_head_rate() {
    HeadRate h;
    h.observe(1.0, 20.0, 0.15);
    STRIX_CHECK(!h.started() && h.rate() == 0.0, "HeadRate: nothing before start()");
    h.start(8.0, 64.0);  // 7 drafts and their verify
    STRIX_CHECK(h.started() && std::abs(h.rate() - 8.0 / 64.0) < 1e-12, "HeadRate: starts at the full chain");
    h.observe(2.0, 24.0, 0.15);  // the start counts as one round: (8 + 2) / 2 tokens, (64 + 24) / 2 ms
    STRIX_CHECK(std::abs(h.rate() - 5.0 / 44.0) < 1e-12, "HeadRate: one round, rate ", h.rate());
    h.observe(2.0, 24.0, 0.15);  // (8 + 2 + 2) / 3 tokens, (64 + 24 + 24) / 3 ms
    STRIX_CHECK(std::abs(h.rate() - 12.0 / 112.0) < 1e-12, "HeadRate: two rounds, rate ", h.rate());
    for (int i = 0; i < 100; ++i) h.observe(2.0, 24.0, 0.15);
    STRIX_CHECK(std::abs(h.rate() - 2.0 / 24.0) < 1e-6, "HeadRate: converges to the rounds' rate, ", h.rate());
    h.observe(8.0, 64.0, 1.0);
    STRIX_CHECK(std::abs(h.rate() - 8.0 / 64.0) < 1e-12, "HeadRate: decay 1 keeps the last round alone");
    // What the start decides, on Qwen4-35B-A3B's verify curve (ms by rows, gfx1151) with 0.73 ms a draft step and
    // mtp-draft 7: a fresh request takes a chain only where a long repeat proposes it; after two rounds of a head
    // that keeps one draft of two, a short repeat's chain as well.
    const double verify[] = {0, 15.26, 18.06, 21.17, 24.18, 27.30, 32.47, 35.36, 37.79, 39.20, 41.17, 43.21};
    const double step = 0.73;
    const auto cost = [&](int64_t rows) { return verify[rows] + step; };
    const auto chain = [&](int64_t match_len) {
        double p[SuffixAcceptance::kMaxLen], r = 0;
        SuffixAcceptance().steps(0, SuffixAcceptance::match_class(match_len), 0, 10, p);
        SuffixAcceptance::best_len(p, 10, cost, &r);
        return r;
    };
    HeadRate fresh;
    fresh.start(8.0, verify[8] + 7 * step);
    STRIX_CHECK(chain(12) < fresh.rate() && chain(20) < fresh.rate() && fresh.rate() < chain(40),
                "a fresh request: the head's full chain ", fresh.rate(), ", chains ", chain(12), " ", chain(20), " ",
                chain(40));
    fresh.observe(2.0, verify[3] + 2 * step, 0.15), fresh.observe(2.0, verify[3] + 2 * step, 0.15);
    STRIX_CHECK(chain(12) > fresh.rate() && chain(4) < fresh.rate(), "a weak head: ", fresh.rate(), ", chains ",
                chain(12), " ", chain(4));
}

}  // namespace

int main() {
    test_planted_copy();
    test_self_overlap();
    test_against_brute_force();
    test_sync_truncates();
    test_acceptance_and_length();
    test_head_rate();
    std::printf("test_suffix_draft: all tests passed\n");
    return 0;
}
