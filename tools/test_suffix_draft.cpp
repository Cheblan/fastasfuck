// Unit tests for serve/suffix_draft.hpp (SuffixIndex, SuffixAcceptance). Host-only; no GPU.
//
// Usage: test_suffix_draft

#include "common/check.hpp"
#include "serve/suffix_draft.hpp"

#include <cstdio>
#include <random>
#include <vector>

namespace {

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
    // Flat cost: the longest chain wins for any a > 0; steep cost and low a: one draft.
    auto flat = [](int64_t) { return 10.0; };
    STRIX_CHECK(SuffixAcceptance::best_len(0.9, 10, flat) == 10, "flat cost: longest chain");
    auto steep = [](int64_t rows) { return 25.0 + 4.4 * (double)(rows - 1); };  // the 125B solo verify curve
    STRIX_CHECK(SuffixAcceptance::best_len(0.3, 10, steep) == 1, "steep cost, low acceptance: 1 draft");
    const int64_t k_hi = SuffixAcceptance::best_len(0.95, 10, steep);
    STRIX_CHECK(k_hi >= 8, "steep cost, high acceptance: a long chain (", k_hi, ")");
    double r1 = 0, r2 = 0;
    SuffixAcceptance::best_len(0.6, 10, steep, &r1);
    SuffixAcceptance::best_len(0.9, 10, steep, &r2);
    STRIX_CHECK(r2 > r1, "higher acceptance, higher rate");

    SuffixAcceptance acc;
    const double p0 = acc.rate(0, 2);
    for (int i = 0; i < 50; ++i) acc.observe(0, 2, 8, 8, false);
    STRIX_CHECK(acc.rate(0, 2) > p0 && acc.rate(0, 2) > 0.95, "all accepted: rate up (", acc.rate(0, 2), ")");
    for (int i = 0; i < 200; ++i) acc.observe(0, 2, 8, 0, false);
    STRIX_CHECK(acc.rate(0, 2) < 0.15, "all rejected: rate down (", acc.rate(0, 2), ")");
    STRIX_CHECK(acc.rate(1, 2) == p0, "regimes are separate");
    const double c0 = acc.rate(0, 4);
    acc.observe(0, 4, 8, 3, true);
    STRIX_CHECK(acc.rate(0, 4) > c0, "censored round records no rejection");
    STRIX_CHECK(SuffixAcceptance::bucket(3) == 0 && SuffixAcceptance::bucket(4) == 1 &&
                    SuffixAcceptance::bucket(64) == SuffixAcceptance::kBuckets - 1,
                "buckets");
    acc.reset();
    STRIX_CHECK(acc.rate(0, 2) == p0, "reset restores prior rate");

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

}  // namespace

int main() {
    test_planted_copy();
    test_self_overlap();
    test_against_brute_force();
    test_sync_truncates();
    test_acceptance_and_length();
    std::printf("test_suffix_draft: all tests passed\n");
    return 0;
}
