// Qwen BPE: verify rank ordering, tie breaking and both sides of the short-piece cutoff. Remembered segments: the ids
// must be those of a tokenizer that has seen no other text.
#include "tools/test_support.hpp"

#include <atomic>
#include <random>
#include <thread>

int main() {
    using namespace faf;
    const auto path = test_support::write_synthetic_tokenizer("test_tokenizer",
        {{"a", "a"}, {"b", "c"}, {"a", "b"}, {"d", "a"}, {"a", "bc"}, {"abc", "d"}});
    const Tokenizer tok(path);

    const auto expect = [&](std::string_view text, const std::vector<int32_t> &ids) {
        FAF_CHECK(tok.encode(text) == ids, "BPE mismatch for '", text, "'");
    };
    expect("", {});
    expect("a", {'a'});
    expect("aaa", {256, 'a'});                  // The left pair wins a tie.
    expect("abc", {260});                       // bc beats ab, then refresh the left boundary.
    expect("abcd", {261});                      // Refresh the right boundary too.
    expect("dabc", {259, 257});                 // da beats the newly available a + bc.
    expect("aaabc", {256, 260});
    expect("a1b", {'a', '1', 'b'});
    expect("e\u0301", {0xc3, 0xa9});             // NFC before byte-level merging.
    for (size_t n = 2; n <= 64; ++n) {
        std::vector<int32_t> ids(n / 2, 256);
        if (n % 2) ids.push_back('a');
        expect(std::string(n, 'a'), ids);
        ids.assign(n, 'x');
        ids.push_back(261);
        expect(std::string(n, 'x') + "abcd", ids);
    }

    // Segments seen before, in new surroundings: next to an added token, joined to another segment, inside a plain span
    // (whose ends may cut a character), or with an added token's text of their own.
    using Spans = std::vector<std::pair<size_t, size_t>>;
    std::mt19937_64 g(5);
    const char *parts[] = {"a", "b", "c", "d", "abcd", "'s", " ", "\n", "  \n", "1", "x!", "e", "\u0301", "\u00e9",
                           "\u4e2d", "\U0001f600", "<|im_", "<|im_end|>", "<think>"};
    std::vector<std::string> pool(24);
    for (std::string &t : pool)
        for (const size_t n = 200 + g() % 400; t.size() < n;) t += parts[g() % std::size(parts)];
    std::vector<std::pair<std::string, Spans>> texts(400);
    std::vector<std::vector<int32_t>> want;
    for (auto &[text, plain] : texts) {
        for (int k = 0; k < 5; ++k) {
            const size_t at = text.size();
            text += pool[g() % pool.size()];
            if (g() % 3) text += g() % 2 ? "<|im_end|>" : "</think>";
            if (g() % 3 == 0) plain.emplace_back(at + g() % 4, text.size() - g() % 4);
        }
        want.push_back(Tokenizer(path).encode(text, plain));
        FAF_CHECK(tok.encode(text, plain) == want.back(), "text ", want.size(), ": remembered segments change the ids");
    }
    std::atomic<int> wrong{0};
    const Tokenizer shared(path);
    std::vector<std::thread> threads;
    for (size_t t = 0; t < 8; ++t)
        threads.emplace_back([&, t] {
            for (size_t i = 0; i < texts.size(); ++i) {
                const size_t k = (i * 7 + t * 50) % texts.size();
                wrong += shared.encode(texts[k].first, texts[k].second) != want[k];
            }
        });
    for (std::thread &t : threads) t.join();
    FAF_CHECK(wrong == 0, wrong.load(), " wrong results from concurrent requests");
    std::filesystem::remove(path);

    // Both halves remembered apart: joined, they still merge ("a" + "bc") and compose ("e" + U+0301) across the border.
    const std::string x(300, 'x');
    const std::vector<int32_t> xs(300, 'x');
    const auto joined = [&](std::vector<int32_t> mid) {
        mid.insert(mid.begin(), xs.begin(), xs.end());
        mid.insert(mid.end(), xs.begin(), xs.end());
        return mid;
    };
    expect(x + "a<|im_end|>bc" + x, joined({'a', tok.id_of("<|im_end|>"), 257}));
    expect(x + "abc" + x, joined({260}));
    expect(x + "e<|im_end|>\u0301" + x, joined({'e', tok.id_of("<|im_end|>"), 0xcc, 0x81}));
    expect(x + "e\u0301" + x, joined({0xc3, 0xa9}));
    for (int i = 0; i < 2; ++i) {
        bool threw = false;
        try { (void)tok.encode(x + "\xc3"); }
        catch (const Error &) { threw = true; }
        FAF_CHECK(threw, "accepted invalid UTF-8 at the end of a remembered text");
    }

    // A repeated text takes no more memory; many different ones stay within the bound.
    const size_t before = tok.segment_bytes();
    expect(x + "abc" + x, joined({260}));
    FAF_CHECK(before > 0 && tok.segment_bytes() == before, "a repeated text was stored again");
    for (int i = 0; i < 20; ++i) {
        const size_t n = 1u << 20;
        std::vector<int32_t> ids(n, 'x');
        ids[(size_t)i] = 'a';
        std::string big(n, 'x');
        big[(size_t)i] = 'a';
        expect(big, ids);
        FAF_CHECK(tok.segment_bytes() <= Tokenizer::kMaxSegmentBytes, tok.segment_bytes(), " bytes of segments held");
    }
    FAF_CHECK(tok.segment_bytes() > Tokenizer::kMaxSegmentBytes / 2, "only ", tok.segment_bytes(), " bytes held");
}
