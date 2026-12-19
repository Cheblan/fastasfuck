// Qwen BPE: verify rank ordering, tie breaking and both sides of the short-piece cutoff.
#include "tools/test_support.hpp"

int main() {
    using namespace strix;
    const auto path = test_support::write_synthetic_tokenizer("test_tokenizer",
        {{"a", "a"}, {"b", "c"}, {"a", "b"}, {"d", "a"}, {"a", "bc"}, {"abc", "d"}});
    const Tokenizer tok(path);
    std::filesystem::remove(path);

    const auto expect = [&](std::string_view text, const std::vector<int32_t> &ids) {
        STRIX_CHECK(tok.encode(text) == ids, "BPE mismatch for '", text, "'");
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
}
