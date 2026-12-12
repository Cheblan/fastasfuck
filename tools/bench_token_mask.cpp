// Host-only replay through the server's structured output path. Run with the same tokenizer on both revisions.
// "cold" creates a fresh automaton per document. "warm" reuses one with all visited states and masks cached.
#include "common/check.hpp"
#include "serve/json_schema.hpp"
#include "serve/structured_output.hpp"

#include <cstdio>
#include <ctime>

using namespace strix;

int main(int argc, char **argv) {
    STRIX_CHECK(argc == 2, "usage: bench_token_mask <tokenizer.json>");
    const Tokenizer tok(argv[1]);
    const TokenMasker masker(tok, (tok.size() + 255) / 256 * 256);
    const auto grammar = json_schema::compile_any_object();
    const auto tokens = tok.encode(R"({"action":"edit","file":"src/main.cpp","lines":[3,17,42],"ok":true,"note":"тест"})");
    const int32_t end = tok.id_of("<|im_end|>");
    const int32_t think = tok.id_of("</think>");
    auto replay = [&](const std::shared_ptr<grammar::GrammarAutomaton> &automaton) {
        StructuredOutput output(automaton, masker, tok, think, {end}, true);
        for (int32_t id : tokens) {
            const auto mask = output.masks_for({});
            STRIX_CHECK(TokenMasker::allowed(mask.bits, id), "disallowed token ", id);
            output.feed(id);
        }
        STRIX_CHECK(output.complete() && TokenMasker::allowed(output.masks_for({}).bits, end), "missing end token");
    };

    const auto cached = std::make_shared<grammar::GrammarAutomaton>(grammar);
    std::puts("mode,trial,tokens,cpu_us_per_document");
    for (bool warm : {false, true}) {
        const int repeats = warm ? 512 : 1;
        for (int trial = 0; trial <= 5; ++trial) {
            const auto start = std::clock();
            for (int i = 0; i < repeats; ++i) {
                if (warm) replay(cached);
                else replay(std::make_shared<grammar::GrammarAutomaton>(grammar));
            }
            const auto elapsed = std::clock() - start;
            if (trial) std::printf("%s,%d,%zu,%.3f\n", warm ? "warm" : "cold", trial, tokens.size(),
                                   1e6 * elapsed / CLOCKS_PER_SEC / repeats);
        }
    }
}
