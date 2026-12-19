// Host only: test_token_mask <tokenizer.json>. Check every bit against independent per-token walks.
#include "common/check.hpp"
#include "serve/json_schema.hpp"
#include "serve/structured_output.hpp"

#include <array>
#include <barrier>
#include <cstdio>
#include <thread>

using namespace strix;
using grammar::GrammarAutomaton;

// Exercise boundaries shared by alternatives with different continuations. The reference
// matcher reads the original byte ranges directly, without the automaton's transition cache.
static void check_byte_classes() {
    using grammar::Element;
    auto g = std::make_shared<grammar::Grammar>();
    const int root = g->add_rule("overlap");
    g->add_alternative(root, {Element::byte_range(0, 127), Element::byte('a')});
    g->add_alternative(root, {Element::byte_set({{63, 128}, {250, 255}}), Element::byte('b')});
    g->add_alternative(root, {Element::byte(255)});
    g->set_root(root);
    g->validate();
    GrammarAutomaton automaton(g, true);
    for (int i = 0; i < 256; ++i) {
        const uint8_t byte = static_cast<uint8_t>(i);
        grammar::GrammarMatcher ref(g);
        const int32_t state = automaton.next(automaton.initial(), byte);
        STRIX_CHECK(ref.advance(byte) == (state != GrammarAutomaton::kDead), "first byte ", i);
        if (state == GrammarAutomaton::kDead) continue;
        STRIX_CHECK(ref.accepting() == automaton.accepting(state), "accepting after ", i);
        for (uint8_t c : {'a', 'b', 'c'}) {
            auto next = ref;
            STRIX_CHECK(next.advance(c) == (automaton.next(state, c) != GrammarAutomaton::kDead),
                        "continuation after ", i);
        }
    }
    STRIX_CHECK(automaton.transition_count() < 256, "equivalent bytes did not share transitions");
}

int main(int argc, char **argv) {
    STRIX_CHECK(argc == 2, "usage: test_token_mask <tokenizer.json>");
    check_byte_classes();
    const Tokenizer tok(argv[1]);
    const TokenMasker masker(tok, tok.size() + 37);  // include padding and a partial final word
    auto check = [&](const std::shared_ptr<const grammar::Grammar> &grammar, std::string_view prefix) {
        GrammarAutomaton ref(grammar), actual(grammar);
        const int32_t start = ref.next(ref.initial(), prefix);
        STRIX_CHECK(start != GrammarAutomaton::kDead, "invalid test prefix");
        std::vector<uint32_t> expected(masker.mask_words());
        for (int32_t id = 0; id < tok.size(); ++id) {
            if (tok.is_added(id) || tok.token_bytes(id).empty()) continue;
            if (ref.next(start, tok.token_bytes(id)) != GrammarAutomaton::kDead)
                expected[id >> 5] |= 1u << (id & 31);
        }
        const int32_t state = actual.next(actual.initial(), prefix);
        STRIX_CHECK(masker.compute(actual, state) == expected, "mask mismatch after ", prefix);
        const auto cached = masker.mask(actual, state);
        STRIX_CHECK(*cached == expected && cached == masker.mask(actual, state), "cache mismatch after ", prefix);
    };

    const auto object = json_schema::compile_any_object();
    for (const char *prefix : {"", "{", "{\"", "{\"x\":12", "{\"x\":\"a", "{\"x\":\"\\", "{\"x\":\"\\u0",
                               "{\"x\":\"\xe4", "{\"x\":[true,", "{}"})
        check(object, prefix);
    const auto bounded = json_schema::compile(json::Value::parse(R"({"type":"string","maxLength":12})"), "test");
    check(bounded, "\"a");
    check(bounded, "\"abcdefghijkl");
    const auto choice = json_schema::compile(json::Value::parse(R"({"enum":["a","ab","abc","b"]})"), "test");
    check(choice, "\"a");

    // A verify batch spans reasoning, the content boundary, JSON and an accepting state. Compare every
    // mask bit with the single-token predicate, including end tokens and row padding.
    const int32_t think = tok.id_of("</think>"), end = tok.id_of("<|im_end|>");
    StructuredOutput output(std::make_shared<GrammarAutomaton>(object), masker, tok, think, {end}, false);
    const std::vector<int32_t> pending{think, tok.byte_token('{'), tok.byte_token('}')};
    const auto batch = output.masks_for(pending);
    STRIX_CHECK(batch.rows == 4 && batch.words == masker.mask_words(), "wrong verify mask shape");
    auto cursor = output.cursor();
    for (size_t r = 0; r <= pending.size(); ++r) {
        const auto *row = batch.row(r);
        for (int32_t id = 0; id < batch.words * 32; ++id) {
            const bool allowed = (row[id >> 5] >> (id & 31)) & 1u;
            STRIX_CHECK(allowed == output.allows(cursor, id), "row ", r, " token ", id);
        }
        if (r < pending.size()) cursor = output.after(cursor, pending[r]);
    }
    STRIX_CHECK(!output.in_content(), "speculation changed the live cursor");

    // Concurrent misses on a shared automaton. All workers must see the same complete mask.
    GrammarAutomaton shared(object);
    const int32_t state = shared.next(shared.initial(), "{\"x\":\"");
    std::array<std::vector<uint32_t>, 4> results;
    std::barrier start(4);
    std::vector<std::thread> workers;
    for (auto &result : results) {
        workers.emplace_back([&] {
            start.arrive_and_wait();
            result = *masker.mask(shared, state);
        });
    }
    for (auto &worker : workers) worker.join();
    const auto expected = masker.compute(shared, state);
    for (const auto &result : results) STRIX_CHECK(result == expected, "concurrent mask mismatch");
    std::printf("test_token_mask: all pass (%d ids)\n", tok.size());
}
