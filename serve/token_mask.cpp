#include "serve/token_mask.hpp"

#include "common/check.hpp"

#include <algorithm>
#include <limits>
#include <string_view>

namespace faf {

TokenMasker::TokenMasker(const Tokenizer &tokenizer, int32_t mask_rows) : mask_rows_(mask_rows) {
    FAF_CHECK(mask_rows >= tokenizer.size(), "TokenMasker: mask_rows ", mask_rows,
                " must cover the tokenizer's ", tokenizer.size(), " ids (the logits row width)");
    struct Token {
        std::string_view bytes;
        int32_t id;
        uint16_t shared = 0;
    };
    std::vector<Token> tokens;
    tokens.reserve(tokenizer.size());
    for (int32_t id = 0; id < tokenizer.size(); ++id) {
        if (tokenizer.is_added(id)) continue;
        const std::string &bytes = tokenizer.token_bytes(id);
        if (bytes.empty()) continue;
        FAF_CHECK(bytes.size() < std::numeric_limits<uint16_t>::max(), "TokenMasker: token ", id, " has ",
                    bytes.size(), " bytes, more than a uint16 prefix length holds");
        tokens.push_back({bytes, id});
        longest_token_ = std::max(longest_token_, bytes.size());
    }
    FAF_CHECK(!tokens.empty(), "TokenMasker: the tokenizer has no plain (non-added, non-empty) tokens");
    std::sort(tokens.begin(), tokens.end(), [](const Token &a, const Token &b) { return a.bytes < b.bytes; });

    // Each token contributes only its suffix after the previous token's common prefix. Count first so
    // growth of the edge array cannot double the resident footprint of the engine's vocabulary index.
    size_t count = 0;
    std::string_view previous;
    for (auto &[bytes, id, shared] : tokens) {
        while (shared < previous.size() && shared < bytes.size() && previous[shared] == bytes[shared]) ++shared;
        count += bytes.size() - shared;
        previous = bytes;
    }
    FAF_CHECK(count <= std::numeric_limits<uint32_t>::max(), "TokenMasker: vocabulary trie exceeds 32-bit offsets");
    edges_.reserve(count);
    // The open path is the previous token. A shorter common prefix closes the remaining subtrees.
    std::vector<uint32_t> path;
    auto close_to = [&](size_t depth) {
        while (path.size() > depth) {
            edges_[path.back()].end = static_cast<uint32_t>(edges_.size());
            path.pop_back();
        }
    };
    for (const auto &[bytes, id, shared] : tokens) {
        close_to(shared);
        for (size_t d = shared; d < bytes.size(); ++d) {
            path.push_back(static_cast<uint32_t>(edges_.size()));
            edges_.push_back({-1, 0, static_cast<uint16_t>(d), static_cast<uint8_t>(bytes[d])});
        }
        FAF_CHECK(edges_.back().id == -1, "TokenMasker: duplicate byte string for token ", id, " and ",
                    edges_.back().id);
        edges_.back().id = id;  // Tokenizer guarantees unique byte strings, sorted prefixes come first.
    }
    close_to(0);
}

std::vector<uint32_t> TokenMasker::compute(grammar::GrammarAutomaton &automaton, int32_t state) const {
    FAF_CHECK(state >= 0 && static_cast<size_t>(state) < automaton.state_count(), "TokenMasker::compute: state ",
                state, " outside the automaton's [0, ", automaton.state_count(), ")");
    std::vector<uint32_t> mask(static_cast<size_t>(mask_words()), 0u);
    std::vector<int32_t> states_by_depth(longest_token_ + 1);
    states_by_depth[0] = state;
    // JSON strings revisit a few states for many vocabulary bytes. Cache exact transitions for this walk
    // only, avoiding a shared automaton lock per edge. A collision just replaces the entry.
    struct Transition {
        int32_t from = -1;
        int32_t to = 0;
    };
    Transition recent[4][256];
    for (size_t i = 0; i < edges_.size();) {
        const Edge &edge = edges_[i];
        const int32_t from = states_by_depth[edge.depth];
        auto &entry = recent[from & 3][edge.byte];
        if (entry.from != from) entry = {from, automaton.next(from, edge.byte)};
        if (entry.to == grammar::GrammarAutomaton::kDead) {
            i = edge.end;
            continue;
        }
        states_by_depth[edge.depth + 1] = entry.to;
        if (edge.id >= 0) mask[static_cast<size_t>(edge.id) >> 5] |= 1u << (edge.id & 31);
        ++i;
    }
    return mask;
}

std::shared_ptr<const std::vector<uint32_t>> TokenMasker::mask(grammar::GrammarAutomaton &automaton,
                                                               int32_t state) const {
    if (std::shared_ptr<const std::vector<uint32_t>> cached = automaton.cached_mask(state, this)) return cached;
    std::vector<uint32_t> fresh = compute(automaton, state);  // computed outside any automaton lock (its next()
    return automaton.store_mask(state, this, std::move(fresh));  // takes them itself; concurrent misses converge)
}

}  // namespace faf
