#include "serve/tokenizer.hpp"

#include "common/check.hpp"
#include "serve/json.hpp"
#include "serve/unicode.hpp"

#include <algorithm>
#include <fstream>
#include <queue>
#include <sstream>
#include <tuple>

namespace faf {

namespace {

// The pre-tokenizer patterns this implementation supports.
constexpr const char *kPattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|"
    "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
constexpr const char *kPatternNoMark =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|"
    "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

// GPT-2's byte-level alphabet: printable bytes map to themselves, the other 68 to U+0100.. in byte order.
std::vector<uint32_t> byte_to_cp() {
    std::vector<uint32_t> m(256);
    uint32_t next = 256;
    for (uint32_t b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        m[b] = printable ? b : next++;
    }
    return m;
}

std::string read_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    FAF_CHECK(f.good(), "Tokenizer: can't open '", path, "'");
    std::ostringstream ss;
    ss << f.rdbuf();
    FAF_CHECK(!f.bad(), "Tokenizer: read of '", path, "' failed");
    return ss.str();
}

const json::Value &need(const json::Value &v, const char *key, const std::string &where) {
    const json::Value *x = v.find(key);
    FAF_CHECK(x != nullptr, "Tokenizer: '", where, "' has no '", key, "'");
    return *x;
}

void expect_str(const json::Value &v, const char *key, const std::string &want, const std::string &where) {
    const std::string &got = need(v, key, where).as_string(where + "." + key);
    FAF_CHECK(got == want, "Tokenizer: ", where, ".", key, " is '", got, "', this tokenizer implements '", want, "'");
}

void expect_bool(const json::Value &v, const char *key, bool want, const std::string &where) {
    const bool got = need(v, key, where).as_bool(where + "." + key);
    FAF_CHECK(got == want, "Tokenizer: ", where, ".", key, " is ", got, ", this tokenizer implements ", want);
}

void check_byte_level(const json::Value &v, const std::string &where) {
    expect_str(v, "type", "ByteLevel", where);
}

bool apostrophe_s(uint32_t c) { return c == 's' || c == 'S' || c == 0x17F; }  // (?i) also folds U+017F LONG S to s
bool ci(uint32_t c, char lower) { return c == (uint32_t)lower || c == (uint32_t)(lower - 32); }

std::string base64_decode(std::string_view s) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::string out;
    out.reserve((s.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : s) {
        int8_t v = kDec[c];
        if (v == -2) break;
        if (v < 0) continue;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

}  // namespace

Tokenizer::Tokenizer(const std::string &path) {
    const std::string text = read_file(path);
    const json::Value root = json::Value::parse(text);
    const std::string p = "'" + path + "'";

    // Detect Tekken v15 format (config + special_tokens + vocab array)
    if (root.find("config") != nullptr && root.find("special_tokens") != nullptr &&
        root.find("vocab") != nullptr && root.find("vocab")->is_array()) {
        is_tekken_ = true;
        const json::Value &cfg = need(root, "config", p);
        const int64_t vocab_size = need(cfg, "default_vocab_size", p + ".config").as_int("default_vocab_size");
        n_special_ = static_cast<int32_t>(
            need(cfg, "default_num_special_tokens", p + ".config").as_int("default_num_special_tokens"));
        n_vocab_ = static_cast<int32_t>(vocab_size);
        bytes_.resize(static_cast<size_t>(vocab_size));
        for (int i = 0; i < 256; ++i) byte_id_[i] = -1;

        const auto &specials = need(root, "special_tokens", p).as_array(p + ".special_tokens");
        for (size_t k = 0; k < specials.size(); ++k) {
            const json::Value &st = specials[k];
            const int32_t id = static_cast<int32_t>(need(st, "rank", p).as_int("special_tokens.rank"));
            const std::string &tok = need(st, "token_str", p).as_string("special_tokens.token_str");
            FAF_CHECK(id >= 0 && id < n_special_, "Tekken special token rank out of range: ", id);
            bytes_[static_cast<size_t>(id)] = tok;
            by_text_[tok] = id;
            if (!tok.empty() && tok.rfind("<SPECIAL_", 0) != 0) {
                added_.emplace_back(tok, id);
            }
        }

        const auto &vocab = need(root, "vocab", p).as_array(p + ".vocab");
        for (size_t k = 0; k < vocab.size(); ++k) {
            const json::Value &ve = vocab[k];
            const int32_t rank = static_cast<int32_t>(need(ve, "rank", p).as_int("vocab.rank"));
            const int32_t id = n_special_ + rank;
            if (id < 0 || id >= n_vocab_) continue;
            const std::string raw = base64_decode(need(ve, "token_bytes", p).as_string("vocab.token_bytes"));
            bytes_[static_cast<size_t>(id)] = raw;
            by_bytes_.emplace(raw, id);
            if (raw.size() == 1) byte_id_[static_cast<unsigned char>(raw[0])] = id;
            if (const auto *ts = ve.find("token_str"); ts && ts->is_string() && !ts->as_string("token_str").empty()) {
                by_text_.emplace(ts->as_string("token_str"), id);
            }
        }
        for (int b = 0; b < 256; ++b) {
            FAF_CHECK(byte_id_[b] >= 0, "Tekken: missing single-byte token for ", b);
        }
        std::stable_sort(added_.begin(), added_.end(),
                         [](const auto &x, const auto &y) { return x.first.size() > y.first.size(); });
        for (const auto &a : added_) added_first_[static_cast<unsigned char>(a.first[0])] = true;
        return;
    }
    // Only what this implementation does is accepted.
    const json::Value &model = need(root, "model", p);
    expect_str(model, "type", "BPE", p + ".model");
    FAF_CHECK(need(model, "unk_token", p).is_null(), "Tokenizer: ", p, ".model.unk_token must be null");
    expect_bool(model, "byte_fallback", false, p + ".model");
    expect_bool(model, "ignore_merges", false, p + ".model");
    expect_str(model, "continuing_subword_prefix", "", p + ".model");
    expect_str(model, "end_of_word_suffix", "", p + ".model");
    FAF_CHECK(need(model, "dropout", p).is_null(), "Tokenizer: ", p, ".model.dropout must be null");
    expect_str(need(root, "normalizer", p), "type", "NFC", p + ".normalizer");
    const json::Value &pre = need(root, "pre_tokenizer", p);
    expect_str(pre, "type", "Sequence", p + ".pre_tokenizer");
    const auto &pres = need(pre, "pretokenizers", p).as_array(p + ".pre_tokenizer.pretokenizers");
    FAF_CHECK(pres.size() == 2, "Tokenizer: ", p, ": ", pres.size(), " pre-tokenizers, expected Split + ByteLevel");
    expect_str(pres[0], "type", "Split", p + ".pretokenizers[0]");
    const std::string &pat = need(pres[0], "pattern", p).find("Regex")->as_string(p + ".pretokenizers[0].pattern.Regex");
    FAF_CHECK(pat == kPattern || pat == kPatternNoMark, "Tokenizer: ", p, ".pretokenizers[0].pattern.Regex is '", pat, "', unsupported");
    expect_str(pres[0], "behavior", "Isolated", p + ".pretokenizers[0]");
    expect_bool(pres[0], "invert", false, p + ".pretokenizers[0]");
    check_byte_level(pres[1], p + ".pretokenizers[1]");
    check_byte_level(need(root, "decoder", p), p + ".decoder");

    // Byte-level text -> raw bytes.
    const std::vector<uint32_t> b2c = byte_to_cp();
    std::unordered_map<uint32_t, uint8_t> c2b;
    for (uint32_t b = 0; b < 256; ++b) c2b[b2c[b]] = (uint8_t)b;
    const auto to_bytes = [&](const std::string &tok) {
        std::string out;
        for (uint32_t c : unicode::decode_utf8(tok, "Tokenizer: vocab token")) {
            const auto it = c2b.find(c);
            FAF_CHECK(it != c2b.end(), "Tokenizer: vocab token '", tok, "' has U+", std::hex, c, std::dec,
                        ", outside the byte-level alphabet");
            out += (char)it->second;
        }
        return out;
    };

    const auto &vocab = need(model, "vocab", p).as_object(p + ".model.vocab");
    n_vocab_ = (int32_t)vocab.size();
    bytes_.assign((size_t)n_vocab_, std::string());
    std::vector<bool> seen((size_t)n_vocab_, false);
    for (const auto &[tok, idv] : vocab) {
        const int64_t id = idv.as_int(p + ".model.vocab['" + tok + "']");
        FAF_CHECK(id >= 0 && id < n_vocab_ && !seen[(size_t)id], "Tokenizer: vocab id ", id, " of '", tok,
                    "' out of [0, ", n_vocab_, ") or repeated");
        seen[(size_t)id] = true;
        bytes_[(size_t)id] = to_bytes(tok);
        FAF_CHECK(by_bytes_.emplace(bytes_[(size_t)id], (int32_t)id).second, "Tokenizer: two vocab tokens decode to the same bytes ('", tok, "')");
        by_text_.emplace(tok, (int32_t)id);
    }
    for (int b = 0; b < 256; ++b) {
        const auto it = by_bytes_.find(std::string(1, (char)b));
        FAF_CHECK(it != by_bytes_.end(), "Tokenizer: byte 0x", std::hex, b, std::dec, " has no token (byte-level BPE needs all 256)");
        byte_id_[b] = it->second;
    }

    const auto &merges = need(model, "merges", p).as_array(p + ".model.merges");
    merges_.reserve(merges.size() * 2);
    for (size_t r = 0; r < merges.size(); ++r) {
        std::string a, b;
        if (merges[r].is_string()) {
            const std::string &m = merges[r].as_string("merge");
            const size_t sp = m.find(' ');
            FAF_CHECK(sp != std::string::npos && m.find(' ', sp + 1) == std::string::npos, "Tokenizer: merge ", r,
                        " '", m, "' isn't 'left right'");
            a = m.substr(0, sp), b = m.substr(sp + 1);
        } else {
            const auto &pair = merges[r].as_array("merge");
            FAF_CHECK(pair.size() == 2, "Tokenizer: merge ", r, " has ", pair.size(), " parts, expected 2");
            a = pair[0].as_string("merge"), b = pair[1].as_string("merge");
        }
        const auto ia = by_text_.find(a), ib = by_text_.find(b), iab = by_text_.find(a + b);
        FAF_CHECK(ia != by_text_.end() && ib != by_text_.end() && iab != by_text_.end(), "Tokenizer: merge ", r,
                    " ('", a, "' + '", b, "') refers to a token not in the vocab");
        merges_.emplace(((uint64_t)(uint32_t)ia->second << 32) | (uint32_t)ib->second,
                        std::pair{(int32_t)r, iab->second});  // a repeated pair keeps its first (lowest) rank
    }

    const auto &added = need(root, "added_tokens", p).as_array(p + ".added_tokens");
    for (size_t k = 0; k < added.size(); ++k) {
        const std::string w = p + ".added_tokens[" + std::to_string(k) + "]";
        const json::Value &a = added[k];
        const std::string &content = need(a, "content", w).as_string(w + ".content");
        const int64_t id = need(a, "id", w).as_int(w + ".id");
        for (const char *flag : {"single_word", "lstrip", "rstrip", "normalized"})
            expect_bool(a, flag, false, w + " ('" + content + "')");
        FAF_CHECK(id == (int64_t)bytes_.size(), "Tokenizer: added token '", content, "' has id ", id, ", expected ",
                    bytes_.size(), " (added tokens follow the vocab in order)");
        FAF_CHECK(!content.empty() && json::valid_utf8(content), "Tokenizer: added token ", id, " is empty or not UTF-8");
        bytes_.push_back(content);
        FAF_CHECK(by_text_.emplace(content, (int32_t)id).second, "Tokenizer: added token '", content, "' repeats a vocab token");
        added_.emplace_back(content, (int32_t)id);
    }
    std::stable_sort(added_.begin(), added_.end(), [](const auto &x, const auto &y) { return x.first.size() > y.first.size(); });
    for (const auto &a : added_) added_first_[(unsigned char)a.first[0]] = true;
}

const std::string &Tokenizer::token_bytes(int32_t id) const {
    FAF_CHECK(id >= 0 && id < size(), "Tokenizer::token_bytes: id ", id, " outside [0, ", size(), ")");
    return bytes_[(size_t)id];
}

std::string Tokenizer::decode(const std::vector<int32_t> &ids) const {
    std::string out;
    for (int32_t id : ids) out += token_bytes(id);
    return out;
}

int32_t Tokenizer::id_of(std::string_view token_text) const {
    const auto it = by_text_.find(std::string(token_text));
    FAF_CHECK(it != by_text_.end(), "Tokenizer::id_of: no token '", token_text, "'");
    return it->second;
}

std::vector<std::pair<size_t, size_t>> Tokenizer::pretokenize(const std::vector<uint32_t> &c) {
    using unicode::char_class, unicode::is_white_space, unicode::kLetter, unicode::kMark, unicode::kNumber;
    const size_t n = c.size();
    const auto lm = [&](size_t k) { return (char_class(c[k]) & (kLetter | kMark)) != 0; };
    const auto nl = [&](size_t k) { return c[k] == '\r' || c[k] == '\n'; };
    // [^\s\p{L}\p{M}\p{N}]
    const auto punct = [&](size_t k) { return !is_white_space(c[k]) && char_class(c[k]) == 0; };
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t i = 0; i < n;) {
        size_t end = i;
        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c[i] == '\'' && i + 1 < n) {
            const uint32_t a = c[i + 1], b = i + 2 < n ? c[i + 2] : 0;
            if (apostrophe_s(a) || ci(a, 't') || ci(a, 'm') || ci(a, 'd')) end = i + 2;
            else if ((ci(a, 'r') && ci(b, 'e')) || (ci(a, 'v') && ci(b, 'e')) || (ci(a, 'l') && ci(b, 'l'))) end = i + 3;
        }
        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (end == i) {
            size_t j = i;
            const uint8_t k0 = char_class(c[i]);
            if (!nl(i) && !(k0 & (kLetter | kNumber)) && i + 1 < n && lm(i + 1)) j = i + 1;
            if (j < n && lm(j)) {
                while (j < n && lm(j)) ++j;
                end = j;
            }
        }
        // 3. \p{N}
        if (end == i && (char_class(c[i]) & kNumber)) end = i + 1;
        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (end == i) {
            size_t j = i;
            if (c[i] == ' ' && i + 1 < n && punct(i + 1)) j = i + 1;
            if (punct(j)) {
                while (j < n && punct(j)) ++j;
                while (j < n && nl(j)) ++j;
                end = j;
            }
        }
        if (end == i && is_white_space(c[i])) {
            size_t w = i;
            while (w < n && is_white_space(c[w])) ++w;
            // 5. \s*[\r\n]+ - up to and including the last newline of the run.
            for (size_t k = w; k > i; --k)
                if (nl(k - 1)) { end = k; break; }
            // 6. \s+(?!\S) - the run, less its last character when a non-space follows.
            if (end == i) {
                if (w == n) end = w;
                else if (w - i >= 2) end = w - 1;
            }
            // 7. \s+
            if (end == i) end = w;
        }
        FAF_CHECK(end > i, "Tokenizer::pretokenize: no alternative matched U+", std::hex, c[i], std::dec, " at ", i);
        out.emplace_back(i, end);
        i = end;
    }
    return out;
}

void Tokenizer::bpe(std::string_view piece, std::vector<int32_t> &out) const {
    const size_t n = piece.size();
    if (n == 1) {
        out.push_back(byte_id_[(unsigned char)piece[0]]);
        return;
    }
    struct Sym {
        int32_t id;
        int prev, next;
    };
    std::vector<Sym> s(n);
    for (size_t k = 0; k < n; ++k) s[k] = {byte_id_[(unsigned char)piece[k]], (int)k - 1, k + 1 < n ? (int)k + 1 : -1};
    struct Cand {
        int32_t rank;
        int pos;
        int32_t left, right, merged;
        bool operator>(const Cand &o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> q;
    const auto consider = [&](int a) {
        if (a < 0 || s[(size_t)a].next < 0) return;
        const int b = s[(size_t)a].next;
        const auto it = merges_.find(((uint64_t)(uint32_t)s[(size_t)a].id << 32) | (uint32_t)s[(size_t)b].id);
        if (it != merges_.end()) q.push({it->second.first, a, s[(size_t)a].id, s[(size_t)b].id, it->second.second});
    };
    for (int k = 0; k + 1 < (int)n; ++k) consider(k);
    while (!q.empty()) {
        const Cand m = q.top();
        q.pop();
        Sym &a = s[(size_t)m.pos];
        if (a.id != m.left || a.next < 0 || s[(size_t)a.next].id != m.right) continue;  // stale
        const int b = a.next;
        a.id = m.merged;
        a.next = s[(size_t)b].next;
        if (a.next >= 0) s[(size_t)a.next].prev = m.pos;
        s[(size_t)b].id = -1;  // dead
        consider(a.prev);
        consider(m.pos);
    }
    for (int k = 0; k >= 0; k = s[(size_t)k].next) out.push_back(s[(size_t)k].id);
}

void Tokenizer::bpe_piece(std::string_view piece, std::vector<int32_t> &out) const {
    const size_t n = piece.size();
    // Short pieces: keep just the best merge at each live boundary. Scanning
    // left to right breaks ties by position, exactly like the heap in bpe().
    constexpr size_t kSmall = 16;
    if (n > kSmall) return bpe(piece, out);
    struct Node {
        int32_t id, rank, merged;
    };
    Node nodes[kSmall];
    size_t len = n;
    for (size_t i = 0; i < n; ++i) nodes[i] = {byte_id_[(unsigned char)piece[i]], 0, -1};
    const auto update = [&](size_t i) {
        auto &a = nodes[i];
        const auto it = merges_.find(((uint64_t)(uint32_t)a.id << 32) | (uint32_t)nodes[i + 1].id);
        if (it == merges_.end()) a.merged = -1;
        else std::tie(a.rank, a.merged) = it->second;
    };
    for (size_t i = 0; i + 1 < n; ++i) update(i);
    while (len > 1) {
        size_t best = len;
        for (size_t i = 0; i + 1 < len; ++i)
            if (nodes[i].merged >= 0 && (best == len || nodes[i].rank < nodes[best].rank)) best = i;
        if (best == len) break;
        nodes[best].id = nodes[best].merged;
        std::move(nodes + best + 2, nodes + len, nodes + best + 1);
        --len;
        if (best > 0) update(best - 1);
        if (best + 1 < len) update(best);
    }
    for (size_t i = 0; i < len; ++i) out.push_back(nodes[i].id);
}

std::vector<std::pair<size_t, size_t>> Tokenizer::pretokenize_tekken(const std::vector<uint32_t> &c) {
    using unicode::char_class, unicode::is_lower_letter, unicode::is_upper_or_title_letter, unicode::is_white_space,
        unicode::kLetter, unicode::kMark, unicode::kNumber;
    const size_t n = c.size();
    const auto is_l = [&](size_t k) { return (char_class(c[k]) & kLetter) != 0; };
    const auto is_n = [&](size_t k) { return (char_class(c[k]) & kNumber) != 0; };
    const auto is_m = [&](size_t k) { return (char_class(c[k]) & kMark) != 0; };
    const auto is_upper_cls = [&](size_t k) { return (is_l(k) && !is_lower_letter(c[k])) || is_m(k); };
    const auto is_lower_cls = [&](size_t k) { return (is_l(k) && !is_upper_or_title_letter(c[k])) || is_m(k); };
    const auto nl = [&](size_t k) { return c[k] == '\r' || c[k] == '\n'; };
    const auto punct = [&](size_t k) { return !is_white_space(c[k]) && !is_l(k) && !is_n(k); };

    std::vector<std::pair<size_t, size_t>> out;
    for (size_t i = 0; i < n;) {
        size_t end = i;
        // 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        for (int use_prefix = 1; use_prefix >= 0 && end == i; --use_prefix) {
            size_t p = i;
            if (use_prefix) {
                if (p >= n || nl(p) || is_l(p) || is_n(p)) continue;
                ++p;
            }
            if (p >= n) continue;
            size_t q = p;
            while (q < n && is_upper_cls(q)) ++q;
            size_t r = q;
            while (r < n && is_lower_cls(r)) ++r;
            if (r > q) {
                end = r;
                break;
            }
            // Backtrack greedy upper_cls* to the rightmost lower_cls character in [p, q).
            for (size_t k = q; k > p; --k) {
                if (is_lower_cls(k - 1)) {
                    end = k;
                    break;
                }
            }
        }
        // 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        for (int use_prefix = 1; use_prefix >= 0 && end == i; --use_prefix) {
            size_t p = i;
            if (use_prefix) {
                if (p >= n || nl(p) || is_l(p) || is_n(p)) continue;
                ++p;
            }
            if (p >= n) continue;
            size_t q = p;
            while (q < n && is_upper_cls(q)) ++q;
            if (q > p) {
                size_t r = q;
                while (r < n && is_lower_cls(r)) ++r;
                end = r;
                break;
            }
        }
        // 3: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
        if (end == i && is_n(i)) {
            size_t j = i + 1;
            while (j < n && is_n(j)) ++j;
            size_t rem = (j - i) % 3;
            end = i + (rem != 0 ? rem : 3);
        }
        // 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if (end == i && (punct(i) || (c[i] == ' ' && i + 1 < n && punct(i + 1)))) {
            size_t j = i + (c[i] == ' ' ? 1 : 0);
            while (j < n && punct(j)) ++j;
            while (j < n && (c[j] == '\r' || c[j] == '\n' || c[j] == '/')) ++j;
            end = j;
        }
        // 5, 6, 7: \s*[\r\n]+|\s+(?!\S)|\s+
        if (end == i && is_white_space(c[i])) {
            size_t j = i;
            size_t last_nl_end = i;
            while (j < n && is_white_space(c[j])) {
                if (nl(j)) last_nl_end = j + 1;
                ++j;
            }
            if (last_nl_end > i) {
                end = last_nl_end;
            } else if (j < n && j - i > 1) {
                end = j - 1;
            } else {
                end = j;
            }
        }
        FAF_CHECK(end > i, "Tokenizer::pretokenize_tekken: no alternative matched U+", std::hex, c[i], std::dec, " at ", i);
        out.emplace_back(i, end);
        i = end;
    }
    return out;
}

void Tokenizer::bpe_tekken(std::string_view piece, std::vector<int32_t> &out) const {
    if (piece.empty()) return;
    if (piece.size() == 1) {
        out.push_back(byte_id_[static_cast<unsigned char>(piece[0])]);
        return;
    }
    if (const auto it_whole = by_bytes_.find(piece); it_whole != by_bytes_.end()) {
        out.push_back(it_whole->second);
        return;
    }
    struct Sym {
        size_t off, len;
        int32_t id;
        int prev, next;
        bool alive;
    };
    const int n = static_cast<int>(piece.size());
    std::vector<Sym> s(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        s[static_cast<size_t>(i)] = {
            static_cast<size_t>(i), 1, byte_id_[static_cast<unsigned char>(piece[static_cast<size_t>(i)])],
            i - 1, (i + 1 < n) ? (i + 1) : -1, true};
    }
    struct Cand {
        int32_t id;
        int a, b;
        size_t la, lb;
        bool operator>(const Cand &o) const { return id != o.id ? id > o.id : a > o.a; }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
    auto push = [&](int a) {
        const int b = s[static_cast<size_t>(a)].next;
        if (b < 0) return;
        const std::string_view merged = piece.substr(s[static_cast<size_t>(a)].off,
                                                     s[static_cast<size_t>(a)].len + s[static_cast<size_t>(b)].len);
        if (const auto it = by_bytes_.find(merged); it != by_bytes_.end()) {
            pq.push({it->second, a, b, s[static_cast<size_t>(a)].len, s[static_cast<size_t>(b)].len});
        }
    };
    for (int i = 0; i + 1 < n; ++i) push(i);

    while (!pq.empty()) {
        const Cand c = pq.top();
        pq.pop();
        auto &sa = s[static_cast<size_t>(c.a)];
        auto &sb = s[static_cast<size_t>(c.b)];
        if (!sa.alive || !sb.alive || sa.next != c.b || sa.len != c.la || sb.len != c.lb) continue;
        sa.len += sb.len;
        sa.id = c.id;
        sa.next = sb.next;
        if (sb.next >= 0) s[static_cast<size_t>(sb.next)].prev = c.a;
        sb.alive = false;
        if (sa.prev >= 0) push(sa.prev);
        push(c.a);
    }
    for (int k = 0; k >= 0; k = s[static_cast<size_t>(k)].next) {
        out.push_back(s[static_cast<size_t>(k)].id);
    }
}

void Tokenizer::encode_plain(std::string_view text, std::vector<int32_t> &out) const {
    if (text.empty()) return;
    if (is_tekken_) {
        const std::vector<uint32_t> cps = unicode::decode_utf8(text, "Tokenizer::encode");
        for (const auto &[b, e] : pretokenize_tekken(cps)) bpe_tekken(unicode::encode_utf8(cps, b, e), out);
        return;
    }
    auto cps = unicode::decode_utf8(text, "Tokenizer::encode");
    // One byte per decoded code point means ASCII: already NFC, with identical byte offsets.
    const bool ascii = cps.size() == text.size();
    if (!ascii) cps = unicode::nfc(cps);
    for (const auto &[b, e] : pretokenize(cps)) {
        if (e == b + 1 && cps[b] < 128) out.push_back(byte_id_[cps[b]]);
        else if (ascii) bpe_piece(text.substr(b, e - b), out);
        else bpe_piece(unicode::encode_utf8(cps, b, e), out);
    }
}

size_t Tokenizer::segment_bytes() const {
    std::lock_guard<std::mutex> lock(segments_mu_);
    return segment_bytes_;
}

void Tokenizer::encode_segment(std::string_view text, std::vector<int32_t> &out) const {
    // Short texts cost little to encode. One of more than 4 MiB fits no context and would push out all the others.
    if (text.size() < 256 || text.size() > kMaxSegmentBytes / 16) return encode_plain(text, out);
    {
        std::lock_guard<std::mutex> lock(segments_mu_);
        if (const auto it = segment_of_.find(text); it != segment_of_.end()) {
            segments_.splice(segments_.begin(), segments_, it->second);
            out.insert(out.end(), it->second->ids.begin(), it->second->ids.end());
            return;
        }
    }
    const size_t begin = out.size();
    encode_plain(text, out);
    std::list<Segment> added;
    added.push_back({std::string(text), std::vector<int32_t>(out.begin() + (ptrdiff_t)begin, out.end())});
    std::lock_guard<std::mutex> lock(segments_mu_);
    if (!segment_of_.emplace(added.front().text, added.begin()).second) return;  // another request encoded it meanwhile
    segment_bytes_ += added.front().bytes();
    while (segment_bytes_ > kMaxSegmentBytes) {
        segment_bytes_ -= segments_.back().bytes();
        segment_of_.erase(segments_.back().text);
        segments_.pop_back();
    }
    segments_.splice(segments_.begin(), added);
}

std::vector<int32_t> Tokenizer::encode(std::string_view text) const { return encode(text, {}); }

std::vector<int32_t> Tokenizer::encode(std::string_view text, const std::vector<std::pair<size_t, size_t>> &plain_spans) const {
    FAF_CHECK(json::valid_utf8(text), "Tokenizer::encode: text (", text.size(), " bytes) is not valid UTF-8");
    for (size_t k = 0; k < plain_spans.size(); ++k) {
        const auto [b, e] = plain_spans[k];
        FAF_CHECK(b <= e && e <= text.size() && (k == 0 || plain_spans[k - 1].second <= b), "Tokenizer::encode: plain span ",
                    k, " [", b, ", ", e, ") of ", plain_spans.size(), " - expected sorted, non-overlapping spans inside the ",
                    text.size(), "-byte text", k > 0 ? " (previous ends at " + std::to_string(plain_spans[k - 1].second) + ")" : "");
    }
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 4);
    size_t plain = 0, span = 0;
    for (size_t i = 0; i < text.size();) {
        int32_t hit = -1;
        size_t len = 0;
        if (!added_first_[(unsigned char)text[i]]) {
            ++i;
            continue;
        }
        while (span < plain_spans.size() && plain_spans[span].second <= i) ++span;
        if (span < plain_spans.size() && plain_spans[span].first <= i) {  // inside a plain span: skip to its end
            i = plain_spans[span].second;
            continue;
        }
        const size_t room = span < plain_spans.size() ? plain_spans[span].first - i : text.size() - i;
        for (const auto &[content, id] : added_)  // longest first: the first hit is the longest here
            if (content.size() <= room && text.compare(i, content.size(), content) == 0) {
                hit = id, len = content.size();
                break;
            }
        if (hit < 0) {
            ++i;
            continue;
        }
        encode_segment(text.substr(plain, i - plain), out);
        out.push_back(hit);
        i += len, plain = i;
    }
    encode_segment(text.substr(plain), out);
    return out;
}

}  // namespace faf
