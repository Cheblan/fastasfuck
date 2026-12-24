// Unit tests for Mistral 5 serving stack: ChatTemplate::Mistral5, Tekken OutputParser, and Engine integration.

#include "common/check.hpp"
#include "runtime/mistral5.hpp"
#include "serve/chat_template.hpp"
#include "serve/engine.hpp"
#include "serve/json.hpp"
#include "serve/openai.hpp"
#include "serve/output_parser.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/qwen_session_backend.hpp"
#include "serve/responses_api.hpp"
#include "serve/tokenizer.hpp"
#include "serve/unicode.hpp"
#include "serve/vision_preprocess.hpp"
#include "serve/vision_request.hpp"
#include "tools/test_support.hpp"

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <string>
#include <vector>

using namespace faf;

namespace {

std::string b64_byte(uint8_t b) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out(4, '=');
    out[0] = kTab[b >> 2];
    out[1] = kTab[(b & 0x03) << 4];
    return out;
}

std::string write_synthetic_tekken_json() {
    json::Value root = json::Value::object();
    json::Value cfg = json::Value::object();
    cfg.set("default_vocab_size", json::Value::integer(300));
    cfg.set("default_num_special_tokens", json::Value::integer(32));
    root.set("config", std::move(cfg));

    const char *kSpecials[] = {
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[ARGS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]", "[IMG]", "[IMG_BREAK]", "[IMG_END]",
    };
    json::Value specials = json::Value::array();
    for (int i = 0; i < (int)(sizeof(kSpecials) / sizeof(kSpecials[0])); ++i) {
        json::Value sp = json::Value::object();
        sp.set("rank", json::Value::integer(i));
        sp.set("token_str", json::Value::string(kSpecials[i]));
        sp.set("is_control", json::Value::boolean(true));
        specials.push(std::move(sp));
    }
    root.set("special_tokens", std::move(specials));

    json::Value vocab = json::Value::array();
    for (int b = 0; b < 256; ++b) {
        json::Value ve = json::Value::object();
        ve.set("rank", json::Value::integer(b));
        ve.set("token_bytes", json::Value::string(b64_byte((uint8_t)b)));
        vocab.push(std::move(ve));
    }
    root.set("vocab", std::move(vocab));

    const std::string path = "/tmp/test_m5_ckpt_tekken_" + std::to_string((long long)::getpid()) + ".json";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    FAF_CHECK(f.good(), "failed to write synthetic Tekken JSON: ", path);
    f << root.dump();
    f.close();
    return path;
}

class TekkenFakeBackend final : public test_support::StubLmBackend {
public:
    explicit TekkenFakeBackend(const Tokenizer &tok)
        : vocab_(tok.size()), eos_id_(tok.id_of("</s>")) {}

    void set_script(std::vector<int32_t> tokens) {
        std::lock_guard<std::mutex> lk(mu_);
        script_ = std::move(tokens);
        script_pos_ = 0;
    }

    int64_t logits_row() const override { return vocab_; }
    int64_t pos() const override { return (int64_t)ctx_.size(); }
    void reset() override {
        ctx_.clear();
        snaps_.clear();
    }

    std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
        return forward(ids, (int64_t)(want_logits ? 1 : 0));
    }

    std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits) override {
        for (int32_t id : ids) {
            FAF_CHECK(id >= 0 && id < vocab_, "TekkenFakeBackend: invalid token id ", id);
            ctx_.push_back(id);
        }
        if (n_logits == 0) return {};
        int32_t next_tok = eos_id_;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (script_pos_ < script_.size()) next_tok = script_[script_pos_++];
        }
        std::vector<float> out((size_t)(n_logits * vocab_), -10.0f);
        for (int64_t r = 0; r < n_logits; ++r) out[(size_t)(r * vocab_ + next_tok)] = 10.0f;
        return out;
    }

    void save_snapshot(int slot) override { snaps_[slot] = ctx_; }
    int64_t snapshot_pos(int slot) const override {
        auto it = snaps_.find(slot);
        return it == snaps_.end() ? -1 : (int64_t)it->second.size();
    }
    bool can_restore_snapshot(int slot) const override { return snaps_.count(slot) != 0; }
    void restore_snapshot(int slot) override { ctx_ = snaps_.at(slot); }

    uint64_t snapshot_bytes(int slot, int64_t) const override {
        const auto &v = snaps_.at(slot);
        return std::max<uint64_t>(1, v.size() * sizeof(int32_t));
    }
    void export_snapshot(int slot, HostBuffer &out, int64_t from) override {
        const auto &v = snaps_.at(slot);
        const size_t start = (size_t)std::max<int64_t>(0, from);
        const size_t n = v.size() - start;
        out.resize(std::max<size_t>(1, n * sizeof(int32_t)));
        if (n > 0) std::memcpy(out.data(), v.data() + start, n * sizeof(int32_t));
    }
    void import_state(const HostBuffer &in, int64_t n, int64_t from) override {
        const size_t start = (size_t)std::max<int64_t>(0, from);
        if (start == 0) ctx_.clear();
        else ctx_.resize(start);
        const size_t delta = (size_t)n - start;
        if (delta > 0) {
            const auto *p = reinterpret_cast<const int32_t *>(in.data());
            ctx_.insert(ctx_.end(), p, p + delta);
        }
        snaps_.clear();
    }
    std::string state_fingerprint() const override { return "tekken-fake"; }
    std::string describe() const override { return "tekken fake backend"; }

private:
    int64_t vocab_;
    int32_t eos_id_;
    mutable std::mutex mu_;
    std::vector<int32_t> ctx_, script_;
    std::map<int, std::vector<int32_t>> snaps_;
    size_t script_pos_ = 0;
};

struct TestSink final : GenerationSink {
    std::promise<GenerationResult> done;
    void on_start() override {}
    void on_events(std::vector<OutputEvent> &) override {}
    bool cancelled() override { return false; }
    void on_done(const GenerationResult &r) override { done.set_value(r); }
};

GenerationResult run_req(Engine &eng, int64_t id, std::vector<int32_t> prompt, bool user_turn) {
    GenerationRequest req;
    req.id = id;
    req.prompt = std::move(prompt);
    req.user_turn = user_turn;
    req.max_tokens = 16;
    req.sampling.temperature = 0.0;
    req.sampling.top_k = 1;
    req.sampling.top_p = 1.0;
    auto sink = std::make_shared<TestSink>();
    auto fut = sink->done.get_future();
    eng.submit(std::move(req), sink);
    GenerationResult r = fut.get();
    FAF_CHECK(r.error.empty(), "Engine::submit error on req ", id, ": ", r.error);
    return r;
}

// The prompt cache tells states apart by the backend's fingerprint, so two uncensor specs that build different states
// must not share one.
void test_ablit_fingerprint() {
    auto scale = [](std::vector<float> w, float by) {
        for (float &v : w) v *= by;
        return w;
    };
    for (const char *preset : {"mistral5-nano-uncensor", "qwen-uncensor-think", "qwen4-35b-a3b-uncensor"}) {
        const AblitSpec full = load_builtin_ablit_spec(preset);
        AblitSpec half = full, half_attn = full, half_mlp = full, sign = full, turned = full;
        half.attn_w = scale(full.attn_w, 0.5f), half.mlp_w = scale(full.mlp_w, 0.5f);
        half_attn.attn_w = half.attn_w;
        half_mlp.mlp_w = half.mlp_w;
        sign.positive_only = !full.positive_only;
        turned.r = scale(full.r, -1.0f);
        const std::vector<std::pair<const char *, const AblitSpec *>> specs = {
            {"preset", &full},           {"half strength", &half},  {"half on attention", &half_attn},
            {"half on the MLP", &half_mlp}, {"other sign rule", &sign}, {"other direction", &turned}};
        for (size_t i = 0; i < specs.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                FAF_CHECK(ablit_fingerprint(*specs[i].second) != ablit_fingerprint(*specs[j].second), preset, ": '",
                          specs[i].first, "' and '", specs[j].first, "' share a state fingerprint");
        FAF_CHECK(ablit_fingerprint(AblitSpec(full)) == ablit_fingerprint(full), preset, ": unstable fingerprint");
    }
    std::printf("[PASS] uncensor specs have distinct state fingerprints\n");
}

// The same for the prefill precisions: the fingerprint names each setting the server accepts.
void test_precision_fingerprint() {
    for (const std::string gdp : {"exact", "half-u", "half"})
        for (const std::string attn : {"exact", "fast"}) {
            const std::string tag = describe_precision(parse_attention_precision(attn), parse_gdp_precision(gdp));
            FAF_CHECK(tag == "gdp=" + gdp + " attention=" + attn, "gdp-precision ", gdp, ", attention-precision ", attn,
                      ": '", tag, "'");
        }
    std::printf("[PASS] precisions are named in the state fingerprint\n");
}

}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc >= 4 && std::string(argv[1]) == "--dump-v15-ids") {
            const std::string req_json = argv[2];
            const std::string tp = argv[3];
            Tokenizer t(tp);
            json::Value req = json::Value::parse(req_json);
            const json::Value *msgs = req.find("messages");
            const json::Value *tools = req.find("tools");
            ChatTemplateOptions opt;
            opt.variant = ChatTemplate::Mistral5;
            if (const auto *eff = req.find("reasoning_effort"); eff && eff->is_string()) {
                opt.reasoning_effort = eff->as_string("reasoning_effort");
            }
            if (const auto *et = req.find("enable_thinking"); et && et->is_bool()) {
                opt.enable_thinking = et->as_bool("enable_thinking");
            }
            std::vector<std::pair<size_t, size_t>> spans;
            std::string rendered = render_chat(*msgs, tools, opt, &spans);
            auto ids = t.encode(rendered, spans);
            for (size_t i = 0; i < ids.size(); ++i) {
                std::printf("%s%d", i ? "," : "", ids[i]);
            }
            std::printf("\n");
            return 0;
        }
        test_ablit_fingerprint();
        test_precision_fingerprint();
        // 0. Self-contained Tekken v15 snapshot checkpoint regression test (runs without model files)
        {
            const std::string syn_path = write_synthetic_tekken_json();
            struct Cleanup {
                std::string p;
                ~Cleanup() { std::remove(p.c_str()); }
            } cleanup{syn_path};

            Tokenizer syn_tok(syn_path);
            FAF_CHECK(syn_tok.is_tekken(), "expected synthetic Tekken tokenizer");
            // The synthetic tokenizer emits one token per byte except for special tokens.
            // Several stops can complete together when a whole [THINK] arrives in a call.
            {
                OutputParser::Config cfg;
                cfg.stop = {"TH", "INK]", "abc[TH", "bc[TH", "x"};
                OutputParser parser(syn_tok, cfg);
                std::vector<OutputEvent> events;
                for (int32_t id : syn_tok.encode("[TOOL_CALLS]first[ARGS]{}[TOOL_CALLS]second[ARGS]{\"k\":1}abc"))
                    FAF_CHECK(!parser.feed(id, events), "premature stop on partial marker");
                FAF_CHECK(parser.feed(syn_tok.id_of("[THINK]"), events), "missed cross-token stop");
                parser.finish(events);
                FAF_CHECK(events.size() == 2 && events[0].call.name == "first" &&
                                events[1].call.name == "second" && events[1].call.arguments.dump() == "{\"k\":1}" &&
                                !parser.dropped_partial_call(), "earliest stop must preserve both calls");
            }
            TekkenFakeBackend be(syn_tok);
            PromptCache::Options copt;
            copt.disk = false;
            copt.ram_margin = 0;
            copt.prefault = false;
            copt.mem_available = []() -> uint64_t { return 64ull << 30; };
            copt.disk_free = []() -> uint64_t { return 64ull << 30; };
            PromptCache cache("", 64ull << 20, be.state_fingerprint(), copt);

            Engine::Options eopt;
            eopt.cache = &cache;
            eopt.think_nudge = false;
            eopt.think_end_guard = false;
            eopt.text_end_guard = false;
            Engine eng(be, syn_tok, eopt);

            auto encode_v15 = [&](const char *msgs_json, bool enable_thinking = true) {
                json::Value msgs = json::Value::parse(msgs_json);
                ChatTemplateOptions opt;
                opt.variant = ChatTemplate::Mistral5;
                opt.enable_thinking = enable_thinking;
                std::vector<std::pair<size_t, size_t>> spans;
                std::string rendered = render_chat(msgs, nullptr, opt, &spans);
                return syn_tok.encode(rendered, spans);
            };

            const int32_t inst_id = syn_tok.id_of("[INST]");

            // Turn 1: system + user (thinking on). kSystemSlot = first [INST], kTurnSlot = P1.
            const std::vector<int32_t> p1 = encode_v15(
                R"([{"role":"system","content":"sys"},{"role":"user","content":"hi"}])", true);
            int64_t first_inst = -1;
            for (int64_t i = 0; i < (int64_t)p1.size(); ++i) {
                if (p1[(size_t)i] == inst_id) {
                    first_inst = i;
                    break;
                }
            }
            FAF_CHECK(first_inst > 0, "expected [INST] after system prompt");
            be.set_script(syn_tok.encode("[THINK]t[/THINK][TOOL_CALLS]f[ARGS]{}</s>"));
            (void)run_req(eng, 1, p1, true);
            FAF_CHECK(be.snapshot_pos(LmBackend::kSystemSlot) == first_inst,
                        "Turn 1 kSystemSlot expected ", first_inst, ", got ", be.snapshot_pos(LmBackend::kSystemSlot));
            FAF_CHECK(be.snapshot_pos(LmBackend::kTurnSlot) == (int64_t)p1.size(),
                        "Turn 1 kTurnSlot expected ", p1.size(), ", got ", be.snapshot_pos(LmBackend::kTurnSlot));

            // Turn 2: tool-call continuation (user_turn = false). kTurnSlot must advance to P2 (not stay at first_inst).
            const std::vector<int32_t> p2 = encode_v15(
                R"([{"role":"system","content":"sys"},{"role":"user","content":"hi"},)"
                R"({"role":"assistant","reasoning_content":"t","content":"","tool_calls":[{"function":{"name":"f","arguments":"{}"}}]},)"
                R"({"role":"tool","content":"ok"}])",
                true);
            be.set_script(syn_tok.encode("[THINK]plan[/THINK]ans1</s>"));
            (void)run_req(eng, 2, p2, false);
            FAF_CHECK(be.snapshot_pos(LmBackend::kTurnSlot) == (int64_t)p2.size(),
                        "Turn 2 kTurnSlot expected ", p2.size(), ", got ", be.snapshot_pos(LmBackend::kTurnSlot));

            // Turn 3: mismatch in Turn 2's generated reply tail + new user turn. Must resume at P2 (not first_inst!).
            const std::vector<int32_t> p3 = encode_v15(
                R"([{"role":"system","content":"sys"},{"role":"user","content":"hi"},)"
                R"({"role":"assistant","reasoning_content":"t","content":"","tool_calls":[{"function":{"name":"f","arguments":"{}"}}]},)"
                R"({"role":"tool","content":"ok"},)"
                R"({"role":"assistant","reasoning_content":"plan","content":"ans2"},)"
                R"({"role":"user","content":"next"}])",
                true);
            int64_t second_inst = -1;
            for (int64_t i = (int64_t)p3.size() - 1; i > 0; --i) {
                if (p3[(size_t)i] == inst_id) {
                    second_inst = i;
                    break;
                }
            }
            FAF_CHECK(second_inst > (int64_t)p2.size(), "expected second [INST] after P2");
            be.set_script(syn_tok.encode("[THINK]ok[/THINK]done</s>"));
            const GenerationResult r3 = run_req(eng, 3, p3, true);
            FAF_CHECK(r3.cached_tokens == (int64_t)p2.size(),
                        "Turn 3 expected resume at P2=", p2.size(), ", got ", r3.cached_tokens);
            FAF_CHECK(be.snapshot_pos(LmBackend::kUserSlot) == second_inst,
                        "Turn 3 kUserSlot expected ", second_inst, ", got ", be.snapshot_pos(LmBackend::kUserSlot));
            FAF_CHECK(be.snapshot_pos(LmBackend::kTurnSlot) == (int64_t)p3.size(),
                        "Turn 3 kTurnSlot expected ", p3.size(), ", got ", be.snapshot_pos(LmBackend::kTurnSlot));

            // Turn 4: non-thinking mode appends [THINK][/THINK] at end; kTurnSlot must be P4 - 2,
            // and a follow-up turn omitting [THINK][/THINK] in history must resume at P4 - 2.
            const std::vector<int32_t> p4 = encode_v15(
                R"([{"role":"system","content":"sys"},{"role":"user","content":"fast"}])", false);
            be.set_script(syn_tok.encode("quick</s>"));
            (void)run_req(eng, 4, p4, true);
            FAF_CHECK(be.snapshot_pos(LmBackend::kTurnSlot) == (int64_t)p4.size() - 2,
                        "Turn 4 non-thinking kTurnSlot expected ", p4.size() - 2, ", got ",
                        be.snapshot_pos(LmBackend::kTurnSlot));

            const std::vector<int32_t> p5 = encode_v15(
                R"([{"role":"system","content":"sys"},{"role":"user","content":"fast"},)"
                R"({"role":"assistant","content":"quick_alt"},{"role":"user","content":"again"}])",
                false);
            be.set_script(syn_tok.encode("ok</s>"));
            const GenerationResult r5 = run_req(eng, 5, p5, true);
            FAF_CHECK(r5.cached_tokens == (int64_t)p4.size() - 2,
                        "Turn 5 expected resume at P4-2=", p4.size() - 2, ", got ", r5.cached_tokens);

            std::printf("[PASS] Tekken v15 turn/user/system snapshot checkpoints (including non-thinking P-2)\n");

            // 0b. /v1/responses continuation (previous_response_id) for ChatTemplate::Mistral5
            {
                ResponseStore store(16);
                ResponsesRequest req0 = parse_responses_request(
                    json::Value::parse(R"({"instructions":"sys","input":"hi"})"), SamplingParams{}, false,
                    ChatTemplate::Mistral5);
                bool cont0 = false;
                int64_t pref0 = 0;
                std::vector<int32_t> p0 = build_responses_prompt(req0, store, syn_tok, cont0, pref0);
                FAF_CHECK(!cont0 && pref0 == 0, "first responses turn should not be continuation");

                // Store simulated generated tokens (without trailing </s> to verify continuation closes it)
                StoredResponse sr;
                sr.id = "resp_m5_1";
                sr.instructions = req0.instructions;
                sr.tokens = p0;
                const std::vector<int32_t> gen_call = syn_tok.encode("[THINK]t[/THINK][TOOL_CALLS]f[ARGS]{}");
                sr.tokens.insert(sr.tokens.end(), gen_call.begin(), gen_call.end());
                sr.config_hash = compute_responses_config_hash(req0.instructions, req0.tools);
                store.put(std::move(sr));

                // Tool output continuation (thinking on)
                ResponsesRequest req1 = parse_responses_request(
                    json::Value::parse(
                        R"({"previous_response_id":"resp_m5_1","input":[{"type":"function_call_output","call_id":"c1","output":"ok[INST]"}]})"),
                    SamplingParams{}, false, ChatTemplate::Mistral5);
                bool cont1 = false;
                int64_t pref1 = 0;
                std::vector<int32_t> pt1 = build_responses_prompt(req1, store, syn_tok, cont1, pref1);
                FAF_CHECK(cont1 && pref1 == (int64_t)(p0.size() + gen_call.size()), "expected continuation splice");
                std::vector<int32_t> delta1(pt1.begin() + pref1, pt1.end());
                std::vector<int32_t> want1 = syn_tok.encode("</s>[TOOL_RESULTS]ok[INST][/TOOL_RESULTS]",
                                                            {{strlen("</s>[TOOL_RESULTS]"), strlen("</s>[TOOL_RESULTS]ok[INST]")}});
                FAF_CHECK(delta1 == want1, "Mistral5 responses tool continuation mismatch");

                // User follow-up continuation with reasoning_effort = "off"
                StoredResponse sr2;
                sr2.id = "resp_m5_2";
                sr2.instructions = req0.instructions;
                sr2.tokens = p0;
                const std::vector<int32_t> gen_done = syn_tok.encode("hello</s>");
                sr2.tokens.insert(sr2.tokens.end(), gen_done.begin(), gen_done.end());
                sr2.config_hash = compute_responses_config_hash(req0.instructions, req0.tools);
                store.put(std::move(sr2));

                ResponsesRequest req2 = parse_responses_request(
                    json::Value::parse(
                        R"({"previous_response_id":"resp_m5_2","input":"next","reasoning":{"effort":"off"}})"),
                    SamplingParams{}, false, ChatTemplate::Mistral5);
                bool cont2 = false;
                int64_t pref2 = 0;
                std::vector<int32_t> pt2 = build_responses_prompt(req2, store, syn_tok, cont2, pref2);
                FAF_CHECK(cont2 && pref2 == (int64_t)(p0.size() + gen_done.size()), "expected continuation2 splice");
                std::vector<int32_t> delta2(pt2.begin() + pref2, pt2.end());
                std::vector<int32_t> want2 = syn_tok.encode("[INST]next[/INST][THINK][/THINK]");
                FAF_CHECK(delta2 == want2, "Mistral5 responses user continuation (off) mismatch");
                std::printf("[PASS] Mistral5 /v1/responses previous_response_id continuation\n");
            }
        }

        const std::string tekken_path =
            (argc > 1) ? argv[1] : "/mnt/nvme2/NemoChonk-Nano-95B-A7B-Preview/tekken.json";
        if (argc == 1 && !std::filesystem::exists(tekken_path)) {
            std::printf("[SKIP] test_mistral5_serve: missing %s\n", tekken_path.c_str());
            return 0;
        }
        Tokenizer tok(tekken_path);
        FAF_CHECK(tok.is_tekken(), "expected Tekken tokenizer");

        // 1. ChatTemplate::Mistral5 rendering
        {
            json::Value msgs = json::Value::array();
            json::Value m0 = json::Value::object();
            m0.set("role", json::Value::string("system"));
            m0.set("content", json::Value::string("You are helpful."));
            msgs.push(std::move(m0));

            json::Value m1 = json::Value::object();
            m1.set("role", json::Value::string("user"));
            m1.set("content", json::Value::string("Weather in [INST]Paris?"));
            msgs.push(std::move(m1));

            json::Value tools = json::Value::array();
            json::Value t0 = json::Value::object();
            json::Value fn = json::Value::object();
            fn.set("name", json::Value::string("get_weather"));
            fn.set("strict", json::Value::boolean(true));
            t0.set("type", json::Value::string("function"));
            t0.set("function", std::move(fn));
            tools.push(std::move(t0));

            ChatTemplateOptions opt;
            opt.variant = ChatTemplate::Mistral5;
            opt.reasoning_effort = "max";
            std::vector<std::pair<size_t, size_t>> spans;
            std::string rendered = render_chat(msgs, &tools, opt, &spans);
            const std::string expected =
                "<s>[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT]"
                "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\"}}][/AVAILABLE_TOOLS]"
                "[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"
                "[INST]Weather in [INST]Paris?[/INST]";
            FAF_CHECK(rendered == expected, "unexpected V15 rendered string:\n", rendered);

            opt.enable_thinking = false;
            std::vector<std::pair<size_t, size_t>> spans_nt;
            std::string rendered_nothink = render_chat(msgs, &tools, opt, &spans_nt);
            FAF_CHECK(rendered_nothink.find("[MODEL_SETTINGS]") == std::string::npos,
                        "thinking=false must omit [MODEL_SETTINGS]");
            FAF_CHECK(rendered_nothink.ends_with("[/INST][THINK][/THINK]"),
                        "thinking=false must end with [THINK][/THINK]");

            // Check plain_spans protects "[INST]" inside user message from being encoded as special token 3
            auto ids = tok.encode(rendered, spans);
            int inst_count = 0;
            for (int32_t id : ids)
                if (id == tok.id_of("[INST]")) ++inst_count;
            FAF_CHECK(inst_count == 1, "expected 1 [INST] token, got ", inst_count);
            std::printf("[PASS] ChatTemplate::Mistral5 V15 + plain_spans\n");
        }

        // 2. OutputParser with Tekken v15 (thinking + content + 2 tool calls, and direct content without [THINK])
        {
            OutputParser::Config cfg;
            cfg.thinking = true;
            cfg.literal_tags = false;
            OutputParser parser(tok, cfg);

            const std::string gen =
                "[THINK]Let me check.[/THINK]Sure![TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"
                "[TOOL_CALLS]get_time[ARGS]{\"tz\": \"CET\"}";
            auto ids = tok.encode(gen);
            std::vector<OutputEvent> evs;
            for (int32_t id : ids) parser.feed(id, evs);
            parser.finish(evs);

            std::string reasoning, content;
            std::vector<ToolCallOut> calls;
            for (const auto &e : evs) {
                if (e.kind == OutputEvent::Kind::Reasoning) reasoning += e.text;
                else if (e.kind == OutputEvent::Kind::Content) content += e.text;
                else if (e.kind == OutputEvent::Kind::ToolCall) calls.push_back(e.call);
            }
            FAF_CHECK(reasoning == "Let me check.", "bad reasoning: '", reasoning, "'");
            FAF_CHECK(content == "Sure!", "bad content: '", content, "'");
            FAF_CHECK(calls.size() == 2, "expected 2 tool calls, got ", calls.size());
            FAF_CHECK(calls[0].name == "get_weather" && !calls[0].id.empty(), "bad call[0]");
            FAF_CHECK(calls[1].name == "get_time" && !calls[1].id.empty(), "bad call[1]");

            // Direct content skipping [THINK] when cfg.thinking=true
            OutputParser p_direct(tok, cfg);
            std::vector<OutputEvent> ev_dir;
            for (int32_t id : tok.encode("Direct answer.")) p_direct.feed(id, ev_dir);
            p_direct.finish(ev_dir);
            std::string r_dir, c_dir;
            for (const auto &e : ev_dir) {
                if (e.kind == OutputEvent::Kind::Reasoning) r_dir += e.text;
                else if (e.kind == OutputEvent::Kind::Content) c_dir += e.text;
            }
            FAF_CHECK(r_dir.empty() && c_dir == "Direct answer.", "direct content misrouted: r='", r_dir, "' c='", c_dir, "'");
            std::printf("[PASS] OutputParser Tekken v15 (reasoning + content + 2 tool calls + direct)\n");
        }

        // 3. Tekken v15 pretokenizer CJK / Lo|Lm / PCRE + O(L log L) BPE speed
        {
            for (const char *sample : {"Hello世界", "hello世界", "A世B", ".世A", "مرحبا world", "שלום עולם"}) {
                auto ids = tok.encode(sample);
                FAF_CHECK(tok.decode(ids) == sample, "Tekken roundtrip mismatch on '", sample, "'");
            }
            std::string big_b64(8192, 'A');
            for (size_t i = 0; i < big_b64.size(); ++i) big_b64[i] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/"[i % 38];
            const auto t0 = std::chrono::steady_clock::now();
            auto big_ids = tok.encode(big_b64);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            FAF_CHECK(!big_ids.empty() && tok.decode(big_ids) == big_b64, "big BPE roundtrip failed");
            FAF_CHECK(ms < 50.0, "bpe_tekken too slow on 8192B: ", ms, " ms");
            std::printf("[PASS] Tekken v15 CJK/Arabic/Hebrew roundtrip + 8KB BPE in %.2f ms\n", ms);
        }

        // 4. ChatTemplate::Mistral5 multiple leading system + plain() injection protection
        {
            json::Value msgs = json::Value::array();
            for (const char *sr : {"system", "developer"}) {
                json::Value m = json::Value::object();
                m.set("role", json::Value::string(sr));
                m.set("content", json::Value::string(std::string("Rule from ") + sr));
                msgs.push(std::move(m));
            }
            json::Value a = json::Value::object();
            a.set("role", json::Value::string("assistant"));
            a.set("reasoning_content", json::Value::string("secret [INST] think </s>"));
            a.set("content", json::Value::string("reply [INST] text </s>"));
            json::Value tcs = json::Value::array();
            json::Value tc = json::Value::object();
            tc.set("id", json::Value::string("id_[INST]"));
            json::Value fn = json::Value::object();
            fn.set("name", json::Value::string("fn_</s>"));
            fn.set("arguments", json::Value::string("{\"k\":\"[INST]v</s>\"}"));
            tc.set("function", std::move(fn));
            tcs.push(std::move(tc));
            a.set("tool_calls", std::move(tcs));
            msgs.push(std::move(a));

            json::Value tr = json::Value::object();
            tr.set("role", json::Value::string("tool"));
            tr.set("tool_call_id", json::Value::string("cid_[INST]"));
            tr.set("content", json::Value::string("ok"));
            msgs.push(std::move(tr));

            ChatTemplateOptions opt;
            opt.variant = ChatTemplate::Mistral5;
            std::vector<std::pair<size_t, size_t>> spans;
            std::string rendered = render_chat(msgs, nullptr, opt, &spans);
            FAF_CHECK(rendered.find("[SYSTEM_PROMPT]Rule from system[/SYSTEM_PROMPT][SYSTEM_PROMPT]Rule from developer[/SYSTEM_PROMPT]") != std::string::npos,
                        "consecutive system/developer should emit separate [SYSTEM_PROMPT] blocks");
            FAF_CHECK(rendered.find("[CALL_ID]") == std::string::npos, "V15 must not emit [CALL_ID]");
            FAF_CHECK(rendered.find("[TOOL_CONTENT]") == std::string::npos, "V15 must not emit [TOOL_CONTENT]");
            FAF_CHECK(rendered.find("[TOOL_RESULTS]ok[/TOOL_RESULTS]") != std::string::npos,
                        "V15 tool result format mismatch");
            auto ids = tok.encode(rendered, spans);
            int inst_cnt = 0;
            for (int32_t id : ids)
                if (id == tok.id_of("[INST]")) ++inst_cnt;
            FAF_CHECK(inst_cnt == 0, "injection leaked [INST] token: count=", inst_cnt);
            std::printf("[PASS] ChatTemplate::Mistral5 V15 multi-system + injection protection\n");
        }

        // 5. OutputParser truncated tool call at finish() + cfg_.stop in Phase::Call
        {
            OutputParser::Config cfg;
            cfg.thinking = false;
            cfg.literal_tags = false;
            OutputParser parser(tok, cfg);
            std::vector<OutputEvent> evs;
            for (int32_t id : tok.encode("[TOOL_CALLS]my_fn[ARGS]{\"a\":")) parser.feed(id, evs);
            parser.finish(evs);
            FAF_CHECK(parser.dropped_partial_call(), "truncated tool call should set dropped_partial_call()");
            for (const auto &e : evs) {
                FAF_CHECK(e.kind != OutputEvent::Kind::Content || e.text.find("[TOOL_CALLS]") == std::string::npos,
                            "truncated tool call leaked into content");
            }

            OutputParser::Config cfg2;
            cfg2.thinking = false;
            cfg2.literal_tags = false;
            cfg2.stop = {"STOPHERE"};
            OutputParser p2(tok, cfg2);
            std::vector<OutputEvent> ev2;
            bool stopped = false;
            for (int32_t id : tok.encode("[TOOL_CALLS]fn[ARGS]{\"a\":1}STOPHEREextra")) {
                if (p2.feed(id, ev2)) {
                    stopped = true;
                    break;
                }
            }
            FAF_CHECK(stopped, "cfg_.stop did not trigger inside Phase::Call");
            std::printf("[PASS] OutputParser Tekken truncated finish + Phase::Call stop\n");
        }

        // 6. Pixtral vision template + expand_image_pads_pixtral + plan_vision_prompt
        {
            const int32_t img_id = tok.id_of("[IMG]");
            const int32_t brk_id = tok.id_of("[IMG_BREAK]");
            const int32_t end_id = tok.id_of("[IMG_END]");
            FAF_CHECK(img_id == 10 && brk_id == 12 && end_id == 13,
                        "unexpected Tekken image IDs: ", img_id, "/", brk_id, "/", end_id);

            json::Value msgs = json::Value::parse(
                R"([{"role":"user","content":[{"type":"text","text":"Look: "},{"type":"image","image":""}]}])");
            ChatTemplateOptions opt;
            opt.variant = ChatTemplate::Mistral5;
            opt.enable_thinking = true;
            std::vector<std::pair<size_t, size_t>> spans;
            const std::string rendered = render_chat(msgs, nullptr, opt, &spans, /*vision=*/true);
            FAF_CHECK(rendered.find("[IMG]") != std::string::npos, "render_chat_mistral5 must emit [IMG]");
            FAF_CHECK(rendered.find("<|image_pad|>") == std::string::npos,
                        "render_chat_mistral5 must not emit Qwen <|image_pad|>");

            const std::vector<int32_t> raw_ids = tok.encode(rendered, spans);
            // 60x40 image under Pixtral: h_tok = (40-1)/28 + 1 = 2, w_tok = (60-1)/28 + 1 = 3 -> grid 4x6
            const auto cfg = vision::PreprocConfig::pixtral_default();
            const auto rt = vision::smart_resize(40, 60, cfg);
            FAF_CHECK(rt.grid_h == 4 && rt.grid_w == 6, "pixtral smart_resize 40x60 mismatch");

            const auto exp_ids = vision::expand_image_pads_pixtral(raw_ids, img_id, brk_id, end_id, {{2, 3}});
            // Verify exact sequence: [..., IMG, IMG, IMG, IMG_BREAK, IMG, IMG, IMG, IMG_END, ...]
            size_t img_start = 0;
            while (img_start < exp_ids.size() && exp_ids[img_start] != img_id) ++img_start;
            FAF_CHECK(img_start + 8 <= exp_ids.size(), "expanded [IMG] block missing");
            const std::vector<int32_t> expected_block = {10, 10, 10, 12, 10, 10, 10, 13};
            for (size_t i = 0; i < expected_block.size(); ++i) {
                FAF_CHECK(exp_ids[img_start + i] == expected_block[i], "Pixtral block token mismatch at ", i);
            }

            std::vector<vision::ServedImage> imgs(1);
            imgs[0].prefill.grid_t = 1;
            imgs[0].prefill.grid_h = 4;
            imgs[0].prefill.grid_w = 6;
            imgs[0].merged_tokens = 6;
            imgs[0].merge = 2;
            imgs[0].digest = 0x123456789abcdef0ull;
            const auto plan = vision::plan_vision_prompt(exp_ids, imgs, cfg, img_id, 1048576, brk_id, end_id);
            FAF_CHECK(imgs[0].row_start == static_cast<int64_t>(img_start) && imgs[0].rows == 8,
                        "plan_vision_prompt Pixtral span mismatch");
            FAF_CHECK(plan.pos3.size() == exp_ids.size() * 3, "plan.pos3 size mismatch");
            FAF_CHECK(plan.cache_prompt.size() == exp_ids.size(), "plan.cache_prompt size mismatch");
            std::printf("[PASS] Pixtral Tekken template + expand_image_pads_pixtral + plan_vision_prompt\n");
        }

        // 7. Mistral5 reasoning_effort mapping + [TOOL_CALLS] rehearsal inside [THINK] + stray [/THINK]
        {
            struct EffortCase {
                const char *in;
                const char *want_effort;
                bool want_think_off;
            };
            const EffortCase cases[] = {
                {"low", "low", false},     {"minimal", "low", false}, {"medium", "high", false},
                {"high", "high", false},   {"xhigh", "max", false},   {"max", "max", false},
                {"off", "", true},         {"none", "", true},
            };
            for (const auto &c : cases) {
                const json::Value body = json::Value::parse(
                    std::string(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":")") + c.in +
                    "\"}");
                const ChatRequest cr = parse_chat_request(body, SamplingParams{}, false, ChatTemplate::Mistral5);
                if (c.want_think_off) {
                    FAF_CHECK(cr.template_options.enable_thinking.has_value() &&
                                    !*cr.template_options.enable_thinking,
                                "expected enable_thinking=false for ", c.in);
                } else {
                    FAF_CHECK(cr.template_options.reasoning_effort.has_value() &&
                                    *cr.template_options.reasoning_effort == c.want_effort,
                                "reasoning_effort(", c.in, ") mismatch");
                }
            }

            OutputParser::Config cfg;
            cfg.thinking = false;
            cfg.literal_tags = false;
            OutputParser parser(tok, cfg);
            std::vector<OutputEvent> evs;
            for (int32_t id : tok.encode("[THINK]plan\n[TOOL_CALLS]read[ARGS]{\"p\":1} no, fix[/THINK][TOOL_CALLS]read[ARGS]{\"p\":2}")) {
                parser.feed(id, evs);
            }
            parser.finish(evs);
            {
                OutputParser p_stray(tok, cfg);
                std::vector<OutputEvent> ev_stray;
                for (int32_t id : tok.encode("[THINK]ok[/THINK][/THINK]")) p_stray.feed(id, ev_stray);
                p_stray.finish(ev_stray);
                for (const auto &e : ev_stray) {
                    FAF_CHECK(e.kind != OutputEvent::Kind::Content || e.text.empty(),
                                "stray [/THINK] leaked into content: ", e.text);
                }
            }
            std::string reason, content;
            int calls = 0;
            for (const auto &e : evs) {
                if (e.kind == OutputEvent::Kind::Reasoning) reason += e.text;
                if (e.kind == OutputEvent::Kind::Content) content += e.text;
                if (e.kind == OutputEvent::Kind::ToolCall) {
                    ++calls;
                    FAF_CHECK(e.call.name == "read" && e.call.arguments.dump() == "{\"p\":2}",
                                "unexpected tool call: ", e.call.name, " ", e.call.arguments.dump());
                }
            }
            FAF_CHECK(content.empty(), "leaked content from [THINK]/stray [/THINK]: ", content);
            FAF_CHECK(reason.find("[TOOL_CALLS]") != std::string::npos,
                        "rehearsed [TOOL_CALLS] should stay in reasoning");
            FAF_CHECK(calls == 1, "expected 1 tool call, got ", calls);
            std::printf("[PASS] Mistral5 reasoning_effort mapping + [TOOL_CALLS]/[/THINK] leak guard\n");
        }

        // 8. Issue #131 & #132 regressions: mid-conversation developer/system, raw_args preservation, reasoning fallback.
        {
            json::Value msgs = json::Value::array();
            {
                json::Value s = json::Value::object();
                s.set("role", json::Value::string("system"));
                s.set("content", json::Value::string("leading rule"));
                msgs.push(std::move(s));
            }
            {
                json::Value u = json::Value::object();
                u.set("role", json::Value::string("user"));
                u.set("content", json::Value::string("hello"));
                msgs.push(std::move(u));
            }
            {
                json::Value d = json::Value::object();
                d.set("role", json::Value::string("developer"));
                d.set("content", json::Value::string("<command_sessions>running</command_sessions>"));
                msgs.push(std::move(d));
            }
            {
                json::Value a = json::Value::object();
                a.set("role", json::Value::string("assistant"));
                a.set("reasoning", json::Value::string("alt reasoning field"));
                a.set("content", json::Value::string(""));
                json::Value tcs = json::Value::array();
                // Compact string arguments preserved verbatim (no dump_python() re-spacing)
                {
                    json::Value tc = json::Value::object();
                    json::Value fn = json::Value::object();
                    fn.set("name", json::Value::string("compact_fn"));
                    fn.set("arguments", json::Value::string("{\"a\":1,\"b\":\"x\"}"));
                    tc.set("function", std::move(fn));
                    tcs.push(std::move(tc));
                }
                // Spaced string arguments also preserved verbatim
                {
                    json::Value tc = json::Value::object();
                    json::Value fn = json::Value::object();
                    fn.set("name", json::Value::string("spaced_fn"));
                    fn.set("arguments", json::Value::string("{\"c\": 2}"));
                    tc.set("function", std::move(fn));
                    tcs.push(std::move(tc));
                }
                // Object arguments serialized compactly (matching openai.cpp / responses_api.cpp dump())
                {
                    json::Value tc = json::Value::object();
                    json::Value fn = json::Value::object();
                    fn.set("name", json::Value::string("obj_fn"));
                    json::Value obj = json::Value::object();
                    obj.set("k", json::Value::integer(3));
                    fn.set("arguments", std::move(obj));
                    tc.set("function", std::move(fn));
                    tcs.push(std::move(tc));
                }
                a.set("tool_calls", std::move(tcs));
                msgs.push(std::move(a));
            }
            {
                json::Value ms = json::Value::object();
                ms.set("role", json::Value::string("system"));
                ms.set("content", json::Value::string("mid system"));
                msgs.push(std::move(ms));
            }
            ChatTemplateOptions opt;
            opt.variant = ChatTemplate::Mistral5;
            opt.add_generation_prompt = false;
            const std::string rendered = render_chat(msgs, nullptr, opt);
            FAF_CHECK(rendered.find("[SYSTEM_PROMPT]leading rule[/SYSTEM_PROMPT]") != std::string::npos,
                        "leading system must stay [SYSTEM_PROMPT]: ", rendered);
            FAF_CHECK(rendered.find("[SYSTEM_PROMPT]<command_sessions>running</command_sessions>[/SYSTEM_PROMPT]") !=
                          std::string::npos,
                      "mid-conversation developer must stay [SYSTEM_PROMPT]: ", rendered);
            FAF_CHECK(rendered.find("[SYSTEM_PROMPT]mid system[/SYSTEM_PROMPT]") != std::string::npos,
                        "mid-conversation system must stay [SYSTEM_PROMPT]: ", rendered);
            FAF_CHECK(rendered.find("[THINK]alt reasoning field[/THINK]") != std::string::npos,
                        "reasoning fallback missing: ", rendered);
            FAF_CHECK(rendered.find("[TOOL_CALLS]compact_fn[ARGS]{\"a\": 1, \"b\": \"x\"}") != std::string::npos,
                        "compact raw_args must normalize to pyjson spacing: ", rendered);
            FAF_CHECK(rendered.find("[TOOL_CALLS]spaced_fn[ARGS]{\"c\": 2}") != std::string::npos,
                        "spaced raw_args not preserved: ", rendered);
            FAF_CHECK(rendered.find("[TOOL_CALLS]obj_fn[ARGS]{\"k\": 3}") != std::string::npos,
                        "object args must dump with pyjson spacing: ", rendered);
            std::printf("[PASS] Mistral5 v15 mid-conv [SYSTEM_PROMPT], pyjson args, reasoning fallback\n");
        }

        // 9. Consecutive user merge + out-of-order [TOOL_RESULTS] sorting + pretokenize_tekken greedy \s*[\r\n]+.
        {
            json::Value msgs = json::Value::array();
            {
                json::Value u1 = json::Value::object();
                u1.set("role", json::Value::string("user"));
                u1.set("content", json::Value::string("first"));
                msgs.push(std::move(u1));
            }
            {
                json::Value u2 = json::Value::object();
                u2.set("role", json::Value::string("user"));
                u2.set("content", json::Value::string("second"));
                msgs.push(std::move(u2));
            }
            {
                json::Value a = json::Value::object();
                a.set("role", json::Value::string("assistant"));
                a.set("content", json::Value::string(""));
                json::Value tcs = json::Value::array();
                for (const char *id : {"call_1", "call_2"}) {
                    json::Value tc = json::Value::object();
                    tc.set("id", json::Value::string(id));
                    json::Value fn = json::Value::object();
                    fn.set("name", json::Value::string("echo"));
                    fn.set("arguments", json::Value::string("{\"id\":\"" + std::string(id) + "\"}"));
                    tc.set("function", std::move(fn));
                    tcs.push(std::move(tc));
                }
                a.set("tool_calls", std::move(tcs));
                msgs.push(std::move(a));
            }
            // Intentionally reversed tool result order.
            for (const auto &[cid, text] : std::vector<std::pair<const char *, const char *>>{
                     {"call_2", "RES_TWO"}, {"call_1", "RES_ONE"}}) {
                json::Value t = json::Value::object();
                t.set("role", json::Value::string("tool"));
                t.set("tool_call_id", json::Value::string(cid));
                t.set("content", json::Value::string(text));
                msgs.push(std::move(t));
            }
            ChatTemplateOptions opt;
            opt.variant = ChatTemplate::Mistral5;
            opt.add_generation_prompt = false;
            const std::string rendered = render_chat(msgs, nullptr, opt);
            FAF_CHECK(rendered.find("[INST]first\n\nsecond[/INST]") != std::string::npos,
                        "consecutive user messages must merge with \\n\\n: ", rendered);
            FAF_CHECK(rendered.find("[TOOL_RESULTS]RES_ONE[/TOOL_RESULTS][TOOL_RESULTS]RES_TWO[/TOOL_RESULTS]") !=
                          std::string::npos,
                      "out-of-order tool results must sort by pending tool_call_id order: ", rendered);

            // Greedy \s*[\r\n]+ check on blank indented lines.
            const std::string ws_sample = "  \n   \n  x";
            const auto cps = unicode::decode_utf8(ws_sample, "test");
            const auto spans = Tokenizer::pretokenize_tekken(cps);
            FAF_CHECK(spans.size() == 3, "expected 3 spans for '  \\n   \\n  x', got ", spans.size());
            FAF_CHECK(unicode::encode_utf8(cps, spans[0].first, spans[0].second) == "  \n   \n",
                        "expected greedy \\s*[\\r\\n]+ span '  \\n   \\n'");
            FAF_CHECK(unicode::encode_utf8(cps, spans[1].first, spans[1].second) == " ",
                        "expected trailing space span ' '");
            FAF_CHECK(unicode::encode_utf8(cps, spans[2].first, spans[2].second) == " x",
                        "expected prefixed word span ' x'");
            std::printf("[PASS] Mistral5 consecutive user merge + tool_results sort + tekken \\s*[\\r\\n]+\n");
        }

        // 10. Tekken control-token mask inside [THINK] blocks [TOOL_CALLS]/[ARGS]/[INST] without blocking [/THINK].
        {
            const std::string tk_path = write_synthetic_tekken_json();
            const Tokenizer tk(tk_path);
            const int32_t think_b = tk.id_of("[THINK]");
            const int32_t think_e = tk.id_of("[/THINK]");
            const int32_t tc_b = tk.id_of("[TOOL_CALLS]");
            const int32_t args_id = tk.id_of("[ARGS]");
            const int32_t eos_id = tk.id_of("</s>");
            const int32_t ok_id = tk.byte_token('x');

            class ControlProbeBackend final : public test_support::StubLmBackend {
            public:
                ControlProbeBackend(int32_t vocab, int32_t tb, int32_t tcb, int32_t args, int32_t te, int32_t ok,
                                    int32_t eos)
                    : vocab_(vocab), ok_(ok), seq_{tb, tcb, args, te, ok, eos} {}
                int64_t logits_row() const override { return vocab_; }
                std::vector<float> forward(const std::vector<int32_t> &, bool) override {
                    return forward({}, (int64_t)1);
                }
                std::vector<float> forward(const std::vector<int32_t> &, int64_t n_logits) override {
                    if (n_logits == 0) return {};
                    std::vector<float> out((size_t)(n_logits * vocab_), -10.0f);
                    const int32_t pick = step_ < seq_.size() ? seq_[step_++] : ok_;
                    for (int64_t r = 0; r < n_logits; ++r) {
                        out[(size_t)(r * vocab_ + ok_)] = 2.0f;   // fallback safe text token
                        out[(size_t)(r * vocab_ + pick)] = 10.0f;  // preferred token
                    }
                    return out;
                }
            private:
                int32_t vocab_, ok_;
                std::vector<int32_t> seq_;
                size_t step_ = 0;
            };

            ControlProbeBackend be(tk.size(), think_b, tc_b, args_id, think_e, ok_id, eos_id);
            Engine::Options opts;
            opts.think_end_guard = true;
            opts.think_nudge = false;
            Engine eng(be, tk, opts);
            struct Sink final : GenerationSink {
                std::mutex mu;
                std::condition_variable cv;
                bool done = false;
                std::string reasoning, content;
                GenerationResult res;
                void on_start() override {}
                void on_events(std::vector<OutputEvent> &e) override {
                    for (const auto &ev : e) {
                        if (ev.kind == OutputEvent::Kind::Reasoning) reasoning += ev.text;
                        if (ev.kind == OutputEvent::Kind::Content) content += ev.text;
                    }
                }
                void on_done(const GenerationResult &r) override {
                    std::lock_guard<std::mutex> lk(mu);
                    res = r;
                    done = true;
                    cv.notify_all();
                }
                bool cancelled() override { return false; }
            };
            GenerationRequest req;
            req.prompt = {tk.id_of("[INST]"), ok_id, tk.id_of("[/INST]")};
            req.max_tokens = 32;
            req.sampling.temperature = 0.0;
            req.parser.thinking = true;
            auto sink = std::make_shared<Sink>();
            eng.submit(std::move(req), sink);
            std::unique_lock<std::mutex> lk(sink->mu);
            FAF_CHECK(sink->cv.wait_for(lk, std::chrono::seconds(5), [&] { return sink->done; }),
                      "control mask E2E timed out");
            FAF_CHECK(sink->reasoning.find("[TOOL_CALLS]") == std::string::npos &&
                          sink->reasoning.find("[ARGS]") == std::string::npos,
                      "control tokens leaked into [THINK]: ", sink->reasoning);
            FAF_CHECK(sink->content == "x" && sink->res.finish_reason == "stop",
                      "expected clean [/THINK] -> 'x' stop, got content='", sink->content,
                      "' finish=", sink->res.finish_reason);
            std::filesystem::remove(tk_path);
            std::printf("[PASS] Tekken control-token mask inside [THINK]\n");
        }

        // 11. Multi-slot dispatch_locked: pinned continuation must not head-of-line block unrelated request,
        // and cancelled queued requests are pruned before occupying a slot.
        {
            const std::string tk_path = write_synthetic_tekken_json();
            const Tokenizer tk(tk_path);
            const int32_t tok_a = tk.byte_token('a');
            const int32_t tok_b = tk.byte_token('b');
            const int32_t tok_c = tk.byte_token('c');
            const int32_t eos_id = tk.id_of("</s>");

            class TwoSlotHoldBackend final : public test_support::StubLmBackend {
            public:
                explicit TwoSlotHoldBackend(int32_t vocab, int32_t eos) : vocab_(vocab), eos_(eos) {}
                int n_seqs() const override { return 2; }
                int64_t logits_row() const override { return vocab_; }
                int64_t pos() const override { return 0; }
                int64_t pos(int s) const override { return (int64_t)ctx_[s].size(); }
                void reset() override {
                    ctx_[0].clear();
                    ctx_[1].clear();
                }
                void reset(int s) override { ctx_[s].clear(); }
                std::vector<float> forward(const std::vector<int32_t> &, bool) override { return {}; }
                LogitRows forward_rows(int s, const std::vector<int32_t> &ids, int64_t n_logits, bool, int64_t,
                                       const LogitMasks *) override {
                    ctx_[s].insert(ctx_[s].end(), ids.begin(), ids.end());
                    LogitRows lr;
                    lr.rows = n_logits;
                    lr.row = vocab_;
                    lr.full.assign((size_t)(n_logits * vocab_), -10.0f);
                    for (int64_t r = 0; r < n_logits; ++r) lr.full[(size_t)(r * vocab_ + eos_)] = 10.0f;
                    return lr;
                }
                int32_t tok_a_ = -1;
            private:
                int32_t vocab_, eos_;
                std::vector<int32_t> ctx_[2];
            };

            TwoSlotHoldBackend be(tk.size(), eos_id);
            be.tok_a_ = tok_a;
            Engine::Options opts;
            opts.think_nudge = false;
            Engine eng(be, tk, opts);

            struct DoneSink final : GenerationSink {
                std::mutex mu;
                std::condition_variable cv, cv_entered, cv_release;
                std::atomic<bool> is_cancelled{false};
                bool hold_on_poll = false, entered = false, release = false;
                bool started = false, done = false;
                GenerationResult res;
                void on_start() override {
                    started = true;
                    if (hold_on_poll) {
                        std::unique_lock<std::mutex> lk(mu);
                        entered = true;
                        cv_entered.notify_all();
                        cv_release.wait(lk, [&] { return release; });
                    }
                }
                void on_events(std::vector<OutputEvent> &) override {}
                void on_done(const GenerationResult &r) override {
                    std::lock_guard<std::mutex> lk(mu);
                    res = r;
                    done = true;
                    cv.notify_all();
                }
                bool cancelled() override { return is_cancelled.load(); }
            };

            // R1 occupies slot 0 with prompt [a, a] and pauses in cancelled() (outside GpuArbiter's lock!).
            GenerationRequest r1;
            r1.prompt = {tok_a, tok_a};
            r1.max_tokens = 4;
            r1.sampling.temperature = 0.0;
            auto s1 = std::make_shared<DoneSink>();
            s1->hold_on_poll = true;
            eng.submit(std::move(r1), s1);
            {
                std::unique_lock<std::mutex> lk(s1->mu);
                FAF_CHECK(s1->cv_entered.wait_for(lk, std::chrono::seconds(5), [&] { return s1->entered; }),
                          "R1 did not enter cancelled() pause");
            }

            // R2 continues R1's prompt [a, a, b] -> pinned to busy slot 0.
            GenerationRequest r2;
            r2.prompt = {tok_a, tok_a, tok_b};
            r2.max_tokens = 4;
            r2.sampling.temperature = 0.0;
            auto s2 = std::make_shared<DoneSink>();
            eng.submit(std::move(r2), s2);

            // R3 is unrelated [c, c] -> MUST NOT be blocked by R2; must complete while R1 is still held!
            GenerationRequest r3;
            r3.prompt = {tok_c, tok_c};
            r3.max_tokens = 4;
            r3.sampling.temperature = 0.0;
            auto s3 = std::make_shared<DoneSink>();
            eng.submit(std::move(r3), s3);
            {
                std::unique_lock<std::mutex> lk(s3->mu);
                FAF_CHECK(s3->cv.wait_for(lk, std::chrono::seconds(5), [&] { return s3->done; }),
                          "unrelated R3 was head-of-line blocked by pinned continuation R2!");
                FAF_CHECK(s3->res.finish_reason == "stop", "R3 unexpected finish: ", s3->res.finish_reason);
            }

            // Cancel R2 while it is still queued behind busy slot 0, then release R1.
            s2->is_cancelled.store(true);
            {
                std::lock_guard<std::mutex> lk(s1->mu);
                s1->release = true;
                s1->cv_release.notify_all();
            }
            {
                std::unique_lock<std::mutex> lk(s1->mu);
                FAF_CHECK(s1->cv.wait_for(lk, std::chrono::seconds(5), [&] { return s1->done; }), "R1 timed out");
            }
            {
                std::unique_lock<std::mutex> lk(s2->mu);
                FAF_CHECK(s2->cv.wait_for(lk, std::chrono::seconds(5), [&] { return s2->done; }), "R2 timed out");
                FAF_CHECK(s2->res.finish_reason == "cancelled" && !s2->started,
                          "cancelled queued R2 should be pruned without running, got finish=",
                          s2->res.finish_reason, " started=", s2->started);
            }
            std::filesystem::remove(tk_path);
            std::printf("[PASS] Multi-slot dispatch_locked FIFO unblocking + cancel pruning\n");
        }

        std::printf("ALL MISTRAL 5 SERVE TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
