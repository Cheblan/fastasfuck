// Regression test for Engine::ensure_kv_pages_for CoW & PromptCache shared-page eviction.
#include "common/check.hpp"
#include "common/kv_pool_error.hpp"
#include "serve/engine.hpp"
#include "serve/json.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/tokenizer.hpp"
#include "tools/test_support.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace faf;

namespace {

std::string write_tok() {
    return test_support::write_synthetic_tokenizer("test_kv_evict");
}

struct FakePool {
    int64_t total_pages = 4;
    std::mutex mu;
    std::vector<int> rc;
    std::map<std::vector<int32_t>, int> prefix_idx;

    explicit FakePool(int64_t n) : total_pages(n), rc((size_t)n, 0) {}

    int64_t free_pages() {
        std::lock_guard<std::mutex> lk(mu);
        int64_t f = 0; for (int c : rc) if (c == 0) ++f; return f;
    }
    bool alloc_pages(std::vector<int> &bt, int64_t tokens) {
        int64_t need = (tokens + 255) / 256;
        if ((int64_t)bt.size() >= need) return true;
        std::lock_guard<std::mutex> lk(mu);
        int64_t add = need - (int64_t)bt.size();
        std::vector<int> pids;
        for (int i = 0; i < total_pages && (int64_t)pids.size() < add; ++i)
            if (rc[(size_t)i] == 0) pids.push_back(i);
        if ((int64_t)pids.size() < add) return false;
        for (int p : pids) { rc[(size_t)p] = 1; bt.push_back(p); }
        return true;
    }
    void truncate(std::vector<int> &bt, int64_t keep_tokens) {
        int64_t keep = keep_tokens <= 0 ? 0 : (keep_tokens + 255) / 256;
        std::lock_guard<std::mutex> lk(mu);
        while ((int64_t)bt.size() > keep) {
            int p = bt.back(); bt.pop_back();
            --rc[(size_t)p];
        }
    }
    bool cow(std::vector<int> &bt, size_t page_idx) {
        std::lock_guard<std::mutex> lk(mu);
        int old_p = bt[page_idx];
        if (rc[(size_t)old_p] == 1) return true;
        for (int i = 0; i < total_pages; ++i) {
            if (rc[(size_t)i] == 0) {
                --rc[(size_t)old_p];
                rc[(size_t)i] = 1;
                bt[page_idx] = i;
                return true;
            }
        }
        return false;
    }
    bool tail_shared(const std::vector<int> &bt, int64_t pos) {
        if (pos <= 0 || (pos & 255) == 0 || bt.empty()) return false;
        size_t idx = (size_t)(pos >> 8);
        if (idx >= bt.size()) return false;
        std::lock_guard<std::mutex> lk(mu);
        return rc[(size_t)bt[idx]] > 1;
    }
    int64_t private_pages(const std::vector<int> &bt) {
        std::lock_guard<std::mutex> lk(mu);
        int64_t c = 0;
        for (int p : bt) if (rc[(size_t)p] == 1) ++c;
        return c;
    }
    void publish(const std::vector<int> &bt, const std::vector<int32_t> &toks, int64_t pos) {
        int64_t np = pos / 256;
        std::lock_guard<std::mutex> lk(mu);
        for (int64_t k = 0; k < np; ++k) {
            std::vector<int32_t> key(toks.begin(), toks.begin() + (k + 1) * 256);
            prefix_idx[key] = bt[(size_t)k];
        }
    }
    int64_t probe(const std::vector<int32_t> &toks, int64_t max_t) {
        int64_t np = std::min<int64_t>((int64_t)toks.size(), max_t) / 256;
        std::lock_guard<std::mutex> lk(mu);
        int64_t hit = 0;
        for (int64_t k = 0; k < np; ++k) {
            std::vector<int32_t> key(toks.begin(), toks.begin() + (k + 1) * 256);
            auto it = prefix_idx.find(key);
            if (it == prefix_idx.end() || rc[(size_t)it->second] == 0) break;
            hit = (k + 1) * 256;
        }
        return hit;
    }
    bool acquire(const std::vector<int32_t> &toks, int64_t np, std::vector<int> &out) {
        std::lock_guard<std::mutex> lk(mu);
        out.clear();
        for (int64_t k = 0; k < np; ++k) {
            std::vector<int32_t> key(toks.begin(), toks.begin() + (k + 1) * 256);
            auto it = prefix_idx.find(key);
            if (it == prefix_idx.end() || rc[(size_t)it->second] == 0) {
                for (int p : out) --rc[(size_t)p];
                out.clear(); return false;
            }
            ++rc[(size_t)it->second];
            out.push_back(it->second);
        }
        return true;
    }
};

class PoolGroupBackend : public test_support::StubLmBackend {
public:
    PoolGroupBackend(std::shared_ptr<FakePool> pool, int n_seqs, int64_t vocab, int32_t eos)
        : pool_(std::move(pool)), seqs_((size_t)n_seqs), vocab_(vocab), eos_id_(eos) {}

    int n_seqs() const override { return (int)seqs_.size(); }
    int64_t capacity() const override { return 2048; }
    int64_t logits_row() const override { return vocab_; }

    int64_t pos() const override { return pos(0); }
    int64_t pos(int seq) const override { return (int64_t)seqs_[(size_t)seq].ctx.size(); }
    void reset() override { reset(0); }
    void reset(int seq) override {
        pool_->truncate(seqs_[(size_t)seq].bt, 0);
        seqs_[(size_t)seq].ctx.clear();
        seqs_[(size_t)seq].snaps.clear();
    }

    std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
        auto rows = forward_rows(0, ids, want_logits ? 1 : 0, false, 0, nullptr);
        return std::move(rows.full);
    }
    LogitRows forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool, int64_t,
                           const LogitMasks *) override {
        auto &st = seqs_[(size_t)seq];
        if (!st.ctx.empty() && (st.ctx.size() & 255) != 0 && !st.bt.empty()) {
            size_t cp = st.ctx.size() >> 8;
            if (cp < st.bt.size() && !pool_->cow(st.bt, cp))
                throw runtime::KvPoolExhaustedError("FakePool exhausted on CoW page");
        }
        if (!pool_->alloc_pages(st.bt, (int64_t)st.ctx.size() + (int64_t)ids.size()))
            throw runtime::KvPoolExhaustedError("FakePool exhausted on alloc_pages");
        st.ctx.insert(st.ctx.end(), ids.begin(), ids.end());
        if (n_logits > 0) {
            std::vector<float> logits((size_t)(n_logits * vocab_), -10.0f);
            for (int64_t r = 0; r < n_logits; ++r) logits[(size_t)(r * vocab_ + eos_id_)] = 10.0f;
            return LogitRows::from_full(std::move(logits), vocab_);
        }
        return {};
    }

    void save_snapshot(int slot) override { save_snapshot(0, slot); }
    void save_snapshot(int seq, int slot) override { seqs_[(size_t)seq].snaps[slot] = seqs_[(size_t)seq].ctx; }
    int64_t snapshot_pos(int slot) const override { return snapshot_pos(0, slot); }
    int64_t snapshot_pos(int seq, int slot) const override {
        auto it = seqs_[(size_t)seq].snaps.find(slot);
        return it == seqs_[(size_t)seq].snaps.end() ? -1 : (int64_t)it->second.size();
    }
    bool can_restore_snapshot(int slot) const override { return can_restore_snapshot(0, slot); }
    bool can_restore_snapshot(int seq, int slot) const override { return seqs_[(size_t)seq].snaps.count(slot) != 0; }
    void restore_snapshot(int slot) override { restore_snapshot(0, slot); }
    void restore_snapshot(int seq, int slot) override {
        auto &st = seqs_[(size_t)seq];
        st.ctx = st.snaps.at(slot);
        pool_->truncate(st.bt, (int64_t)st.ctx.size());
    }
    void export_snapshot(int slot, HostBuffer &out, int64_t from) override { export_snapshot(0, slot, out, from); }
    std::atomic<int> failing_exports{0};
    void export_snapshot(int seq, int slot, HostBuffer &out, int64_t from) override {
        if (failing_exports > 0 && failing_exports-- > 0) throw Error("no memory for the copy");
        const int64_t sz = (int64_t)seqs_[(size_t)seq].snaps.at(slot).size();
        const int64_t n = std::max<int64_t>(1, sz - from);
        out = HostBuffer((size_t)n * 4);
    }
    uint64_t snapshot_bytes(int slot, int64_t from) const override { return snapshot_bytes(0, slot, from); }
    uint64_t snapshot_bytes(int seq, int slot, int64_t from) const override {
        const int64_t sz = (int64_t)seqs_[(size_t)seq].snaps.at(slot).size();
        const int64_t n = std::max<int64_t>(1, sz - from);
        return (uint64_t)n * 4;
    }
    void import_state(const HostBuffer &s, int64_t n, int64_t from) override { import_state(0, s, n, from); }
    void import_state(int seq, const HostBuffer &, int64_t pos, int64_t from) override {
        auto &st = seqs_[(size_t)seq];
        if (from == 0) pool_->truncate(st.bt, 0);
        if (!pool_->alloc_pages(st.bt, pos))
            throw runtime::KvPoolExhaustedError("FakePool exhausted on import_state");
        st.ctx.assign((size_t)pos, 100);
    }

    int64_t kv_pool_free_pages() const override { return pool_->free_pages(); }
    int64_t kv_pool_total_pages() const override { return pool_->total_pages; }
    bool kv_tail_page_shared() const override { return kv_tail_page_shared(0); }
    int64_t kv_private_pages() const override { return kv_private_pages(0); }
    bool kv_tail_page_shared(int seq) const override {
        const auto &st = seqs_[(size_t)seq];
        return pool_->tail_shared(st.bt, (int64_t)st.ctx.size());
    }
    int64_t kv_private_pages(int seq) const override {
        return pool_->private_pages(seqs_[(size_t)seq].bt);
    }
    bool publish_shared_prefix(int seq, const std::vector<int32_t> &toks, int64_t pos) override {
        pool_->publish(seqs_[(size_t)seq].bt, toks, pos);
        return true;
    }
    int64_t probe_shared_prefix(const std::vector<int32_t> &toks, int64_t max_t) const override {
        return pool_->probe(toks, max_t);
    }
    bool restore_shared_prefix(int seq, const std::vector<int32_t> &toks, int64_t n_pages) override {
        std::vector<int> pids;
        if (!pool_->acquire(toks, n_pages, pids)) return false;
        auto &st = seqs_[(size_t)seq];
        pool_->truncate(st.bt, 0);
        st.bt = std::move(pids);
        st.ctx.assign(toks.begin(), toks.begin() + n_pages * 256);
        return true;
    }
    std::string state_fingerprint() const override { return "fake-pool"; }
    std::string describe() const override { return "fake pool backend"; }

private:
    struct SeqState {
        std::vector<int> bt;
        std::vector<int32_t> ctx;
        std::map<int, std::vector<int32_t>> snaps;
    };
    std::shared_ptr<FakePool> pool_;
    std::vector<SeqState> seqs_;
    int64_t vocab_;
    int32_t eos_id_;
};

struct WaitSink : public GenerationSink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    GenerationResult res;
    void on_start() override {}
    void on_events(std::vector<OutputEvent> &) override {}
    void on_done(const GenerationResult &r) override {
        std::lock_guard<std::mutex> lk(mu);
        res = r; done = true; cv.notify_all();
    }
    bool cancelled() override { return false; }
    GenerationResult wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return done; });
        return res;
    }
};

// Holds its request in the prefill, once `past` tokens are done, until let go.
struct HoldSink : public WaitSink {
    const int64_t past;
    bool held = false, go = false;
    explicit HoldSink(int64_t past) : past(past) {}
    void on_prefill(const PrefillProgress &p) override {
        std::unique_lock<std::mutex> lk(mu);
        if (p.processed <= past) return;
        held = true, cv.notify_all();
        cv.wait(lk, [&] { return go; });
    }
    void wait_held() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return held; });
    }
    void let_go() {
        std::lock_guard<std::mutex> lk(mu);
        go = true, cv.notify_all();
    }
};

GenerationResult run_req(Engine &eng, std::vector<int32_t> prompt, bool user_turn) {
    GenerationRequest req;
    req.prompt = std::move(prompt);
    req.user_turn = user_turn;
    req.max_tokens = 1;
    req.sampling.temperature = 0;
    auto sink = std::make_shared<WaitSink>();
    eng.submit(std::move(req), sink);
    auto r = sink->wait();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    return r;
}

}  // namespace

int main() {
    std::printf("Running KV eviction & CoW tests...\n");
    const std::string tok_path = write_tok();
    Tokenizer tok(tok_path);
    const int32_t eos = tok.id_of("<|im_end|>");
    const int32_t im_start = tok.id_of("<|im_start|>");

    // Case A: CoW + new page at pos=300 when free_pages == 1 (< need 2) and idle slot holds private pages.
    {
        auto pool = std::make_shared<FakePool>(5);
        PoolGroupBackend be(pool, 3, tok.size(), eos);
        PromptCache::Options pc_opts;
        pc_opts.disk = false;
        pc_opts.ram_margin = 0;
        PromptCache pc("", 64ULL << 20, "fake-pool", pc_opts);
        Engine::Options opts;
        opts.cache = &pc;
        Engine eng(be, tok, opts);

        std::vector<int32_t> p1(522);
        for (int i = 0; i < 522; ++i) p1[i] = 65 + (i % 26);
        p1[0] = im_start;
        p1[300] = im_start;
        p1[515] = im_start;
        FAF_CHECK(run_req(eng, p1, false).finish_reason != "error", "Case A r1 failed");

        std::vector<int32_t> p2(p1.begin(), p1.begin() + 512);
        p2.insert(p2.end(), 10, 67);
        FAF_CHECK(run_req(eng, p2, false).finish_reason != "error", "Case A r2 failed");

        std::vector<int32_t> p3(200, 68);
        FAF_CHECK(run_req(eng, p3, false).finish_reason != "error", "Case A r3 failed");

        std::vector<int32_t> p1_edit(p1.begin(), p1.begin() + 300);
        p1_edit.insert(p1_edit.end(), 222, 69);
        auto r4 = run_req(eng, p1_edit, false);
        FAF_CHECK(r4.finish_reason != "error", "Case A CoW eviction failed: ", r4.error);
        std::printf("  [PASS] case_a_cow_evicts_idle_slot\n");
    }

    // Case B: PromptCache reload on a slot holding shared pages (refcount=2) while idle slot holds private pages.
    {
        auto pool = std::make_shared<FakePool>(6);
        PoolGroupBackend be(pool, 3, tok.size(), eos);
        PromptCache::Options pc_opts;
        pc_opts.disk = false;
        pc_opts.ram_margin = 0;
        PromptCache pc("", 64ULL << 20, "fake-pool", pc_opts);
        Engine::Options opts;
        opts.cache = &pc;
        Engine eng(be, tok, opts);

        std::vector<int32_t> pA(512), pB1(522), pB2(522), pC(400);
        for (int i = 0; i < 512; ++i) { pA[i] = 65 + ((i * 3) % 26); pB1[i] = 65 + ((i * 5 + 7) % 26); pB2[i] = pB1[i]; }
        pA[500] = im_start;
        for (int i = 512; i < 522; ++i) { pB1[i] = 66; pB2[i] = 67; }
        pB1[515] = im_start;
        for (int i = 0; i < 400; ++i) pC[i] = 68 + (i % 20);

        FAF_CHECK(run_req(eng, pA, false).finish_reason != "error", "B1");
        FAF_CHECK(run_req(eng, pB1, false).finish_reason != "error", "B2");
        FAF_CHECK(run_req(eng, pB2, false).finish_reason != "error", "B3");
        FAF_CHECK(run_req(eng, pC, false).finish_reason != "error", "B4");
        FAF_CHECK(pool->free_pages() == 0, "Case B expected free_pages == 0");

        auto r5 = run_req(eng, pA, false);
        FAF_CHECK(r5.finish_reason != "error", "Case B PromptCache reload eviction failed: ", r5.error);
        std::printf("  [PASS] case_b_prompt_cache_reload_shared_slot\n");
    }

    // Case C: with several slots the system prompt is in the RAM tier before the request that computed it has its
    // first token, and a request that starts with it on another slot resumes there. With one slot nobody could.
    for (const int slots : {1, 2}) {
        auto pool = std::make_shared<FakePool>(16);
        PoolGroupBackend be(pool, slots, tok.size(), eos);
        PromptCache::Options pc_opts;
        pc_opts.disk = false;
        pc_opts.ram_margin = 0;
        PromptCache pc("", 64ULL << 20, "fake-pool", pc_opts);
        Engine::Options opts;
        opts.cache = &pc;
        Engine eng(be, tok, opts);

        constexpr int64_t sys = 300;
        std::vector<int32_t> a(600);
        for (int i = 0; i < 600; ++i) a[(size_t)i] = 65 + ((i * 3) % 26);
        a[0] = a[(size_t)sys] = a[590] = im_start;
        std::vector<int32_t> b = a;
        b[400] = 97;

        GenerationRequest req;
        req.prompt = a;
        req.max_tokens = 1;
        req.sampling.temperature = 0;
        auto first = std::make_shared<HoldSink>(sys);
        eng.submit(std::move(req), first);
        first->wait_held();
        const bool saved = pc.contains(a.data(), sys);
        const int64_t resumed = slots > 1 ? run_req(eng, b, false).cached_tokens : 0;
        first->let_go();
        FAF_CHECK(first->wait().finish_reason != "error", "Case C: the first request failed: ", first->res.error);
        FAF_CHECK(saved == (slots > 1), "Case C, ", slots, " slot(s): the system prompt is ", saved ? "" : "not ",
                    "in the cache while its request runs");
        FAF_CHECK(resumed == (slots > 1 ? sys : 0), "Case C: the second request resumed at ", resumed,
                    ", expected ", sys);

        a[1] = 98;  // another system prompt, whose early copy fails: the request goes on
        be.failing_exports = 1;
        const auto r = run_req(eng, a, false);
        FAF_CHECK(r.finish_reason != "error", "Case C: a failed copy failed the request: ", r.error);
    }
    std::printf("  [PASS] case_c_system_prompt_saved_early\n");

    std::remove(tok_path.c_str());
    std::printf("All KV eviction & CoW tests passed!\n");
    return 0;
}
