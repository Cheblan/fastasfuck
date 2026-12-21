#pragma once

// Several conversations on one backend (feat/multi-sequence step 5): the engine runs one worker thread per slot,
// each with a SeqBackend - an LmBackend whose calls address that slot's seq of the shared backend - and a GpuArbiter
// that orders every call of every slot on the one GPU stream and batches the slots' MTP verifies into one forward.
//
// The arbiter keeps the shared backend's rules (Qwen4ExpSession, "batched forwards"):
//   - one call at a time (the session is single-threaded);
//   - a draft chain runs uninterrupted: once a seq drafts step 0 it owns the GPU until its verify or a forward
//     (another seq's draft would overwrite the head's shared streams mid-chain);
//   - a verify joins a batch: the batch runs when every decoding seq has its verify in (or batch_wait_locked() after
//     the first one came in - a seq busy elsewhere does not hold the others), packed into the backend's row budget;
//   - after a batched verify only its resolutions (keep / drop) and hints run until every member resolved;
//   - a call that fails midway leaves every seq's state suspect (LmBackend::failed): every seq's next call refuses
//     until it reset()s, and the first reset after the failure resets the whole backend.
// Every configuration (1..8 slots) routes through GpuArbiter and SeqBackend so solo and multi-slot share
// the exact same scheduling and bucketed Renewal-Reward EMA path.

#include "serve/engine.hpp"
#include "serve/mtp_calib.hpp"

#include <array>
#include <condition_variable>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <vector>

namespace faf {

class GpuArbiter {
public:
    explicit GpuArbiter(LmBackend &be);
    LmBackend &backend() { return be_; }
    const LmBackend &backend() const { return be_; }

    enum class Kind {
        Call,     // a plain call (a snapshot, an import, a reset); ends the seq's draft chain
        Prefill,  // a heavy prefill forward chunk (forward_rows / forward_image_prefill); yields under DRR
        Draft,    // a draft step: step 0 starts the seq's chain, the GPU stays the seq's until it verifies / forwards
        Resolve,  // keep / drop of the seq's run of the batched verify awaiting resolution
        Hint,     // prefetch / lookahead / reads: never blocked by a chain or a pending batch
    };
    // Runs f for seq under the GPU turn (see the rules above). Returns whether f ran.
    // A failed call poisons the shared backend until each seq resets it: Call / Draft / Resolve throw then (a real
    // call on suspect state must fail the request cleanly), a Hint - advisory reads and prefetches - skips f and
    // returns false: an advisory call must never be what takes a slot's worker down (serve/engine.cpp).
    // rows: a Prefill's token count (the ordering of waiting prefills, prefill_turn_locked).
    // A queued text prefill may become too large when another slot starts decoding. In that case
    // return false before charging a turn so the engine can recompute its chunk and lookahead.
    bool run(int seq, Kind kind, const std::function<void()> &f, int64_t rows = 0, int64_t shared_chunk = 0);
    // Runs a per-seq read or export (export_snapshot, export_small_snapshot, snapshot/pos metadata reads) without
    // acquiring or blocking on busy_, so concurrent forwards/verifies on other slots never stall or wait for it.
    // Whole-backend reset() waits until every concurrent call finishes; per-seq reset(seq) waits on seq's own.
    // When advisory is true, a poisoned seq skips f and returns false instead of throwing.
    bool run_concurrent(int seq, bool advisory, const std::function<void()> &f);
    // seq's verify, joined into a batch with the other decoding seqs' (see above); returns seq's rows.
    LogitRows verify(int seq, const LmBackend::VerifyRun &run, bool cands, int64_t n_valid);
    // seq's draft, joined into a batch with other decoding seqs'; returns seq's top2.
    Top2 draft_top2(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f);
    // Leviathan's draft through the batch: the same wait, the candidate rows back (PendingDraft::cands).
    LmBackend::MtpDraftCands draft_cands(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f,
                                         int64_t n_valid = 0);
    // Resolve seq's pending verify (batched across resolving seqs when multiple slots resolve together).
    void resolve_verify(int seq, int64_t rows, int32_t carry, bool drop);
    // seq resets its state: after a failure the first one resets the whole backend; a pending resolution of seq's is
    // dropped first.
    void reset(int seq);
    // seq starts a new request: nothing of its prefill is counted yet (a cancelled or failed request leaves no
    // other trace here, so the engine says so before every request).
    void begin_request(int seq);
    int prefill_waiting_count() const;  // Prefill calls waiting for the GPU
    // The seq runs a request's decode (it will verify soon) / is done with it (its verifies are not waited for).
    void set_decoding(int seq, bool on);
    // A call failed midway since seq's last reset (its state is suspect: reset before using it).
    bool stale(int seq) const;
    // Another seq than this one is running a request's decode (set_decoding): the engine then prefills in smaller
    // chunks (Engine::Options::shared_chunk) so those decode steps run between them.
    bool others_decoding(int seq) const;
    // How many seqs are running a request's decode (the engine sizes its draft chains so their verifies fit one batch).
    int decoding_count() const;

    // Cluster / solo-unified MTP metrics and hardware scaling (bucketed by active concurrency n_dec)
    int pending_verifies_count() const;
    int64_t pending_verify_rows() const;
    int active_drafting_count() const;
    float cluster_tau() const;
    float scale_verify() const;
    float scale_draft() const;
    float ema_round_gpu_ms() const;
    float ema_draft_step_ms() const;
    float bucket_scale_verify(int bucket) const;
    float bucket_tau(int bucket) const;
    void report_slot_acceptance(int seq, int accepted);
    void set_hw_profile(const MtpHardwareProfile *prof);

    // How long a waiting verify holds its batch for a decoding seq that hasn't sent its own yet,
    // within [kBatchWaitMinSeconds, kBatchWaitMaxSeconds].
    static constexpr double kBatchWaitMinSeconds = 0.002, kBatchWaitMaxSeconds = 0.020;
    static constexpr double kDraftWaitMaxSeconds = 0.0010;
    static constexpr double kResolveWaitMaxSeconds = 0.0005;
    static constexpr int64_t kDefaultPrefillYieldBatches = 2;
    static constexpr int kPrefillMaxPasses = 4;  // how often in a row other prefills may run past a waiting one
    void set_prefill_yield_batches(int64_t n);
    // The hold: a slot between two prefill chunks is on the host, not in the queue. Prefills with more rows than it
    // leave it the GPU for kPrefillHoldSeconds after its chunk. A plain call of its own in between (the engine's
    // snapshot saves, a prompt's short tail) does not use that up: what was left when the slot queued it is given back
    // once it has run. Until then the old deadline stands - the clock does not stop while the call waits.
    static constexpr double kPrefillHoldSeconds = 0.002;
    double batch_wait_locked() const;

    struct Stats {
        int64_t verify_batches = 0, verify_runs = 0;  // batched verify forwards and the runs they carried
        int64_t max_runs = 0;                         // the most runs one batch carried
        int64_t verify_alone = 0;  // verifies run alone because their seq isn't batchable (image rows: mRoPE)
        int64_t draft_batches = 0, draft_runs = 0;    // batched draft forwards and the runs they carried
    };
    Stats stats() const;

private:
    struct Pending {
        LmBackend::VerifyRun run;
        bool cands = false;
        int64_t n_valid = 0;
        double since = 0;
        bool batchable = true;  // LmBackend::batchable(seq) when the verify arrived: false runs alone
        bool done = false;
        LogitRows rows;
        std::exception_ptr error;
    };
    struct PendingDraft {
        LmBackend::MtpDraftRun run;
        double since = 0;
        bool done = false;
        bool want_cands = false;  // Leviathan: fill cands too (the batch runs forward_mtp_cands_batch)
        Top2 result;
        LmBackend::MtpDraftCands cands;
        std::exception_ptr error;
    };
    struct PendingResolve {
        LmBackend::VerifyResolve req;
        double since = 0;
        bool done = false;
        std::exception_ptr error;
    };
    void check_ok_locked(int seq) const;
    // The draft_top2 / draft_cands wait: register the run, join the next batch, return the finished record.
    PendingDraft draft_wait_locked(std::unique_lock<std::mutex> &lock, LmBackend::MtpDraftRun run, bool want_cands);
    bool poisoned_locked(int seq) const;  // a failure since seq's last reset (check_ok_locked's condition, inverted)
    void fail_locked();  // a call failed with the backend failed(): every seq refuses until its reset
    bool can_run_locked(int seq, Kind kind, double now) const;
    bool has_pending_verifies_locked() const;
    bool prefill_due_locked(double now) const;
    bool others_decoding_locked(int seq) const;
    // seq's waiting prefill may run: it is next among those waiting outside decode - the fewest rows run for its
    // request (a short tool result goes before a long cold prompt), ties round-robin - and no slot with fewer rows
    // holds the GPU (kPrefillHoldSeconds). While at most 5 wait at once none is passed over more than
    // kPrefillMaxPasses times in a row (with 5 the order turns oldest-first after the first pick); with 6 or more that
    // bound is not guaranteed.
    bool prefill_turn_locked(int seq, double now) const;
    bool lead_ready_locked(double now) const;  // the pending verifies should run as a batch now
    void run_batch(std::unique_lock<std::mutex> &lock);
    bool draft_ready_locked(double now) const;  // the pending drafts should run as a batch now
    void run_draft_batch(std::unique_lock<std::mutex> &lock);
    void mark_gpu_free_locked();

    LmBackend &be_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool busy_ = false;               // a call or a batch is on the GPU
    double gpu_free_since_ = 0.0;     // when the GPU last became idle (!busy_ && resolving_.empty())
    std::map<int, Pending> pending_;  // verifies waiting for their batch (and their results until taken)
    std::map<int, PendingDraft> pending_drafts_;  // drafts waiting for their batch
    std::map<int, PendingResolve> pending_resolves_;  // keep/drop resolves waiting for their batch
    std::set<int> resolving_;         // seqs of the last batch that have not kept / dropped yet
    std::set<int> decoding_;
    bool failed_ = false;             // a failure since: every seq resets before its next call
    std::vector<uint64_t> epoch_;     // per seq: the failure count at its last reset
    uint64_t failures_ = 0;
    Stats stats_;
    double last_batch_seconds_ = 0;  // the last batched verify's forward time
    // Fairness between prefill and decoding seqs: pure event-driven Deficit Round Robin interleaving.
    // When other seqs are actively decoding, prefill slots yield so decoding runs a quantum of verify
    // batches (kPrefillYieldBatches). Tracking is GLOBAL across all prefill slots: only ONE prefill
    // chunk can execute before decode receives another verify quantum, eliminating multi-slot prefill
    // gang-up and reducing inter-token latency spikes.
    std::multiset<int> calls_waiting_;
    std::multiset<int> prefill_waiting_;
    int64_t prefill_yield_batches_ = kDefaultPrefillYieldBatches;
    int64_t last_prefill_batch_ = -kDefaultPrefillYieldBatches;  // stats_.verify_batches when the last prefill chunk ran
    int last_prefill_seq_ = -1;             // seq that ran the last prefill chunk (for round-robin)
    // The hold (kPrefillHoldSeconds); set_decoding, begin_request, reset and a failed call end it early.
    int hold_seq_ = -1;                     // seq whose prefill chunk ran last, outside decode
    double hold_until_ = 0;                 // until when prefills with more rows leave it the GPU
    std::vector<int64_t> prefill_rows_;     // per seq: prefill rows run for its current request (begin_request)
    std::vector<int> prefill_passed_;       // per seq: prefill chunks run past its waiting one (0 when not waiting)
    std::vector<int> concurrent_;           // per-seq active run_concurrent calls (awaited by reset)
    int concurrent_total_ = 0;              // total active across all seqs (awaited by whole reset)

    static constexpr int kMaxBuckets = 8;
    struct MtpBucket {
        float ema_round_gpu_ms = 45.0f;
        float ema_slot_E = 2.0f;
        float ema_draft_step_ms = 1.64f;
        float s_verify = 1.0f;
        float s_draft = 1.0f;
        uint64_t verify_rounds = 0;
        uint64_t draft_rounds = 0;
        uint64_t accept_rounds = 0;
        uint32_t verify_outliers = 0;
        uint32_t draft_outliers = 0;
    };
    const MtpBucket &read_bucket_locked(int requested_b, int &eff_b) const;

    const MtpHardwareProfile *hw_prof_ = nullptr;
    std::vector<double> slot_draft_ms_;
    std::vector<int> last_verify_bucket_;
    std::array<MtpBucket, kMaxBuckets + 1> buckets_{};
    int last_active_bucket_ = 1;
    static constexpr float kEmaDecay = 0.05f;
    static constexpr uint64_t kOutlierWarmupRounds = 16;
};

// One slot's view of the shared backend: LmBackend's single-conversation calls, mapped to seq's.
class SeqBackend : public LmBackend {
public:
    SeqBackend(GpuArbiter &arb, int seq);
    int seq() const { return seq_; }

    int64_t capacity() const override { return be().capacity(); }
    int64_t max_chunk() const override { return be().max_chunk(); }
    int64_t logits_row() const override { return be().logits_row(); }
    int64_t pos() const override;
    void reset() override;
    std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override;
    std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits) override;
    void set_lookahead(const std::vector<int32_t> &next_ids) override;
    bool has_mtp() const override { return be().has_mtp(); }
    bool has_dflash2() const override { return be().has_dflash2(); }
    DFlash2Draft forward_dflash2(int32_t anchor_token, int64_t block_size) override;
    float mtp_draft_step_ms() const override { return arb_.backend().mtp_draft_step_ms(); }
    float mtp_draft_extra_ms(int64_t pos) const override { return arb_.backend().mtp_draft_extra_ms(pos); }
    float mtp_verify_extra_ms(int64_t pos, int64_t rows) const override {
        return arb_.backend().mtp_verify_extra_ms(pos, rows);
    }
    Top2 forward_mtp_top2(int32_t token_id, int64_t step, float inv_T = 1.0f) override;
    bool supports_draft_cands() const override { return arb_.backend().supports_draft_cands(); }
    bool supports_shortlist() const override { return arb_.backend().supports_shortlist(); }
    MtpDraftCands forward_mtp_cands(int32_t token_id, int64_t step, float inv_T = 1.0f,
                                      int64_t n_valid = 0) override;
    std::vector<float> forward_verify(const std::vector<int32_t> &ids, int64_t n_logits) override;
    LogitRows forward_rows(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                           const LogitMasks *masks = nullptr) override;
    bool try_prefill(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                     const LogitMasks *masks, int64_t shared_chunk, LogitRows &out);
    LogitRows forward_verify_rows(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                                  const LogitMasks *masks = nullptr) override;
    bool has_vision() const override { return be().has_vision(); }
    int64_t max_positions() const override { return be().max_positions(); }
    LogitRows forward_image_prefill(const std::vector<int32_t> &ids, const PrefillImage &image,
                                    const std::vector<int64_t> &pos3, int64_t n_logits, bool cands, int64_t n_valid,
                                    const LogitMasks *masks = nullptr) override;
    BackendStats backend_stats() const override { return arb_.backend().backend_stats(seq_); }
    void reset_ple_wait_max() override { arb_.backend().reset_ple_wait_max(seq_); }
    void prefetch_ple(const std::vector<int32_t> &ids, int64_t first) override;
    void keep_verify() override;
    void drop_verify() override;
    void keep_verify_prefix(const std::vector<int32_t> &ids, int64_t rows) override;
    void save_snapshot(int slot) override;
    int64_t snapshot_pos(int slot) const override;
    bool can_restore_snapshot(int slot) const override;
    void restore_snapshot(int slot) override;
    int64_t kv_pool_free_pages() const override { return be().kv_pool_free_pages(); }
    int64_t kv_pool_total_pages() const override { return be().kv_pool_total_pages(); }
    bool kv_tail_page_shared() const override;
    int64_t kv_private_pages() const override;
    int64_t probe_shared_prefix(const std::vector<int32_t> &tokens, int64_t max_tokens) const override {
        return be().probe_shared_prefix(tokens, max_tokens);
    }
    bool publish_shared_prefix(const std::vector<int32_t> &tokens, int64_t pos) override;
    bool restore_shared_prefix(const std::vector<int32_t> &tokens, int64_t n_pages) override;
    void export_snapshot(int slot, HostBuffer &out, int64_t from = 0) override;
    uint64_t snapshot_bytes(int slot, int64_t from = 0) const override;
    void import_state(const HostBuffer &state, int64_t n, int64_t from = 0) override;
    std::string state_fingerprint() const override { return be().state_fingerprint(); }
    std::string describe() const override { return be().describe() + ", seq " + std::to_string(seq_); }

    // The engine marks a request's start (GpuArbiter::begin_request) and its decode (GpuArbiter::set_decoding).
    void begin_request() { arb_.begin_request(seq_); }
    void set_decoding(bool on) { arb_.set_decoding(seq_, on); }
    bool stale() const { return arb_.stale(seq_); }  // reset() before the next request (GpuArbiter::stale)

private:
    const LmBackend &be() const { return arb_.backend(); }
    GpuArbiter &arb_;
    const int seq_;
    int64_t verify_rows_ = 0;  // the pending verify's rows (keep_verify keeps them all)
};

}  // namespace faf
