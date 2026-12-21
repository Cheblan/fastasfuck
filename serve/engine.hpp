#pragma once

// The serving loop: one worker thread owns the model and runs requests
// one at a time in arrival order (FIFO). Per request: resume from the longest reusable prefix, prefill the rest in
// chunks, then sample / parse / stream token by token until an end-of-turn token, a stop string, max_tokens or a
// cancel.
//
// Prefix reuse ("Sequence state"): the engine knows the tokens in the session (the last prompt + what was fed of
// its generation). A new prompt resumes from the live state when it extends those tokens exactly, else from the
// snapshot - saved at the prompt's last <|im_start|> (the start of the generation prompt, a stable token
// boundary: the next request re-renders the assistant turn from there, dropping or rewriting its reasoning) - when
// the new prompt still matches up to it, else from scratch.
//
// The model sits behind LmBackend, so the loop and the HTTP layer above it are testable without a GPU.

#include "common/check.hpp"
#include "common/log.hpp"
#include "serve/capture.hpp"
#include "serve/output_parser.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/mtp_calib.hpp"
#include "serve/grammar.hpp"
#include "serve/sampler.hpp"
#include "serve/structured_output.hpp"
#include "serve/suffix_draft.hpp"
#include "serve/think_nudge.hpp"
#include "serve/token_mask.hpp"
#include "serve/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace faf {

// Size+frequency-aware slot eviction LRU: evicts smaller/colder idle slots before large/hot ones without LFU stickiness.
inline constexpr double kSlotLruSizeBonusPerDoublingS = 45.0;  // +45 s per 2x context length above 4096
inline constexpr double kSlotLruHeatBonusS = 60.0;             // frequency bonus scale (seconds)
inline constexpr double kSlotLruHeatTauS = 300.0;              // 5-min exponential decay constant
inline constexpr double kSlotLruHeatCap = 8.0;                 // max accumulated heat (~190 s max heat bonus)
inline constexpr double kSlotLruMinTokens = 4096.0;

inline double slot_heat_decay(double heat, double idle_s) {
    const double dt = std::max(0.0, idle_s);
    return std::max(0.0, heat) * std::exp(-dt / kSlotLruHeatTauS);
}

inline double slot_evict_effective_idle(double idle_s, int64_t tokens, double heat, double *heat_now_out = nullptr,
                                        double bonus_scale = 1.0) {
    const double dt = std::max(0.0, idle_s);
    const double tok_scale = std::max(kSlotLruMinTokens, (double)tokens) / kSlotLruMinTokens;
    const double size_bonus = kSlotLruSizeBonusPerDoublingS * std::log2(tok_scale);
    const double h_now = slot_heat_decay(heat, dt);
    if (heat_now_out) *heat_now_out = h_now;
    const double heat_bonus = kSlotLruHeatBonusS * std::log2(1.0 + h_now);
    return dt - bonus_scale * (size_bonus + heat_bonus);
}

// Counters a backend keeps for /metrics and the request log - cumulative, readable from any thread. PLE n-gram rows:
// requested by forwards, distinct per gather, served from the row cache, read from the table file (SSD / page cache);
// gathers and their seconds; forwards that waited for their rows at the PLE layer (the GPU idles meanwhile);
// prefetches (LmBackend::prefetch_ple): rows they read from the table file into the cache (a gather then counts them
// as cached - rows read from the file in all: ngram_rows_read + ngram_rows_prefetched), jobs, seconds, skipped.
struct BackendStats {
    int64_t ngram_rows_requested = 0, ngram_rows_unique = 0, ngram_rows_cached = 0, ngram_rows_read = 0;
    int64_t ngram_rows_prefetched = 0, ngram_rows_deduped = 0;
    int64_t ngram_in_ram = 0;
    uint64_t ngram_resident_bytes = 0;
    int64_t ple_gathers = 0, ple_waits = 0, ple_prefetches = 0, ple_prefetch_skipped = 0;
    double ple_gather_seconds = 0, ple_wait_seconds = 0, ple_wait_max_seconds = 0, ple_prefetch_seconds = 0;
    // Vision tower (Qwen4ExpSession::vision_stats): images = tower forwards (one per image), the patch / merged-token
    // counts they ran, and the time they took (the journal line's span: upload + tower + scatter).
    int64_t vision_images = 0, vision_patches = 0, vision_merged_tokens = 0;
    double vision_tower_seconds = 0, vision_tower_max_seconds = 0;
};

// One tower input for an image prefill (vision): the rows the tower runs over (FP32,
// the producer is serve/vision_preprocess) and the grid. Deliberately model-agnostic types (floats + ints) -
// the engine passes these to the backend, never interprets them.
struct VisionPrefill {
    std::vector<float> pixel_values;
    int64_t grid_t = 1, grid_h = 0, grid_w = 0;
    // Set when pixel_values were left empty because this server decoded the same image bytes before
    // (vision::DecodeMemo - usually the image is behind the resume point and the pixels are never read): builds them
    // from the kept bytes. The engine calls it only for a block its prefill reaches (a resume that came up short of
    // the image), on the worker, and hands the result to the backend as is.
    std::function<std::vector<float>()> decode;
};

// One image at its row span in the prompt (stream order). row_start is the first image_token_id row, rows the
// merged count - the engine aligns prefill chunk boundaries to these spans and hands each image to exactly
// one forward (the one-image-per-forward contract).
struct PrefillImage {
    VisionPrefill prefill;
    int64_t row_start = -1, rows = 0;
};

class LmBackend {
public:
    virtual ~LmBackend() = default;
    virtual int64_t capacity() const = 0;    // positions
    virtual int64_t max_chunk() const = 0;   // tokens per forward
    virtual int64_t logits_row() const = 0;  // floats per logits row (>= the tokenizer's size)
    virtual int64_t pos() const = 0;
    virtual void reset() = 0;
    // Runs ids at pos().., advances pos(); returns the last token's logits if want_logits, else nothing.
    virtual std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) = 0;
    // Hint before a forward: the ids of the forward after it (a long prompt's next chunk), so the backend can
    // prepare for them during this one. Only a hint - nothing may depend on it being used.
    virtual void set_lookahead(const std::vector<int32_t> &next_ids) { (void)next_ids; }
    virtual void set_lookahead(int seq, const std::vector<int32_t> &next_ids) {
        (void)seq;
        set_lookahead(next_ids);
    }
    virtual std::vector<float> forward(const std::vector<int32_t> &ids, int64_t n_logits) {
        return forward(ids, n_logits > 0);
    }
    virtual bool has_mtp() const { return false; }
    struct DFlash2Draft {
        std::vector<int32_t> tokens;
        std::vector<float> probs;
        std::vector<float> margins;
    };
    virtual bool has_dflash2() const { return false; }
    virtual DFlash2Draft forward_dflash2(int seq, int32_t anchor_token, int64_t block_size) {
        (void)seq, (void)anchor_token, (void)block_size;
        return {};
    }
    virtual DFlash2Draft forward_dflash2(int32_t anchor_token, int64_t block_size) {
        return forward_dflash2(0, anchor_token, block_size);
    }
    // Latency of one MTP draft step in milliseconds (used by Cost-gate)
    virtual float mtp_draft_step_ms() const { return 2.16f; }
    // Extra latency (ms) of one MTP draft step at sequence position `pos` (e.g. DSA indexer at pos > dsa_topk).
    virtual float mtp_draft_extra_ms(int64_t pos) const { (void)pos; return 0.0f; }
    // Extra latency (ms) of a verify pass of `rows` tokens at sequence position `pos`.
    virtual float mtp_verify_extra_ms(int64_t pos, int64_t rows) const { (void)pos; (void)rows; return 0.0f; }
    // The MTP head's logits for the token after token_id (step 0: token_id is the last sampled token; step > 0:
    // chained, token_id is step - 1's draft - Qwen4ExpSession::forward_mtp).
    virtual std::vector<float> forward_mtp(int32_t token_id, int64_t step) {
        (void)token_id, (void)step;
        return {};
    }
    // The draft's top2() (serve/sampler.hpp) - what the engine uses of it. The default takes forward_mtp's logits;
    // a backend may reduce them where they are (Qwen4ExpSession::forward_mtp_top2).
    virtual Top2 forward_mtp_top2(int32_t token_id, int64_t step, float inv_T = 1.0f) {
        const std::vector<float> ml = forward_mtp(token_id, step);
        FAF_CHECK(!ml.empty(), "LmBackend::forward_mtp_top2: the backend's MTP draft (step ", step, ") returned no logits");
        Top2 t = top2(ml.data(), (int64_t)ml.size());
        if (!t.nan) {
            const float eff_inv_T = (inv_T > 0.0f && std::isfinite(inv_T)) ? inv_T : 1.0f;
            double sum_exp = 0.0;
            for (float v : ml) {
                const float diff = (v == t.best_v) ? 0.0f : (v - t.best_v) * eff_inv_T;
                if (std::isfinite(diff)) sum_exp += std::exp((double)diff);
            }
            if (sum_exp > 0.0 && std::isfinite(sum_exp)) t.p_top1 = static_cast<float>(1.0 / sum_exp);
        }
        return t;
    }
    // Verifying drafts: a forward whose state changes can be undone (drop) or kept - exactly one of the two before
    // anything else. The default saves / restores snapshot slot kDraftSlot; a backend may do it cheaper.
    virtual std::vector<float> forward_verify(const std::vector<int32_t> &ids, int64_t n_logits) {
        save_snapshot(kDraftSlot);
        return forward(ids, n_logits);
    }
    // forward / forward_verify with the logits as the sampler takes them (LogitRows): with cands, a backend may return
    // each row's top Sampler::kCandidates candidates over ids [0, n_valid) instead of the full row (the engine asks
    // only when Sampler::takes_candidates() - the sampled tokens are the same either way). The default returns full
    // rows; Qwen4ExpBackend reduces them on the GPU (kernels/logits_topk).
    // masks (structured output, logit_bias): null, or one allowed-token mask per returned row (LogitMasks; masks->rows
    // == n_logits) - the rows then hold allowed ids only (candidates from those alone, or full rows with the rest
    // -inf) - and/or a logit bias added to every returned row first (candidates from the biased rows).
    virtual LogitRows forward_rows(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                                   const LogitMasks *masks = nullptr) {
        (void)cands, (void)n_valid;
        LogitRows l = LogitRows::from_full(forward(ids, n_logits), logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    virtual LogitRows forward_verify_rows(const std::vector<int32_t> &ids, int64_t n_logits, bool cands, int64_t n_valid,
                                          const LogitMasks *masks = nullptr) {
        (void)cands, (void)n_valid;
        LogitRows l = LogitRows::from_full(forward_verify(ids, n_logits), logits_row());
        if (masks != nullptr) apply_masks(l, *masks);
        return l;
    }
    // Vision (image prompts). max_positions: the model's position ceiling
    // (the walk refuses past it; 0 = unknown, the check skips). has_vision: image requests may be built at all
    // (the HTTP layer's gate and /health). forward_image_prefill: one prefill forward carrying one image (the
    // block's rows, pos3 the walk's triples for these rows) with the logits as forward_rows takes them. The
    // default refuses naming the missing tower - a text-only backend never runs one.
    virtual bool has_vision() const { return false; }
    virtual int64_t max_positions() const { return 0; }
    virtual LogitRows forward_image_prefill(const std::vector<int32_t> &ids, const PrefillImage &image,
                                            const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                            int64_t n_valid, const LogitMasks *masks = nullptr) {
        (void)ids, (void)image, (void)pos3, (void)n_logits, (void)cands, (void)n_valid, (void)masks;
        FAF_FAIL("the backend ", describe(), " has no vision tower - the image prompt is refused");
    }

    virtual BackendStats backend_stats() const { return {}; }
    virtual BackendStats backend_stats(int seq) const {
        (void)seq;
        return backend_stats();
    }
    virtual void reset_ple_wait_max() {}
    virtual void reset_ple_wait_max(int seq) { (void)seq; }
    // A hint (Qwen4ExpSession::prefetch_ple): the next forward starts with ids (while a verify awaits its outcome:
    // ids start where the verify did); fetch the inputs of ids[first, size) it reads from slow storage now. Changes
    // nothing a forward computes; the default does nothing.
    virtual void prefetch_ple(const std::vector<int32_t> &ids, int64_t first) { (void)ids, (void)first; }
    virtual void keep_verify() {}
    virtual void drop_verify() { restore_snapshot(kDraftSlot); }
    // The third way out: keep only the verify's first `rows` of `ids` (1 <= rows < ids.size()) - the state as if
    // just those had been forwarded (an MTP rejection). The default drops the verify and forwards them again; a
    // backend may keep them without re-running (Qwen4ExpSession::keep_verify_prefix).
    virtual void keep_verify_prefix(const std::vector<int32_t> &ids, int64_t rows) {
        drop_verify();
        forward(std::vector<int32_t>(ids.begin(), ids.begin() + rows), (int64_t)0);
    }
    // ------------------------------------------------ several conversations (feat/multi-sequence)
    // A backend holds n_seqs() conversations ("seqs"; not the snapshot slots below), each its own state at its own
    // position; the calls above are seq 0's. The batched MTP step: every decoding seq drafts its own chain
    // (forward_mtp_top2(seq, ..), chains stay sequential per seq), then one verify_batch() verifies all their runs
    // in one forward (the weights read once for every run), then each run is resolved on its own - keep_verify(seq,
    // rows, carry) or drop_verify(seq) - before anything else runs. The defaults are one seq (0) on the calls above,
    // so a single-conversation backend serves the same step.
    virtual int n_seqs() const { return 1; }
    virtual int64_t pos(int seq) const {
        check_seq(seq, "pos");
        return pos();
    }
    // A plain forward of seq's next ids (a prefill chunk; one seq a forward).
    virtual LogitRows forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool cands,
                                   int64_t n_valid, const LogitMasks *masks = nullptr) {
        check_seq(seq, "forward_rows");
        return forward_rows(ids, n_logits, cands, n_valid, masks);
    }
    virtual LogitRows forward_image_prefill(int seq, const std::vector<int32_t> &ids, const PrefillImage &image,
                                            const std::vector<int64_t> &pos3, int64_t n_logits, bool cands,
                                            int64_t n_valid, const LogitMasks *masks = nullptr) {
        check_seq(seq, "forward_image_prefill");
        return forward_image_prefill(ids, image, pos3, n_logits, cands, n_valid, masks);
    }
    virtual Top2 forward_mtp_top2(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f) {
        check_seq(seq, "forward_mtp_top2");
        return forward_mtp_top2(token_id, step, inv_T);
    }
    struct MtpDraftRun {
        int seq = 0;
        int32_t token_id = 0;
        int64_t step = 0;
        float inv_T = 1.0f;
        int64_t n_valid = 0;
    };
    virtual std::vector<Top2> forward_mtp_top2_batch(const std::vector<MtpDraftRun> &runs) {
        std::vector<Top2> out;
        out.reserve(runs.size());
        for (const auto &r : runs) {
            out.push_back(forward_mtp_top2(r.seq, r.token_id, r.step, r.inv_T));
        }
        return out;
    }
    // One draft step's top candidates (Leviathan speculative sampling): the head's top-kCands (id, raw logit) pairs
    // - vocab-remapped, unmasked, unbiased - plus mtp_pick's reduction (best / margin / p_top1 at inv_T / NaN).
    // p_top1 is at the request's temperature (the LUT's bins); the draft distribution q is built on the host at the
    // draft temperature from these logits (serve/sampler.hpp sample_draft_cands).
    struct MtpDraftCands {
        static constexpr int64_t kCands = 20;  // kernels::kLogitCands (static_assert in the Qwen4Exp backend)
        int32_t best = 0;
        float best_v = 0, second_v = 0;
        bool nan = false;
        float p_top1 = 0.0f;
        int32_t id[kCands];
        float v[kCands];
    };
    virtual bool supports_draft_cands() const { return false; }
    // Whether forwards honor LogitMasks::shortlist (the 2-stage head's exact shortlist rows, full rows where it does
    // not cover a request's params) - so non-top-k truncations (min_p) keep the cheap head.
    virtual bool supports_shortlist() const { return false; }
    virtual MtpDraftCands forward_mtp_cands(int32_t token_id, int64_t step, float inv_T = 1.0f, int64_t n_valid = 0) {
        (void)token_id, (void)step, (void)inv_T, (void)n_valid;
        FAF_CHECK(false, "LmBackend::forward_mtp_cands: this backend does not return draft candidate rows");
        return {};
    }
    virtual MtpDraftCands forward_mtp_cands(int seq, int32_t token_id, int64_t step, float inv_T = 1.0f,
                                            int64_t n_valid = 0) {
        check_seq(seq, "forward_mtp_cands");
        return forward_mtp_cands(token_id, step, inv_T, n_valid);
    }
    virtual std::vector<MtpDraftCands> forward_mtp_cands_batch(const std::vector<MtpDraftRun> &runs) {
        std::vector<MtpDraftCands> out;
        out.reserve(runs.size());
        for (const auto &r : runs) {
            out.push_back(forward_mtp_cands(r.seq, r.token_id, r.step, r.inv_T, r.n_valid));
        }
        return out;
    }
    virtual void prefetch_ple(int seq, const std::vector<int32_t> &ids, int64_t first) {
        check_seq(seq, "prefetch_ple");
        prefetch_ple(ids, first);
    }
    // One run of a batched verify: seq's ids (the token before the drafts, then the drafts), every row's logits
    // back; masks: null, or one mask per row (masks->rows == ids.size()).
    struct VerifyRun {
        int seq = 0;
        std::vector<int32_t> ids;
        const LogitMasks *masks = nullptr;
    };
    // The runs' logits rows, one LogitRows per run in the runs' order. Distinct seqs; the backend's row budget
    // (max_verify_rows()) holds all of them - the caller packs.
    virtual std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool cands, int64_t n_valid) {
        FAF_CHECK(runs.size() == 1, "LmBackend::verify_batch: ", runs.size(), " runs on a one-conversation backend (",
                    describe(), "), expected 1");
        check_seq(runs[0].seq, "verify_batch");
        verify_ids_ = runs[0].ids;
        return {forward_verify_rows(runs[0].ids, (int64_t)runs[0].ids.size(), cands, n_valid, runs[0].masks)};
    }
    virtual int64_t max_verify_rows() const { return 16; }  // rows (and logits rows) of one verify_batch forward
    // Whether seq's verify may share a verify_batch with other seqs' runs; false: it runs alone (GpuArbiter). A
    // conversation with image rows carries mRoPE position state, and a multi-run forward takes scalar positions only.
    virtual bool batchable(int seq) const {
        check_seq(seq, "batchable");
        return true;
    }
    // Resolve seq's run of the pending verify_batch: keep its first `rows` rows (all of them: the whole verify).
    // carry: the token seq's next forward starts with (an MTP rejection's corrected sample; -1: none) - a backend
    // may check it there.
    virtual void keep_verify(int seq, int64_t rows, int32_t carry) {
        check_seq(seq, "keep_verify");
        (void)carry;
        FAF_CHECK(rows >= 1 && rows <= (int64_t)verify_ids_.size(), "LmBackend::keep_verify: keep ", rows,
                    " rows of a ", verify_ids_.size(), "-row verify, expected 1..", verify_ids_.size());
        if (rows == (int64_t)verify_ids_.size()) keep_verify();
        else keep_verify_prefix(verify_ids_, rows);
        verify_ids_.clear();
    }
    virtual void drop_verify(int seq) {
        check_seq(seq, "drop_verify");
        drop_verify();
        verify_ids_.clear();
    }
    struct VerifyResolve {
        int seq = 0;
        int64_t rows = 0;
        int32_t carry = -1;
        bool drop = false;
    };
    virtual void keep_verify_batch(const std::vector<VerifyResolve> &runs) {
        for (const auto &r : runs) {
            if (r.drop) drop_verify(r.seq);
            else keep_verify(r.seq, r.rows, r.carry);
        }
    }
    // A conversation's own state: reset it alone (the others untouched), its own snapshot slots, its prompt-cache
    // export / import. failed(): an earlier call failed midway - every seq's state may be half-written, so only a
    // reset() of the whole backend continues.
    virtual void reset(int seq) {
        check_seq(seq, "reset");
        reset();
    }
    virtual bool failed() const { return false; }
    virtual void save_snapshot(int seq, int slot) {
        check_seq(seq, "save_snapshot");
        save_snapshot(slot);
    }
    virtual int64_t snapshot_pos(int seq, int slot) const {
        check_seq(seq, "snapshot_pos");
        return snapshot_pos(slot);
    }
    virtual bool can_restore_snapshot(int seq, int slot) const {
        check_seq(seq, "can_restore_snapshot");
        return can_restore_snapshot(slot);
    }
    virtual void restore_snapshot(int seq, int slot) {
        check_seq(seq, "restore_snapshot");
        restore_snapshot(slot);
    }
    virtual void export_snapshot(int seq, int slot, HostBuffer &out, int64_t from = 0) {
        check_seq(seq, "export_snapshot");
        export_snapshot(slot, out, from);
    }
    virtual uint64_t snapshot_bytes(int seq, int slot, int64_t from = 0) const {
        check_seq(seq, "snapshot_bytes");
        return snapshot_bytes(slot, from);
    }
    virtual void import_state(int seq, const HostBuffer &state, int64_t n, int64_t from = 0) {
        check_seq(seq, "import_state");
        import_state(state, n, from);
    }

    // Snapshot slots (Qwen4ExpSnapshot): save at pos(), restore if still valid. kTurnSlot: the prompt's generation
    // prompt; kSystemSlot: the end of the system prompt (for the disk cache); kDraftSlot: MTP rollback; kUserSlot:
    // the start of the prompt's last user message - the user-turn checkpoint (for the disk cache): a client that
    // later rewrites that message (e.g. drops a reminder it appended) still resumes here, not at the system prefix.
    static constexpr int kTurnSlot = 0, kSystemSlot = 1, kDraftSlot = 2, kUserSlot = 3;
    virtual void save_snapshot(int slot) = 0;
    virtual int64_t snapshot_pos(int slot) const = 0;  // -1 if none
    virtual bool can_restore_snapshot(int slot) const = 0;
    virtual void restore_snapshot(int slot) = 0;
    // Paged KV pool prefix sharing & capacity queries.
    virtual int64_t kv_pool_free_pages() const { return 0; }
    virtual int64_t kv_pool_total_pages() const { return 0; }
    virtual bool kv_tail_page_shared() const { return kv_tail_page_shared(0); }
    virtual int64_t kv_private_pages() const { return kv_private_pages(0); }
    virtual bool kv_tail_page_shared(int seq) const {
        (void)seq;
        return false;
    }
    virtual int64_t kv_private_pages(int seq) const {
        (void)seq;
        return 0;
    }
    virtual int64_t probe_shared_prefix(const std::vector<int32_t> &tokens, int64_t max_tokens) const {
        (void)tokens;
        (void)max_tokens;
        return 0;
    }
    virtual bool publish_shared_prefix(int seq, const std::vector<int32_t> &tokens, int64_t pos) {
        check_seq(seq, "publish_shared_prefix");
        return publish_shared_prefix(tokens, pos);
    }
    virtual bool restore_shared_prefix(int seq, const std::vector<int32_t> &tokens, int64_t n_pages) {
        check_seq(seq, "restore_shared_prefix");
        return restore_shared_prefix(tokens, n_pages);
    }
    virtual bool publish_shared_prefix(const std::vector<int32_t> &tokens, int64_t pos) {
        (void)tokens;
        (void)pos;
        return false;
    }
    virtual bool restore_shared_prefix(const std::vector<int32_t> &tokens, int64_t n_pages) {
        (void)tokens;
        (void)n_pages;
        return false;
    }
    // States for the prompt cache: a slot's state (KV below its position included) out to host bytes, and host bytes
    // in as the state for positions [0, n) (pos() = n; every slot invalid after). from > 0: a delta - only what changed
    // since position `from` (the KV rows [from, n) and every per-step part; Qwen4ExpSession::state_bytes), imported
    // right after its base (import_state(base, from), then import_state(delta, n, from)).
    virtual void export_snapshot(int slot, HostBuffer &out, int64_t from = 0) = 0;  // resizes out to the state's size
    // The bytes export_snapshot(slot, out, from) will size out to (the prompt cache makes room for them first).
    virtual uint64_t snapshot_bytes(int slot, int64_t from = 0) const = 0;
    virtual void import_state(const HostBuffer &state, int64_t n, int64_t from = 0) = 0;
    // What a saved state fits: model, weights, layout, activation dtype (PromptCache refuses others).
    virtual std::string state_fingerprint() const = 0;
    virtual std::string describe() const = 0;  // for /health and logs

protected:
    void check_seq(int seq, const char *what) const {
        FAF_CHECK(seq >= 0 && seq < n_seqs(), "LmBackend::", what, ": seq ", seq, ", expected 0..", n_seqs() - 1,
                    " (", describe(), ")");
    }

private:
    std::vector<int32_t> verify_ids_;  // the one-seq default's pending verify_batch run (keep_verify's prefix)
};

struct GenerationRequest {
    std::vector<int32_t> prompt;
    // Image prompt (vision): per prompt row the (t, h, w) section positions of the mRoPE walk
    // (serve/vision_request.cpp, the get_rope_index rule) and the images with their spans, stream
    // order. Both empty: a text prompt - today's path, bit-identical, zero cost. The
    // engine refuses them on a backend without a tower (submit-time check) and re-checks spans vs ids rows.
    std::vector<int64_t> image_pos3;
    std::vector<PrefillImage> prefill_images;
    // The stream resume / prompt-cache matching runs on: prompt with each image's pad run replaced by its
    // content-derived pseudo ids (serve/vision_request.cpp). Empty = text prompt (prompt is used as is).
    std::vector<int32_t> cache_key;
    int64_t max_tokens = 0;  // >= 1; prompt + max_tokens <= capacity (the API layer clamps)
    SamplingParams sampling;
    OutputParser::Config parser;  // parser.tools must outlive the request
    // Reasoning tokens allowed before the engine closes the think block itself (feeding kThinkingStop); -1 =
    // no budget. The API layer sets it (an explicit budget, or the answer room).
    int64_t thinking_budget = -1;
    // Past the budget, at most this many more reasoning tokens while the engine waits for the end of a sentence
    // (ends_sentence) before it feeds the stop; 0 = the stop right at the budget. The server's thinking cap sets it
    // (config thinking-cap-grace); a request's own budget leaves it 0.
    int64_t thinking_budget_grace = 0;
    // The prompt's last message is the user's (not tool results): the prefix up to that message's start goes to
    // the disk cache as a checkpoint (PromptCache::Kind::Checkpoint), kept when later turns extend it.
    bool user_turn = false;
    // One message and no tools (a batch client's one-off prompt, nothing a later turn extends): its prompt cache
    // entries stay in RAM and never reach the disk (PromptCache "RAM-only entries").
    bool one_shot = false;
    // Structured output (response_format / tool_choice): the compiled grammar
    // the answer must follow, or null. Shared by requests with the same schema; several slots' workers drive one
    // concurrently (GrammarAutomaton is internally synchronized - serve/grammar.hpp, review item 2).
    std::shared_ptr<grammar::GrammarAutomaton> grammar;
    // logit_bias (OpenAI): added to every logits row the request samples from (serve/sampler.hpp, LogitBias), thinking
    // and answer alike; null = none. Ids below the tokenizer's size (submit checks).
    std::shared_ptr<const LogitBias> logit_bias;
    bool capture_tokens = false;  // capture sl.seq into res.tokens
    bool prefill_only = false;    // prefill + cache state only (max_tokens = 0, no decode/sampling)
    bool logprobs = false;        // compute exact logprobs on full logits rows for content tokens
    int top_logprobs = 0;         // 0..20 top alternatives per token when logprobs is true
    bool raw_completion = false;  // /v1/completions: no text_end_guard, emit logprobs on EOS/flushed tokens
    std::vector<int32_t> force_tool_prefix;  // forced <tool_call>\n<function=... prefix for tool_choice="required"/named
    bool parallel_tool_calls = true;         // false: ban <tool_call> after first completed call
    // Optional stripped-line-number tool-response tokens (separated by -1 sentinels) for SuffixIndex lookup_view.
    std::vector<int32_t> suffix_lookup_tokens;
    int64_t id = 0;       // the HTTP layer's request id, every log line's req=<id>; 0 = none given
    bool stream = false;  // for the log only (the HTTP layer streams or not)
    // The HTTP layer's fields for the request's log lines, printed by the slot's worker when the request starts (left
    // empty when info is off): `route` (method, path, stream) and `start` (max, T, ...) frame the info line's prompt /
    // cached counts - "start   POST /v1/chat/completions stream=1 prompt=3379 cached=0 max=1024 T=0"; `detail` is
    // the debug "request" line (client, body, model, sampling, format, vision).
    struct Log {
        std::vector<LogField> route, start, detail;
    } log;
};

// What the engine feeds when a thinking budget is spent: Qwen's documented early-stop text, then the think close.
constexpr const char *kThinkingStop =
    "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly "
    "now.\n</think>\n\n";

// The reasoning text so far (its tail - the last few hundred bytes are enough) ends a sentence: it ends in a newline,
// or in . ! ? (closing quotes / brackets / * after it allowed) right after a letter, `)` or a closing quote, outside
// inline code (an even number of backticks since the last newline). Digits before the stop don't count ("version 3."
// may go on "3.14"), nor does a dot inside a name the next token continues ("engine." + "cpp" - most such names
// tokenize as "engine" + ".cpp", so the dot never ends the tail).
bool ends_sentence(std::string_view tail);

// Could a message that stopped here be finished? The question the end-of-turn guard asks about the text channel, and
// deliberately weaker than ends_sentence: a newline is where a heading still owes its section, so a turn ending on one
// proves nothing. False only for tails a finished report cannot produce - a heading with nothing under it, a code span
// opened and never closed, a comma / colon / open bracket where the sentence ran on, or the last characters of a tool
// call the model wrote out instead of making. Everything else is taken at its word, because a veto spends a token the
// model did not ask for and most answers do end on a code span, a table row or a bullet with no full stop. An empty or
// white-space tail is a message with nothing unfinished in it: true.
struct TailContext {
    bool inside_fence = false;        // the text ends inside a ``` block it never closed
    int heading_levels_above = 0;     // bit per level: a heading of that level on another line of the answer
    int span_open = -1;               // a code span left open on the line it ends on; -1: judge it from the window
    int heading_level = -1;           // level of the heading it ends on (0: another line); -1: read it from the tail
    bool call_as_text = false;        // it ends on a tool call the model wrote out instead of making
};

// The state of the answer a parser has written so far, as the end-of-turn guard reads it. One place, because the
// decode loop, the label on the response and the test must not disagree about what the parser was asked: counting
// spans in the window instead of the line misread a closed span as an open one on 11 of 632 real answers.
TailContext tail_context_of(const OutputParser &parser);

// The last line of an answer that is not a way for an answer to end, named for the response and the counters. The
// three whose name says the *shape* (`span`, `fence`, `hashes`) and the call are certain; `punctuation` and
// `heading` are bets, and a short answer is left to finish itself on a bet.
enum class TailRule : uint8_t { Finished, Span, Fence, Hashes, Call, Punctuation, Heading };
const char *tail_rule_name(TailRule rule);  // "", "span", "fence", "hashes", "call", "punctuation", "heading"

struct TailVerdict {
    bool finished;          // true: the answer may stop here
    bool certain;           // and when false: false whatever the answer's length, so no shortness floor applies
    TailRule rule = TailRule::Finished;  // which of them, for the label and the counter
};

TailVerdict ends_where(std::string_view tail, TailContext ctx = {});
// ends_where().finished, for a caller that only wants the answer.
bool ends_message(std::string_view tail, TailContext ctx = {});

// What the text guard decides about the answer a parser has written so far - the whole decision, in one place, so
// the decode loop, the label on the response and tools/check_text_end_guard.cpp cannot disagree about it.
struct TailDecision {
    TailVerdict tail;
    int64_t floor = 0;      // how much answer this tail waits for: 16 for a shape, 256 for a bet
    bool vetoable = false;  // and an end of turn sampled here is refused: long enough, and grown since the last veto
};
// `chars` is OutputParser::content_chars() (non-white-space characters of the answer), `veto_at` where the answer
// stood at the previous veto (-1: none), `vetoes` how many the turn spent. The channel and the grammar are the
// caller's business: the guard runs in the text channel, never under a response_format grammar.
TailDecision text_end_guard(const OutputParser &parser, int64_t chars, int64_t veto_at, int64_t vetoes);

// What the engine feeds ahead of a tool call begun inside the think block (Engine::Options::think_close_on_call):
// the template's think close; the newline before it is the model's own.
constexpr const char *kThinkCloseBeforeCall = "</think>\n\n";

constexpr int64_t kMtpMaxDraft = 4;  // rejection-point buckets: j = 0, 1, 2 and 3 or more accepted drafts

// GenerationResult::error_type of a request refused because the shared KV page pool was exhausted
// (KvPoolExhaustedError): the HTTP layer answers 503 with this as the OpenAI error type.
constexpr const char *kErrorKvBudget = "kv_budget_exhausted";

// Another slot's request that ran concurrently with this request (prefill and/or decode).
struct PeerOverlap {
    int64_t req = 0;      // peer request id
    int slot = -1;        // peer slot index
    bool prefill = false; // peer was prefilling while this request was active
    bool decode = false;  // peer was decoding while this request was active
};

inline void record_peer(std::vector<PeerOverlap> &peers, int64_t req_id, int slot, bool prefill, bool decode) {
    if (req_id <= 0 || (!prefill && !decode)) return;
    for (PeerOverlap &p : peers) {
        if (p.req == req_id) {
            p.prefill |= prefill;
            p.decode |= decode;
            return;
        }
    }
    peers.push_back({req_id, slot, prefill, decode});
}

inline LogField log_peers_field(const std::vector<PeerOverlap> &peers) {
    if (peers.empty()) return {};
    LogField f;
    f.text = "with=";
    f.json = "\"peers\":[";
    for (size_t i = 0; i < peers.size(); ++i) {
        const PeerOverlap &p = peers[i];
        if (i > 0) {
            f.text += ',';
            f.json += ',';
        }
        const char *tag = (p.prefill && p.decode) ? "p+d" : p.prefill ? "p" : "d";
        const char *phase = (p.prefill && p.decode) ? "prefill+decode" : p.prefill ? "prefill" : "decode";
        f.text += "req" + std::to_string(p.req) + "(" + tag + ")";
        f.json += "{\"req\":" + std::to_string(p.req) + ",\"slot\":" + std::to_string(p.slot) +
                  ",\"phase\":\"" + phase + "\"}";
    }
    f.json += ']';
    return f;
}

struct GenerationResult {
    std::string finish_reason;  // stop | length | tool_calls | cancelled | error
    std::string error;
    std::vector<int32_t> tokens;  // captured tokens if req.capture_tokens is true          // finish_reason == error
    std::string error_type;     // finish_reason == error: empty (a server error, HTTP 500) or kErrorKvBudget (503)
    int64_t prompt_tokens = 0, cached_tokens = 0, completion_tokens = 0, reasoning_tokens = 0;
    int64_t mtp_drafted_tokens = 0, mtp_accepted_tokens = 0, mtp_rollbacks = 0;
    int64_t mtp_draft_calls = 0;
    double mtp_draft_ms = 0;
    int64_t mtp_rb_draft_calls = 0;  // step 0 calls queued right behind an async rollback replay
    double mtp_rb_draft_ms = 0;
    // Suffix drafts (serve/suffix_draft.hpp): also counted in mtp_drafted_tokens / mtp_accepted_tokens.
    int64_t suffix_rounds = 0, suffix_drafted_tokens = 0, suffix_accepted_tokens = 0;
    int64_t suffix_line_rounds = 0;  // of suffix_rounds: the chain was a source line under a line prefix
    int64_t mtp_reject_at[kMtpMaxDraft] = {};  // rollbacks by drafts j accepted before the rejected one (last: j >= 3)
    double queue_ms = 0, prompt_ms = 0, decode_ms = 0;
    // From the submit to the end of the prefill (the first token's logits are ready) / to the response's end.
    double first_token_ms = 0, total_ms = 0;
    // Trunk forwards of sampled tokens in the decode (a verify counts once), and the tokens the engine fed itself
    // (thinking stop, nudges - each one forward of its own): (completion - fed) / forwards = tokens per forward.
    int64_t decode_forwards = 0, fed_tokens = 0;
    int64_t tool_calls = 0;       // tool calls in the answer
    bool dropped_partial_call = false;
    // The answer ends on a tool call it wrote out as text instead of making: the tool did not run, the model waits
    // for a result, and the client would otherwise read the turn as finished (serve/output_parser.hpp).
    bool ends_on_written_call = false;
    // What the answer's last line was when it was handed over, if that line is one an answer cannot end on
    // (serve/engine.cpp::ends_where). Reported on the response as `faf.cut_tail` and counted per shape.
    // The guard's veto is only available where the model *asked* to stop and could be refused: a request that spent
    // its budget, or one a provider cut, reaches the client with the same hole in the text and no signal at all.
    // A client that can send a turn asks; the label is what makes asking possible.
    TailRule cut_tail = TailRule::Finished;
    bool cut_tail_certain = false;  // and a shape no answer ends on, not the guard's bet about a comma
    int64_t malformed_tool_calls = 0;  // streamed calls that went out but weren't well-formed (OutputParser)
    // The stop string that ended the answer (OutputParser::stop_sequence); empty when none did - finish_reason stop
    // is then the end-of-turn token.
    std::string stop_sequence;
    BackendStats backend;  // this request's share (wait_max: the longest wait of the session so far)
    bool thinking_budget_hit = false;  // the engine closed the think block (kThinkingStop was fed)
    int64_t think_nudges = 0;          // thinking nudges fed (serve/think_nudge.hpp)
    int64_t think_end_blocked = 0;     // rows where the guard took out an end of turn that was the top token
    int64_t text_end_blocked = 0;      // the same, in the text channel, where the message could not have ended yet
    int64_t think_closed_for_call = 0;  // think blocks closed ahead of a tool call begun inside them (think_close_on_call)
    std::vector<PeerOverlap> concurrent_peers;  // other slots active during this request's turn
    int64_t shared_prefill_chunks = 0;          // prefill chunks clamped to shared_chunk due to decoding peers
};

// Where the prefill stands (GenerationSink::on_prefill): `processed` of the prompt's `total` tokens are in the KV
// state, `cached` of them reused from the live session or the prompt cache rather than prefilled; `ms` since the
// prefill started (once the resume point was found and any prompt cache state loaded).
struct PrefillProgress {
    int64_t total = 0, cached = 0, processed = 0;
    double ms = 0;
};

// The request's side of the loop, called on the engine thread. Implementations must not throw: the engine calls
// on_done exactly once per request (the worker's last-line guard does not re-deliver after a delivery was
// attempted), so a throwing sink loses that request's response and takes nothing else down with it.
class GenerationSink {
public:
    virtual ~GenerationSink() = default;
    virtual void on_start() = 0;                               // left the queue
    virtual void on_progress(int64_t done, int64_t total) { (void)done, (void)total; }  // after each prefill chunk
    // The same with the cached tokens and the time, once more at the resume point: the engine calls this one.
    virtual void on_prefill(const PrefillProgress &p) { on_progress(p.processed, p.total); }
    virtual void on_events(std::vector<OutputEvent> &events) = 0;
    virtual void on_done(const GenerationResult &r) = 0;
    virtual bool cancelled() = 0;  // polled between chunks and tokens
};

// Where a request's state came from (faf_agg_resume_total{source}): the live session, a VRAM snapshot (turn end,
// user-turn start, system end), the prompt cache's RAM or disk tier, or nothing at all (cold prefill).
enum ResumeSource : uint8_t { kResumeLive = 0, kResumeVramTurn, kResumeVramUser, kResumeVramSys, kResumeRam,
                              kResumeDisk, kResumeCold, kResumeSources };

// Histogram bucket edges (seconds) for /metrics; emitted cumulative with a +Inf overflow bucket after them.
constexpr double kHistEdges[] = {0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300};
constexpr int kHistBuckets = (int)(sizeof kHistEdges / sizeof *kHistEdges) + 1;  // + the +Inf overflow

struct EngineStats {
    int64_t requests_ok = 0, requests_error = 0, requests_cancelled = 0;
    int64_t prompt_tokens = 0, cached_tokens = 0, prefill_tokens = 0, generated_tokens = 0;
    int64_t mtp_drafted_tokens = 0, mtp_accepted_tokens = 0, mtp_verify_steps = 0;
    int64_t arbiter_verify_batches = 0, arbiter_verify_runs = 0;
    int64_t think_nudges = 0;  // thinking nudges fed
    int64_t think_end_blocked = 0;  // GenerationResult::think_end_blocked, summed
    int64_t text_end_blocked = 0;   // GenerationResult::text_end_blocked, summed
    int64_t written_tool_calls = 0;  // GenerationResult::ends_on_written_call, summed
    // Answers handed over on each refused tail (Engine::run, whatever ended the turn): -1 is not a shape, it is
    // "the guard vetoed and the model fixed it", which never reaches here.
    int64_t cut_tail_span = 0, cut_tail_fence = 0, cut_tail_hashes = 0, cut_tail_call = 0, cut_tail_punctuation = 0,
            cut_tail_heading = 0;
    int64_t think_closed_for_call = 0;  // GenerationResult::think_closed_for_call, summed
    // The time contract (all measured; the phases run back to back, so it sums exactly):
    //   ttft = queue + cache_load + vision + prefill   (a request's first token, from its enqueue)
    //   turn = (ttft - queue) + decode                 (the slot's active time, no queue, no post-finish export)
    double prefill_seconds = 0, decode_seconds = 0, turn_seconds = 0;
    double ttft_seconds = 0, queue_seconds = 0, cache_load_seconds = 0, vision_seconds = 0;
    double decode_wall_seconds = 0, turn_wall_seconds = 0, prefill_wall_seconds = 0;  // union-of-intervals wall
    int64_t completed_requests = 0;
    // Prefill rate over real prefills only (>= 1024 new tokens): micro-continuations are fixed-cost-dominated and
    // would drag the average to nonsense (the log's "-" gate, same rule).
    int64_t prefill_tokens_big = 0;
    double prefill_seconds_big = 0;
    int64_t queued = 0, busy = 0;  // busy: requests running (0..slots)
    int64_t slots = 1;             // conversations served at once (the backend's n_seqs)
    // Per slot: the request it runs (0: idle), the tokens its state holds and its snapshot's position (-1: none).
    std::vector<int64_t> slot_request, slot_live_tokens, slot_snapshot_pos;
    struct SlotStats {
        int64_t live_tokens = 0;
        int64_t turn_requests = 0;
        double turn_seconds = 0, last_turn_seconds = 0, last_turn_tps = 0;
        double prefill_seconds = 0, decode_seconds = 0;
        double ttft_seconds = 0, last_ttft_seconds = 0, queue_seconds = 0, cache_load_seconds = 0;
        int64_t prefill_tokens = 0, decode_tokens = 0, verify_steps = 0;
        double last_prefill_tps = 0, last_decode_tps = 0;
        int64_t mtp_drafted = 0, mtp_accepted = 0;
    };
    std::vector<SlotStats> slot_stats;
    int64_t resume_by[kResumeSources] = {};  // where each request's state came from
    // Per-request histograms (counts per bucket, emitted cumulative; _sum and _count beside them). ttft_hist's
    // _count = ttft_hist_n (requests that reached a first token); turn_hist's = completed_requests.
    int64_t ttft_hist[kHistBuckets] = {}, turn_hist[kHistBuckets] = {};
    double ttft_hist_sum = 0, turn_hist_sum = 0;
    int64_t ttft_hist_n = 0;
    // The last 60 seconds (a ring of one-second bins, lazily rotated): decode_s/tokens/verify_steps tick per decode
    // step, turn_s ticks per step with its prefill part backfilled at finish, wall_* fold the union intervals at
    // every transition - so a curl mid-decode reads live rates. ttft/turn durations and reqs land at finish.
    double win_decode_s = 0, win_turn_s = 0, win_wall_decode_s = 0, win_wall_turn_s = 0, win_tokens = 0,
           win_ttft_s = 0, win_turn_dur_s = 0, win_verify_steps = 0;
    int64_t win_reqs = 0;
    // Seconds since the last request finished (or the engine started); 0 while one runs or waits. `busy` alone reads
    // 1 through a steady agent session, so a batch client sampling it saw a "stuck" flag; this lets it
    // wait for a real gap (e.g. idle_seconds >= 2).
    double idle_seconds = 0;
    int64_t live_tokens = 0;  // the sum of slot_live_tokens: every slot's state, not the last one to finish
    double export_seconds = 0;  // post-turn cache export: outside the turn (it runs after finish())
};

class GpuArbiter;  // serve/seq_backend.hpp (it builds on LmBackend above)
class SeqBackend;

class Engine {
public:
    struct Options {
        enum class MtpGateRule {
            Margin,
            Cost
        };
        enum class MtpLutMode {
            Auto,
            Static
        };
        enum class MtpSpec {
            Auto,  // Leviathan speculative sampling whenever it applies (T > 0, backend has draft cands; any top_k/top_p/min_p)
            On,    // same as auto (kept for A/B: off vs on)
            Off    // argmax draft + exact-match verify (the pre-Leviathan path)
        };
        MtpGateRule mtp_gate_rule = MtpGateRule::Cost;    // default for deterministic/greedy (T = 0)
        MtpGateRule sampled_gate = MtpGateRule::Cost;     // default for sampling (T > 0)
        MtpLutMode mtp_lut_mode = MtpLutMode::Auto;       // acceptance model: auto (online LUT) or static
        MtpSpec mtp_speculative = MtpSpec::Auto;          // Leviathan speculative sampling at T > 0
        float mtp_lut_step_penalty = 0.015f;              // probability penalty deduction per draft step
        float mtp_ema_decay = 0.15f;                      // Renewal-Reward EMA smoothing factor
        std::string mtp_gate_rule_str() const {
            return mtp_gate_rule == MtpGateRule::Cost ? "cost" : "margin";
        }
        std::string sampled_gate_str() const {
            return sampled_gate == MtpGateRule::Cost ? "cost" : "margin";
        }
        std::string mtp_lut_mode_str() const {
            return mtp_lut_mode == MtpLutMode::Static ? "static" : "auto";
        }
        std::string mtp_speculative_str() const {
            return mtp_speculative == MtpSpec::Off ? "off" : (mtp_speculative == MtpSpec::On ? "on" : "auto");
        }
        void set_mtp_gate_rule(const std::string &r) {
            mtp_gate_rule = (r == "cost") ? MtpGateRule::Cost : MtpGateRule::Margin;
        }
        void set_sampled_gate(const std::string &r) {
            sampled_gate = (r == "margin") ? MtpGateRule::Margin : MtpGateRule::Cost;
        }
        void set_mtp_lut_mode(const std::string &r) {
            mtp_lut_mode = (r == "static") ? MtpLutMode::Static : MtpLutMode::Auto;
        }
        void set_mtp_speculative(const std::string &r) {
            mtp_speculative = (r == "off") ? MtpSpec::Off : (r == "on") ? MtpSpec::On : MtpSpec::Auto;
        }
        enum class DrafterKind { Mtp, DFlash2, Off };
        enum class DFlash2Gate { Off, Cost, Margin };
        DrafterKind drafter = DrafterKind::Mtp;
        DFlash2Gate dflash2_gate = DFlash2Gate::Cost;
        float dflash2_margin = 1.0f;
        int64_t dflash2_block = 8;
        PromptCache *cache = nullptr;
        float mtp_margin = 1.5f;  // logit margin (top1 - top2) required to draft MTP token
        int64_t mtp_draft = 1;    // most drafts per verify (the head chained), 1..15
        // Suffix drafting (serve/suffix_draft.hpp, config suffix-draft / suffix-draft-max): when the MTP head's first
        // draft agrees with the continuation of the context's longest earlier repeat, that continuation (up to
        // suffix_draft_max tokens, length chosen by the verify cost curve) is verified instead of the head's chain.
        bool suffix_draft = true;
        int64_t suffix_draft_max = 10;
        int suffix_min_match = 4;
        bool mtp_escalating_margin = true; // escalate MTP margin with draft depth (slope 0.08 per step)
        float mtp_margin_slope = 0.08f;    // margin increase per draft step in escalating mode
        float mtp_alpha = 0.85f;
        float mtp_beta = -0.04f;
        float mtp_bias = 0.0f;
        MtpHardwareProfile mtp_hw_profile;
        // Non-empty: every finished request's token ids and MTP steps are written there (serve/capture.hpp). The
        // directory must exist.
        std::string capture_dir;
        // The thinking nudge (serve/think_nudge.hpp): on in service; off for like-for-like
        // comparisons with engines that don't have it.
        bool think_nudge = true;
        ThinkWatch::Policy think_nudge_policy;  // when it fires (config think-nudge-rate / -min-tokens)
        std::string think_nudge_wording = "commit";  // nudge 1's text (config think-nudge-wording; think_nudge1_text)
        // The think-block guard (config think-end-guard): <|im_end|> / <|endoftext|> are never sampled while the think
        // block or a tool call is open (ban_tokens). Off only for like-for-like comparisons with engines that don't have it.
        bool think_end_guard = true;
        // The text-channel guard (config text-end-guard): an end of turn is never sampled while the message the
        // model has written could not be finished (ends_message) and no tool call has gone out. This is the case the
        // think guard cannot see - the model writes "### 7", reaches for <|im_end|>, and the client gets a report with
        // six sections missing and finish_reason "stop". Off only for like-for-like comparisons with engines that
        // don't have it.
        bool text_end_guard = true;
        // OutputParser::Config::literal_tags (config literal-tags): a tag not right after a newline is text.
        bool literal_tags = true;
        // Called once, on the worker thread, after a request failed with GpuFatalError (the GPU context is lost, every
        // later request would fail): that request and the queued ones have their error responses, new ones are
        // refused. faf-server stops serving and exits non-zero, for its supervisor to restart it. Empty: the
        // engine only refuses.
        std::function<void(const std::string &)> on_fatal;
        // Non-empty: what startup turned down (serve/memory_plan.hpp, low-memory adapt). Startup warns about it, every
        // request's debug lines carry it ("degraded"), and /health reports it.
        std::string degraded;
        // Close the think block before a tool call begun inside it (config think-close-on-call): a
        // <tool_call> sampled right after a newline while the think block is open is reasoning text to the parser,
        // so no call runs; the model then wrote call after call into its thinking (52 in one opencode turn) while the
        // guard kept the turn from ending, until the client cancelled. With this on, the engine feeds
        // kThinkCloseBeforeCall ahead of that <tool_call> and the call is parsed as one. Off only for like-for-like
        // comparisons. (Last, so the positional Options{...} in the tests keep their meaning.)
        bool think_close_on_call = true;
        // Prefill chunk while another slot is decoding (config chunk-shared; several slots only; 0 = the backend's
        // max chunk always). A chunk holds the GPU: at 16,384 tokens the other slots' decode stopped ~10 s a chunk.
        // Read per chunk, so a prefill alone runs full chunks again as soon as the others finish.
        int64_t shared_chunk = 2048;
        int64_t prefill_yield_batches = 2;
    };

    Engine(LmBackend &backend, const Tokenizer &tok, const Options &options);
    Engine(LmBackend &backend, const Tokenizer &tok, PromptCache *cache = nullptr, float mtp_margin = 1.5f);
    ~Engine();  // finishes the running request, fails the queued ones, joins the worker
    Engine(const Engine &) = delete;
    Engine &operator=(const Engine &) = delete;
    // The backend's n_seqs() slots each serve one conversation at a time: a worker per slot, requests in arrival
    // order (FIFO) to an idle slot - the one the prompt continues, else an empty one, else the least recently used
    // (dispatch_locked); a prompt that continues a busy slot's running request waits for that slot. Several slots share the GPU through a GpuArbiter (serve/seq_backend.hpp),
    // which batches their MTP verifies.

    void submit(GenerationRequest req, std::shared_ptr<GenerationSink> sink);
    EngineStats stats() const;
    BackendStats backend_stats() const { return be_.backend_stats(); }  // thread-safe per the backend's contract
    int64_t capacity() const { return capacity_; }
    const LmBackend &backend() const { return be_; }
    const PromptCache *prompt_cache() const { return cache_; }
    struct MtpRuntimeConfig {
        Options::MtpGateRule gate_rule = Options::MtpGateRule::Cost;
        Options::MtpLutMode lut_mode = Options::MtpLutMode::Auto;
        Options::MtpSpec speculative = Options::MtpSpec::Auto;
        int64_t draft = 3;
        float margin = 2.5f;
        bool escalating_margin = false;
        float margin_slope = 0.08f;
        float lut_step_penalty = 0.05f;
        float ema_decay = 0.05f;
        float alpha = 0.85f;
        float beta = 0.0f;
        float bias = 0.0f;
        MtpHardwareProfile hw_profile;
    };
    MtpRuntimeConfig get_mtp_config(bool is_greedy) const {
        std::lock_guard<std::mutex> lk(mtp_mu_);
        MtpRuntimeConfig cfg;
        cfg.gate_rule = is_greedy ? options_.mtp_gate_rule : options_.sampled_gate;
        cfg.lut_mode = options_.mtp_lut_mode;
        cfg.speculative = options_.mtp_speculative;
        cfg.draft = options_.mtp_draft;
        cfg.margin = options_.mtp_margin;
        cfg.escalating_margin = options_.mtp_escalating_margin;
        cfg.margin_slope = options_.mtp_margin_slope;
        cfg.lut_step_penalty = options_.mtp_lut_step_penalty;
        cfg.ema_decay = options_.mtp_ema_decay;
        cfg.alpha = options_.mtp_alpha;
        cfg.beta = options_.mtp_beta;
        cfg.bias = options_.mtp_bias;
        cfg.hw_profile = options_.mtp_hw_profile;
        return cfg;
    }

    float mtp_margin() const { std::lock_guard<std::mutex> lk(mtp_mu_); return options_.mtp_margin; }
    int64_t mtp_draft() const { std::lock_guard<std::mutex> lk(mtp_mu_); return options_.mtp_draft; }
    bool mtp_escalating_margin() const { std::lock_guard<std::mutex> lk(mtp_mu_); return options_.mtp_escalating_margin; }
    float mtp_margin_slope() const { std::lock_guard<std::mutex> lk(mtp_mu_); return options_.mtp_margin_slope; }
    std::string mtp_gate_rule_str() const { std::lock_guard<std::mutex> lk(mtp_mu_); return options_.mtp_gate_rule_str(); }
    std::string sampled_gate_str() const { std::lock_guard<std::mutex> lk(mtp_mu_); return options_.sampled_gate_str(); }
    std::string mtp_lut_mode_str() const { std::lock_guard<std::mutex> lk(mtp_mu_); return options_.mtp_lut_mode_str(); }
    std::string mtp_speculative_str() const { std::lock_guard<std::mutex> lk(mtp_mu_); return options_.mtp_speculative_str(); }
    float mtp_lut_step_penalty() const { std::lock_guard<std::mutex> lk(mtp_mu_); return options_.mtp_lut_step_penalty; }
    float mtp_ema_decay() const { std::lock_guard<std::mutex> lk(mtp_mu_); return options_.mtp_ema_decay; }
    void set_mtp_margin(float m) { std::lock_guard<std::mutex> lk(mtp_mu_); options_.mtp_margin = m; }
    void set_mtp_draft(int64_t d) { std::lock_guard<std::mutex> lk(mtp_mu_); options_.mtp_draft = d; }
    void set_mtp_escalating_margin(bool m) { std::lock_guard<std::mutex> lk(mtp_mu_); options_.mtp_escalating_margin = m; }
    void set_mtp_margin_slope(float s) { std::lock_guard<std::mutex> lk(mtp_mu_); options_.mtp_margin_slope = s; }
    void set_mtp_gate_rule(const std::string &r) { std::lock_guard<std::mutex> lk(mtp_mu_); options_.set_mtp_gate_rule(r); }
    void set_sampled_gate(const std::string &r) { std::lock_guard<std::mutex> lk(mtp_mu_); options_.set_sampled_gate(r); }
    void set_mtp_lut_mode(const std::string &r) { std::lock_guard<std::mutex> lk(mtp_mu_); options_.set_mtp_lut_mode(r); }
    void set_mtp_speculative(const std::string &r) { std::lock_guard<std::mutex> lk(mtp_mu_); options_.set_mtp_speculative(r); }
    void set_mtp_lut_step_penalty(float p) { std::lock_guard<std::mutex> lk(mtp_mu_); options_.mtp_lut_step_penalty = p; }
    void set_mtp_ema_decay(float d) { std::lock_guard<std::mutex> lk(mtp_mu_); options_.mtp_ema_decay = d; }

    struct HwLatencyReport {
        // Verify rows seen: T = k + 1 for k drafts, and a full mtp-draft=15 chain verifies 16 rows. 25 matches the
        // backend's max_verify_rows (kMaxLogits = 24) so the histogram never drops a real run.
        static constexpr int kRows = 25;
        double verify_ms[kRows]{};
        uint64_t verify_counts[kRows]{};
        double draft_ms = 0.0;
        uint64_t draft_count = 0;
    };
    HwLatencyReport hw_latency_report() const;
    void reset_hw_latency_stats();
    // The GpuFatalError that stopped the engine (empty: none); submit refuses every request after it.
    std::string fatal_error() const;
    const std::string &degraded() const { return options_.degraded; }

private:
    struct Job {
        GenerationRequest req;
        std::shared_ptr<GenerationSink> sink;
        double enqueued;
        std::string slot_why;  // why dispatch picked its slot (the debug "slot" line; several slots only)
        // Set right before on_done is called (run()'s finish, or the worker's last-line guard): the guard
        // delivers the error result only when no delivery has happened, so a request gets it exactly once.
        bool result_sent = false;
        std::string finish_reason;  // set by deliver() so release_slot knows whether to reset heat
    };
    // One conversation slot: its backend view (the backend itself with one slot, else a SeqBackend), the tokens its
    // state holds, its worker and the request it was given.
    struct Slot {
        int index = 0;
        LmBackend *be = nullptr;
        std::unique_ptr<SeqBackend> proxy;  // several slots only
        std::vector<int32_t> seq;           // the tokens in the slot's state (seq.size() == be->pos())
        std::thread thread;
        std::unique_ptr<Job> job;     // assigned, not started; under mu_
        bool busy = false;            // a request assigned or running; under mu_
        int64_t running_id = 0;       // under mu_
        std::vector<int32_t> running_key;  // the running request's prompt (its cache key); empty when idle; under mu_
        double last_used = 0;         // when it was last assigned or became idle (steady clock, s); under mu_
        double heat = 1.0;            // exponentially decayed session continuation frequency; under mu_
        int64_t turn_pos = -1;        // its turn snapshot's position after its last request (-1: none); under mu_
        int64_t user_pos = -1;        // its user-turn snapshot's position, fresh and validated (-1: none); under mu_
        bool exporting = false;       // the response went out, the post-turn cache export still runs (the slot is
                                      // busy): a prompt rewriting the last user message waits for it; under mu_
        std::string fatal_pending;    // set by run()'s handler (the slot's thread only)
        bool needs_reset = false;     // the worker's guard saw an error escape the request path: reset before the
                                      // next job (the slot's thread only) - an unclean state must not carry over
        bool evict_requested = false; // another slot needs KV pages from the pool; under mu_
        bool in_turn = false;         // currently executing a turn (post-queue prefill + decode); under mu_
        bool in_prefill = false;      // currently in prefill phase (begin_turn -> begin_decode/end_turn); under mu_
        bool in_decode = false;       // currently inside decode loop; under mu_
        std::vector<PeerOverlap> peers;  // peers that overlapped with current turn; under mu_
        double turn_start = 0;        // steady clock when current turn started; under mu_
        double decode_start = 0;      // steady clock when current decode started; under mu_
        int64_t turn_requests = 0;    // under mu_
        double turn_seconds = 0, last_turn_seconds = 0, last_turn_tps = 0;    // under mu_
        double prefill_seconds = 0, decode_seconds = 0;                       // under mu_
        double ttft_seconds = 0, last_ttft_seconds = 0, queue_seconds = 0, cache_load_seconds = 0;  // under mu_
        int64_t prefill_tokens = 0, decode_tokens = 0, verify_steps = 0;      // under mu_
        double last_prefill_tps = 0, last_decode_tps = 0;                     // under mu_
        int64_t mtp_drafted = 0, mtp_accepted = 0;                            // under mu_
        double last_step_t = 0;       // steady clock at the last decode-step tick (the 60 s ring); under mu_
        SuffixIndex suffix;           // seq's suffix drafting index (the slot's thread only)
        SuffixIndex suffix_lookup;    // stripped-line-number tool_response index (slot's thread only)
        SuffixAcceptance suffix_acc;  // its drafts' acceptance (the slot's thread only)
        HeadRate suffix_head_rate[SuffixAcceptance::kRegimes]{};  // persistent per-regime head rate (slot's thread only)
    };
    void worker(Slot &sl);
    void run(Job &job, Slot &sl);
    void begin_turn(Slot &sl, double t);
    void end_turn(Slot &sl, double t, std::vector<PeerOverlap> *peers_out = nullptr);
    void begin_decode(Slot &sl, double t);
    void end_decode(Slot &sl, double t);
    std::vector<PeerOverlap> snapshot_active_peers(const Slot &sl) const;
    // The 60-second ring (all under mu_): rotate clears the bins the clock passed; wall_fold folds
    // [wall_flush_t_, t] into the bins' wall_* with the current active counts (call before changing them);
    // win_step ticks a decode step (its dt, tokens, verify forwards into the current bin); win_finish lands a
    // finished request (its ttft, turn duration, the turn_s backfill for the prefill part, the forwards after
    // the last tick).
    void win_rotate(double t) const;   // touches only the mutable ring
    void wall_fold(double t) const;    // touches only the mutable ring
    void win_step(Slot &sl, double t, int64_t tokens, int64_t steps);
    void win_finish(double t, double ttft_s, double turn_dur_s, double decode_dur_s, int64_t steps, bool has_ttft);
    // Marks the job's result sent and delivers it, logging (never propagating) a throwing sink (GenerationSink's
    // no-throw contract). The one path to on_done outside run()'s finish.
    static void deliver(Job &job, const GenerationResult &r);
    void dispatch_locked();  // queued requests to idle slots (FIFO; continued conversation, else empty, else LRU)
    // Sets the backend up to prefill from the returned position: the longest reusable prefix among the live state,
    // the two snapshot slots and the prompt cache (restoring / importing / resetting as needed). src: where the
    // state came from (ResumeSource) - the live session, a VRAM snapshot, a prompt cache tier, or nothing.
    int64_t resume_point(Slot &sl, const std::vector<int32_t> &prompt, int64_t lcp, int &src, bool allow_shared = true);
    bool ensure_kv_pages_for(Slot &sl, int64_t target_tokens, bool replace_slot = false);
    // Logs where the prompt left the state it shared the most with (the live session before resume_point, or a
    // prompt cache entry) when that cost >= kResumeLossReportTokens of prefill (serve/resume_loss.hpp).
    // Writes the finished request's tokens and MTP steps to options_.capture_dir (serve/capture.hpp); logs, never
    // throws.
    void capture(Slot &sl, const GenerationRequest &req, const std::vector<CaptureStep> &steps, const std::string &reason);
    void report_resume_loss(const std::vector<int32_t> &prompt, int64_t start, int64_t live_common, int64_t live_n,
                            int64_t id);
    bool save_state(Slot &sl, const int32_t *tokens, int slot, int64_t n, PromptCache::Kind kind, const char *what,
                    bool one_shot, int64_t req_id);

    LmBackend &be_;
    const Tokenizer &tok_;
    Options options_;
    PromptCache *cache_;
    const int64_t capacity_;
    const int32_t im_start_, im_end_, eot_;
    const int32_t think_start_;  // [THINK] on Tekken (-1 otherwise)
    const int32_t think_end_;    // </think>
    const TokenMasker masker_;  // structured output's token masks over the logits row (built once, ~35 ms)
    const std::vector<int32_t> thinking_stop_;  // kThinkingStop, tokenized
    const std::vector<int32_t> nudge_[2];       // kThinkNudge1 / 2, tokenized
    const std::vector<int32_t> nudge_nl_[2];    // "\n\n" + kThinkNudge1 / 2, when boundary_wait fires off a newline
    const std::vector<int32_t> think_close_;    // kThinkCloseBeforeCall, tokenized
    const int32_t call_begin_;                  // <tool_call>
    std::vector<uint8_t> ends_line_;            // [token]: its bytes end in a newline (suffix drafting's line cursor)
    std::unique_ptr<GpuArbiter> arbiter_;  // several slots only
    std::vector<std::unique_ptr<Slot>> slots_;
    mutable std::mutex mu_;
    mutable std::mutex mtp_mu_;
    OnlineMtpLut mtp_lut_;
    OnlineMtpLut mtp_lut_leviathan_{OnlineMtpLut::PriorMode::Leviathan};
    OnlineMtpLut dflash2_lut_{OnlineMtpLut::PriorMode::Argmax};
    OnlineDraftTempTuner draft_temp_tuner_;
    std::condition_variable cv_;
    std::deque<Job> queue_;
    bool stop_ = false;
    std::string fatal_;  // the GpuFatalError's text once one was thrown; under mu_
    EngineStats stats_;
    int64_t active_turns_ = 0, active_decodes_ = 0;
    int64_t active_prefills_ = 0;  // slots in a turn but not decoding (turns - decodes); under mu_
    double turn_busy_since_ = 0, decode_busy_since_ = 0, prefill_busy_since_ = 0;
    // The 60-second ring: bins indexed by second % 60 (WinBin matches EngineStats' win_* aggregates). Lazily
    // rotated: a fold or a read clears the bins the clock passed since the last one. mutable: stats() const folds.
    struct WinBin {
        double decode_s = 0, turn_s = 0, wall_decode_s = 0, wall_turn_s = 0, tokens = 0, ttft_s = 0, turn_dur_s = 0,
               verify_steps = 0;
        int64_t reqs = 0;
    };
    mutable WinBin win_bins_[60] = {};
    mutable int64_t win_sec_ = -1;  // the second of the last rotation; under mu_
    mutable double wall_flush_t_ = 0;  // the wall intervals are folded up to here; under mu_
    double idle_since_ = 0;  // when the last request finished (steady clock, s); under mu_
    int64_t held_logged_ = 0;  // the request whose wait for its conversation's busy slot was logged; under mu_
};

}  // namespace faf
