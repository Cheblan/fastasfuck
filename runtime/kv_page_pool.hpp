#pragma once

// Static precommitted paged KV slab shared across all slots of a session.
//
// Each physical page `pid` holds `kKvPageSize` (256) sequence positions for all full-attention layers,
// QSA block keys (64 blocks of 4 tokens per page), and optional MTP attention K/V + block keys.
// `kKvPageSize = 256` divides both `kKv8Group = 32` and `kQsaBlock = 4` cleanly, so no KV8 group or
// QSA block ever crosses a page boundary.

#include "common/kv_pool_error.hpp"
#include "kernels/kv8.hpp"
#include "kernels/types.hpp"
#include "runtime/device_buffer.hpp"

#include "common/hip_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace faf::runtime {

struct KvPoolSpec {
    int n_attn_layers = 0;
    kernels::Act act = kernels::Act::BF16;
    bool kv_q8 = false;
    int64_t W = 0;            // Hk * D values per row
    bool has_qsa = false;
    int64_t qsa_d = 0;        // indexer head dim (multiple of 8)
    int64_t qsa_keys_per_page = kKvPageQsaBlocks;  // 64 for 4-tok blocks (qwen4), 256 for per-token (mistral5)
    bool has_mtp = false;
    int64_t mtp_W = 0;        // Hk * D for MTP layer
    bool mtp_has_qsa = false;
    int64_t mtp_qsa_d = 0;
};

class KvPagePool {
public:
    static constexpr size_t kStagingBytes = 16ull << 20;  // for each direction of the paged copies below

    // staging_bytes: 0 copies a saved state's rows piece by piece, as the pool does when it can't get the staging.
    KvPagePool(const KvPoolSpec &spec, int64_t pool_capacity_tokens, bool precommit = true,
               size_t staging_bytes = kStagingBytes);

    const KvPoolSpec &spec() const { return spec_; }
    size_t page_bytes() const { return page_bytes_; }
    int64_t total_pages() const { return total_pages_; }
    int64_t pool_capacity_tokens() const { return total_pages_ * kKvPageSize; }
    size_t total_bytes() const { return slab_.size(); }

    int64_t free_pages() const;

    // Ensures `block_table` has enough pages for `tokens` positions.
    // Returns false (leaving `block_table` unchanged) if the pool cannot satisfy the request.
    bool ensure_pages(std::vector<int32_t> &block_table, int64_t tokens);

    // Releases pages beyond `ceil(keep_tokens / kKvPageSize)` back to the pool.
    void truncate_pages(std::vector<int32_t> &block_table, int64_t keep_tokens);

    void release_all(std::vector<int32_t> &block_table) { truncate_pages(block_table, 0); }

    void retain_page(int32_t pid);
    void release_page(int32_t pid);
    int32_t refcount(int32_t pid) const;
    bool is_page_shared(int32_t pid) const { return refcount(pid) > 1; }
    int64_t count_private_pages(const std::vector<int32_t> &block_table) const;
    int64_t cached_pages() const;

    // Prefix sharing (complete pages only; pages are immutable while indexed).
    static uint64_t hash_page(uint64_t prev_hash, const int32_t *tokens);
    uint64_t publish_pages(const std::vector<int32_t> &block_table, const int32_t *tokens, int64_t n_complete_pages);
    void probe_prefix(const int32_t *tokens, int64_t n_tokens, std::vector<uint64_t> &out_chain_hashes) const;
    bool acquire_shared_prefix(const int32_t *tokens, int64_t n_pages, std::vector<int32_t> &out_pids);
    bool ensure_private_page(std::vector<int32_t> &block_table, size_t page_idx, hipStream_t stream,
                             bool *replaced = nullptr);

    // Base pointers for page 0 of each array; page `pid` is at `+ (int64_t)pid * page_bytes_`.
    uint8_t *slab_base() const { return slab_.get(); }
    uint8_t *attn_kv_base(int attn_idx) const { return slab_.get() + attn_kv_off_[(size_t)attn_idx]; }
    uint8_t *attn_k_base(int attn_idx) const { return slab_.get() + attn_k_off_[(size_t)attn_idx]; }
    uint8_t *attn_v_base(int attn_idx) const { return slab_.get() + attn_v_off_[(size_t)attn_idx]; }
    uint8_t *attn_bk_base(int attn_idx) const { return slab_.get() + attn_bk_off_[(size_t)attn_idx]; }
    uint8_t *mtp_k_base() const { return slab_.get() + mtp_k_off_; }
    uint8_t *mtp_v_base() const { return slab_.get() + mtp_v_off_; }
    uint8_t *mtp_bk_base() const { return slab_.get() + mtp_bk_off_; }

    size_t attn_kv_offset(int attn_idx) const { return attn_kv_off_[(size_t)attn_idx]; }
    size_t attn_k_offset(int attn_idx) const { return attn_k_off_[(size_t)attn_idx]; }
    size_t attn_v_offset(int attn_idx) const { return attn_v_off_[(size_t)attn_idx]; }
    size_t attn_bk_offset(int attn_idx) const { return attn_bk_off_[(size_t)attn_idx]; }
    size_t mtp_k_offset() const { return mtp_k_off_; }
    size_t mtp_v_offset() const { return mtp_v_off_; }
    size_t mtp_bk_offset() const { return mtp_bk_off_; }

    // Bytes per token across all pooled arrays (for memory_plan estimates).
    static size_t bytes_per_page(const KvPoolSpec &spec);

    // Copies host entries [synced_pages, host.size()) to the device table. synced_pages is the prefix the device
    // already holds: a truncate lowers it to the new size (truncate_rows), so only pages appended since cost a
    // copy - none per decode step or verify rollback, one per 256 tokens a slot grows.
    static void sync_block_table(const std::vector<int32_t> &host, DeviceBuffer<int32_t> &dev, size_t &synced_pages,
                                 hipStream_t stream);

    // Paged D2H / H2D copies preserving the flat host snapshot format. A page holds up to 16 separate pieces of such a
    // section, and every HIP copy to pageable memory waits for the GPU: a call gathers the pieces on the GPU and copies
    // whole windows (copy_spans). The caller synchronizes the stream at the end.
    void copy_kv8(const std::vector<int32_t> &bt, int attn_idx, uint8_t *&cur, int64_t n, int64_t from, int64_t W,
                  bool to_host, hipStream_t stream) const;
    void copy_plain_kv(const std::vector<int32_t> &bt, uint8_t *base, uint8_t *&cur, int64_t n, int64_t from,
                       size_t row_bytes, bool to_host, hipStream_t stream, const char *what) const;
    void copy_block_keys(const std::vector<int32_t> &bt, uint8_t *base, uint8_t *&cur, int64_t b0, int64_t b1,
                         int64_t D, size_t e, bool to_host, hipStream_t stream) const;

private:
    KvPoolSpec spec_;
    int64_t total_pages_ = 0;
    size_t page_bytes_ = 0;

    std::vector<size_t> attn_kv_off_;
    std::vector<size_t> attn_k_off_;
    std::vector<size_t> attn_v_off_;
    std::vector<size_t> attn_bk_off_;
    size_t mtp_k_off_ = 0;
    size_t mtp_v_off_ = 0;
    size_t mtp_bk_off_ = 0;

    DeviceBuffer<uint8_t> slab_;

    // Device pieces that follow each other in the host buffer.
    struct Span {
        uint8_t *dev;
        size_t bytes;
        const char *what;
    };
    // One per direction: an import holds the GPU turn and must not wait for another slot's export.
    struct Staging {
        std::mutex mu;
        DeviceBuffer<uint8_t> window;
        PinnedHostBuffer pieces;  // the window's CopyPiece list
    };
    mutable Staging export_, import_;
    void copy_spans(const std::vector<Span> &spans, uint8_t *&cur, bool to_host, hipStream_t stream) const;

    mutable std::mutex mu_;
    std::vector<int32_t> refcount_;

    // Intrusive O(1) LRU list of pages with refcount == 0 (head = oldest to evict, tail = most recently freed).
    int32_t lru_head_ = -1;
    int32_t lru_tail_ = -1;
    int64_t lru_size_ = 0;
    std::vector<int32_t> lru_prev_;
    std::vector<int32_t> lru_next_;
    std::vector<uint8_t> in_lru_;

    // Prefix hash index for completed pages (chain_hash == 0 means unindexed).
    std::vector<uint64_t> chain_hash_;
    std::vector<uint64_t> parent_hash_;  // hash input for each indexed page
    std::vector<int32_t> page_index_;
    std::vector<std::vector<int32_t>> page_tokens_;
    std::unordered_map<uint64_t, std::vector<int32_t>> prefix_map_;

    void lru_push_back_locked(int32_t pid);
    void lru_remove_locked(int32_t pid);
    int32_t lru_pop_front_locked();
    void invalidate_page_locked(int32_t pid);
    int32_t find_page_locked(uint64_t h, int32_t page_idx, const int32_t *tokens) const;
};

}  // namespace faf::runtime
