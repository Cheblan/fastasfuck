#pragma once

#include "common/kv_pool_error.hpp"
#include "runtime/gdn_branch_cache.hpp"
#include "runtime/kv_page_pool.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace faf::runtime {

template <typename SeqState>
void kv_ensure_rows(KvPagePool &pool, SeqState &sq, int64_t end, hipStream_t stream, const char *who) {
    if (end <= 0) return;
    if (sq.pos > 0 && (sq.pos & kKvPageMask) != 0 && !sq.block_table.empty()) {
        const size_t cur_page = (size_t)(sq.pos >> kKvPageShift);
        if (cur_page < sq.block_table.size()) {
            bool replaced = false;
            if (!pool.ensure_private_page(sq.block_table, cur_page, stream, &replaced))
                throw KvPoolExhaustedError(std::string(who) + ": KV page pool exhausted on CoW page");
            if (replaced) sq.synced_pages = std::min(sq.synced_pages, cur_page);
        }
    }
    if (!pool.ensure_pages(sq.block_table, end)) {
        throw KvPoolExhaustedError(std::string(who) + ": KV page pool exhausted (needs pages for " +
                                   std::to_string(end) + " tokens, free " + std::to_string(pool.free_pages()) +
                                   " / " + std::to_string(pool.total_pages()) + ")");
    }
    sq.ensured_rows = std::max(sq.ensured_rows, end);
}

inline int64_t kv_probe_shared_prefix(const KvPagePool &pool, const GdnBranchCache &cache,
                                      const std::vector<int32_t> &tokens, int64_t max_tokens) {
    const int64_t lim = std::min<int64_t>((int64_t)tokens.size(), max_tokens);
    if (lim < kKvPageSize) return 0;
    std::vector<uint64_t> hashes;
    pool.probe_prefix(tokens.data(), lim, hashes);
    for (int64_t k = (int64_t)hashes.size(); k >= 1; --k) {
        if (cache.has(hashes[(size_t)(k - 1)], k * kKvPageSize)) return k * kKvPageSize;
    }
    return 0;
}

template <typename SeqState>
bool kv_tail_page_shared(const KvPagePool *pool, const SeqState &sq) {
    if (!pool || sq.pos <= 0 || (sq.pos & kKvPageMask) == 0) return false;
    const size_t cur_page = (size_t)(sq.pos >> kKvPageShift);
    if (cur_page >= sq.block_table.size()) return false;
    return pool->is_page_shared(sq.block_table[cur_page]);
}

template <typename SeqState>
bool kv_publish_shared_prefix(KvPagePool &pool, GdnBranchCache &cache, const SeqState &sq,
                              const std::vector<int32_t> &tokens, int64_t pos, hipStream_t stream, bool broken) {
    if (pos < kKvPageSize || (pos & kKvPageMask) != 0 || (int64_t)tokens.size() < pos) return false;
    if (broken || sq.pos != pos || sq.verify_pending || !sq.pending3.empty() || sq.history_ever_interleaved)
        return false;
    const int64_t n_pages = pos / kKvPageSize;
    if ((int64_t)sq.block_table.size() < n_pages) return false;
    const uint64_t h = pool.publish_pages(sq.block_table, tokens.data(), n_pages);
    if (h == 0) return false;
    if (!cache.has(h, pos)) cache.put(capture_seq_branch_state(sq, h, cache, stream));
    return true;
}

template <typename SeqState, typename ResetFn, typename ApplyFn>
bool kv_restore_shared_prefix(KvPagePool &pool, GdnBranchCache &cache, SeqState &sq,
                              const std::vector<int32_t> &tokens, int64_t n_pages, ResetFn &&reset_fn,
                              ApplyFn &&apply_fn) {
    if (n_pages <= 0) return false;
    const int64_t pos = n_pages * kKvPageSize;
    if ((int64_t)tokens.size() < pos) return false;
    uint64_t h = 0;
    for (int64_t k = 0; k < n_pages; ++k) h = KvPagePool::hash_page(h, tokens.data() + k * kKvPageSize);
    GdnBranchState bstate;
    if (!cache.get(h, pos, bstate)) return false;
    std::vector<int32_t> pids;
    if (!pool.acquire_shared_prefix(tokens.data(), n_pages, pids)) return false;
    reset_fn();
    sq.block_table = std::move(pids);
    sq.synced_pages = 0;
    sq.ensured_rows = pos;
    apply_fn(bstate);
    return true;
}

template <typename SeqState>
void kv_truncate_rows(KvPagePool &pool, SeqState &sq, int64_t keep) {
    pool.truncate_pages(sq.block_table, keep);
    sq.synced_pages = std::min(sq.synced_pages, sq.block_table.size());
}

}  // namespace faf::runtime
