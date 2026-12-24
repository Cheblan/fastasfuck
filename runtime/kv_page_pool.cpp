#include "runtime/kv_page_pool.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "common/log.hpp"
#include "kernels/copy_pieces.hpp"

#include <algorithm>
#include <cstring>

namespace faf::runtime {

namespace {

constexpr size_t kPageAlign = 256;
// A workgroup moves one piece of at most kMaxPiece bytes. The smallest usual one is a page's row of block keys, 1 KiB:
// the piece list has room for a window full of those.
constexpr size_t kMaxPiece = 16 << 10, kSmallPiece = 1 << 10;

size_t align_up(size_t v, size_t a = kPageAlign) { return (v + a - 1) / a * a; }

size_t act_elem_bytes(kernels::Act act) {
    FAF_CHECK(act == kernels::Act::BF16 || act == kernels::Act::F32, "KvPagePool: unsupported activation dtype ",
                (int)act);
    return act == kernels::Act::F32 ? 4 : 2;
}

struct PoolLayout {
    std::vector<size_t> attn_kv_off;
    std::vector<size_t> attn_k_off;
    std::vector<size_t> attn_v_off;
    std::vector<size_t> attn_bk_off;
    size_t mtp_k_off = 0;
    size_t mtp_v_off = 0;
    size_t mtp_bk_off = 0;
    size_t page_bytes = 0;
};

PoolLayout compute_layout(const KvPoolSpec &spec) {
    FAF_CHECK(spec.n_attn_layers >= 1, "KvPagePool: n_attn_layers = ", spec.n_attn_layers, ", expected >= 1");
    FAF_CHECK(spec.W >= 1 && spec.W % kernels::kKv8Block == 0, "KvPagePool: W = ", spec.W,
                ", expected a positive multiple of ", kernels::kKv8Block);
    if (spec.has_qsa) {
        FAF_CHECK(spec.qsa_d >= 8 && spec.qsa_d % 8 == 0, "KvPagePool: qsa_d = ", spec.qsa_d,
                    ", expected a multiple of 8");
        FAF_CHECK(spec.qsa_keys_per_page >= 1, "KvPagePool: qsa_keys_per_page = ", spec.qsa_keys_per_page,
                    ", expected >= 1");
    }
    if (spec.has_mtp) {
        FAF_CHECK(spec.mtp_W >= 1 && spec.mtp_W % kernels::kKv8Block == 0, "KvPagePool: mtp_W = ", spec.mtp_W,
                    ", expected a positive multiple of ", kernels::kKv8Block);
        if (spec.mtp_has_qsa) {
            FAF_CHECK(spec.mtp_qsa_d >= 8 && spec.mtp_qsa_d % 8 == 0, "KvPagePool: mtp_qsa_d = ", spec.mtp_qsa_d,
                        ", expected a multiple of 8");
            FAF_CHECK(spec.qsa_keys_per_page >= 1, "KvPagePool: qsa_keys_per_page = ", spec.qsa_keys_per_page,
                        ", expected >= 1");
        }
    }

    const size_t e = act_elem_bytes(spec.act);
    PoolLayout L;
    size_t cur = 0;

    if (spec.kv_q8) {
        L.attn_kv_off.resize((size_t)spec.n_attn_layers);
        const size_t kv8_sz = kernels::kv8_bytes(kKvPageSize, spec.W);
        for (int i = 0; i < spec.n_attn_layers; ++i) {
            cur = align_up(cur);
            L.attn_kv_off[(size_t)i] = cur;
            cur += kv8_sz;
        }
    } else {
        L.attn_k_off.resize((size_t)spec.n_attn_layers);
        L.attn_v_off.resize((size_t)spec.n_attn_layers);
        const size_t kv_sz = (size_t)kKvPageSize * (size_t)spec.W * e;
        for (int i = 0; i < spec.n_attn_layers; ++i) {
            cur = align_up(cur);
            L.attn_k_off[(size_t)i] = cur;
            cur += kv_sz;
            cur = align_up(cur);
            L.attn_v_off[(size_t)i] = cur;
            cur += kv_sz;
        }
    }

    if (spec.has_qsa) {
        L.attn_bk_off.resize((size_t)spec.n_attn_layers);
        const size_t bk_sz = (size_t)spec.qsa_keys_per_page * (size_t)spec.qsa_d * e;
        for (int i = 0; i < spec.n_attn_layers; ++i) {
            cur = align_up(cur);
            L.attn_bk_off[(size_t)i] = cur;
            cur += bk_sz;
        }
    }

    if (spec.has_mtp) {
        const size_t mtp_kv_sz = (size_t)kKvPageSize * (size_t)spec.mtp_W * e;
        cur = align_up(cur);
        L.mtp_k_off = cur;
        cur += mtp_kv_sz;
        cur = align_up(cur);
        L.mtp_v_off = cur;
        cur += mtp_kv_sz;
        if (spec.mtp_has_qsa) {
            const size_t mtp_bk_sz = (size_t)spec.qsa_keys_per_page * (size_t)spec.mtp_qsa_d * e;
            cur = align_up(cur);
            L.mtp_bk_off = cur;
            cur += mtp_bk_sz;
        }
    }

    L.page_bytes = align_up(cur);
    return L;
}

}  // namespace

size_t KvPagePool::bytes_per_page(const KvPoolSpec &spec) { return compute_layout(spec).page_bytes; }

KvPagePool::KvPagePool(const KvPoolSpec &spec, int64_t pool_capacity_tokens, bool precommit, size_t staging_bytes)
    : spec_(spec) {
    FAF_CHECK(pool_capacity_tokens >= kKvPageSize, "KvPagePool: pool_capacity_tokens = ", pool_capacity_tokens,
                ", expected >= ", kKvPageSize);
    PoolLayout L = compute_layout(spec_);
    attn_kv_off_ = std::move(L.attn_kv_off);
    attn_k_off_ = std::move(L.attn_k_off);
    attn_v_off_ = std::move(L.attn_v_off);
    attn_bk_off_ = std::move(L.attn_bk_off);
    mtp_k_off_ = L.mtp_k_off;
    mtp_v_off_ = L.mtp_v_off;
    mtp_bk_off_ = L.mtp_bk_off;
    page_bytes_ = L.page_bytes;

    total_pages_ = (pool_capacity_tokens + kKvPageSize - 1) / kKvPageSize;
    FAF_CHECK(total_pages_ <= INT32_MAX, "KvPagePool: total_pages ", total_pages_, " exceeds int32");

    const size_t bytes = (size_t)total_pages_ * page_bytes_;
    slab_ = DeviceBuffer<uint8_t>(bytes, "kv_page_pool");
    if (precommit && bytes > 0) {
        FAF_HIP_CHECK(hipMemset(slab_.get(), 0, bytes), "KvPagePool: precommit");
    }
    // Allocated (and precommitted) here, so that no save or restore can run out of memory halfway.
    if (staging_bytes > 0) {
        FAF_CHECK(staging_bytes % kSmallPiece == 0, "KvPagePool: ", staging_bytes,
                    " bytes of staging, expected a multiple of ", kSmallPiece);
        const size_t list_bytes = staging_bytes / kSmallPiece * sizeof(kernels::CopyPiece);
        try {
            for (Staging *s : {&export_, &import_}) {
                s->pieces = PinnedHostBuffer(list_bytes, "kv copy pieces");
                DeviceBuffer<uint8_t> window(staging_bytes, "kv copy staging");
                if (precommit)
                    FAF_HIP_CHECK(hipMemset(window.get(), 0, staging_bytes), "KvPagePool: precommit staging");
                s->window = std::move(window);
            }
        } catch (const std::exception &e) {
            slog(LogLevel::Warning, "kv pool: no staging for the prompt cache's copies, they go piece by piece: %s",
                 e.what());
        }
    }

    refcount_.assign((size_t)total_pages_, 0);
    lru_prev_.assign((size_t)total_pages_, -1);
    lru_next_.assign((size_t)total_pages_, -1);
    in_lru_.assign((size_t)total_pages_, 0);
    chain_hash_.assign((size_t)total_pages_, 0);
    parent_hash_.assign((size_t)total_pages_, 0);
    page_index_.assign((size_t)total_pages_, -1);
    page_tokens_.resize((size_t)total_pages_);
    for (int64_t i = 0; i < total_pages_; ++i) {
        lru_push_back_locked((int32_t)i);
    }
}

void KvPagePool::lru_push_back_locked(int32_t pid) {
    if (in_lru_[(size_t)pid]) return;
    lru_prev_[(size_t)pid] = lru_tail_;
    lru_next_[(size_t)pid] = -1;
    if (lru_tail_ >= 0) lru_next_[(size_t)lru_tail_] = pid;
    else lru_head_ = pid;
    lru_tail_ = pid;
    in_lru_[(size_t)pid] = 1;
    ++lru_size_;
}

void KvPagePool::lru_remove_locked(int32_t pid) {
    if (!in_lru_[(size_t)pid]) return;
    const int32_t p = lru_prev_[(size_t)pid];
    const int32_t n = lru_next_[(size_t)pid];
    if (p >= 0) lru_next_[(size_t)p] = n;
    else lru_head_ = n;
    if (n >= 0) lru_prev_[(size_t)n] = p;
    else lru_tail_ = p;
    lru_prev_[(size_t)pid] = -1;
    lru_next_[(size_t)pid] = -1;
    in_lru_[(size_t)pid] = 0;
    --lru_size_;
}

int32_t KvPagePool::lru_pop_front_locked() {
    const int32_t pid = lru_head_;
    FAF_CHECK(pid >= 0, "KvPagePool::lru_pop_front_locked: empty");
    lru_remove_locked(pid);
    return pid;
}

void KvPagePool::invalidate_page_locked(int32_t pid) {
    const uint64_t h = chain_hash_[(size_t)pid];
    if (h != 0) {
        auto it = prefix_map_.find(h);
        if (it != prefix_map_.end()) {
            auto &v = it->second;
            v.erase(std::remove(v.begin(), v.end(), pid), v.end());
            if (v.empty()) prefix_map_.erase(it);
        }
        chain_hash_[(size_t)pid] = 0;
        parent_hash_[(size_t)pid] = 0;
        page_index_[(size_t)pid] = -1;
        page_tokens_[(size_t)pid].clear();
    }
}

int32_t KvPagePool::find_page_locked(uint64_t h, int32_t page_idx, const int32_t *tokens) const {
    auto it = prefix_map_.find(h);
    if (it == prefix_map_.end()) return -1;
    for (int32_t pid : it->second) {
        if (page_index_[(size_t)pid] != page_idx) continue;
        const auto &pt = page_tokens_[(size_t)pid];
        if (pt.size() == (size_t)kKvPageSize &&
            std::memcmp(pt.data(), tokens, (size_t)kKvPageSize * sizeof(int32_t)) == 0) {
            return pid;
        }
    }
    return -1;
}

int64_t KvPagePool::free_pages() const {
    std::lock_guard<std::mutex> lk(mu_);
    return lru_size_;
}

int64_t KvPagePool::cached_pages() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    for (int32_t pid = lru_head_; pid >= 0; pid = lru_next_[(size_t)pid]) {
        if (chain_hash_[(size_t)pid] != 0) ++n;
    }
    return n;
}

bool KvPagePool::ensure_pages(std::vector<int32_t> &block_table, int64_t tokens) {
    if (tokens <= 0) return true;
    const int64_t need = (tokens + kKvPageSize - 1) / kKvPageSize;
    if ((int64_t)block_table.size() >= need) return true;
    const int64_t add = need - (int64_t)block_table.size();

    std::lock_guard<std::mutex> lk(mu_);
    if (lru_size_ < add) return false;
    block_table.reserve((size_t)need);
    for (int64_t i = 0; i < add; ++i) {
        const int32_t pid = lru_pop_front_locked();
        FAF_CHECK(refcount_[(size_t)pid] == 0, "KvPagePool::ensure_pages: free page ", pid, " has refcount ",
                    refcount_[(size_t)pid]);
        invalidate_page_locked(pid);
        refcount_[(size_t)pid] = 1;
        block_table.push_back(pid);
    }
    return true;
}

void KvPagePool::truncate_pages(std::vector<int32_t> &block_table, int64_t keep_tokens) {
    const int64_t keep = keep_tokens <= 0 ? 0 : (keep_tokens + kKvPageSize - 1) / kKvPageSize;
    if ((int64_t)block_table.size() <= keep) return;

    std::lock_guard<std::mutex> lk(mu_);
    while ((int64_t)block_table.size() > keep) {
        const int32_t pid = block_table.back();
        block_table.pop_back();
        FAF_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::truncate_pages: invalid pid ", pid);
        FAF_CHECK(refcount_[(size_t)pid] > 0, "KvPagePool::truncate_pages: pid ", pid, " already has refcount 0");
        if (--refcount_[(size_t)pid] == 0) {
            lru_push_back_locked(pid);
        }
    }
}

void KvPagePool::retain_page(int32_t pid) {
    std::lock_guard<std::mutex> lk(mu_);
    FAF_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::retain_page: invalid pid ", pid);
    FAF_CHECK(refcount_[(size_t)pid] > 0, "KvPagePool::retain_page: cannot retain free pid ", pid);
    ++refcount_[(size_t)pid];
}

void KvPagePool::release_page(int32_t pid) {
    std::lock_guard<std::mutex> lk(mu_);
    FAF_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::release_page: invalid pid ", pid);
    FAF_CHECK(refcount_[(size_t)pid] > 0, "KvPagePool::release_page: pid ", pid, " already has refcount 0");
    if (--refcount_[(size_t)pid] == 0) {
        lru_push_back_locked(pid);
    }
}

int32_t KvPagePool::refcount(int32_t pid) const {
    std::lock_guard<std::mutex> lk(mu_);
    FAF_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::refcount: invalid pid ", pid);
    return refcount_[(size_t)pid];
}

int64_t KvPagePool::count_private_pages(const std::vector<int32_t> &block_table) const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    for (int32_t pid : block_table) {
        if (pid >= 0 && pid < total_pages_ && refcount_[(size_t)pid] == 1) ++n;
    }
    return n;
}

uint64_t KvPagePool::hash_page(uint64_t prev_hash, const int32_t *tokens) {
    uint64_t h = prev_hash != 0 ? prev_hash : 0x9e3779b97f4a7c15ULL;
    for (int64_t i = 0; i < kKvPageSize; ++i) {
        uint64_t x = (uint64_t)(uint32_t)tokens[i] + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        h ^= x + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2);
    }
    return h == 0 ? 1 : h;
}

uint64_t KvPagePool::publish_pages(const std::vector<int32_t> &block_table, const int32_t *tokens,
                                   int64_t n_complete_pages) {
    if (n_complete_pages <= 0) return 0;
    FAF_CHECK((int64_t)block_table.size() >= n_complete_pages, "KvPagePool::publish_pages: block_table size ",
                block_table.size(), " < ", n_complete_pages);
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t h = 0;
    for (int64_t k = 0; k < n_complete_pages; ++k) {
        const int32_t *ptok = tokens + k * kKvPageSize;
        const int32_t pid = block_table[(size_t)k];
        // Each aligned prefill chunk republishes earlier pages. Reuse the result only for identical hash inputs.
        const auto &saved = page_tokens_[(size_t)pid];
        if (chain_hash_[(size_t)pid] != 0 && page_index_[(size_t)pid] == (int32_t)k &&
            parent_hash_[(size_t)pid] == h && saved.size() == (size_t)kKvPageSize &&
            std::memcmp(saved.data(), ptok, (size_t)kKvPageSize * sizeof(int32_t)) == 0) {
            h = chain_hash_[(size_t)pid];
            continue;
        }
        const uint64_t parent = h;
        h = hash_page(parent, ptok);
        if (chain_hash_[(size_t)pid] == h && page_index_[(size_t)pid] == (int32_t)k) continue;
        if (find_page_locked(h, (int32_t)k, ptok) >= 0) continue;
        invalidate_page_locked(pid);
        chain_hash_[(size_t)pid] = h;
        parent_hash_[(size_t)pid] = parent;
        page_index_[(size_t)pid] = (int32_t)k;
        page_tokens_[(size_t)pid].assign(ptok, ptok + kKvPageSize);
        prefix_map_[h].push_back(pid);
    }
    return h;
}

void KvPagePool::probe_prefix(const int32_t *tokens, int64_t n_tokens,
                              std::vector<uint64_t> &out_chain_hashes) const {
    out_chain_hashes.clear();
    const int64_t n_pages = n_tokens / kKvPageSize;
    if (n_pages <= 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t h = 0;
    for (int64_t k = 0; k < n_pages; ++k) {
        const int32_t *ptok = tokens + k * kKvPageSize;
        h = hash_page(h, ptok);
        if (find_page_locked(h, (int32_t)k, ptok) < 0) break;
        out_chain_hashes.push_back(h);
    }
}

bool KvPagePool::acquire_shared_prefix(const int32_t *tokens, int64_t n_pages, std::vector<int32_t> &out_pids) {
    out_pids.clear();
    if (n_pages <= 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    out_pids.reserve((size_t)n_pages);
    uint64_t h = 0;
    for (int64_t k = 0; k < n_pages; ++k) {
        const int32_t *ptok = tokens + k * kKvPageSize;
        h = hash_page(h, ptok);
        const int32_t pid = find_page_locked(h, (int32_t)k, ptok);
        if (pid < 0) {
            for (int32_t p : out_pids) {
                if (--refcount_[(size_t)p] == 0) lru_push_back_locked(p);
            }
            out_pids.clear();
            return false;
        }
        if (refcount_[(size_t)pid] == 0) lru_remove_locked(pid);
        ++refcount_[(size_t)pid];
        out_pids.push_back(pid);
    }
    return true;
}

bool KvPagePool::ensure_private_page(std::vector<int32_t> &block_table, size_t page_idx, hipStream_t stream,
                                     bool *replaced) {
    if (replaced) *replaced = false;
    FAF_CHECK(page_idx < block_table.size(), "KvPagePool::ensure_private_page: page_idx ", page_idx,
                " >= size ", block_table.size());
    int32_t old_pid = -1;
    int32_t new_pid = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        old_pid = block_table[page_idx];
        if (refcount_[(size_t)old_pid] == 1) {
            // The caller is about to overwrite positions inside this page; unindex it so no future
            // prefix lookup can match stale tokens on mutated KV data.
            invalidate_page_locked(old_pid);
            return true;
        }
        if (lru_size_ == 0) return false;
        new_pid = lru_pop_front_locked();
        invalidate_page_locked(new_pid);
        refcount_[(size_t)new_pid] = 1;
        block_table[page_idx] = new_pid;
    }
    FAF_HIP_CHECK(hipMemcpyAsync(slab_.get() + (size_t)new_pid * page_bytes_,
                                   slab_.get() + (size_t)old_pid * page_bytes_, page_bytes_,
                                   hipMemcpyDeviceToDevice, stream),
                    "KvPagePool::ensure_private_page: D2D copy");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "KvPagePool::ensure_private_page: sync");
    release_page(old_pid);
    if (replaced) *replaced = true;
    return true;
}

void KvPagePool::sync_block_table(const std::vector<int32_t> &host, DeviceBuffer<int32_t> &dev, size_t &synced_pages,
                                  hipStream_t stream) {
    if (synced_pages >= host.size()) {
        synced_pages = host.size();
        return;
    }
    FAF_CHECK(dev.size() >= host.size(), "KvPagePool::sync_block_table: device table has ", dev.size(),
                " entries, need ", host.size());
    const size_t n = host.size() - synced_pages;
    FAF_HIP_CHECK(hipMemcpyAsync(dev.get() + synced_pages, host.data() + synced_pages, n * sizeof(int32_t),
                                   hipMemcpyHostToDevice, stream),
                    "KvPagePool::sync_block_table");
    synced_pages = host.size();
}

namespace {
void copy_chunk(uint8_t *host, uint8_t *dev, size_t bytes, bool to_host, hipStream_t stream, const char *what) {
    if (!bytes) return;
    if (to_host) {
        FAF_HIP_CHECK(hipMemcpyAsync(host, dev, bytes, hipMemcpyDeviceToHost, stream), "KvPagePool export: ", what);
    } else {
        FAF_HIP_CHECK(hipMemcpyAsync(dev, host, bytes, hipMemcpyHostToDevice, stream), "KvPagePool import: ", what);
    }
}
}  // namespace

void KvPagePool::copy_spans(const std::vector<Span> &spans, uint8_t *&cur, bool to_host, hipStream_t stream) const {
    Staging &st = to_host ? export_ : import_;
    if (spans.size() < 2 || st.window.size() == 0) {
        for (const Span &s : spans) {
            copy_chunk(cur, s.dev, s.bytes, to_host, stream, s.what);
            cur += s.bytes;
        }
        return;
    }
    std::lock_guard<std::mutex> lock(st.mu);
    auto *const pieces = static_cast<kernels::CopyPiece *>(st.pieces.get());
    const int64_t max_pieces = (int64_t)(st.pieces.size() / sizeof(kernels::CopyPiece));
    int64_t n = 0;
    size_t used = 0;  // of the window
    const auto flush = [&] {
        if (to_host) kernels::copy_pieces(pieces, n, st.window.get(), true, stream);
        copy_chunk(cur, st.window.get(), used, to_host, stream, spans.front().what);
        if (!to_host) kernels::copy_pieces(pieces, n, st.window.get(), false, stream);
        // The launch reads the pinned list when it runs: the next window's pieces may replace it only after that.
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "KvPagePool: ", spans.front().what);
        cur += used;
        n = 0, used = 0;
    };
    try {
        for (Span s : spans) {
            FAF_CHECK(((uintptr_t)s.dev | s.bytes) % 16 == 0, "KvPagePool: ", s.what, ": ", s.bytes, " bytes at ",
                        (const void *)s.dev, " are not in units of 16");
            while (s.bytes > 0) {
                if (used == st.window.size() || n == max_pieces) flush();
                const size_t len = std::min({s.bytes, kMaxPiece, st.window.size() - used});
                pieces[n++] = {s.dev, (uint32_t)used, (uint32_t)len};
                s.dev += len, s.bytes -= len, used += len;
            }
        }
        flush();
    } catch (...) {
        (void)hipStreamSynchronize(stream);  // the next call may come on another stream
        throw;
    }
}

void KvPagePool::copy_kv8(const std::vector<int32_t> &bt, int attn_idx, uint8_t *&cur, int64_t n, int64_t from,
                          int64_t W, bool to_host, hipStream_t stream) const {
    constexpr int64_t G = kernels::kKv8Group;
    constexpr int64_t kGroupsPerPage = kKvPageSize / G;  // 8
    const int64_t ga = from / G, gb = n / G;
    if (gb <= ga) return;
    const size_t kc_off = 0;
    const size_t kp_off = (size_t)(kKvPageSize * W);
    const size_t vc_off = kp_off + (size_t)(kGroupsPerPage * W) * 4;
    const size_t vp_off = vc_off + (size_t)(kKvPageSize * W);
    const size_t nb = (size_t)(W / kernels::kKv8Block);
    uint8_t *base = attn_kv_base(attn_idx);
    std::vector<Span> spans;

    auto pass = [&](size_t sec_off, size_t bytes_per_group, const char *what) {
        int64_t g = ga;
        while (g < gb) {
            const int64_t p = g / kGroupsPerPage, gp = g % kGroupsPerPage;
            const int64_t cnt = std::min(gb - g, kGroupsPerPage - gp);
            FAF_CHECK(p >= 0 && (size_t)p < bt.size(), "KvPagePool::copy_kv8: page ", p, " out of bounds (",
                        bt.size(), ")");
            uint8_t *dev = base + (size_t)bt[(size_t)p] * page_bytes_ + sec_off + (size_t)gp * bytes_per_group;
            spans.push_back({dev, (size_t)cnt * bytes_per_group, what});
            g += cnt;
        }
    };
    pass(kc_off, (size_t)(G * W), "8-bit K codes");
    pass(kp_off, (size_t)W * 4, "8-bit K params");
    pass(vc_off, (size_t)(G * W), "8-bit V codes");
    pass(vp_off, (size_t)G * nb * 4, "8-bit V params");
    copy_spans(spans, cur, to_host, stream);
}

void KvPagePool::copy_plain_kv(const std::vector<int32_t> &bt, uint8_t *base, uint8_t *&cur, int64_t n, int64_t from,
                               size_t row_bytes, bool to_host, hipStream_t stream, const char *what) const {
    std::vector<Span> spans;
    int64_t r = from;
    while (r < n) {
        const int64_t p = r >> kKvPageShift, rp = r & kKvPageMask;
        const int64_t cnt = std::min(n - r, kKvPageSize - rp);
        FAF_CHECK(p >= 0 && (size_t)p < bt.size(), "KvPagePool::copy_plain_kv: page ", p, " out of bounds (",
                    bt.size(), ")");
        uint8_t *dev = base + (size_t)bt[(size_t)p] * page_bytes_ + (size_t)rp * row_bytes;
        spans.push_back({dev, (size_t)cnt * row_bytes, what});
        r += cnt;
    }
    copy_spans(spans, cur, to_host, stream);
}

void KvPagePool::copy_block_keys(const std::vector<int32_t> &bt, uint8_t *base, uint8_t *&cur, int64_t b0, int64_t b1,
                                 int64_t D, size_t e, bool to_host, hipStream_t stream) const {
    if (b1 <= b0) return;
    const int64_t chunks = D / 8;
    const size_t pitch = (size_t)(kKvPageQsaBlocks * 8) * e;
    std::vector<Span> spans;
    for (int64_t c = 0; c < chunks; ++c) {
        int64_t b = b0;
        while (b < b1) {
            const int64_t p = b / kKvPageQsaBlocks, bp = b % kKvPageQsaBlocks;
            const int64_t cnt = std::min(b1 - b, kKvPageQsaBlocks - bp);
            FAF_CHECK(p >= 0 && (size_t)p < bt.size(), "KvPagePool::copy_block_keys: page ", p, " out of bounds (",
                        bt.size(), ")");
            uint8_t *dev = base + (size_t)bt[(size_t)p] * page_bytes_ + (size_t)c * pitch + (size_t)(bp * 8) * e;
            spans.push_back({dev, (size_t)(cnt * 8) * e, "block keys"});
            b += cnt;
        }
    }
    copy_spans(spans, cur, to_host, stream);
}

}  // namespace faf::runtime
