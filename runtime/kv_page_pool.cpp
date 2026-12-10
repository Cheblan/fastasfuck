#include "runtime/kv_page_pool.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <algorithm>

namespace strix::runtime {

namespace {

constexpr size_t kPageAlign = 256;

size_t align_up(size_t v, size_t a = kPageAlign) { return (v + a - 1) / a * a; }

size_t act_elem_bytes(kernels::Act act) {
    STRIX_CHECK(act == kernels::Act::BF16 || act == kernels::Act::F32, "KvPagePool: unsupported activation dtype ",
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
    STRIX_CHECK(spec.n_attn_layers >= 1, "KvPagePool: n_attn_layers = ", spec.n_attn_layers, ", expected >= 1");
    STRIX_CHECK(spec.W >= 1 && spec.W % kernels::kKv8Block == 0, "KvPagePool: W = ", spec.W,
                ", expected a positive multiple of ", kernels::kKv8Block);
    if (spec.has_qsa) {
        STRIX_CHECK(spec.qsa_d >= 8 && spec.qsa_d % 8 == 0, "KvPagePool: qsa_d = ", spec.qsa_d,
                    ", expected a multiple of 8");
    }
    if (spec.has_mtp) {
        STRIX_CHECK(spec.mtp_W >= 1 && spec.mtp_W % kernels::kKv8Block == 0, "KvPagePool: mtp_W = ", spec.mtp_W,
                    ", expected a positive multiple of ", kernels::kKv8Block);
        if (spec.mtp_has_qsa) {
            STRIX_CHECK(spec.mtp_qsa_d >= 8 && spec.mtp_qsa_d % 8 == 0, "KvPagePool: mtp_qsa_d = ", spec.mtp_qsa_d,
                        ", expected a multiple of 8");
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
        const size_t bk_sz = (size_t)kKvPageQsaBlocks * (size_t)spec.qsa_d * e;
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
            const size_t mtp_bk_sz = (size_t)kKvPageQsaBlocks * (size_t)spec.mtp_qsa_d * e;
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

KvPagePool::KvPagePool(const KvPoolSpec &spec, int64_t pool_capacity_tokens, bool precommit) : spec_(spec) {
    STRIX_CHECK(pool_capacity_tokens >= kKvPageSize, "KvPagePool: pool_capacity_tokens = ", pool_capacity_tokens,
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
    STRIX_CHECK(total_pages_ <= INT32_MAX, "KvPagePool: total_pages ", total_pages_, " exceeds int32");

    const size_t bytes = (size_t)total_pages_ * page_bytes_;
    slab_ = DeviceBuffer<uint8_t>(bytes, "kv_page_pool");
    if (precommit && bytes > 0) {
        STRIX_HIP_CHECK(hipMemset(slab_.get(), 0, bytes), "KvPagePool: precommit");
    }

    refcount_.assign((size_t)total_pages_, 0);
    free_list_.resize((size_t)total_pages_);
    for (int64_t i = 0; i < total_pages_; ++i) {
        free_list_[(size_t)i] = (int32_t)(total_pages_ - 1 - i);
    }
}

int64_t KvPagePool::free_pages() const {
    std::lock_guard<std::mutex> lk(mu_);
    return (int64_t)free_list_.size();
}

int64_t KvPagePool::used_pages() const {
    std::lock_guard<std::mutex> lk(mu_);
    return total_pages_ - (int64_t)free_list_.size();
}

bool KvPagePool::ensure_pages(std::vector<int32_t> &block_table, int64_t tokens) {
    if (tokens <= 0) return true;
    const int64_t need = (tokens + kKvPageSize - 1) / kKvPageSize;
    if ((int64_t)block_table.size() >= need) return true;
    const size_t add = (size_t)(need - (int64_t)block_table.size());

    std::lock_guard<std::mutex> lk(mu_);
    if (free_list_.size() < add) return false;
    block_table.reserve((size_t)need);
    for (size_t i = 0; i < add; ++i) {
        const int32_t pid = free_list_.back();
        free_list_.pop_back();
        STRIX_CHECK(refcount_[(size_t)pid] == 0, "KvPagePool::ensure_pages: free page ", pid, " has refcount ",
                    refcount_[(size_t)pid]);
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
        STRIX_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::truncate_pages: invalid pid ", pid);
        STRIX_CHECK(refcount_[(size_t)pid] > 0, "KvPagePool::truncate_pages: pid ", pid, " already has refcount 0");
        if (--refcount_[(size_t)pid] == 0) {
            free_list_.push_back(pid);
        }
    }
}

void KvPagePool::retain_page(int32_t pid) {
    std::lock_guard<std::mutex> lk(mu_);
    STRIX_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::retain_page: invalid pid ", pid);
    STRIX_CHECK(refcount_[(size_t)pid] > 0, "KvPagePool::retain_page: cannot retain free pid ", pid);
    ++refcount_[(size_t)pid];
}

void KvPagePool::release_page(int32_t pid) {
    std::lock_guard<std::mutex> lk(mu_);
    STRIX_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::release_page: invalid pid ", pid);
    STRIX_CHECK(refcount_[(size_t)pid] > 0, "KvPagePool::release_page: pid ", pid, " already has refcount 0");
    if (--refcount_[(size_t)pid] == 0) {
        free_list_.push_back(pid);
    }
}

int32_t KvPagePool::refcount(int32_t pid) const {
    std::lock_guard<std::mutex> lk(mu_);
    STRIX_CHECK(pid >= 0 && pid < total_pages_, "KvPagePool::refcount: invalid pid ", pid);
    return refcount_[(size_t)pid];
}

void KvPagePool::sync_block_table(const std::vector<int32_t> &host, DeviceBuffer<int32_t> &dev, size_t &synced_pages,
                                  hipStream_t stream) {
    if (synced_pages >= host.size()) {
        synced_pages = host.size();
        return;
    }
    STRIX_CHECK(dev.size() >= host.size(), "KvPagePool::sync_block_table: device table has ", dev.size(),
                " entries, need ", host.size());
    const size_t n = host.size() - synced_pages;
    STRIX_HIP_CHECK(hipMemcpyAsync(dev.get() + synced_pages, host.data() + synced_pages, n * sizeof(int32_t),
                                   hipMemcpyHostToDevice, stream),
                    "KvPagePool::sync_block_table");
    synced_pages = host.size();
}

namespace {
void copy_chunk(uint8_t *host, uint8_t *dev, size_t bytes, bool to_host, hipStream_t stream, const char *what) {
    if (!bytes) return;
    if (to_host) {
        STRIX_HIP_CHECK(hipMemcpyAsync(host, dev, bytes, hipMemcpyDeviceToHost, stream), "KvPagePool export: ", what);
    } else {
        STRIX_HIP_CHECK(hipMemcpyAsync(dev, host, bytes, hipMemcpyHostToDevice, stream), "KvPagePool import: ", what);
    }
}
}  // namespace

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

    auto pass = [&](size_t sec_off, size_t bytes_per_group, const char *what) {
        int64_t g = ga;
        while (g < gb) {
            const int64_t p = g / kGroupsPerPage, gp = g % kGroupsPerPage;
            const int64_t cnt = std::min(gb - g, kGroupsPerPage - gp);
            STRIX_CHECK(p >= 0 && (size_t)p < bt.size(), "KvPagePool::copy_kv8: page ", p, " out of bounds (",
                        bt.size(), ")");
            uint8_t *dev = base + (size_t)bt[(size_t)p] * page_bytes_ + sec_off + (size_t)gp * bytes_per_group;
            const size_t len = (size_t)cnt * bytes_per_group;
            copy_chunk(cur, dev, len, to_host, stream, what);
            cur += len;
            g += cnt;
        }
    };
    pass(kc_off, (size_t)(G * W), "8-bit K codes");
    pass(kp_off, (size_t)W * 4, "8-bit K params");
    pass(vc_off, (size_t)(G * W), "8-bit V codes");
    pass(vp_off, (size_t)G * nb * 4, "8-bit V params");
}

void KvPagePool::copy_plain_kv(const std::vector<int32_t> &bt, uint8_t *base, uint8_t *&cur, int64_t n, int64_t from,
                               size_t row_bytes, bool to_host, hipStream_t stream, const char *what) const {
    int64_t r = from;
    while (r < n) {
        const int64_t p = r >> kKvPageShift, rp = r & kKvPageMask;
        const int64_t cnt = std::min(n - r, kKvPageSize - rp);
        STRIX_CHECK(p >= 0 && (size_t)p < bt.size(), "KvPagePool::copy_plain_kv: page ", p, " out of bounds (",
                    bt.size(), ")");
        uint8_t *dev = base + (size_t)bt[(size_t)p] * page_bytes_ + (size_t)rp * row_bytes;
        const size_t len = (size_t)cnt * row_bytes;
        copy_chunk(cur, dev, len, to_host, stream, what);
        cur += len;
        r += cnt;
    }
}

void KvPagePool::copy_block_keys(const std::vector<int32_t> &bt, uint8_t *base, uint8_t *&cur, int64_t b0, int64_t b1,
                                 int64_t D, size_t e, bool to_host, hipStream_t stream) const {
    if (b1 <= b0) return;
    const int64_t chunks = D / 8;
    const size_t pitch = (size_t)(kKvPageQsaBlocks * 8) * e;
    for (int64_t c = 0; c < chunks; ++c) {
        int64_t b = b0;
        while (b < b1) {
            const int64_t p = b / kKvPageQsaBlocks, bp = b % kKvPageQsaBlocks;
            const int64_t cnt = std::min(b1 - b, kKvPageQsaBlocks - bp);
            STRIX_CHECK(p >= 0 && (size_t)p < bt.size(), "KvPagePool::copy_block_keys: page ", p, " out of bounds (",
                        bt.size(), ")");
            uint8_t *dev = base + (size_t)bt[(size_t)p] * page_bytes_ + (size_t)c * pitch + (size_t)(bp * 8) * e;
            const size_t len = (size_t)(cnt * 8) * e;
            copy_chunk(cur, dev, len, to_host, stream, "block keys");
            cur += len;
            b += cnt;
        }
    }
}

}  // namespace strix::runtime
