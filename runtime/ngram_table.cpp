#include "runtime/ngram_table.hpp"

#include "common/check.hpp"
#include "common/io.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace strix {

// Concurrent row reads (the SSD queue depth). 64 reads a cold gather ~1.25x faster than 32 (16,384 random rows 168 ->
// 134 ms, 65,536 rows 630 -> 494 ms); 128 and 256 gain nothing more.
constexpr size_t kReadThreads = 64;
size_t ngram_read_threads() { return kReadThreads; }

namespace {

// Persistent row readers for parallel_rows: starting a std::thread per read cost more than the read itself (a 16-row
// gather ~1 ms of thread start-up vs ~0.17 ms of SSD reads in parallel). A batch is n indices; the caller works on its
// own batch too and returns when every index is done. Concurrent batches (a gather and a prefetch) share the threads.
class ReadPool {
public:
    static ReadPool &get() {
        static ReadPool pool(kReadThreads);
        return pool;
    }
    ~ReadPool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread &t : threads_) t.join();
    }
    void run(size_t n, size_t max_helpers, const std::function<void(size_t)> &fn) {
        Batch b;
        b.fn = &fn, b.n = n, b.helpers_left = std::min(max_helpers, threads_.size());
        {
            std::lock_guard<std::mutex> lock(mu_);
            queue_.push_back(&b);
        }
        cv_.notify_all();
        work(b);  // the caller too
        std::unique_lock<std::mutex> lock(mu_);
        // Off the queue before it goes out of scope; then wait for helpers still inside it.
        queue_.erase(std::find(queue_.begin(), queue_.end(), &b));
        done_cv_.wait(lock, [&] { return b.active == 0; });
        if (b.err) std::rethrow_exception(b.err);
    }

private:
    struct Batch {
        const std::function<void(size_t)> *fn = nullptr;
        size_t n = 0, helpers_left = 0, active = 0;  // helpers_left / active under mu_
        std::atomic<size_t> next{0};
        std::exception_ptr err;  // under mu_
    };
    explicit ReadPool(size_t threads) {
        for (size_t k = 0; k < threads; ++k) threads_.emplace_back([this] { loop(); });
    }
    void work(Batch &b) {  // indices until none are left; the first failure is kept, the rest still run
        for (size_t u; (u = b.next.fetch_add(1)) < b.n;) {
            try {
                (*b.fn)(u);
            } catch (...) {
                std::lock_guard<std::mutex> lock(mu_);
                if (!b.err) b.err = std::current_exception();
            }
        }
    }
    void loop() {
        for (;;) {
            Batch *b = nullptr;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&] {
                    if (stop_) return true;
                    for (Batch *q : queue_)
                        if (q->helpers_left > 0 && q->next.load() < q->n) return true;
                    return false;
                });
                if (stop_) return;
                // `next` moves without the lock (the caller works on its own batch): the batch that woke this thread
                // may be used up by now - then wait again.
                for (Batch *q : queue_)
                    if (q->helpers_left > 0 && q->next.load() < q->n) {
                        b = q;
                        break;
                    }
                if (b == nullptr) continue;
                --b->helpers_left, ++b->active;
            }
            work(*b);
            {
                std::lock_guard<std::mutex> lock(mu_);
                --b->active;
            }
            done_cv_.notify_all();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    std::vector<Batch *> queue_;
    std::vector<std::thread> threads_;
    bool stop_ = false;
};

}  // namespace

void parallel_rows(size_t n, size_t max_threads, const std::function<void(size_t)> &fetch) {
    STRIX_CHECK(max_threads >= 1, "parallel_rows: max_threads = 0");
    STRIX_CHECK(fetch != nullptr, "parallel_rows: empty fetch function");
    if (n == 0) return;
    if (n == 1 || max_threads == 1) {
        for (size_t u = 0; u < n; ++u) fetch(u);
        return;
    }
    ReadPool::get().run(n, std::min(max_threads, n) - 1, fetch);
}

NgramTableRows::NgramTableRows(const std::string &path, int64_t cache_rows, bool in_ram)
    : file_(path), in_ram_(in_ram), cap_(0) {
    STRIX_CHECK(cache_rows >= 0 && cache_rows <= (1ll << 26), "NgramTableRows: cache_rows = ", cache_rows,
                ", expected 0..2^26 (up to ", 1ll << 26, " rows)");
    STRIX_CHECK(file_.info().rows < (int64_t)UINT32_MAX, "NgramTableRows: rows = ", file_.info().rows,
                " exceeds uint32_t limit (", (uint64_t)UINT32_MAX, ")");
    if (!in_ram_) {
        resize_cache(cache_rows);
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t rb = (uint64_t)file_.info().row_bytes();
    resident_table_bytes_ = (uint64_t)file_.info().rows * rb;
    resident_aligned_bytes_ = align_table_bytes(resident_table_bytes_);
    if (resident_aligned_bytes_ == 0) {
        load_seconds_ = 0.0;
        mlock_ok_ = true;
        return;
    }

    void *buf = ::mmap(nullptr, resident_aligned_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    STRIX_CHECK(buf != MAP_FAILED, "NgramTableRows: mmap(MAP_ANONYMOUS, ", resident_aligned_bytes_,
                " bytes) failed for '", path, "': ", std::strerror(errno));
    resident_buf_ = static_cast<uint8_t *>(buf);

    // Advise transparent huge pages before the first touch so Zen 5 faults 2 MiB pages.
    const int adv_rc = ::madvise(resident_buf_, resident_aligned_bytes_, MADV_HUGEPAGE);
    (void)adv_rc;

    // Parallel load in windows strictly aligned to 2 MiB so no two workers fault the same THP page.
    // 4 threads saturates NVMe sequential read without QLC queue contention (~1.06 GiB/s vs ~0.90 GiB/s at 16t).
    constexpr uint64_t kWinBytes = 64ULL << 20;
    const uint64_t n_wins = (resident_table_bytes_ + kWinBytes - 1) / kWinBytes;
    const size_t n_threads = std::min<size_t>((size_t)n_wins, 4);
    std::atomic<uint64_t> next_win{0};
    std::mutex err_mu;
    std::exception_ptr err;

    auto worker = [&] {
        for (;;) {
            const uint64_t w = next_win.fetch_add(1, std::memory_order_relaxed);
            if (w >= n_wins) break;
            const uint64_t win_off = w * kWinBytes;
            const uint64_t win_len = std::min<uint64_t>(kWinBytes, resident_table_bytes_ - win_off);
            try {
                io::pread_all(file_.fd(), resident_buf_ + win_off, (size_t)win_len,
                              kNgramTableDataOffset + win_off,
                              "NgramTableRows: resident load of '" + file_.path() + "' at offset " +
                                  std::to_string(win_off));
                // Drop this window from the file page cache immediately to avoid a double-peak copy.
                ::posix_fadvise(file_.fd(), (off_t)(kNgramTableDataOffset + win_off), (off_t)win_len,
                                POSIX_FADV_DONTNEED);
            } catch (...) {
                std::lock_guard<std::mutex> lock(err_mu);
                if (!err) err = std::current_exception();
                break;
            }
        }
    };

    try {
        std::vector<std::thread> threads;
        threads.reserve(n_threads > 0 ? n_threads - 1 : 0);
        for (size_t t = 1; t < n_threads; ++t) threads.emplace_back(worker);
        worker();
        for (std::thread &t : threads) t.join();
        if (err) std::rethrow_exception(err);

        const int mp_rc = ::mprotect(resident_buf_, resident_aligned_bytes_, PROT_READ);
        STRIX_CHECK(mp_rc == 0, "NgramTableRows: mprotect(PROT_READ) failed for '", path, "': ", std::strerror(errno));

        // Best-effort mlock strictly after all preads finish (avoids single-threaded zero-populate inside mlock).
        if (::mlock(resident_buf_, resident_aligned_bytes_) == 0) {
            mlock_ok_ = true;
            mlock_errno_ = 0;
        } else {
            mlock_ok_ = false;
            mlock_errno_ = errno;
        }
    } catch (...) {
        ::munmap(resident_buf_, resident_aligned_bytes_);
        resident_buf_ = nullptr;
        resident_aligned_bytes_ = 0;
        throw;
    }

    load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

NgramTableRows::~NgramTableRows() {
    if (resident_buf_ != nullptr) {
        ::munmap(resident_buf_, resident_aligned_bytes_);
        resident_buf_ = nullptr;
    }
}

int32_t NgramTableRows::find_slot(uint32_t row) const {
    if (table_.empty()) return -1;
    uint32_t idx = fmix32(row) & table_mask_;
    for (;;) {
        const TableEntry &e = table_[idx];
        if (e.row == kEmptyRow) return -1;
        if (e.row == row) return e.slot;
        idx = (idx + 1) & table_mask_;
    }
}

void NgramTableRows::table_insert(uint32_t row, int32_t slot) const {
    uint32_t idx = fmix32(row) & table_mask_;
    for (;;) {
        TableEntry &e = table_[idx];
        if (e.row == kEmptyRow) {
            e.row = row;
            e.slot = slot;
            return;
        }
        if (e.row == row) {
            e.slot = slot;
            return;
        }
        idx = (idx + 1) & table_mask_;
    }
}

void NgramTableRows::table_erase(uint32_t row) const {
    if (table_.empty()) return;
    uint32_t idx = fmix32(row) & table_mask_;
    for (;;) {
        if (table_[idx].row == kEmptyRow) return;  // not found
        if (table_[idx].row == row) break;
        idx = (idx + 1) & table_mask_;
    }
    uint32_t curr = idx;
    uint32_t next = (curr + 1) & table_mask_;
    for (;;) {
        if (table_[next].row == kEmptyRow) {
            table_[curr].row = kEmptyRow;
            table_[curr].slot = -1;
            return;
        }
        uint32_t natural = fmix32(table_[next].row) & table_mask_;
        if (((curr - natural) & table_mask_) < ((next - natural) & table_mask_)) {
            table_[curr] = table_[next];
            curr = next;
        }
        next = (next + 1) & table_mask_;
    }
}

int32_t NgramTableRows::take_slot(uint32_t row) const {
    if (used_ < cap_) {
        int32_t s = used_++;
        slot_row_[(size_t)s] = row;
        clock_ref_[(size_t)s] = 1;
        table_insert(row, s);
        return s;
    }
    for (;;) {
        int32_t s = clock_hand_;
        clock_hand_ = (clock_hand_ + 1 == cap_) ? 0 : clock_hand_ + 1;
        if (clock_ref_[(size_t)s] == 0) {
            uint32_t old_row = slot_row_[(size_t)s];
            table_erase(old_row);
            slot_row_[(size_t)s] = row;
            clock_ref_[(size_t)s] = 1;
            table_insert(row, s);
            return s;
        }
        clock_ref_[(size_t)s] = 0;
    }
}

std::vector<int64_t> NgramTableRows::unique_rows(const int64_t *rows, int64_t n, const char *fn) const {
    STRIX_CHECK(rows || n == 0, "NgramTableRows::", fn, ": null rows with n = ", n);
    STRIX_CHECK(n >= 0, "NgramTableRows::", fn, ": n = ", n);
    const NgramTableInfo &info = file_.info();
    std::vector<int64_t> uniq(rows, rows + n);
    for (int64_t r : uniq)
        STRIX_CHECK(r >= 0 && r < info.rows, "NgramTableRows::", fn, ": row id ", r, " outside the table's 0..",
                    info.rows - 1);
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    return uniq;
}

namespace {

void read_row_pread(const NgramTableFile &file, int64_t row_id, size_t rb, uint8_t *dst, const char *ctx) {
    io::pread_all(file.fd(), dst, rb, kNgramTableDataOffset + (uint64_t)row_id * rb,
                  "NgramTableRows: " + std::string(ctx) + " of row " + std::to_string(row_id) + " from '" +
                      file.path() + "'");
}

}  // namespace

void NgramTableRows::gather(const int64_t *rows, int64_t n, uint16_t *out) const {
    gather_tracked(rows, n, out, nullptr);
}

void NgramTableRows::prefetch(const int64_t *rows, int64_t n) const {
    prefetch_tracked(rows, n, nullptr);
}

void NgramTableRows::gather_tracked(const int64_t *rows, int64_t n, uint16_t *out, Stats *op_stats) const {
    STRIX_CHECK(out || n == 0, "NgramTableRows::gather: null out with n = ", n);
    STRIX_CHECK(rows || n == 0, "NgramTableRows::gather: null rows with n = ", n);
    STRIX_CHECK(n >= 0, "NgramTableRows::gather: n = ", n);
    const NgramTableInfo &info = file_.info();
    const size_t D = (size_t)info.row_dim;
    const size_t rb = (size_t)info.row_bytes();
    if (n == 0) return;

    if (in_ram_) {
        for (int64_t i = 0; i < n; ++i)
            STRIX_CHECK(rows[i] >= 0 && rows[i] < info.rows, "NgramTableRows::gather: row id ", rows[i],
                        " outside the table's 0..", info.rows - 1);
        if (n >= 256) {
            constexpr int64_t kBlock = 1024;
            const size_t blocks = (size_t)((n + kBlock - 1) / kBlock);
            const size_t hw = std::thread::hardware_concurrency();
            const size_t max_t = std::min<size_t>(blocks, std::min<size_t>(16, std::max<size_t>(1, hw ? hw / 2 : 8)));
            parallel_rows(blocks, max_t, [&](size_t b) {
                const int64_t lo = (int64_t)b * kBlock;
                const int64_t hi = std::min<int64_t>(n, lo + kBlock);
                for (int64_t i = lo; i < hi; ++i) {
                    ngram_decode_row(info, resident_buf_ + (size_t)rows[i] * rb, out + i * (int64_t)D);
                }
            });
        } else {
            for (int64_t i = 0; i < n; ++i) {
                ngram_decode_row(info, resident_buf_ + (size_t)rows[i] * rb, out + i * (int64_t)D);
            }
        }
        resident_requested_.fetch_add((uint64_t)n, std::memory_order_relaxed);
        resident_hits_.fetch_add((uint64_t)n, std::memory_order_relaxed);
        if (op_stats) {
            op_stats->requested += (uint64_t)n;
            op_stats->unique += (uint64_t)n;
            op_stats->hits += (uint64_t)n;
        }
        return;
    }

    const std::vector<int64_t> uniq = unique_rows(rows, n, "gather");
    if (uniq.empty()) return;

    struct MissItem {
        size_t u;
        uint32_t row;
        std::shared_ptr<InFlight> inf;
    };
    struct WaitItem {
        size_t u;
        std::shared_ptr<InFlight> inf;
    };

    std::vector<uint8_t> raw_uniq(uniq.size() * rb);
    std::vector<MissItem> miss;
    std::vector<WaitItem> wait_list;
    Stats op;
    {
        std::lock_guard<std::mutex> lock(mu_);
        op.requested = (uint64_t)n;
        op.unique = uniq.size();
        for (size_t u = 0; u < uniq.size(); ++u) {
            const uint32_t r = (uint32_t)uniq[u];
            int32_t s = cap_ > 0 ? find_slot(r) : -1;
            if (s >= 0) {
                std::memcpy(raw_uniq.data() + u * rb, data_.data() + (size_t)s * rb, rb);
                clock_ref_[(size_t)s] = 1;
                ++op.hits;
                continue;
            }
            auto it = inflight_.find(r);
            if (it != inflight_.end()) {
                wait_list.push_back({u, it->second});
                ++op.inflight_deduped;
            } else {
                auto inf = std::make_shared<InFlight>();
                inflight_.emplace(r, inf);
                miss.push_back({u, r, std::move(inf)});
            }
        }
        op.reads = miss.size();
        stats_.requested += op.requested;
        stats_.unique += op.unique;
        stats_.hits += op.hits;
        stats_.reads += op.reads;
        stats_.inflight_deduped += op.inflight_deduped;
    }

    if (!miss.empty()) {
        const size_t kReadThreads = ngram_read_threads();
        std::exception_ptr read_err;
        try {
            parallel_rows(miss.size(), kReadThreads, [&](size_t m) {
                const size_t u = miss[m].u;
                read_row_pread(file_, uniq[u], rb, raw_uniq.data() + u * rb, "read");
            });
        } catch (...) {
            read_err = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (size_t m = 0; m < miss.size(); ++m) {
                const auto &item = miss[m];
                if (read_err) {
                    item.inf->err = read_err;
                } else {
                    const uint8_t *src = raw_uniq.data() + item.u * rb;
                    item.inf->data.assign(src, src + rb);
                    if (cap_ > 0) {
                        int32_t s = find_slot(item.row);
                        if (s >= 0) {
                            clock_ref_[(size_t)s] = 1;
                        } else {
                            int32_t ns = take_slot(item.row);
                            std::memcpy(data_.data() + (size_t)ns * rb, src, rb);
                        }
                    }
                }
                item.inf->done = true;
                inflight_.erase(item.row);
            }
        }
        inflight_cv_.notify_all();
        if (read_err) std::rethrow_exception(read_err);
    }

    if (!wait_list.empty()) {
        std::unique_lock<std::mutex> lock(mu_);
        for (const WaitItem &w : wait_list) {
            inflight_cv_.wait(lock, [&] { return w.inf->done; });
            if (w.inf->err) std::rethrow_exception(w.inf->err);
            std::memcpy(raw_uniq.data() + w.u * rb, w.inf->data.data(), rb);
        }
    }

    if (op_stats) {
        op_stats->requested += op.requested;
        op_stats->unique += op.unique;
        op_stats->hits += op.hits;
        op_stats->reads += op.reads;
        op_stats->inflight_deduped += op.inflight_deduped;
    }

    // Decode directly outside of lock
    std::vector<uint16_t> decoded_uniq(uniq.size() * D);
    for (size_t u = 0; u < uniq.size(); ++u) {
        ngram_decode_row(file_.info(), raw_uniq.data() + u * rb, decoded_uniq.data() + u * D);
    }
    const size_t vb = D * 2;
    for (int64_t i = 0; i < n; ++i) {
        const size_t u = (size_t)(std::lower_bound(uniq.begin(), uniq.end(), rows[i]) - uniq.begin());
        std::memcpy(out + i * (int64_t)D, decoded_uniq.data() + u * D, vb);
    }
}

void NgramTableRows::prefetch_tracked(const int64_t *rows, int64_t n, Stats *op_stats) const {
    if (in_ram_) return;
    const std::vector<int64_t> uniq = unique_rows(rows, n, "prefetch");
    if (cap_ == 0 || uniq.empty()) return;
    const size_t rb = (size_t)file_.info().row_bytes();

    struct MissItem {
        size_t u;
        uint32_t row;
        std::shared_ptr<InFlight> inf;
    };

    std::vector<MissItem> miss;
    uint64_t deduped = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (cap_ == 0) return;
        for (size_t u = 0; u < uniq.size(); ++u) {
            const uint32_t r = (uint32_t)uniq[u];
            if (find_slot(r) >= 0) continue;
            if (inflight_.find(r) != inflight_.end()) {
                ++deduped;
                continue;
            }
            auto inf = std::make_shared<InFlight>();
            inflight_.emplace(r, inf);
            miss.push_back({u, r, std::move(inf)});
        }
        stats_.inflight_deduped += deduped;
    }
    if (op_stats) op_stats->inflight_deduped += deduped;
    if (miss.empty()) return;

    std::vector<uint8_t> raw_miss(miss.size() * rb);
    const size_t kReadThreads = ngram_read_threads();
    std::exception_ptr read_err;
    try {
        parallel_rows(miss.size(), kReadThreads, [&](size_t m) {
            read_row_pread(file_, uniq[miss[m].u], rb, raw_miss.data() + m * rb, "prefetch read");
        });
    } catch (...) {
        read_err = std::current_exception();
    }

    size_t inserted = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t m = 0; m < miss.size(); ++m) {
            const auto &item = miss[m];
            if (read_err) {
                item.inf->err = read_err;
            } else {
                const uint8_t *src = raw_miss.data() + m * rb;
                item.inf->data.assign(src, src + rb);
                if (cap_ > 0 && find_slot(item.row) < 0) {
                    int32_t s = take_slot(item.row);
                    std::memcpy(data_.data() + (size_t)s * rb, src, rb);
                    ++inserted;
                }
            }
            item.inf->done = true;
            inflight_.erase(item.row);
        }
        stats_.prefetched += inserted;
    }
    inflight_cv_.notify_all();
    if (op_stats) op_stats->prefetched += inserted;
    if (read_err) std::rethrow_exception(read_err);
}

void NgramTableRows::clear_cache() const {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto &e : table_) {
        e.row = kEmptyRow;
        e.slot = -1;
    }
    std::fill(clock_ref_.begin(), clock_ref_.end(), 0);
    std::fill(slot_row_.begin(), slot_row_.end(), kEmptyRow);
    clock_hand_ = 0;
    used_ = 0;
}

int64_t NgramTableRows::cache_rows() const {
    std::lock_guard<std::mutex> lock(mu_);
    return cap_;
}

void NgramTableRows::resize_cache(int64_t rows) const {
    if (in_ram_) {
        STRIX_CHECK(rows == 0, "NgramTableRows::resize_cache: cannot allocate row cache when ngram-in-ram = on");
        return;
    }
    STRIX_CHECK(rows >= 0 && rows <= (1ll << 26), "NgramTableRows::resize_cache: rows = ", rows, ", expected 0..2^26");
    std::lock_guard<std::mutex> lock(mu_);
    const size_t rb = (size_t)file_.info().row_bytes();
    cap_ = rows;
    used_ = 0;
    clock_hand_ = 0;
    std::vector<uint8_t>((size_t)(rows * rb)).swap(data_);
    std::vector<uint32_t>((size_t)rows, kEmptyRow).swap(slot_row_);
    std::vector<uint8_t>((size_t)rows, 0).swap(clock_ref_);
    if (rows > 0) {
        size_t ts = 16;
        while (ts < (size_t)rows * 2) ts <<= 1;
        table_mask_ = (uint32_t)(ts - 1);
        std::vector<TableEntry>(ts, TableEntry{kEmptyRow, -1}).swap(table_);
    } else {
        table_mask_ = 0;
        std::vector<TableEntry>().swap(table_);
    }
}

NgramTableRows::Stats NgramTableRows::stats() const {
    if (in_ram_) {
        Stats s;
        s.requested = resident_requested_.load(std::memory_order_relaxed);
        s.unique = s.requested;
        s.hits = resident_hits_.load(std::memory_order_relaxed);
        return s;
    }
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

}  // namespace strix
