#pragma once

// Host-side LRU cache of GDN / small-state branch checkpoints indexed by (chain_hash, pos)
// for zero-copy KV page prefix sharing across slots.

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace strix::runtime {

struct GdnBranchState {
    uint64_t chain_hash = 0;
    int64_t pos = 0;
    int64_t rope_delta = 0;
    std::vector<uint8_t> ple_hist_bytes;
    std::vector<uint8_t> blob;
};

class GdnBranchCache {
public:
    explicit GdnBranchCache(size_t max_bytes = (2ULL << 30)) : max_bytes_(max_bytes) {}

    bool has(uint64_t chain_hash, int64_t pos) const {
        if (chain_hash == 0 || pos <= 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(make_key(chain_hash, pos));
        return it != map_.end() && it->second->pos == pos && it->second->chain_hash == chain_hash;
    }

    bool get(uint64_t chain_hash, int64_t pos, GdnBranchState &out) {
        if (chain_hash == 0 || pos <= 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(make_key(chain_hash, pos));
        if (it == map_.end() || it->second->pos != pos || it->second->chain_hash != chain_hash) return false;
        lru_.splice(lru_.begin(), lru_, it->second);
        out = *it->second;
        return true;
    }

    void put(GdnBranchState state) {
        if (state.chain_hash == 0 || state.pos <= 0 || state.blob.empty()) return;
        if (state.blob.size() > max_bytes_) return;
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t key = make_key(state.chain_hash, state.pos);
        auto it = map_.find(key);
        if (it != map_.end()) {
            total_bytes_ -= it->second->blob.size();
            *it->second = std::move(state);
            total_bytes_ += it->second->blob.size();
            lru_.splice(lru_.begin(), lru_, it->second);
        } else {
            total_bytes_ += state.blob.size();
            lru_.push_front(std::move(state));
            map_[key] = lru_.begin();
        }
        while (total_bytes_ > max_bytes_ && !lru_.empty()) {
            const auto &back = lru_.back();
            total_bytes_ -= back.blob.size();
            map_.erase(make_key(back.chain_hash, back.pos));
            lru_.pop_back();
        }
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return lru_.size();
    }

    size_t total_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_;
    }

private:
    static uint64_t make_key(uint64_t chain_hash, int64_t pos) {
        uint64_t x = (uint64_t)pos * 0x9e3779b97f4a7c15ULL;
        return chain_hash ^ (x + (x << 6) + (x >> 2));
    }

    size_t max_bytes_;
    size_t total_bytes_ = 0;
    mutable std::mutex mu_;
    std::list<GdnBranchState> lru_;
    std::unordered_map<uint64_t, std::list<GdnBranchState>::iterator> map_;
};

}  // namespace strix::runtime

// Shared device<->host small-state packing helpers for Qwen4ExpSeqState / Qwen4MoeSeqState.
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include <cstring>

namespace strix::runtime {

template <typename SeqState>
inline GdnBranchState capture_seq_branch_state(const SeqState &sq, uint64_t chain_hash, hipStream_t stream) {
    GdnBranchState out;
    out.chain_hash = chain_hash;
    out.pos = sq.pos;
    out.rope_delta = sq.rope_delta;
    out.ple_hist_bytes.resize(sizeof(sq.ple_hist));
    std::memcpy(out.ple_hist_bytes.data(), &sq.ple_hist, sizeof(sq.ple_hist));

    size_t total = 0;
    for (size_t l = 0; l < sq.conv_state.size(); ++l) {
        total += sq.conv_state[l].size() * sizeof(*sq.conv_state[l].get());
        total += sq.rec_state[l].size() * sizeof(*sq.rec_state[l].get());
        total += sq.tail[sq.tail_cur][l].size() * sizeof(*sq.tail[sq.tail_cur][l].get());
        total += sq.kv8_tail[sq.tail_cur][l].size() * sizeof(*sq.kv8_tail[sq.tail_cur][l].get());
    }
    total += sq.ple_state.size() * sizeof(*sq.ple_state.get());
    total += sq.tail_mtp[sq.mtp_tail_cur].size() * sizeof(*sq.tail_mtp[sq.mtp_tail_cur].get());
    total += sq.mtp_prev.size() * sizeof(*sq.mtp_prev.get());

    out.blob.resize(total);
    uint8_t *cur = out.blob.data();
    auto copy_out = [&](const auto &buf, const char *what) {
        const size_t bytes = buf.size() * sizeof(*buf.get());
        if (!bytes) return;
        STRIX_HIP_CHECK(hipMemcpyAsync(cur, buf.get(), bytes, hipMemcpyDeviceToHost, stream), "capture branch: ", what);
        cur += bytes;
    };
    for (size_t l = 0; l < sq.conv_state.size(); ++l) {
        copy_out(sq.conv_state[l], "conv_state");
        copy_out(sq.rec_state[l], "rec_state");
        copy_out(sq.tail[sq.tail_cur][l], "tail");
        copy_out(sq.kv8_tail[sq.tail_cur][l], "kv8_tail");
    }
    copy_out(sq.ple_state, "ple_state");
    copy_out(sq.tail_mtp[sq.mtp_tail_cur], "tail_mtp");
    copy_out(sq.mtp_prev, "mtp_prev");
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "capture_seq_branch_state sync");
    return out;
}

template <typename SeqState>
inline void apply_seq_branch_state(SeqState &sq, const GdnBranchState &in, hipStream_t stream) {
    STRIX_CHECK(in.ple_hist_bytes.size() == sizeof(sq.ple_hist), "apply_seq_branch_state: ple_hist size mismatch");
    std::memcpy(&sq.ple_hist, in.ple_hist_bytes.data(), sizeof(sq.ple_hist));

    const uint8_t *cur = in.blob.data();
    const uint8_t *end = cur + in.blob.size();
    auto copy_in = [&](auto &buf, const char *what) {
        const size_t bytes = buf.size() * sizeof(*buf.get());
        if (!bytes) return;
        STRIX_CHECK((size_t)(end - cur) >= bytes, "apply_seq_branch_state: truncated ", what);
        STRIX_HIP_CHECK(hipMemcpyAsync(buf.get(), cur, bytes, hipMemcpyHostToDevice, stream), "apply branch: ", what);
        cur += bytes;
    };
    for (size_t l = 0; l < sq.conv_state.size(); ++l) {
        copy_in(sq.conv_state[l], "conv_state");
        copy_in(sq.rec_state[l], "rec_state");
        copy_in(sq.tail[sq.tail_cur][l], "tail");
        copy_in(sq.kv8_tail[sq.tail_cur][l], "kv8_tail");
    }
    copy_in(sq.ple_state, "ple_state");
    copy_in(sq.tail_mtp[sq.mtp_tail_cur], "tail_mtp");
    copy_in(sq.mtp_prev, "mtp_prev");
    STRIX_CHECK(cur == end, "apply_seq_branch_state: trailing bytes");
    STRIX_HIP_CHECK(hipStreamSynchronize(stream), "apply_seq_branch_state sync");

    sq.pos = in.pos;
    sq.rope_delta = in.rope_delta;
    sq.history_ever_interleaved = false;
    sq.pos3_host.clear();
    sq.pos3_start = sq.pos;
    sq.mtp_chain_step = -1;
    sq.verify_pending = false;
    sq.rewind_to.push_back(sq.pos);
}

}  // namespace strix::runtime
