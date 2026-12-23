// Paged KV, COW, snapshot delta, and PromptCache tests for Mistral 5.

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "formats/faf.hpp"
#include "kernels/attention_mqa.hpp"
#include "kernels/dsa_indexer.hpp"
#include "kernels/kv8.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/kv_page_pool.hpp"
#include "runtime/mistral5.hpp"
#include "serve/mistral5_backend.hpp"
#include "serve/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace faf;
using namespace faf::kernels;

namespace {

uint16_t f2bf(float x) { return f32_to_bf16_bits(x); }
float bf2f(uint16_t b) { return bf16_bits_to_f32(b); }

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b) {
    FAF_CHECK(a.size() == b.size(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    FAF_CHECK(a.size() == b.size(), "max_abs_diff size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

void test_shuffled_paged_kernels() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int64_t cap = 4096;  // 16 pages of 256
    const int64_t Hq = 16, D = 256, H_idx = 4, D_idx = 128, topk = 2048;
    const int64_t P = 2500;
    const int64_t n_pages = cap / runtime::kKvPageSize;

    runtime::KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = Act::BF16;
    spec.kv_q8 = false;
    spec.W = D;
    spec.has_qsa = true;
    spec.qsa_d = D_idx;
    spec.qsa_keys_per_page = runtime::kKvPageSize;
    runtime::KvPagePool pool(spec, cap);

    std::vector<int32_t> bt(static_cast<size_t>(n_pages));
    std::iota(bt.begin(), bt.end(), 0);
    std::shuffle(bt.begin(), bt.end(), rng);
    DeviceBuffer<int32_t> d_bt(static_cast<size_t>(n_pages), "test_bt");
    FAF_HIP_CHECK(hipMemcpy(d_bt.get(), bt.data(), bt.size() * 4, hipMemcpyHostToDevice), "bt h2d");
    const int64_t page_stride = static_cast<int64_t>(pool.page_bytes());

    // Populate KV + k_idx in chunks via split_dsa_qkv_and_cache & copy_k_idx
    DeviceBuffer<uint16_t> lin_k(static_cast<size_t>(cap * D), "lin_k");
    DeviceBuffer<uint16_t> lin_v(static_cast<size_t>(cap * D), "lin_v");
    DeviceBuffer<uint16_t> lin_ki(static_cast<size_t>(cap * D_idx), "lin_ki");

    const int64_t q_dim = Hq * D;
    const int64_t row_w = q_dim + 2 * D;
    std::vector<uint16_t> h_qkv(static_cast<size_t>(P * row_w));
    std::vector<uint16_t> h_ki(static_cast<size_t>(P * D_idx));
    for (auto &x : h_qkv) x = f2bf(dist(rng));
    for (auto &x : h_ki) x = f2bf(dist(rng));

    DeviceBuffer<uint16_t> d_qkv(h_qkv.size(), "d_qkv");
    DeviceBuffer<uint16_t> d_ki(h_ki.size(), "d_ki");
    DeviceBuffer<uint16_t> d_q_lin(static_cast<size_t>(P * q_dim), "d_q_lin");
    DeviceBuffer<uint16_t> d_q_pag(static_cast<size_t>(P * q_dim), "d_q_pag");
    FAF_HIP_CHECK(hipMemcpy(d_qkv.get(), h_qkv.data(), h_qkv.size() * 2, hipMemcpyHostToDevice), "qkv h2d");
    FAF_HIP_CHECK(hipMemcpy(d_ki.get(), h_ki.data(), h_ki.size() * 2, hipMemcpyHostToDevice), "ki h2d");

    split_dsa_qkv_and_cache(d_qkv.get(), d_q_lin.get(), lin_k.get(), lin_v.get(), P, 0, q_dim, D, Act::BF16, nullptr);
    split_dsa_qkv_and_cache(d_qkv.get(), d_q_pag.get(), pool.attn_k_base(0), pool.attn_v_base(0), P, 0, q_dim, D,
                            Act::BF16, nullptr, d_bt.get(), page_stride);
    copy_k_idx(d_ki.get(), lin_ki.get(), P, 0, D_idx, Act::BF16, nullptr);
    copy_k_idx(d_ki.get(), pool.attn_bk_base(0), P, 0, D_idx, Act::BF16, nullptr, d_bt.get(), page_stride);

    auto check_case = [&](int64_t T, int64_t pos0, bool use_split, const char *label) {
        std::vector<uint16_t> h_qi(static_cast<size_t>(T * H_idx * D_idx));
        std::vector<float> h_w(static_cast<size_t>(T * H_idx));
        std::vector<uint16_t> h_q(static_cast<size_t>(T * Hq * D));
        for (auto &x : h_qi) x = f2bf(dist(rng));
        for (auto &x : h_w) x = dist(rng) + 0.5f;
        for (auto &x : h_q) x = f2bf(dist(rng));

        DeviceBuffer<uint16_t> d_qi(h_qi.size(), "qi");
        DeviceBuffer<float> d_w(h_w.size(), "wi");
        DeviceBuffer<uint16_t> d_q(h_q.size(), "q");
        FAF_HIP_CHECK(hipMemcpy(d_qi.get(), h_qi.data(), h_qi.size() * 2, hipMemcpyHostToDevice), "qi");
        FAF_HIP_CHECK(hipMemcpy(d_w.get(), h_w.data(), h_w.size() * 4, hipMemcpyHostToDevice), "wi");
        FAF_HIP_CHECK(hipMemcpy(d_q.get(), h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice), "q");

        const int64_t scores_ld = pos0 + T;
        DeviceBuffer<uint16_t> sc_lin(static_cast<size_t>(T * scores_ld), "sc_lin");
        DeviceBuffer<uint16_t> sc_pag(static_cast<size_t>(T * scores_ld), "sc_pag");
        DeviceBuffer<int32_t> tk_lin(static_cast<size_t>(T * topk), "tk_lin");
        DeviceBuffer<int32_t> tk_pag(static_cast<size_t>(T * topk), "tk_pag");
        DeviceBuffer<uint8_t> tk_ws(dsa_topk_workspace_bytes(T), "tk_ws");
        DeviceBuffer<uint16_t> out_lin(static_cast<size_t>(T * Hq * D), "out_lin");
        DeviceBuffer<uint16_t> out_pag(static_cast<size_t>(T * Hq * D), "out_pag");
        DeviceBuffer<float> sws(use_split ? dsa_mqa_split_workspace_bytes(T, Hq, D) / 4 : 1, "sws");

        dsa_indexer_scores_topk(d_qi.get(), lin_ki.get(), d_w.get(), tk_lin.get(), sc_lin.get(), scores_ld, T, pos0,
                                H_idx, D_idx, topk, 1.0f, Act::BF16, nullptr, tk_ws.get());
        dsa_indexer_scores_topk(d_qi.get(), pool.attn_bk_base(0), d_w.get(), tk_pag.get(), sc_pag.get(), scores_ld, T,
                                pos0, H_idx, D_idx, topk, 1.0f, Act::BF16, nullptr, tk_ws.get(), d_bt.get(),
                                page_stride);

        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        dsa_mqa_attention(d_q.get(), lin_k.get(), lin_v.get(), tk_lin.get(), out_lin.get(), T, pos0, Hq, D, topk,
                          scale, Act::BF16, nullptr, use_split ? sws.get() : nullptr);
        dsa_mqa_attention(d_q.get(), pool.attn_k_base(0), pool.attn_v_base(0), tk_pag.get(), out_pag.get(), T, pos0,
                          Hq, D, topk, scale, Act::BF16, nullptr, use_split ? sws.get() : nullptr, d_bt.get(),
                          page_stride);
        FAF_HIP_CHECK(hipDeviceSynchronize(), "sync");

        std::vector<int32_t> h_tkl(static_cast<size_t>(T * topk)), h_tkp(static_cast<size_t>(T * topk));
        std::vector<uint16_t> h_ol(static_cast<size_t>(T * Hq * D)), h_op(static_cast<size_t>(T * Hq * D));
        FAF_HIP_CHECK(hipMemcpy(h_tkl.data(), tk_lin.get(), h_tkl.size() * 4, hipMemcpyDeviceToHost), "tkl");
        FAF_HIP_CHECK(hipMemcpy(h_tkp.data(), tk_pag.get(), h_tkp.size() * 4, hipMemcpyDeviceToHost), "tkp");
        FAF_HIP_CHECK(hipMemcpy(h_ol.data(), out_lin.get(), h_ol.size() * 2, hipMemcpyDeviceToHost), "ol");
        FAF_HIP_CHECK(hipMemcpy(h_op.data(), out_pag.get(), h_op.size() * 2, hipMemcpyDeviceToHost), "op");

        FAF_CHECK(h_tkl == h_tkp, "shuffled paged topk mismatch on ", label);
        float max_d = 0.0f;
        for (size_t i = 0; i < h_ol.size(); ++i) max_d = std::max(max_d, std::abs(bf2f(h_ol[i]) - bf2f(h_op[i])));
        FAF_CHECK(max_d == 0.0f, "shuffled paged attention mismatch on ", label, ": max_diff=", max_d);
        std::printf("[PASS] shuffled_paged_%s (T=%lld, pos0=%lld): 0-ULP exact match!\n", label, (long long)T,
                    (long long)pos0);
    };

    check_case(4, 2400, false, "scalar_sparse");
    check_case(2, 2400, true, "splitk_sparse");
    check_case(32, 2400, false, "wmma_sparse");
    check_case(32, 100, false, "wmma_dense");

    // Shuffled physical pages test for dsa_mqa_attention_kv8 (T=4 sparse & T=32 sparse at pos0=2400)
    {
        runtime::KvPoolSpec qspec = spec;
        qspec.kv_q8 = true;
        runtime::KvPagePool qpool_contig(qspec, P);
        runtime::KvPagePool qpool_shuf(qspec, P);
        std::vector<int32_t> bt_contig(bt.size());
        std::iota(bt_contig.begin(), bt_contig.end(), 0);
        auto d_bt_contig = DeviceBuffer<int32_t>::from_host(bt_contig, "btc");
        const int64_t q_stride = static_cast<int64_t>(qpool_contig.page_bytes());

        // Use k/v from h_qkv (slice out k and v)
        std::vector<uint16_t> h_k(P * D), h_v(P * D);
        for (int64_t p = 0; p < P; ++p) {
            for (int64_t d = 0; d < D; ++d) {
                h_k[p * D + d] = h_qkv[p * (q_dim + 2 * D) + q_dim + d];
                h_v[p * D + d] = h_qkv[p * (q_dim + 2 * D) + q_dim + D + d];
            }
        }
        auto d_k = DeviceBuffer<uint16_t>::from_host(h_k, "k_sh");
        auto d_v = DeviceBuffer<uint16_t>::from_host(h_v, "v_sh");
        const size_t t_bytes = kv8_tail_bytes(D, Act::BF16);
        DeviceBuffer<uint8_t> tc_a(t_bytes, "tca"), tc_b(t_bytes, "tcb"), ts_a(t_bytes, "tsa"), ts_b(t_bytes, "tsb");
        DeviceBuffer<uint32_t> err_c(3, "ec"), err_s(3, "es");
        FAF_HIP_CHECK(hipMemset(tc_a.get(), 0, t_bytes), "z");
        FAF_HIP_CHECK(hipMemset(tc_b.get(), 0, t_bytes), "z");
        FAF_HIP_CHECK(hipMemset(ts_a.get(), 0, t_bytes), "z");
        FAF_HIP_CHECK(hipMemset(ts_b.get(), 0, t_bytes), "z");
        FAF_HIP_CHECK(hipMemset(err_c.get(), 0, 12), "z");
        FAF_HIP_CHECK(hipMemset(err_s.get(), 0, 12), "z");

        const int64_t pos0 = 2400;
        kv8_commit(d_k.get(), d_v.get(), D, pos0, 0, tc_a.get(), tc_b.get(), qpool_contig.attn_kv_base(0),
                   runtime::kKvPageSize, D, Act::BF16, err_c.get(), nullptr, d_bt_contig.get(), q_stride);
        kv8_commit(d_k.get(), d_v.get(), D, pos0, 0, ts_a.get(), ts_b.get(), qpool_shuf.attn_kv_base(0),
                   runtime::kKvPageSize, D, Act::BF16, err_s.get(), nullptr, d_bt.get(), q_stride);

        auto check_kv8_shuf = [&](int64_t T, const char *label) {
            std::vector<uint16_t> h_qi(static_cast<size_t>(T * H_idx * D_idx));
            std::vector<float> h_w(static_cast<size_t>(T * H_idx));
            std::vector<uint16_t> h_q(static_cast<size_t>(T * Hq * D));
            for (auto &x : h_qi) x = f2bf(dist(rng));
            for (auto &x : h_w) x = dist(rng) + 0.5f;
            for (auto &x : h_q) x = f2bf(dist(rng));

            auto d_qi = DeviceBuffer<uint16_t>::from_host(h_qi, "qi8");
            auto d_w = DeviceBuffer<float>::from_host(h_w, "wi8");
            auto d_q = DeviceBuffer<uint16_t>::from_host(h_q, "q8");
            const int64_t scores_ld = pos0 + T;
            DeviceBuffer<uint16_t> sc(static_cast<size_t>(T * scores_ld), "sc8");
            DeviceBuffer<int32_t> tk(static_cast<size_t>(T * topk), "tk8");
            DeviceBuffer<uint8_t> tk_ws(dsa_topk_workspace_bytes(T), "tkws8");
            dsa_indexer_scores_topk(d_qi.get(), pool.attn_bk_base(0), d_w.get(), tk.get(), sc.get(), scores_ld, T, pos0,
                                    H_idx, D_idx, topk, 1.0f, Act::BF16, nullptr, tk_ws.get(), d_bt.get(), page_stride);

            kv8_commit(d_k.get() + pos0 * D, d_v.get() + pos0 * D, D, T, pos0, tc_b.get(), tc_a.get(),
                       qpool_contig.attn_kv_base(0), runtime::kKvPageSize, D, Act::BF16, err_c.get(), nullptr,
                       d_bt_contig.get(), q_stride);
            kv8_commit(d_k.get() + pos0 * D, d_v.get() + pos0 * D, D, T, pos0, ts_b.get(), ts_a.get(),
                       qpool_shuf.attn_kv_base(0), runtime::kKvPageSize, D, Act::BF16, err_s.get(), nullptr,
                       d_bt.get(), q_stride);

            Kv8View kvc{}, kvs{};
            kvc.store = qpool_contig.attn_kv_base(0);
            kvc.capacity = runtime::kKvPageSize;
            kvc.W = D;
            kvc.tail_in = tc_b.get();
            kvc.k_new = d_k.get() + pos0 * D;
            kvc.v_new = d_v.get() + pos0 * D;
            kvc.new_ts = D;
            kvc.pos0 = pos0;
            kvc.block_table = d_bt_contig.get();
            kvc.page_stride = q_stride;

            kvs = kvc;
            kvs.store = qpool_shuf.attn_kv_base(0);
            kvs.tail_in = ts_b.get();
            kvs.block_table = d_bt.get();

            DeviceBuffer<uint16_t> out_c(static_cast<size_t>(T * Hq * D), "oc"), out_s(static_cast<size_t>(T * Hq * D), "os");
            const float scale = 1.0f / std::sqrt(static_cast<float>(D));
            dsa_mqa_attention_kv8(d_q.get(), kvc, tk.get(), out_c.get(), T, pos0, Hq, D, topk, scale, Act::BF16, nullptr);
            dsa_mqa_attention_kv8(d_q.get(), kvs, tk.get(), out_s.get(), T, pos0, Hq, D, topk, scale, Act::BF16, nullptr);
            FAF_HIP_CHECK(hipDeviceSynchronize(), "sync kv8 shuf");
            FAF_CHECK(out_c.to_host() == out_s.to_host(), "shuffled kv8 mismatch on ", label);
            std::printf("[PASS] shuffled_paged_kv8_%s (T=%lld, pos0=%lld): 0-ULP exact match!\n", label, (long long)T,
                        (long long)pos0);
        };
        check_kv8_shuf(4, "scalar_sparse");
        // Re-sync tail_b after T=4 so check_kv8_shuf(32) starts cleanly at pos0=2400
        kv8_commit(d_k.get(), d_v.get(), D, pos0, 0, tc_a.get(), tc_b.get(), qpool_contig.attn_kv_base(0),
                   runtime::kKvPageSize, D, Act::BF16, err_c.get(), nullptr, d_bt_contig.get(), q_stride);
        kv8_commit(d_k.get(), d_v.get(), D, pos0, 0, ts_a.get(), ts_b.get(), qpool_shuf.attn_kv_base(0),
                   runtime::kKvPageSize, D, Act::BF16, err_s.get(), nullptr, d_bt.get(), q_stride);
        check_kv8_shuf(32, "wmma_sparse");
    }
}

void test_pool_cow_and_delta() {
    runtime::KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = Act::BF16;
    spec.kv_q8 = false;
    spec.W = 256;
    spec.has_qsa = true;
    spec.qsa_d = 128;
    spec.qsa_keys_per_page = runtime::kKvPageSize;
    spec.has_mtp = true;
    spec.mtp_W = 256;
    spec.mtp_has_qsa = true;
    spec.mtp_qsa_d = 128;

    runtime::KvPagePool pool(spec, 2048);
    const int64_t total_pages = pool.total_pages();
    FAF_CHECK(pool.free_pages() == total_pages, "initial free_pages mismatch");

    // 1. Page 256 COW test
    std::vector<int32_t> bt1;
    FAF_CHECK(pool.ensure_pages(bt1, 256), "ensure 256");
    std::vector<int32_t> toks(256);
    std::iota(toks.begin(), toks.end(), 10);
    const uint64_t h = pool.publish_pages(bt1, toks.data(), 1);
    FAF_CHECK(h != 0, "publish_pages failed");

    std::vector<int32_t> bt2;
    FAF_CHECK(pool.acquire_shared_prefix(toks.data(), 1, bt2), "acquire_shared_prefix failed");
    FAF_CHECK(pool.refcount(bt2[0]) == 2, "shared page refcount != 2");

    // Simulate mtp_pos = 255 write on page 0 -> ensure_private_page must CoW-allocate!
    bool replaced = false;
    FAF_CHECK(pool.ensure_private_page(bt2, 0, nullptr, &replaced), "ensure_private_page failed");
    FAF_CHECK(replaced && bt2[0] != bt1[0], "CoW did not replace shared page 0");
    FAF_CHECK(pool.refcount(bt1[0]) == 1 && pool.refcount(bt2[0]) == 1, "post-CoW refcount != 1");

    // Truncate rollback
    FAF_CHECK(pool.ensure_pages(bt2, 513), "ensure 513");
    pool.truncate_pages(bt2, 256);
    FAF_CHECK(bt2.size() == 1, "truncate_pages failed");
    pool.release_all(bt1);
    pool.release_all(bt2);
    FAF_CHECK(pool.free_pages() == total_pages, "page leak after release_all");

    // 2. Delta assembly check for [0, 255) + [255, 511)
    std::vector<int32_t> bt;
    FAF_CHECK(pool.ensure_pages(bt, 512), "ensure 512");
    std::vector<uint16_t> h_src(511 * 128);
    for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = static_cast<uint16_t>((i * 17 + 3) & 0xFFFFu);
    DeviceBuffer<uint16_t> d_src(h_src.size(), "src");
    FAF_HIP_CHECK(hipMemcpy(d_src.get(), h_src.data(), h_src.size() * 2, hipMemcpyHostToDevice), "src h2d");
    copy_k_idx(d_src.get(), pool.mtp_bk_base(), 511, 0, 128, Act::BF16, nullptr,
               nullptr, 0);
    // Write using block_table
    DeviceBuffer<int32_t> d_bt(bt.size(), "bt");
    FAF_HIP_CHECK(hipMemcpy(d_bt.get(), bt.data(), bt.size() * 4, hipMemcpyHostToDevice), "bt");
    copy_k_idx(d_src.get(), pool.mtp_bk_base(), 511, 0, 128, Act::BF16, nullptr, d_bt.get(),
               static_cast<int64_t>(pool.page_bytes()));
    FAF_HIP_CHECK(hipDeviceSynchronize(), "sync");

    const size_t row_b = 128 * 2;
    std::vector<uint8_t> base_buf(255 * row_b), delta_buf((511 - 255) * row_b);
    uint8_t *p0 = base_buf.data();
    pool.copy_plain_kv(bt, pool.mtp_bk_base(), p0, 255, 0, row_b, true, nullptr, "base");
    uint8_t *p1 = delta_buf.data();
    pool.copy_plain_kv(bt, pool.mtp_bk_base(), p1, 511, 255, row_b, true, nullptr, "delta");
    FAF_HIP_CHECK(hipDeviceSynchronize(), "sync");

    std::vector<uint8_t> assembled(511 * row_b);
    std::memcpy(assembled.data(), base_buf.data(), base_buf.size());
    std::memcpy(assembled.data() + base_buf.size(), delta_buf.data(), delta_buf.size());
    FAF_CHECK(std::memcmp(assembled.data(), h_src.data(), assembled.size()) == 0,
                "mtp_dsa delta [0..255)+[255..511) mismatch");

    pool.release_all(bt);
    FAF_CHECK(pool.free_pages() == total_pages, "page leak in delta test");

    // 3. kv_q8 layout check: 1984 KiB/page -> 4096 pages (1M pool) = 7.75 GiB
    {
        runtime::KvPoolSpec qspec = spec;
        qspec.n_attn_layers = 8;
        qspec.kv_q8 = true;
        runtime::KvPagePool qpool(qspec, 4096LL * runtime::kKvPageSize);
        FAF_CHECK(qpool.page_bytes() == 1984ULL * 1024ULL, "kv_q8 page_bytes expected 1984 KiB, got ",
                    qpool.page_bytes());
        FAF_CHECK(qpool.total_bytes() == 4096ULL * 1984ULL * 1024ULL, "kv_q8 1M pool expected 7.75 GiB");
    }
    std::printf("[PASS] pool_cow_and_delta (page-256 CoW + truncate + [from-1, n-1) delta + kv_q8 7.75 GiB/1M layout)\n");
}

void test_decode_batch(const Mistral5Model &model, bool kv_q8) {
    constexpr int slots = 8;
    const int64_t vocab = model.dims().vocab;
    Mistral5Backend solo(model, 2304, 512, true, slots, 0, kv_q8);
    Mistral5Backend batch(model, 2304, 512, true, slots, 0, kv_q8);
    // Cross a KV8 group, a physical page and the dense-to-sparse DSA transition in different slots.
    const int lengths[slots] = {31, 255, 17, 127, 2047, 2050, 62, 512};
    for (int seq = 0; seq < slots; ++seq) {
        for (int start = 0; start < lengths[seq]; start += 512) {
            std::vector<int32_t> ids(std::min(512, lengths[seq] - start));
            std::iota(ids.begin(), ids.end(), 1000 + seq * 4096 + start);
            solo.forward_rows(seq, ids, 0, false, 0);
            batch.forward_rows(seq, ids, 0, false, 0);
        }
    }

    for (int count : {2, 4, 8}) {
        float max_diff = 0;
        for (int pass = 0; pass < 3; ++pass) {
            const bool cands = pass == 1;
            std::vector<LmBackend::MtpDraftRun> drafts;
            for (int i = 0; i < count; ++i) {
                const int seq = (count + pass - 1 - i) % count;
                drafts.push_back({seq, 3000 + pass * slots + i, 0, 1.0f + 0.1f * i, vocab});
            }
            const auto first = batch.forward_mtp_top2_batch(drafts);
            for (int i = 0; i < count; ++i) {
                auto &r = drafts[i];
                const auto ref = solo.forward_mtp_top2(r.seq, r.token_id, 0, r.inv_T);
                FAF_CHECK(!ref.nan && !first[i].nan && ref.best == first[i].best &&
                            std::abs(ref.best_v - first[i].best_v) <= 1e-4f &&
                            std::abs(ref.p_top1 - first[i].p_top1) <= 1e-5f, "MTP draft mismatch, seq ", r.seq);
                r.step = 1;
                r.token_id = ref.best;
            }
            const auto second = batch.forward_mtp_cands_batch(drafts);
            std::vector<LmBackend::VerifyRun> runs;
            std::vector<LmBackend::VerifyResolve> keep;
            for (int i = 0; i < count; ++i) {
                const auto &r = drafts[i];
                const auto ref = solo.forward_mtp_cands(r.seq, r.token_id, 1, r.inv_T, vocab);
                FAF_CHECK(!ref.nan && !second[i].nan && ref.best == second[i].best &&
                            std::abs(ref.best_v - second[i].best_v) <= 1e-4f, "MTP chain mismatch, seq ", r.seq);
                std::vector<int32_t> ids{3000 + pass * slots + i, r.token_id, ref.best};
                if (pass == 1) ids.front() += 13;  // force catch-up including pair zero
                const int n = (i % 2 == 0) ? 3 : 1;
                ids.resize(n);
                runs.push_back({r.seq, std::move(ids), nullptr});
                keep.push_back({r.seq, (i + pass) % n + 1, -1, pass == 1 && i == count - 1});
            }
            const auto all = batch.verify_batch(runs, cands, vocab);
            for (int i = 0; i < count; ++i) {
                const auto &r = runs[i];
                const auto ref = solo.verify_batch({r}, cands, vocab).front();
                const auto &got = all[i];
                FAF_CHECK(ref.rows == got.rows && ref.row == got.row && ref.cands == got.cands, "batch shape");
                if (cands) {
                    FAF_CHECK(ref.nan == got.nan && ref.cand_id == got.cand_id, "candidate IDs, seq ", r.seq);
                    max_diff = std::max(max_diff, max_abs_diff(ref.cand_v, got.cand_v));
                } else {
                    for (int64_t j = 0; j < ref.rows; ++j) {
                        auto greedy = [&](const LogitRows &l) {
                            const auto start = l.full.begin() + j * l.row;
                            return std::max_element(start, start + l.row) - start;
                        };
                        FAF_CHECK(greedy(ref) == greedy(got), "greedy token, seq ", r.seq, " row ", j);
                    }
                    max_diff = std::max(max_diff, max_abs_diff(ref.full, got.full));
                }
                FAF_CHECK(max_diff <= 1e-4f, "batch logit delta ", max_diff, " seq ", r.seq, " pass ", pass);
                if (keep[i].drop) solo.drop_verify(r.seq);
                else solo.keep_verify(r.seq, keep[i].rows, -1);
            }
            std::reverse(keep.begin(), keep.end());
            batch.keep_verify_batch(keep);
            for (int seq = 0; seq < count; ++seq)
                FAF_CHECK(batch.pos(seq) == solo.pos(seq), "verify resolution position, seq ", seq);
        }
        std::printf("[PASS] decode batch slots=%d kv_q8=%d max logit delta=%g\n", count, kv_q8, max_diff);
    }
}

// Two blocks (GDP, DSA) in the speedy_ht4 formats with random weights: session tests without a checkpoint.
std::string write_tiny_model() {
    constexpr int64_t d = 256, vocab = 512, Hq = 2, D = 256, Hv = 4, C = Hv * 4 * 128 + Hv * 3 * 64, O = Hv * 64;
    constexpr auto F32 = FafEncoding::F32, BF16 = FafEncoding::BF16, HT4 = FafEncoding::HT4;
    constexpr auto Q8 = FafEncoding::Q8RowMajor;
    std::vector<FafTensor> ts;
    auto add = [&](const std::string &name, FafEncoding enc, std::vector<int64_t> shape) {
        FafTensor t;
        t.name = name;
        t.encoding = enc;
        t.shape = std::move(shape);
        t.group_size = enc == Q8 ? 64 : 0;
        ts.push_back(std::move(t));
    };
    add("tok_embeddings.weight", BF16, {vocab, d});
    add("wide_residual_readout.read_logit", F32, {3});
    add("norm.weight", F32, {d});
    add("lm_head.weight", Q8, {vocab, d});
    for (const std::string b : {"blk.0.", "blk.1."}) {
        for (const char *n : {"attn_read_logit", "attn_write_logit", "attn_ret_logit"}) add(b + n, F32, {3});
        add(b + "attn_norm", F32, {d});
    }
    add("blk.0.gdp_in_proj", HT4, {C + O, d});
    add("blk.0.gdp_decay_beta", BF16, {Hv * 4, d});
    add("blk.0.gdp_conv1d", F32, {C, 4});
    add("blk.0.gdp_A_log", F32, {Hv});
    add("blk.0.gdp_dt_bias", F32, {Hv});
    add("blk.0.gdp_o_norm", F32, {O});
    add("blk.0.gdp_wo", HT4, {d, O});
    add("blk.1.attn_qkv", HT4, {(Hq + 2) * D, d});
    add("blk.1.attn_wo", HT4, {d, Hq * D});
    add("blk.1.idx_q_norm_w", F32, {d});
    add("blk.1.idx_q_norm_b", F32, {d});
    add("blk.1.idx_wq_b", Q8, {4 * 128, d});
    add("blk.1.idx_wk", BF16, {128, d});
    add("blk.1.idx_k_norm_w", F32, {128});
    add("blk.1.idx_k_norm_b", F32, {128});
    add("blk.1.idx_weights_proj", F32, {4, d});

    const std::string path = "/tmp/faf_test_m5_tiny_" + std::to_string((long long)::getpid()) + ".faf";
    FafWriter w(path,
                {{"arch", "mistral5"}, {"dim", "256"}, {"n_blocks", "2"}, {"hybrid_layer_pattern", "M*"},
                 {"head_dim", "256"}, {"n_heads", "2"}, {"n_kv_heads", "1"}, {"hidden_dim", "256"},
                 {"vocab_size", "512"}, {"norm_eps", "1e-5"}, {"max_position_embeddings", "4096"},
                 {"squared_relu_tanh_clamp_scale", "16"}, {"dsa_topk", "2048"}, {"dsa_n_heads", "4"},
                 {"dsa_head_dim", "128"}, {"dsa_norm_eps", "1e-6"}, {"moe_num_experts", "32"}, {"moe_top_k", "10"},
                 {"moe_routed_scale", "1"}, {"moe_expert_hidden_dim", "256"}, {"moe_expert_latent_dim", "256"},
                 {"gdp_n_qk_heads", "4"}, {"gdp_n_v_heads", "4"}, {"gdp_qk_head_dim", "128"},
                 {"gdp_v_head_dim", "64"}, {"gdp_conv_kernel_size", "4"}, {"gdp_num_householder", "3"},
                 {"wide_residual_num_residuals", "3"}, {"wide_residual_max_forget", "0.1"}},
                std::move(ts));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < w.tensors().size(); ++i) {
        const FafEncoding enc = w.tensors()[i].encoding;
        for (const FafComponent &c : w.tensors()[i].components) {
            std::vector<uint8_t> buf(c.bytes);
            if (c.role == FafRole::Q) {
                for (auto &v : buf) v = static_cast<uint8_t>(rng());
            } else if (enc == F32 || enc == HT4) {  // values near 1, or HT4's signs (+-1 in su, +-1/16 in sv)
                auto *v = reinterpret_cast<float *>(buf.data());
                const float a = c.role == FafRole::Sv ? 0.0625f : 1.0f;
                for (size_t k = 0; k < buf.size() / 4; ++k)
                    v[k] = enc == F32 ? 1.0f + 0.2f * nd(rng) : (rng() & 1 ? a : -a);
            } else {  // BF16 data, or Q8 groups spanning +-0.1
                auto *v = reinterpret_cast<uint16_t *>(buf.data());
                for (size_t k = 0; k < buf.size() / 2; ++k)
                    v[k] = f2bf(c.role == FafRole::Scale ? 0.2f / 255
                                : c.role == FafRole::Min ? -0.1f
                                                         : 0.06f * nd(rng));
            }
            w.write(i, c.role, buf.data(), buf.size());
        }
    }
    w.finish();
    return path;
}

// Around the kernel switches at 16 and 32 rows, a prefill must match 1-by-1 decode and must not depend on what an
// earlier request left in the session's work buffers.
void test_prefill_rows() {
    const std::string path = write_tiny_model();
    {
        Mistral5Model model(path, Act::BF16);
        Mistral5Session sess(model, 256, 64, 1, false);
        auto prompt = [](int64_t n, int32_t first) {
            std::vector<int32_t> ids(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) ids[static_cast<size_t>(i)] = static_cast<int32_t>((first + 37 * i) % 512);
            return ids;
        };
        std::vector<std::vector<float>> one;
        for (int32_t id : prompt(64, 5)) one.push_back(sess.forward({id}, 1));
        for (const int64_t T : {16, 17, 31, 32, 33, 64}) {
            std::vector<float> got[2];
            for (int k = 0; k < 2; ++k) {
                sess.reset();
                sess.forward(prompt(64, 100 + k), 0);
                sess.reset();
                got[k] = sess.forward(prompt(T, 5), 1);
            }
            FAF_CHECK(got[0] == got[1], "a ", T, "-token prefill depends on the request before it");
            const double cos = cosine_sim(got[0], one[static_cast<size_t>(T - 1)]);
            FAF_CHECK(cos > 0.999, "a ", T, "-token prefill differs from 1-by-1 decode, cosine ", cos);
        }
    }
    std::remove(path.c_str());
    std::printf("[PASS] prefill rows 16, 17, 31, 32, 33, 64 on a used session\n");
}

void test_with_weights(const std::string &weights_path) {
    Mistral5Model model(weights_path, Act::BF16);
    test_decode_batch(model, false);
    test_decode_batch(model, true);
    const int64_t cap = 2048;
    const int64_t pool_cap = 4096;

    // 1. Prefill (T=128) vs 1-by-1 decode cosine > 0.999
    {
        Mistral5Session s_pf(model, cap, 512, 1, false, pool_cap);
        Mistral5Session s_1b1(model, cap, 512, 1, false, pool_cap);
        std::vector<int32_t> prompt(128);
        for (int i = 0; i < 128; ++i) prompt[i] = 100 + (i * 37) % 10000;
        const std::vector<float> lg_pf = s_pf.forward(prompt, 1, 0);
        std::vector<float> lg_1b1;
        for (int i = 0; i < 128; ++i) lg_1b1 = s_1b1.forward({prompt[i]}, (i == 127) ? 1 : 0, 0);
        const double cos = cosine_sim(lg_pf, lg_1b1);
        std::printf("[PASS] prefill_vs_1by1 (T=128): cosine=%.6f\n", cos);
        FAF_CHECK(cos > 0.999, "prefill vs 1-by-1 cosine too low: ", cos);
    }

    // 2. drop_verify / keep_verify across pos=256 boundary + 0 page leaks
    {
        Mistral5Session sess(model, cap, 512, 1, true, pool_cap);
        const int64_t init_free = sess.kv_pool_free_pages();
        std::vector<int32_t> p254(254);
        for (int i = 0; i < 254; ++i) p254[i] = 200 + i;
        sess.forward(p254, 1, 0);
        FAF_CHECK(sess.kv_pool_free_pages() == init_free - 1, "expected 1 page at pos=254");
        const auto previous_h = sess.make_snapshot().last_h;

        // Verify 5 tokens across 256 -> allocates page 1, then drop_verify must return page 1!
        sess.want_candidates(model.dims().vocab);
        sess.forward_verify({10, 11, 12, 13, 14}, 5, 0);
        const auto fallback = sess.last_full_logits_slice(3, 2);
        FAF_CHECK(sess.kv_pool_free_pages() == init_free - 2, "expected 2 pages during verify across 256");
        sess.drop_verify(0);
        FAF_CHECK(sess.kv_pool_free_pages() == init_free - 1, "drop_verify leaked page 1!");
        FAF_CHECK(sess.make_snapshot().last_h == previous_h, "drop_verify changed MTP predecessor");

        // Verify 5 tokens again, keep_verify(rows=1) -> pos=255 -> still 1 page!
        const auto dense = sess.forward_verify({10, 11, 12, 13, 14}, 2, 0);
        FAF_CHECK(dense.size() == fallback.size() &&
                      std::memcmp(dense.data(), fallback.data(), dense.size() * sizeof(float)) == 0,
                    "verify candidate fallback changed LM head input");
        sess.keep_verify(0, 1);
        FAF_CHECK(sess.pos(0) == 255 && sess.kv_pool_free_pages() == init_free - 1, "keep_verify(1) leaked page!");

        // Verify 5 tokens again from 255, keep_verify(rows=3) -> pos=258 -> 2 pages!
        sess.forward_verify({11, 12, 13, 14, 15}, 5, 0);
        sess.keep_verify(0, 3);
        FAF_CHECK(sess.pos(0) == 258 && sess.kv_pool_free_pages() == init_free - 2, "keep_verify(3) page count wrong!");

        sess.reset(0);
        FAF_CHECK(sess.kv_pool_free_pages() == init_free, "reset leaked pages!");
        std::printf("[PASS] verify_rollback_across_256 (0 page leaks)\n");
    }

    // 3. Shared prefix + CoW on pos=256 (run_mtp_body step=0 writes slot 255) + forward
    {
        Mistral5Backend be(model, cap, 512, true, 2, pool_cap);
        std::vector<int32_t> prefix(256);
        for (int i = 0; i < 256; ++i) prefix[i] = 500 + (i * 13) % 5000;

        be.forward_rows(0, prefix, 1, false, 0);
        FAF_CHECK(be.publish_shared_prefix(0, prefix, 256), "publish_shared_prefix(256) failed");
        FAF_CHECK(be.restore_shared_prefix(1, prefix, 1), "restore_shared_prefix(1) failed");
        FAF_CHECK(be.kv_tail_page_shared(1), "expected kv_tail_page_shared=true at pos=256 with MTP");

        // Trigger CoW in run_mtp_body(step=0) on seq 1, then forward next token on both seqs
        const auto m0 = be.session().forward_mtp(777, 0, 0);
        const auto m1 = be.session().forward_mtp(777, 0, 1);
        FAF_CHECK(!be.kv_tail_page_shared(1), "expected CoW to make page 0 private on seq 1");
        FAF_CHECK(max_abs_diff(m0, m1) == 0.0f, "shared prefix MTP logits mismatch after CoW");

        const auto f0 = be.forward_rows(0, {777, 778}, 1, false, 0).full;
        const auto f1 = be.forward_rows(1, {777, 778}, 1, false, 0).full;
        FAF_CHECK(max_abs_diff(f0, f1) == 0.0f, "shared prefix forward logits mismatch");
        std::printf("[PASS] shared_prefix_pos256_cow_and_mtp (0-ULP exact)\n");
    }

    // 4. Full & incremental (from=256) export_snapshot / import_state bit-identity
    {
        Mistral5Backend be_ref(model, cap, 512, true, 1, pool_cap);
        Mistral5Backend be_full(model, cap, 512, true, 1, pool_cap);
        Mistral5Backend be_delta(model, cap, 512, true, 1, pool_cap);

        std::vector<int32_t> p512(512);
        for (int i = 0; i < 512; ++i) p512[i] = 300 + (i * 29) % 8000;

        be_ref.forward_rows(std::vector<int32_t>(p512.begin(), p512.begin() + 256), 1, false, 0);
        be_ref.save_snapshot(0);
        HostBuffer buf_base;
        be_ref.export_snapshot(0, buf_base, 0);

        be_ref.forward_rows(std::vector<int32_t>(p512.begin() + 256, p512.end()), 1, false, 0);
        be_ref.save_snapshot(1);
        HostBuffer buf_full, buf_delta;
        be_ref.export_snapshot(1, buf_full, 0);
        be_ref.export_snapshot(1, buf_delta, 256);

        be_full.import_state(buf_full, 512, 0);
        be_delta.import_state(buf_base, 256, 0);
        be_delta.import_state(buf_delta, 512, 256);

        const auto m_ref = be_ref.forward_mtp(888, 0);
        const auto m_full = be_full.forward_mtp(888, 0);
        const auto m_delta = be_delta.forward_mtp(888, 0);
        FAF_CHECK(max_abs_diff(m_ref, m_full) == 0.0f, "full snapshot MTP logits mismatch");
        FAF_CHECK(max_abs_diff(m_ref, m_delta) == 0.0f, "delta snapshot MTP logits mismatch");

        const auto f_ref = be_ref.forward_rows({888}, 1, false, 0).full;
        const auto f_full = be_full.forward_rows({888}, 1, false, 0).full;
        const auto f_delta = be_delta.forward_rows({888}, 1, false, 0).full;
        FAF_CHECK(max_abs_diff(f_ref, f_full) == 0.0f, "full snapshot forward logits mismatch");
        FAF_CHECK(max_abs_diff(f_ref, f_delta) == 0.0f, "delta snapshot forward logits mismatch");
        std::printf("[PASS] export_import_full_and_delta_from256 (0-ULP exact forward + MTP)\n");
    }

    // 5. kv_q8 = true: prefill vs 1by1, partial keep_verify across pos=32 & 256, and delta export/import at from=256 & 100
    {
        // 5a. Prefill T=128 vs 1by1
        Mistral5Session s_pf(model, cap, 512, 1, false, pool_cap, /*kv_q8=*/true);
        Mistral5Session s_1b1(model, cap, 512, 1, false, pool_cap, /*kv_q8=*/true);
        std::vector<int32_t> prompt(128);
        for (int i = 0; i < 128; ++i) prompt[i] = 100 + (i * 37) % 10000;
        const auto lg_pf = s_pf.forward(prompt, 1, 0);
        std::vector<float> lg_1b1;
        for (int i = 0; i < 128; ++i) lg_1b1 = s_1b1.forward({prompt[i]}, (i == 127) ? 1 : 0, 0);
        const double cos = cosine_sim(lg_pf, lg_1b1);
        FAF_CHECK(cos > 0.999, "kv_q8 prefill vs 1by1 cosine too low: ", cos);
        std::printf("[PASS] kv_q8 prefill_vs_1by1 (T=128): cosine=%.6f\n", cos);

        // 5b. Partial keep_verify across pos=30..36 (kKv8Group=32) and pos=254..260 (page=256) vs raw reference
        Mistral5Session s_ver(model, cap, 512, 1, true, pool_cap, /*kv_q8=*/true);
        Mistral5Session s_raw(model, cap, 512, 1, true, pool_cap, /*kv_q8=*/true);
        const int64_t init_free = s_ver.kv_pool_free_pages();
        std::vector<int32_t> p30(30);
        for (int i = 0; i < 30; ++i) p30[i] = 200 + i;
        s_ver.forward(p30, 1, 0);
        s_raw.forward(p30, 1, 0);
        s_ver.forward_verify({10, 11, 12, 13, 14, 15}, 6, 0);
        s_ver.keep_verify(0, 4);  // pos = 34 (crosses 32!)
        s_raw.forward({10, 11, 12, 13}, 1, 0);
        const auto lg_v1 = s_ver.forward({14}, 1, 0);
        const auto lg_r1 = s_raw.forward({14}, 1, 0);
        FAF_CHECK(max_abs_diff(lg_v1, lg_r1) == 0.0f, "kv_q8 partial keep_verify across 32 mismatch");

        std::vector<int32_t> fill(254 - 35);
        for (size_t i = 0; i < fill.size(); ++i) fill[i] = 400 + static_cast<int32_t>(i);
        s_ver.forward(fill, 1, 0);
        s_raw.forward(fill, 1, 0);
        s_ver.forward_verify({20, 21, 22, 23, 24, 25}, 6, 0);
        s_ver.keep_verify(0, 3);  // pos = 257 (crosses 256!)
        s_raw.forward({20, 21, 22}, 1, 0);
        FAF_CHECK(s_ver.kv_pool_free_pages() == init_free - 2, "kv_q8 keep_verify(257) page count wrong");
        const auto lg_v2 = s_ver.forward({23}, 1, 0);
        const auto lg_r2 = s_raw.forward({23}, 1, 0);
        FAF_CHECK(max_abs_diff(lg_v2, lg_r2) == 0.0f, "kv_q8 partial keep_verify across 256 mismatch");
        s_ver.reset(0);
        FAF_CHECK(s_ver.kv_pool_free_pages() == init_free, "kv_q8 reset leaked pages");
        std::printf("[PASS] kv_q8 verify_rollback across pos=32 and pos=256 (0-ULP exact vs raw, 0 leaks)\n");

        // 5c. Full & delta export_snapshot / import_state at from=256 and from=100 (from % 32 != 0)
        Mistral5Backend be_ref(model, cap, 512, true, 1, pool_cap, /*kv_q8=*/true);
        Mistral5Backend be_full(model, cap, 512, true, 1, pool_cap, /*kv_q8=*/true);
        Mistral5Backend be_d256(model, cap, 512, true, 1, pool_cap, /*kv_q8=*/true);
        Mistral5Backend be_d100(model, cap, 512, true, 1, pool_cap, /*kv_q8=*/true);

        std::vector<int32_t> p512(512);
        for (int i = 0; i < 512; ++i) p512[i] = 300 + (i * 29) % 8000;

        be_ref.forward_rows(std::vector<int32_t>(p512.begin(), p512.begin() + 100), 1, false, 0);
        be_ref.save_snapshot(0);
        HostBuffer buf_100;
        be_ref.export_snapshot(0, buf_100, 0);

        be_ref.forward_rows(std::vector<int32_t>(p512.begin() + 100, p512.begin() + 256), 1, false, 0);
        be_ref.save_snapshot(1);
        HostBuffer buf_256;
        be_ref.export_snapshot(1, buf_256, 0);

        be_ref.forward_rows(std::vector<int32_t>(p512.begin() + 256, p512.end()), 1, false, 0);
        be_ref.save_snapshot(2);
        HostBuffer buf_full, buf_d256, buf_d100;
        be_ref.export_snapshot(2, buf_full, 0);
        be_ref.export_snapshot(2, buf_d256, 256);
        be_ref.export_snapshot(2, buf_d100, 100);

        be_full.import_state(buf_full, 512, 0);
        be_d256.import_state(buf_256, 256, 0);
        be_d256.import_state(buf_d256, 512, 256);
        be_d100.import_state(buf_100, 100, 0);
        be_d100.import_state(buf_d100, 512, 100);

        const auto m_ref = be_ref.forward_mtp(888, 0);
        const auto m_full = be_full.forward_mtp(888, 0);
        const auto m_d256 = be_d256.forward_mtp(888, 0);
        const auto m_d100 = be_d100.forward_mtp(888, 0);
        FAF_CHECK(max_abs_diff(m_ref, m_full) == 0.0f, "kv_q8 full snapshot MTP mismatch");
        FAF_CHECK(max_abs_diff(m_ref, m_d256) == 0.0f, "kv_q8 delta(256) snapshot MTP mismatch");
        FAF_CHECK(max_abs_diff(m_ref, m_d100) == 0.0f, "kv_q8 delta(100) snapshot MTP mismatch");

        const auto f_ref = be_ref.forward_rows({888}, 1, false, 0).full;
        const auto f_full = be_full.forward_rows({888}, 1, false, 0).full;
        const auto f_d256 = be_d256.forward_rows({888}, 1, false, 0).full;
        const auto f_d100 = be_d100.forward_rows({888}, 1, false, 0).full;
        FAF_CHECK(max_abs_diff(f_ref, f_full) == 0.0f, "kv_q8 full snapshot forward mismatch");
        FAF_CHECK(max_abs_diff(f_ref, f_d256) == 0.0f, "kv_q8 delta(256) snapshot forward mismatch");
        FAF_CHECK(max_abs_diff(f_ref, f_d100) == 0.0f, "kv_q8 delta(100) snapshot forward mismatch");
        std::printf("[PASS] kv_q8 export_import_full_and_delta (from=256 and from=100, 0-ULP exact)\n");
    }
}

void eval_kv8_kld(const std::string &weights_path, const std::string &tok_path, const std::string &text_path,
                  int64_t max_tokens) {
    std::ifstream ifs(text_path);
    FAF_CHECK(ifs.good(), "failed to open text_path: ", text_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();

    Tokenizer tok(tok_path);
    std::vector<int32_t> ids = tok.encode(text);
    if (static_cast<int64_t>(ids.size()) > max_tokens) ids.resize(static_cast<size_t>(max_tokens));
    const int64_t N = static_cast<int64_t>(ids.size());
    FAF_CHECK(N >= 64, "corpus too short: ", N);

    Mistral5Model model(weights_path, Act::BF16);
    const int64_t V = model.dims().vocab;
    const int64_t chunk = 256;
    const int64_t cap = N + chunk;

    Mistral5Session s_bf16(model, cap, chunk, 1, false, cap, /*kv_q8=*/false);
    Mistral5Session s_q8(model, cap, chunk, 1, false, cap, /*kv_q8=*/true);

    double nll_bf16 = 0.0, nll_q8 = 0.0;
    double kld_all = 0.0, kld_dense = 0.0, kld_sparse = 0.0;
    int64_t cnt_all = 0, cnt_dense = 0, cnt_sparse = 0;
    int64_t same_top1 = 0, in_top5 = 0;

    for (int64_t off = 0; off < N - 1; off += chunk) {
        const int64_t C = std::min<int64_t>(chunk, N - off);
        std::vector<int32_t> c_ids(ids.begin() + off, ids.begin() + off + C);
        const auto lg_b = s_bf16.forward(c_ids, C, 0);
        const auto lg_q = s_q8.forward(c_ids, C, 0);

        const int64_t eval_rows = std::min<int64_t>(C, (N - 1) - off);
        for (int64_t r = 0; r < eval_rows; ++r) {
            const int64_t pos = off + r;
            const int32_t target = ids[static_cast<size_t>(pos + 1)];
            const float *pb = lg_b.data() + static_cast<size_t>(r) * V;
            const float *pq = lg_q.data() + static_cast<size_t>(r) * V;

            double max_b = -1e30, max_q = -1e30;
            int32_t arg_b = 0, arg_q = 0;
            for (int64_t v = 0; v < V; ++v) {
                const double xb = pb[v], xq = pq[v];
                if (xb > max_b) {
                    max_b = xb;
                    arg_b = static_cast<int32_t>(v);
                }
                if (xq > max_q) {
                    max_q = xq;
                    arg_q = static_cast<int32_t>(v);
                }
            }
            double sum_b = 0.0, sum_q = 0.0;
            for (int64_t v = 0; v < V; ++v) {
                sum_b += std::exp(static_cast<double>(pb[v]) - max_b);
                sum_q += std::exp(static_cast<double>(pq[v]) - max_q);
            }
            const double lse_b = max_b + std::log(sum_b);
            const double lse_q = max_q + std::log(sum_q);
            double kld = 0.0;
            for (int64_t v = 0; v < V; ++v) {
                const double lpb = static_cast<double>(pb[v]) - lse_b;
                const double lpq = static_cast<double>(pq[v]) - lse_q;
                kld += std::exp(lpb) * (lpb - lpq);
            }
            const double nb = lse_b - static_cast<double>(pb[target]);
            const double nq = lse_q - static_cast<double>(pq[target]);

            nll_bf16 += nb;
            nll_q8 += nq;
            kld_all += kld;
            ++cnt_all;
            if (pos < 2048) {
                kld_dense += kld;
                ++cnt_dense;
            } else {
                kld_sparse += kld;
                ++cnt_sparse;
            }
            if (arg_b == arg_q) ++same_top1;
            const float thresh = pq[arg_b];
            int rank_gt = 0;
            for (int64_t v = 0; v < V; ++v) {
                if (pq[v] > thresh) {
                    if (++rank_gt >= 5) break;
                }
            }
            if (rank_gt < 5) ++in_top5;
        }
    }

    const double ppl_b = std::exp(nll_bf16 / cnt_all);
    const double ppl_q = std::exp(nll_q8 / cnt_all);
    std::printf("=== EXACT FULL-VOCAB KV-CACHE Q8 vs BF16 EVAL (%lld tokens) ===\n", (long long)cnt_all);
    std::printf("BF16 PPL     : %.6f\n", ppl_b);
    std::printf("Q8   PPL     : %.6f (delta=%.6f)\n", ppl_q, ppl_q - ppl_b);
    std::printf("Mean KLD     : %.6f (dense <2048: %.6f [%lld] | sparse >=2048: %.6f [%lld])\n",
                kld_all / cnt_all, cnt_dense ? kld_dense / cnt_dense : 0.0, (long long)cnt_dense,
                cnt_sparse ? kld_sparse / cnt_sparse : 0.0, (long long)cnt_sparse);
    std::printf("Same Top-1   : %.3f%% (%lld / %lld)\n", 100.0 * same_top1 / cnt_all, (long long)same_top1,
                (long long)cnt_all);
    std::printf("Top-5 Recall : %.3f%% (%lld / %lld)\n", 100.0 * in_top5 / cnt_all, (long long)in_top5,
                (long long)cnt_all);
}

}  // namespace

int main(int argc, char **argv) {
    std::string weights_path, tok_path, kld_text_path;
    int64_t max_tokens = 10240;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tok_path = argv[++i];
        else if (a == "--eval-kv8-kld" && i + 1 < argc) kld_text_path = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) max_tokens = std::stoll(argv[++i]);
    }
    if (!kld_text_path.empty()) {
        FAF_CHECK(!weights_path.empty() && !tok_path.empty(),
                    "--eval-kv8-kld requires --weights and --tokenizer");
        eval_kv8_kld(weights_path, tok_path, kld_text_path, max_tokens);
        return 0;
    }
    test_shuffled_paged_kernels();
    test_pool_cow_and_delta();
    test_prefill_rows();
    if (!weights_path.empty()) {
        test_with_weights(weights_path);
    } else {
        std::printf("[SKIP] test_mistral5_paged_kv model tests (pass --weights <path>)\n");
    }
    std::printf("ALL MISTRAL 5 PAGED KV TESTS PASSED!\n");
    return 0;
}
