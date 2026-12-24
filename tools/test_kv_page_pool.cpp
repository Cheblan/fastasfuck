// Unit & 0-ULP shuffled-page Bit-Identity tests for runtime::KvPagePool and paged KV kernels.

#include "common/check.hpp"
#include "common/hip_runtime.hpp"
#include "kernels/attention_gqa.hpp"
#include "kernels/kv8.hpp"
#include "kernels/qsa_indexer.hpp"
#include "kernels/types.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/gdn_branch_cache.hpp"
#include "runtime/kv_page_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>

using namespace faf;
using namespace faf::runtime;

namespace {

std::vector<uint16_t> make_bf16_data(size_t n, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        float v = dist(rng);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        out[i] = static_cast<uint16_t>(u >> 16);
    }
    return out;
}

void assert_exact_bytes(const void *a, const void *b, size_t bytes, const char *what) {
    if (std::memcmp(a, b, bytes) == 0) return;
    const auto *pa = static_cast<const uint8_t *>(a);
    const auto *pb = static_cast<const uint8_t *>(b);
    for (size_t i = 0; i < bytes; ++i) {
        if (pa[i] != pb[i]) {
            FAF_FAIL(what, ": byte mismatch at offset ", i, " / ", bytes, " (", (int)pa[i], " vs ", (int)pb[i], ")");
        }
    }
}

void test_pool_lifecycle() {
    KvPoolSpec spec;
    spec.n_attn_layers = 2;
    spec.act = kernels::Act::BF16;
    spec.kv_q8 = true;
    spec.W = 2 * 256;
    spec.has_qsa = true;
    spec.qsa_d = 128;
    spec.has_mtp = true;
    spec.mtp_W = 2 * 256;
    spec.mtp_has_qsa = true;
    spec.mtp_qsa_d = 128;

    // 4 pages = 1024 tokens
    KvPagePool pool(spec, 1024, /*precommit=*/true);
    FAF_CHECK(pool.total_pages() == 4, "expected 4 pages");
    FAF_CHECK(pool.free_pages() == 4, "expected 4 free pages");
    FAF_CHECK(pool.page_bytes() > 0, "expected non-zero page_bytes");

    std::vector<int32_t> bt_a, bt_b, bt_c;
    FAF_CHECK(pool.ensure_pages(bt_a, 512), "alloc 512 for A");
    FAF_CHECK(bt_a.size() == 2 && pool.free_pages() == 2, "A should use 2 pages");
    FAF_CHECK(pool.ensure_pages(bt_b, 512), "alloc 512 for B");
    FAF_CHECK(bt_b.size() == 2 && pool.free_pages() == 0, "B should use 2 pages");

    // Exhaustion: C cannot allocate, pool remains intact
    FAF_CHECK(!pool.ensure_pages(bt_c, 1), "pool exhaustion must return false");
    FAF_CHECK(bt_c.empty() && pool.free_pages() == 0, "exhausted alloc must not leak");

    // Refcount test on bt_a[0]
    int32_t p0 = bt_a[0];
    pool.retain_page(p0);
    FAF_CHECK(pool.refcount(p0) == 2, "refcount should be 2");
    pool.truncate_pages(bt_a, 256);
    FAF_CHECK(bt_a.size() == 1 && pool.free_pages() == 1, "truncate 512->256 frees 1 page");
    pool.release_all(bt_a);
    FAF_CHECK(bt_a.empty() && pool.free_pages() == 1, "retained page must stay allocated");
    FAF_CHECK(pool.refcount(p0) == 1, "refcount should drop to 1");
    pool.release_page(p0);
    FAF_CHECK(pool.free_pages() == 2 && pool.refcount(p0) == 0, "releasing last ref frees page");

    pool.release_all(bt_b);
    FAF_CHECK(pool.free_pages() == 4, "all pages must be returned");
    std::printf("  [PASS] test_pool_lifecycle\n");
}

void test_shuffled_page_bit_identity_plain() {
    constexpr int64_t Hq = 16, Hk = 2, D = 256, W = Hk * D;
    constexpr int64_t IdxH = 4, IdxD = 128;
    constexpr int64_t QStride = Hq * 2 * D + 2 * W + IdxH * IdxD + IdxD;
    constexpr int64_t T = 317;  // crosses page 0 (256) -> page 1 (61)
    constexpr int64_t Cap = 1024;
    constexpr int64_t CapBlocks = Cap / 4 + 1;
    constexpr auto Act = kernels::Act::BF16;

    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = Act;
    spec.kv_q8 = false;
    spec.W = W;
    spec.has_qsa = true;
    spec.qsa_d = IdxD;
    KvPagePool pool(spec, 2048, /*precommit=*/true);  // 8 pages

    // Shuffle page IDs deliberately: allocate 8 pages, keep [6, 1, 7, 3]
    std::vector<int32_t> all_bt;
    FAF_CHECK(pool.ensure_pages(all_bt, 2048), "alloc 8 pages");
    std::vector<int32_t> bt = {6, 1, 7, 3};
    DeviceBuffer<int32_t> d_bt(bt.size(), "shuffled bt");
    FAF_HIP_CHECK(hipMemcpy(d_bt.get(), bt.data(), bt.size() * sizeof(int32_t), hipMemcpyHostToDevice), "upload bt");
    const int64_t page_stride = static_cast<int64_t>(pool.page_bytes());

    // Inputs
    auto h_proj = make_bf16_data((size_t)(T * QStride), 42);
    auto h_inv_freq = std::vector<float>(D / 2, 1e-4f);
    for (int64_t i = 0; i < D / 2; ++i) h_inv_freq[(size_t)i] = std::pow(10000.0f, -2.0f * i / D);
    std::vector<float> h_qnorm((size_t)D, 1.0f), h_knorm((size_t)D, 1.0f);
    std::vector<float> h_iqnorm((size_t)IdxD, 1.0f), h_iknorm((size_t)IdxD, 1.0f);

    DeviceBuffer<uint16_t> d_proj_lin(h_proj.size(), "proj_lin"), d_proj_pg(h_proj.size(), "proj_pg");
    FAF_HIP_CHECK(hipMemcpy(d_proj_lin.get(), h_proj.data(), h_proj.size() * 2, hipMemcpyHostToDevice), "proj_lin");
    FAF_HIP_CHECK(hipMemcpy(d_proj_pg.get(), h_proj.data(), h_proj.size() * 2, hipMemcpyHostToDevice), "proj_pg");

    DeviceBuffer<float> d_inv(h_inv_freq.size(), "inv_freq");
    FAF_HIP_CHECK(hipMemcpy(d_inv.get(), h_inv_freq.data(), h_inv_freq.size() * 4, hipMemcpyHostToDevice), "inv");

    auto upload_norm = [](const std::vector<float> &v, const char *name) {
        DeviceBuffer<float> b(v.size(), name);
        FAF_HIP_CHECK(hipMemcpy(b.get(), v.data(), v.size() * 4, hipMemcpyHostToDevice), name);
        return b;
    };
    auto d_qn = upload_norm(h_qnorm, "qn");
    auto d_kn = upload_norm(h_knorm, "kn");
    auto d_iqn = upload_norm(h_iqnorm, "iqn");
    auto d_ikn = upload_norm(h_iknorm, "ikn");

    DeviceBuffer<uint16_t> d_k_lin((size_t)(Cap * W), "k_lin"), d_v_lin((size_t)(Cap * W), "v_lin");
    DeviceBuffer<uint16_t> d_bk_lin((size_t)(CapBlocks * IdxD), "bk_lin");
    DeviceBuffer<uint16_t> d_tail_lin(3 * IdxD, "tail_lin"), d_tail_pg(3 * IdxD, "tail_pg");

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");

    // 1. qk_norm_rope_jobs (linear vs paged)
    {
        auto *pl = reinterpret_cast<uint8_t *>(d_proj_lin.get());
        auto *pp = reinterpret_cast<uint8_t *>(d_proj_pg.get());
        kernels::NormRopeJob jobs_lin[4] = {
            {pl, QStride, 2 * D, pl, QStride, 2 * D, Hq, D, d_qn.get()},
            {pl + (Hq * 2 * D) * 2, QStride, D, d_k_lin.get(), W, D, Hk, D, d_kn.get()},
            {pl + (Hq * 2 * D + W) * 2, QStride, D, d_v_lin.get(), W, D, Hk, D, nullptr},
            {pl + (Hq * 2 * D + 2 * W) * 2, QStride, IdxD, pl + (Hq * 2 * D + 2 * W) * 2, QStride, IdxD, IdxH, IdxD,
             d_iqn.get()}};
        kernels::NormRopeJob jobs_pg[4] = {
            {pp, QStride, 2 * D, pp, QStride, 2 * D, Hq, D, d_qn.get()},
            {pp + (Hq * 2 * D) * 2, QStride, D, pool.attn_k_base(0), W, D, Hk, D, d_kn.get(), d_bt.get(), page_stride,
             0},
            {pp + (Hq * 2 * D + W) * 2, QStride, D, pool.attn_v_base(0), W, D, Hk, D, nullptr, d_bt.get(), page_stride,
             0},
            {pp + (Hq * 2 * D + 2 * W) * 2, QStride, IdxD, pp + (Hq * 2 * D + 2 * W) * 2, QStride, IdxD, IdxH, IdxD,
             d_iqn.get()}};
        kernels::qk_norm_rope_jobs(jobs_lin, 4, T, 1e-6f, 64, 0, d_inv.get(), Act, stream);
        kernels::qk_norm_rope_jobs(jobs_pg, 4, T, 1e-6f, 64, 0, d_inv.get(), Act, stream);
    }

    // 2. qsa_block_keys (linear vs paged)
    {
        auto *kl = reinterpret_cast<uint8_t *>(d_proj_lin.get()) + (Hq * 2 * D + 2 * W + IdxH * IdxD) * 2;
        auto *kp = reinterpret_cast<uint8_t *>(d_proj_pg.get()) + (Hq * 2 * D + 2 * W + IdxH * IdxD) * 2;
        kernels::qsa_block_keys(kl, QStride, T, 0, nullptr, d_tail_lin.get(), IdxD, d_ikn.get(), 1e-6f, d_inv.get(), 64,
                                d_bk_lin.get(), CapBlocks, Act, stream);
        kernels::qsa_block_keys(kp, QStride, T, 0, nullptr, d_tail_pg.get(), IdxD, d_ikn.get(), 1e-6f, d_inv.get(), 64,
                                pool.attn_bk_base(0), kKvPageQsaBlocks, Act, stream, 1.0f, {}, 0, d_bt.get(),
                                page_stride);
    }

    // 3. qsa_scores (linear vs paged)
    const int64_t ld = 96;
    DeviceBuffer<float> d_sc_lin((size_t)(T * ld), "sc_lin"), d_sc_pg((size_t)(T * ld), "sc_pg");
    {
        auto *ql = reinterpret_cast<uint8_t *>(d_proj_lin.get()) + (Hq * 2 * D + 2 * W) * 2;
        auto *qp = reinterpret_cast<uint8_t *>(d_proj_pg.get()) + (Hq * 2 * D + 2 * W) * 2;
        kernels::qsa_scores(ql, QStride, IdxD, T, 0, IdxH, IdxD, d_bk_lin.get(), CapBlocks, d_sc_lin.get(), ld, Act,
                            stream);
        kernels::qsa_scores(qp, QStride, IdxD, T, 0, IdxH, IdxD, pool.attn_bk_base(0), kKvPageQsaBlocks, d_sc_pg.get(),
                            ld, Act, stream, kernels::ScoresPath::Auto, d_bt.get(), page_stride);
    }

    // 4. attention & attention_wmma & attention_gathered & attention_gathered_wmma
    const kernels::AttentionShape as{T, 0, Hq, Hk, D, QStride, 2 * D};
    const float scale = 1.0f / std::sqrt((float)D);
    size_t ws_bytes = std::max(
        {kernels::attention_workspace_bytes(as), kernels::attention_wmma_workspace_bytes(as),
         kernels::attention_gathered_workspace_bytes(as, 16),
         kernels::attention_gathered_wmma_workspace_bytes(as, 16)});
    DeviceBuffer<float> d_ws(ws_bytes / 4 + 1, "attn_ws");
    DeviceBuffer<uint16_t> d_out_lin((size_t)(T * Hq * D), "out_lin"), d_out_pg((size_t)(T * Hq * D), "out_pg");
    DeviceBuffer<uint32_t> d_err(3, "attn_err");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 12, stream), "zero err");

    auto check_out = [&](const char *label) {
        FAF_HIP_CHECK(hipStreamSynchronize(stream), label);
        std::vector<uint8_t> hl(d_out_lin.size() * 2), hp(d_out_pg.size() * 2);
        FAF_HIP_CHECK(hipMemcpy(hl.data(), d_out_lin.get(), hl.size(), hipMemcpyDeviceToHost), "d2h lin");
        FAF_HIP_CHECK(hipMemcpy(hp.data(), d_out_pg.get(), hp.size(), hipMemcpyDeviceToHost), "d2h pg");
        assert_exact_bytes(hl.data(), hp.data(), hl.size(), label);
    };

    auto *ql = reinterpret_cast<uint8_t *>(d_proj_lin.get());
    auto *qp = reinterpret_cast<uint8_t *>(d_proj_pg.get());

    kernels::attention(ql, ql + D * 2, d_k_lin.get(), d_v_lin.get(), Cap, as, scale, d_out_lin.get(), d_ws.get(),
                       ws_bytes, Act, stream);
    kernels::attention(qp, qp + D * 2, pool.attn_k_base(0), pool.attn_v_base(0), kKvPageSize, as, scale,
                       d_out_pg.get(), d_ws.get(), ws_bytes, Act, stream, d_bt.get(), page_stride);
    check_out("attention(plain)");

    kernels::attention_wmma(ql, ql + D * 2, d_k_lin.get(), d_v_lin.get(), Cap, as, scale, d_out_lin.get(), d_ws.get(),
                            ws_bytes, Act, stream);
    kernels::attention_wmma(qp, qp + D * 2, pool.attn_k_base(0), pool.attn_v_base(0), kKvPageSize, as, scale,
                            d_out_pg.get(), d_ws.get(), ws_bytes, Act, stream, kernels::AttnPrecision::Exact,
                            d_bt.get(), page_stride);
    check_out("attention_wmma(plain)");

    // Gathered (select blocks spanning both pages: e.g. blocks 0, 3, 63, 64, 70)
    const int64_t qsa_k = 16;
    std::vector<int32_t> h_sel((size_t)(T * qsa_k), 0), h_nsel((size_t)T, 5);
    for (int64_t t = 0; t < T; ++t) {
        int32_t *row = h_sel.data() + t * qsa_k;
        row[0] = 0;
        row[1] = 3;
        row[2] = 63;
        row[3] = 64;
        row[4] = 70;
        h_nsel[(size_t)t] = std::min<int32_t>(5, (int32_t)(t / 4 + 1));
    }
    DeviceBuffer<int32_t> d_sel(h_sel.size(), "sel"), d_nsel(h_nsel.size(), "nsel");
    FAF_HIP_CHECK(hipMemcpy(d_sel.get(), h_sel.data(), h_sel.size() * 4, hipMemcpyHostToDevice), "sel");
    FAF_HIP_CHECK(hipMemcpy(d_nsel.get(), h_nsel.data(), h_nsel.size() * 4, hipMemcpyHostToDevice), "nsel");

    kernels::attention_gathered(ql, ql + D * 2, d_k_lin.get(), d_v_lin.get(), Cap, as, d_sel.get(), d_nsel.get(),
                                qsa_k, scale, d_out_lin.get(), d_ws.get(), ws_bytes, d_err.get(), Act, stream);
    kernels::attention_gathered(qp, qp + D * 2, pool.attn_k_base(0), pool.attn_v_base(0), kKvPageSize, as, d_sel.get(),
                                d_nsel.get(), qsa_k, scale, d_out_pg.get(), d_ws.get(), ws_bytes, d_err.get(), Act,
                                stream, d_bt.get(), page_stride);
    check_out("attention_gathered(plain)");

    kernels::attention_gathered_wmma(ql, ql + D * 2, d_k_lin.get(), d_v_lin.get(), Cap, as, d_sel.get(), d_nsel.get(),
                                     qsa_k, scale, d_out_lin.get(), d_ws.get(), ws_bytes, d_err.get(), Act, stream);
    kernels::attention_gathered_wmma(qp, qp + D * 2, pool.attn_k_base(0), pool.attn_v_base(0), kKvPageSize, as,
                                     d_sel.get(), d_nsel.get(), qsa_k, scale, d_out_pg.get(), d_ws.get(), ws_bytes,
                                     d_err.get(), Act, stream, kernels::AttnPrecision::Exact, d_bt.get(),
                                     page_stride);
    check_out("attention_gathered_wmma(plain)");

    // Check qsa_scores exactness too
    {
        std::vector<float> sl(d_sc_lin.size()), sp(d_sc_pg.size());
        FAF_HIP_CHECK(hipMemcpy(sl.data(), d_sc_lin.get(), sl.size() * 4, hipMemcpyDeviceToHost), "sc_lin");
        FAF_HIP_CHECK(hipMemcpy(sp.data(), d_sc_pg.get(), sp.size() * 4, hipMemcpyDeviceToHost), "sc_pg");
        assert_exact_bytes(sl.data(), sp.data(), sl.size() * 4, "qsa_scores(plain)");
    }

    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("  [PASS] test_shuffled_page_bit_identity_plain (0-ULP)\n");
}

void test_shuffled_page_bit_identity_kv8() {
    constexpr int64_t Hq = 16, Hk = 2, D = 256, W = Hk * D;
    constexpr int64_t QStride = Hq * 2 * D;
    constexpr int64_t T = 307;  // crosses kKv8Group=32 and kKvPageSize=256, leaves 19-row tail
    constexpr int64_t Cap = 512;
    constexpr auto Act = kernels::Act::BF16;

    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = Act;
    spec.kv_q8 = true;
    spec.W = W;
    KvPagePool pool(spec, 2048, /*precommit=*/true);  // 8 pages

    std::vector<int32_t> all_bt;
    FAF_CHECK(pool.ensure_pages(all_bt, 2048), "alloc 8 pages");
    std::vector<int32_t> bt = {5, 2, 7, 0};
    DeviceBuffer<int32_t> d_bt(bt.size(), "shuffled bt");
    FAF_HIP_CHECK(hipMemcpy(d_bt.get(), bt.data(), bt.size() * sizeof(int32_t), hipMemcpyHostToDevice), "upload bt");
    const int64_t page_stride = static_cast<int64_t>(pool.page_bytes());

    auto h_q = make_bf16_data((size_t)(T * QStride), 77);
    auto h_kv = make_bf16_data((size_t)(T * 2 * W), 88);
    DeviceBuffer<uint16_t> d_q(h_q.size(), "q"), d_kv(h_kv.size(), "kv");
    FAF_HIP_CHECK(hipMemcpy(d_q.get(), h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice), "q");
    FAF_HIP_CHECK(hipMemcpy(d_kv.get(), h_kv.data(), h_kv.size() * 2, hipMemcpyHostToDevice), "kv");

    DeviceBuffer<uint8_t> d_store_lin(kernels::kv8_bytes(Cap, W), "kv8_lin");
    DeviceBuffer<uint8_t> d_tail_lin(kernels::kv8_tail_bytes(W, Act), "tail_lin");
    DeviceBuffer<uint8_t> d_tail_pg(kernels::kv8_tail_bytes(W, Act), "tail_pg");
    DeviceBuffer<uint32_t> d_err(3, "err");

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");
    FAF_HIP_CHECK(hipMemsetAsync(d_err.get(), 0, 12, stream), "zero err");

    const uint8_t *k_in = reinterpret_cast<const uint8_t *>(d_kv.get());
    const uint8_t *v_in = k_in + (size_t)W * 2;
    kernels::kv8_commit(k_in, v_in, 2 * W, T, 0, nullptr, d_tail_lin.get(), d_store_lin.get(), Cap, W, Act,
                        d_err.get(), stream);
    kernels::kv8_commit(k_in, v_in, 2 * W, T, 0, nullptr, d_tail_pg.get(), pool.attn_kv_base(0), kKvPageSize, W, Act,
                        d_err.get(), stream, d_bt.get(), page_stride);

    // Verify staged dequant exactness
    const int64_t exact_rows = kernels::kv8_exact_from(T - 1);
    DeviceBuffer<uint16_t> d_sk_lin((size_t)(exact_rows * W), "sk_lin"), d_sv_lin((size_t)(exact_rows * W), "sv_lin");
    DeviceBuffer<uint16_t> d_sk_pg((size_t)(exact_rows * W), "sk_pg"), d_sv_pg((size_t)(exact_rows * W), "sv_pg");
    kernels::kv8_dequant(d_store_lin.get(), Cap, W, 0, exact_rows, d_sk_lin.get(), d_sv_lin.get(), Act, true, stream);
    kernels::kv8_dequant(pool.attn_kv_base(0), kKvPageSize, W, 0, exact_rows, d_sk_pg.get(), d_sv_pg.get(), Act, true,
                         stream, d_bt.get(), page_stride);

    FAF_HIP_CHECK(hipStreamSynchronize(stream), "kv8_dequant");
    {
        std::vector<uint8_t> hl(d_sk_lin.size() * 2), hp(d_sk_pg.size() * 2);
        FAF_HIP_CHECK(hipMemcpy(hl.data(), d_sk_lin.get(), hl.size(), hipMemcpyDeviceToHost), "sk_lin");
        FAF_HIP_CHECK(hipMemcpy(hp.data(), d_sk_pg.get(), hp.size(), hipMemcpyDeviceToHost), "sk_pg");
        assert_exact_bytes(hl.data(), hp.data(), hl.size(), "kv8_dequant K");
        FAF_HIP_CHECK(hipMemcpy(hl.data(), d_sv_lin.get(), hl.size(), hipMemcpyDeviceToHost), "sv_lin");
        FAF_HIP_CHECK(hipMemcpy(hp.data(), d_sv_pg.get(), hp.size(), hipMemcpyDeviceToHost), "sv_pg");
        assert_exact_bytes(hl.data(), hp.data(), hl.size(), "kv8_dequant V");
    }

    // Verify attention & attention_wmma on Kv8View (both unstaged and staged)
    kernels::Kv8View view_lin{d_store_lin.get(), Cap, W, nullptr, k_in, v_in, 2 * W, 0};
    kernels::Kv8View view_pg{pool.attn_kv_base(0), kKvPageSize, W, nullptr, k_in, v_in, 2 * W, 0, nullptr, nullptr, 0,
                             d_bt.get(), page_stride};

    const kernels::AttentionShape as{T, 0, Hq, Hk, D, QStride, 2 * D};
    const float scale = 1.0f / std::sqrt((float)D);
    size_t ws_bytes = std::max(kernels::attention_workspace_bytes(as), kernels::attention_wmma_workspace_bytes(as));
    DeviceBuffer<float> d_ws(ws_bytes / 4 + 1, "attn_ws");
    DeviceBuffer<uint16_t> d_out_lin((size_t)(T * Hq * D), "out_lin"), d_out_pg((size_t)(T * Hq * D), "out_pg");

    auto check_out = [&](const char *label) {
        FAF_HIP_CHECK(hipStreamSynchronize(stream), label);
        std::vector<uint8_t> hl(d_out_lin.size() * 2), hp(d_out_pg.size() * 2);
        FAF_HIP_CHECK(hipMemcpy(hl.data(), d_out_lin.get(), hl.size(), hipMemcpyDeviceToHost), "d2h lin");
        FAF_HIP_CHECK(hipMemcpy(hp.data(), d_out_pg.get(), hp.size(), hipMemcpyDeviceToHost), "d2h pg");
        assert_exact_bytes(hl.data(), hp.data(), hl.size(), label);
    };

    auto *q_ptr = reinterpret_cast<uint8_t *>(d_q.get());
    kernels::attention(q_ptr, q_ptr + D * 2, view_lin, as, scale, d_out_lin.get(), d_ws.get(), ws_bytes, Act, stream);
    kernels::attention(q_ptr, q_ptr + D * 2, view_pg, as, scale, d_out_pg.get(), d_ws.get(), ws_bytes, Act, stream);
    check_out("attention(kv8)");

    kernels::attention_wmma(q_ptr, q_ptr + D * 2, view_lin, as, scale, d_out_lin.get(), d_ws.get(), ws_bytes, Act,
                            stream);
    kernels::attention_wmma(q_ptr, q_ptr + D * 2, view_pg, as, scale, d_out_pg.get(), d_ws.get(), ws_bytes, Act,
                            stream);
    check_out("attention_wmma(kv8)");

    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("  [PASS] test_shuffled_page_bit_identity_kv8 (0-ULP)\n");
}

void test_prefix_sharing_and_resurrection() {
    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = kernels::Act::BF16;
    spec.kv_q8 = true;
    spec.W = 256;
    KvPagePool pool(spec, /*pool_capacity_tokens=*/1024, /*precommit=*/false);

    std::vector<int32_t> toks(512);
    for (int i = 0; i < 512; ++i) toks[(size_t)i] = 1000 + i;

    std::vector<int32_t> slot0, slot1, slot2;
    FAF_CHECK(pool.ensure_pages(slot0, 512), "alloc slot0");
    FAF_CHECK(pool.free_pages() == 2, "2 free after slot0");
    const uint64_t h = pool.publish_pages(slot0, toks.data(), 2);
    FAF_CHECK(h != 0, "publish hash");

    std::vector<uint64_t> hashes;
    pool.probe_prefix(toks.data(), 512, hashes);
    FAF_CHECK(hashes.size() == 2 && hashes[1] == h, "probe_prefix matched 2 pages");

    FAF_CHECK(pool.acquire_shared_prefix(toks.data(), 2, slot1), "acquire slot1");
    FAF_CHECK(slot1 == slot0, "zero-copy same physical pages");
    FAF_CHECK(pool.free_pages() == 2, "sharing costs 0 extra pages");
    FAF_CHECK(pool.refcount(slot0[0]) == 2 && pool.refcount(slot0[1]) == 2, "refcount == 2");

    pool.release_all(slot0);
    FAF_CHECK(pool.refcount(slot1[0]) == 1 && pool.free_pages() == 2, "slot1 still owns");

    pool.release_all(slot1);
    FAF_CHECK(pool.free_pages() == 4 && pool.cached_pages() == 2, "cached in free_lru");

    FAF_CHECK(pool.acquire_shared_prefix(toks.data(), 2, slot2), "resurrect slot2");
    FAF_CHECK(pool.free_pages() == 2 && pool.cached_pages() == 0, "resurrected from free_lru");
    FAF_CHECK(pool.refcount(slot2[0]) == 1 && pool.refcount(slot2[1]) == 1, "refcount == 1");
    pool.release_all(slot2);
    std::printf("  [PASS] test_prefix_sharing_and_resurrection\n");
}

void test_republish_prefix() {
    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.W = 32;
    constexpr int64_t pages = 4, n = pages * kKvPageSize;
    KvPagePool pool(spec, n, false);
    std::vector<int32_t> ids(n), bt, hit;
    for (int64_t i = 0; i < n; ++i) ids[(size_t)i] = (int32_t)i;
    FAF_CHECK(pool.ensure_pages(bt, n), "allocate prefix");
    const auto check = [&](int64_t count) {
        uint64_t h = 0;
        for (int64_t i = 0; i < count; ++i)
            h = KvPagePool::hash_page(h, ids.data() + i * kKvPageSize);
        FAF_CHECK(pool.publish_pages(bt, ids.data(), count) == h, "wrong chain hash for ", count, " pages");
        FAF_CHECK(pool.acquire_shared_prefix(ids.data(), count, hit) && (int64_t)hit.size() == count &&
                        std::equal(hit.begin(), hit.end(), bt.begin()),
                    "prefix acquisition mismatch");
        pool.release_all(hit);
    };
    for (int64_t i = 1; i <= pages; ++i) check(i);
    check(pages);
    const auto old = ids;
    ids[kKvPageSize - 1] = -1;  // later pages are identical but have different ancestors
    check(pages);
    FAF_CHECK(!pool.acquire_shared_prefix(old.data(), pages, hit), "stale prefix still indexed");
    pool.release_all(bt);
    FAF_CHECK(pool.ensure_pages(bt, n), "reuse evicted pages");
    check(pages);
    pool.release_all(bt);
    std::printf("  [PASS] test_republish_prefix\n");
}

void test_cow_ensure_private_page() {
    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = kernels::Act::BF16;
    spec.kv_q8 = false;
    spec.W = 64;
    KvPagePool pool(spec, /*pool_capacity_tokens=*/1024, /*precommit=*/false);

    hipStream_t stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&stream), "stream");

    std::vector<int32_t> toks(256, 42);
    std::vector<int32_t> slot0, slot1;
    FAF_CHECK(pool.ensure_pages(slot0, 256), "alloc slot0");
    std::vector<uint8_t> pattern(pool.page_bytes());
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = (uint8_t)(i * 131 + 7);
    FAF_HIP_CHECK(hipMemcpyAsync(pool.slab_base() + (size_t)slot0[0] * pool.page_bytes(), pattern.data(),
                                   pattern.size(), hipMemcpyHostToDevice, stream),
                    "h2d pattern");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync");
    pool.publish_pages(slot0, toks.data(), 1);
    FAF_CHECK(pool.acquire_shared_prefix(toks.data(), 1, slot1), "acquire slot1");
    FAF_CHECK(pool.refcount(slot0[0]) == 2, "refcount == 2");

    const int32_t shared_pid = slot0[0];
    bool replaced = false;
    FAF_CHECK(pool.ensure_private_page(slot1, 0, stream, &replaced), "CoW");
    FAF_CHECK(replaced && slot1[0] != shared_pid, "CoW allocated new page");
    FAF_CHECK(pool.refcount(shared_pid) == 1 && pool.refcount(slot1[0]) == 1, "both private");

    std::vector<uint8_t> got(pool.page_bytes());
    FAF_HIP_CHECK(hipMemcpy(got.data(), pool.slab_base() + (size_t)slot1[0] * pool.page_bytes(), got.size(),
                              hipMemcpyDeviceToHost),
                    "d2h cow");
    assert_exact_bytes(pattern.data(), got.data(), got.size(), "cow_page_copy");

    pool.release_all(slot0);
    pool.release_all(slot1);
    FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
    std::printf("  [PASS] test_cow_ensure_private_page\n");
}

void test_pool_exhaustion_no_crash() {
    KvPoolSpec spec;
    spec.n_attn_layers = 1;
    spec.act = kernels::Act::BF16;
    spec.kv_q8 = true;
    spec.W = 256;
    KvPagePool pool(spec, /*pool_capacity_tokens=*/1024, /*precommit=*/false);

    std::vector<int32_t> slot0, slot1;
    FAF_CHECK(pool.ensure_pages(slot0, 768), "slot0 takes 3 pages");
    FAF_CHECK(!pool.ensure_pages(slot1, 512), "slot1 cannot take 2 pages when 1 free");
    FAF_CHECK(slot1.empty() && pool.free_pages() == 1, "slot1 unchanged on failure");
    pool.release_all(slot0);
    FAF_CHECK(pool.free_pages() == 4, "all 4 free after release");
    std::printf("  [PASS] test_pool_exhaustion_no_crash\n");
}

// Host only: a cache that hands evicted blobs over to new entries keeps and returns what a cache without that does.
void test_branch_cache_take_evicted() {
    constexpr size_t kBlob = 1000;
    GdnBranchCache plain(8 * kBlob + kBlob / 2), reusing(8 * kBlob + kBlob / 2);
    std::mt19937 rng(3);
    int reused = 0, hits = 0;
    for (int i = 0; i < 20000; ++i) {
        const uint64_t hash = 1 + rng() % 24;
        const int64_t pos = kKvPageSize * (1 + (int64_t)(rng() % 2));
        GdnBranchState a, b;
        const bool known = plain.has(hash, pos);
        FAF_CHECK(reusing.has(hash, pos) == known, "take_evicted evicted another entry than put, operation ", i);
        if (known) {
            FAF_CHECK(plain.get(hash, pos, a) && reusing.get(hash, pos, b), "lost an entry, operation ", i);
            FAF_CHECK(*a.blob == *b.blob, "wrong blob, operation ", i);
            ++hits;
            continue;
        }
        a.chain_hash = hash, a.pos = pos;
        a.blob = std::make_shared<std::vector<uint8_t>>(rng() % 8 ? kBlob : kBlob / 2, (uint8_t)rng());  // two sizes
        b.chain_hash = hash, b.pos = pos;
        b.blob = reusing.take_evicted(a.blob->size());
        reused += !b.blob->empty();
        *b.blob = *a.blob;
        plain.put(std::move(a));
        reusing.put(std::move(b));
    }
    FAF_CHECK(reused > 1000 && hits > 1000, "only ", reused, " blobs reused and ", hits, " restored");
    // A blob larger than the whole cache is never stored, so nothing may go for it.
    FAF_CHECK(reusing.take_evicted(100 * kBlob)->empty(), "handed out storage for a blob the cache never takes");
    for (uint64_t hash = 1; hash <= 24; ++hash)
        for (const int64_t pos : {kKvPageSize, 2 * kKvPageSize})
            FAF_CHECK(reusing.has(hash, pos) == plain.has(hash, pos), "evicted for a blob the cache never takes");
    std::printf("  [PASS] test_branch_cache_take_evicted (%d reused, %d restored)\n", reused, hits);
}

// Host only: a restore reads the cached blob itself. It stays alive and unchanged meanwhile, whatever happens to its
// entry, and becomes storage for a new blob only afterwards.
void test_branch_cache_restore_in_place() {
    constexpr size_t kBlob = 4096;
    GdnBranchCache cache(3 * kBlob);
    // Every byte of a blob is its hash and a version.
    const auto state = [](uint64_t hash, std::shared_ptr<std::vector<uint8_t>> blob, int version) {
        GdnBranchState s;
        s.chain_hash = hash, s.pos = kKvPageSize, s.blob = std::move(blob);
        s.blob->assign(kBlob, (uint8_t)(hash * 16 + (uint64_t)version));
        return s;
    };
    const auto publish = [&](uint64_t hash, int version) {
        cache.put(state(hash, cache.take_evicted(kBlob), version));
    };
    const auto intact = [](const GdnBranchState &s, int version) {
        const uint8_t want = (uint8_t)(s.chain_hash * 16 + (uint64_t)version);
        return s.blob->size() == kBlob && std::count(s.blob->begin(), s.blob->end(), want) == (ptrdiff_t)kBlob;
    };
    for (uint64_t h = 1; h <= 3; ++h) publish(h, 0);
    GdnBranchState a, b, c;
    FAF_CHECK(cache.get(1, kKvPageSize, a) && cache.get(1, kKvPageSize, b), "lost an entry");
    FAF_CHECK(a.blob == b.blob, "a restore copied the blob");

    for (uint64_t h = 4; h <= 6; ++h) publish(h, 0);  // evicts 2, 3 and then 1, which is being read
    FAF_CHECK(!cache.has(1, kKvPageSize) && intact(a, 0), "take_evicted() touched a blob that is being read");
    FAF_CHECK(cache.get(4, kKvPageSize, b) && cache.get(5, kKvPageSize, c), "lost an entry");
    cache.put(state(5, std::make_shared<std::vector<uint8_t>>(), 7));  // replaced while being read
    FAF_CHECK(intact(c, 0) && cache.get(5, kKvPageSize, c) && intact(c, 7), "replaced while a restore read it");
    publish(8, 0);                                                     // evicts 6
    cache.put(state(9, std::make_shared<std::vector<uint8_t>>(), 0));  // evicts 4, which is being read
    FAF_CHECK(!cache.has(4, kKvPageSize) && intact(b, 0), "put() touched a blob that is being read");
    const uint8_t *storage = c.blob->data();
    a = b = c = {};  // the restores are done
    publish(10, 0);  // evicts 5
    FAF_CHECK(cache.get(10, kKvPageSize, a) && a.blob->data() == storage, "storage not reused once nobody reads it");
    a = {};
    {
        GdnBranchCache gone(kBlob);
        gone.put(state(1, std::make_shared<std::vector<uint8_t>>(), 3));
        FAF_CHECK(gone.get(1, kKvPageSize, b), "lost an entry");
    }
    FAF_CHECK(intact(b, 3), "the cache went away while a restore read a blob");

    // Restores, some of the same entry, against two threads that publish: every blob read must be in one piece.
    std::atomic<int> torn{0}, restored{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 6; ++t)
        threads.emplace_back([&, t] {
            std::mt19937 rng((unsigned)t);
            for (int i = 0; i < 4000; ++i) {
                const uint64_t hash = 1 + rng() % 5;
                GdnBranchState s;
                if (t < 2) {
                    publish(hash, (int)(rng() % 16));
                } else if (cache.get(hash, kKvPageSize, s)) {
                    torn += !intact(s, s.blob->at(0) % 16);
                    ++restored;
                }
            }
        });
    for (std::thread &t : threads) t.join();
    FAF_CHECK(torn == 0 && restored > 1000, torn.load(), " of ", restored.load(), " blobs changed while being read");
    std::printf("  [PASS] test_branch_cache_restore_in_place (%d restored next to 8000 publishes)\n", restored.load());
}

}  // namespace

int main() {
    std::printf("Running KvPagePool & shuffled-page 0-ULP tests...\n");
    test_branch_cache_take_evicted();
    test_branch_cache_restore_in_place();
    test_pool_lifecycle();
    test_shuffled_page_bit_identity_plain();
    test_shuffled_page_bit_identity_kv8();
    test_prefix_sharing_and_resurrection();
    test_republish_prefix();
    test_cow_ensure_private_page();
    test_pool_exhaustion_no_crash();
    std::printf("All KvPagePool tests passed!\n");
    return 0;
}
