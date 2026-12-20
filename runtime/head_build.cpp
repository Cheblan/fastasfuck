#include "runtime/head_build.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "formats/q4.hpp"
#include "kernels/draft2s.hpp"
#include "kernels/linear_q8.hpp"

#include <algorithm>
#include <cstring>
#include <thread>

namespace faf::runtime {

namespace {

template <typename WeightT, typename ViewT>
WeightT slice_q_rows_impl(const char *fn, const ViewT &v, int64_t rb, const char *tag,
                          const std::vector<int32_t> &selected_rows) {
    const int64_t N = v.N, K = v.K;
    FAF_CHECK(v.q && v.scale && v.minv && v.G >= 1 && K % v.G == 0, fn, ": the ", tag, " LM head view is incomplete");
    const int64_t rows = (int64_t)selected_rows.size();
    const int64_t groups_per_row = K / v.G;

    WeightT out;
    out.N = rows, out.K = K, out.G = v.G;
    out.q.resize((size_t)(rows * rb));
    out.scale.resize((size_t)(rows * groups_per_row));
    out.minv.resize(out.scale.size());

    std::vector<uint8_t> full_q((size_t)(N * rb));
    std::vector<uint16_t> full_scale((size_t)(N * groups_per_row));
    std::vector<uint16_t> full_minv(full_scale.size());
    FAF_HIP_CHECK(hipMemcpy(full_q.data(), v.q, full_q.size(), hipMemcpyDeviceToHost), fn, ": read back full ", tag, " codes");
    FAF_HIP_CHECK(hipMemcpy(full_scale.data(), v.scale, full_scale.size() * 2, hipMemcpyDeviceToHost), fn, ": read back full ", tag, " scales");
    FAF_HIP_CHECK(hipMemcpy(full_minv.data(), v.minv, full_minv.size() * 2, hipMemcpyDeviceToHost), fn, ": read back full ", tag, " mins");

    for (int64_t i = 0; i < rows; ++i) {
        const int64_t src = selected_rows[(size_t)i];
        FAF_CHECK(src >= 0 && src < N, fn, ": selected row ", src, " out of range [0, ", N, ")");
        std::memcpy(out.q.data() + i * rb, full_q.data() + src * rb, (size_t)rb);
        std::memcpy(out.scale.data() + i * groups_per_row, full_scale.data() + src * groups_per_row,
                    (size_t)(groups_per_row * sizeof(uint16_t)));
        std::memcpy(out.minv.data() + i * groups_per_row, full_minv.data() + src * groups_per_row,
                    (size_t)(groups_per_row * sizeof(uint16_t)));
    }
    return out;
}

}  // namespace

Q6Weight slice_q6_rows(const char *fn, const Q6DeviceView &v, const std::vector<int32_t> &selected_rows) {
    return slice_q_rows_impl<Q6Weight>(fn, v, q6_row_bytes(v.K), "Q6", selected_rows);
}

Q8Weight slice_q8_rows(const char *fn, const Q8DeviceView &v, const std::vector<int32_t> &selected_rows) {
    return slice_q_rows_impl<Q8Weight>(fn, v, v.K, "Q8", selected_rows);
}

void build_head_2s_impl(const char *fn, const Q8DeviceView &w_q8, int64_t vocab,
                        const std::vector<uint16_t> &e_bf16, int64_t R,
                        const std::vector<int32_t> &selected_rows, int32_t M_cand, int32_t cap, int threads,
                        const char *tag, DeviceBuffer<uint16_t> &out_E, Q4Device &out_P,
                        DeviceBuffer<int32_t> &out_map, size_t &out_bytes) {
    const int64_t N_full = w_q8.N, K = w_q8.K;
    FAF_CHECK(N_full == vocab, fn, ": LM head rows ", N_full, " != vocab ", vocab);
    FAF_CHECK(R >= 64 && R <= K && R % 64 == 0, fn, ": invalid rank R=", R, " (expected multiple of 64 <= ", K, ")");
    FAF_CHECK((int64_t)e_bf16.size() == R * K, fn, ": E size ", e_bf16.size(), " != R*K ", R * K);
    FAF_CHECK(M_cand >= 1 && cap >= M_cand && cap <= kernels::kDraft2SMaxCap, fn, ": invalid M_cand/cap ", M_cand,
                "/", cap);
    FAF_CHECK(threads >= 1 && threads <= 64, fn, ": invalid threads ", threads);

    const int64_t V = selected_rows.empty() ? N_full : (int64_t)selected_rows.size();
    FAF_CHECK(V >= 1 && V <= N_full, fn, ": V=", V, " out of range");
    for (int32_t r : selected_rows) {
        FAF_CHECK(r >= 0 && r < N_full, fn, ": selected_row ", r, " out of range [0, ", N_full, ")");
    }

    DeviceBuffer<uint16_t> d_E = DeviceBuffer<uint16_t>::from_host(e_bf16, std::string(tag) + ".E");
    const int64_t chunk_R = std::min<int64_t>(64, R);
    DeviceBuffer<float> d_dot((size_t)(chunk_R * N_full), std::string(tag) + ".dot_tmp");
    std::vector<float> dot_host((size_t)(chunk_R * N_full));
    std::vector<float> P_host((size_t)(V * R));

    hipStream_t build_stream = nullptr;
    FAF_HIP_CHECK(hipStreamCreateWithFlags(&build_stream, hipStreamNonBlocking), fn, ": stream");
    try {
        for (int64_t r0 = 0; r0 < R; r0 += chunk_R) {
            const int64_t cr = std::min(chunk_R, R - r0);
            kernels::linear_q8(d_E.get() + (size_t)r0 * K, w_q8, d_dot.get(), cr, kernels::Act::BF16, kernels::Act::F32,
                               build_stream);
            FAF_HIP_CHECK(hipMemcpyAsync(dot_host.data(), d_dot.get(), (size_t)(cr * N_full) * sizeof(float),
                                           hipMemcpyDeviceToHost, build_stream),
                            fn, ": readback preview dots");
            FAF_HIP_CHECK(hipStreamSynchronize(build_stream), fn, ": sync preview dots");

            std::vector<std::thread> workers;
            const int n_t = std::min<int>(threads, (int)V);
            for (int t = 0; t < n_t; ++t) {
                workers.emplace_back([&, t]() {
                    const int64_t v0 = (V * t) / n_t;
                    const int64_t v1 = (V * (t + 1)) / n_t;
                    for (int64_t v = v0; v < v1; ++v) {
                        const int64_t src = selected_rows.empty() ? v : (int64_t)selected_rows[(size_t)v];
                        float *dst = P_host.data() + v * R + r0;
                        for (int64_t r = 0; r < cr; ++r) dst[r] = dot_host[(size_t)(r * N_full + src)];
                    }
                });
            }
            for (auto &w : workers) w.join();
        }
    } catch (...) {
        (void)hipStreamDestroy(build_stream);
        throw;
    }
    FAF_HIP_CHECK(hipStreamDestroy(build_stream), fn, ": destroy stream");

    constexpr int64_t kQ4G = 64;
    Q4Weight P_q4;
    P_q4.N = V, P_q4.K = R, P_q4.G = kQ4G;
    P_q4.q.resize((size_t)(V * R / 2));
    P_q4.scale.resize((size_t)(V * (R / kQ4G)));
    P_q4.minv.resize(P_q4.scale.size());
    {
        const int n_t = std::min<int>(threads, (int)V);
        const int64_t gpr = R / kQ4G;
        std::vector<std::thread> workers;
        for (int t = 0; t < n_t; ++t) {
            workers.emplace_back([&, t]() {
                const int64_t v0 = (V * t) / n_t;
                const int64_t v1 = (V * (t + 1)) / n_t;
                if (v1 <= v0) return;
                Q4Weight part = quantize_q4(P_host.data() + v0 * R, v1 - v0, R, kQ4G);
                std::memcpy(P_q4.q.data() + (size_t)(v0 * R / 2), part.q.data(), part.q.size());
                std::memcpy(P_q4.scale.data() + (size_t)(v0 * gpr), part.scale.data(), part.scale.size() * 2);
                std::memcpy(P_q4.minv.data() + (size_t)(v0 * gpr), part.minv.data(), part.minv.size() * 2);
            });
        }
        for (auto &w : workers) w.join();
    }

    out_P = Q4Device::upload(P_q4, std::string(tag) + ".P_q4");
    out_map = selected_rows.empty() ? DeviceBuffer<int32_t>{}
                                    : DeviceBuffer<int32_t>::from_host(selected_rows, std::string(tag) + ".row_map");
    out_E = std::move(d_E);
    out_bytes = (size_t)(R * K) * sizeof(uint16_t) + P_q4.bytes() + selected_rows.size() * sizeof(int32_t);
}

}  // namespace faf::runtime
