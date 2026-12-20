#include "kernels/logits_lora.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/logits_lora_math.hpp"

#include <climits>
#include <cmath>

namespace faf::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int kRowTile = 8;  // logits rows accumulated per pass over B^T

// One thread per token id. B^T (rank-major) is read once per tile: row j of it is 256 consecutive ids, so a
// workgroup's read is coalesced and no id's row is fetched twice for the tile's rows. Every row keeps the exact
// fma chain of logits_lora_math::add - j ascending, acc from 0.f, then fmaf(scale, acc, logit) - so the delta is
// bit-identical to the [ids, rank] path's, whatever the tile split.
__global__ void __launch_bounds__(kThreads)
    lora_kernel(float *__restrict__ logits, int64_t ld, int64_t n, const uint16_t *__restrict__ b_t,
                int64_t b_t_ld, const float *__restrict__ z, int64_t rows, int rank, float scale) {
    const int64_t id = (int64_t)blockIdx.x * kThreads + threadIdx.x;
    if (id >= n) return;
    for (int64_t r0 = 0; r0 < rows; r0 += kRowTile) {
        const int nr = (int)((rows - r0) < kRowTile ? (rows - r0) : kRowTile);
        float acc[kRowTile];
#pragma unroll
        for (int t = 0; t < kRowTile; ++t) acc[t] = 0.f;
        const float *zr = z + r0 * (int64_t)rank;
        for (int j = 0; j < rank; ++j) {
            const float bj = bf16_bits_to_f32(b_t[(int64_t)j * b_t_ld + id]);
#pragma unroll
            for (int t = 0; t < kRowTile; ++t)
                if (t < nr) acc[t] = fmaf(bj, zr[(int64_t)t * rank + j], acc[t]);
        }
#pragma unroll
        for (int t = 0; t < kRowTile; ++t)
            if (t < nr) {
                float *p = logits + (r0 + t) * ld + id;
                *p = fmaf(scale, acc[t], *p);
            }
    }
}

}  // namespace

void logits_lora(float *logits, int64_t rows, int64_t ld, int64_t n, const LogitsLora &l, hipStream_t stream) {
    const char *fn = "kernels::logits_lora";
    FAF_CHECK(logits != nullptr && l.b != nullptr && l.b_t != nullptr && l.z != nullptr, fn, ": logits ",
                (const void *)logits, ", B ", (const void *)l.b, ", B^T ", (const void *)l.b_t, ", z ", (const void *)l.z,
                ", expected all non-null");
    FAF_CHECK(rows >= 1 && rows <= INT32_MAX, fn, ": rows = ", rows, ", expected 1..", INT32_MAX);
    FAF_CHECK(ld >= 1 && ld <= INT32_MAX, fn, ": ld = ", ld, ", expected 1..", INT32_MAX);
    FAF_CHECK(n >= 1 && n <= ld, fn, ": n = ", n, " ids, expected 1..ld = ", ld);
    FAF_CHECK(l.b_t_ld >= n, fn, ": B^T stride ", l.b_t_ld, " < ", n, " ids");
    FAF_CHECK(l.rank >= 1 && l.rank <= kLogitsLoraMaxRank, fn, ": rank = ", l.rank, ", expected 1..",
                kLogitsLoraMaxRank);
    FAF_CHECK(std::isfinite(l.scale), fn, ": non-finite scale ", l.scale);
    const int64_t blocks = (n + kThreads - 1) / kThreads;
    lora_kernel<<<(unsigned)blocks, kThreads, 0, stream>>>(logits, ld, n, l.b_t, l.b_t_ld, l.z, rows, (int)l.rank,
                                                          l.scale);
    FAF_HIP_CHECK_LAUNCH("logits_lora rows=", rows, " n=", n, " rank=", l.rank);
}

}  // namespace faf::kernels
