#include "kernels/logits_lora.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/logits_lora_math.hpp"

#include <algorithm>
#include <climits>
#include <cmath>

namespace strix::kernels {

namespace {

constexpr int kThreads = 256;
constexpr int64_t kMaxZ = 8192;  // z values one launch keeps in LDS (32 KiB): its rows x rank

// One thread per token id, a loop over the launch's logits rows: a workgroup reads its 256 rows of B from memory
// once (rank x 2 bytes each) and from cache for every further row. z of the launch's rows is staged in LDS.
__global__ void __launch_bounds__(kThreads)
    lora_kernel(float *__restrict__ logits, int64_t ld, int64_t n, const uint16_t *__restrict__ b,
                const float *__restrict__ z, int rows, int rank, float scale) {
    extern __shared__ float s_z[];  // [rows, rank]
    for (int i = (int)threadIdx.x; i < rows * rank; i += kThreads) s_z[i] = z[i];
    __syncthreads();
    const int64_t id = (int64_t)blockIdx.x * kThreads + threadIdx.x;
    if (id >= n) return;
    const uint16_t *b_row = b + id * rank;
    for (int t = 0; t < rows; ++t) {
        float *p = logits + (int64_t)t * ld + id;
        *p = logits_lora_math::add(*p, b_row, s_z + t * rank, rank, scale);
    }
}

}  // namespace

void logits_lora(float *logits, int64_t rows, int64_t ld, int64_t n, const LogitsLora &l, hipStream_t stream) {
    const char *fn = "kernels::logits_lora";
    STRIX_CHECK(logits != nullptr && l.b != nullptr && l.z != nullptr, fn, ": logits ", (const void *)logits, ", B ",
                (const void *)l.b, ", z ", (const void *)l.z, ", expected all non-null");
    STRIX_CHECK(rows >= 1 && rows <= INT32_MAX, fn, ": rows = ", rows, ", expected 1..", INT32_MAX);
    STRIX_CHECK(ld >= 1 && ld <= INT32_MAX, fn, ": ld = ", ld, ", expected 1..", INT32_MAX);
    STRIX_CHECK(n >= 1 && n <= ld, fn, ": n = ", n, " ids, expected 1..ld = ", ld);
    STRIX_CHECK(l.rank >= 1 && l.rank <= kLogitsLoraMaxRank, fn, ": rank = ", l.rank, ", expected 1..",
                kLogitsLoraMaxRank);
    STRIX_CHECK(std::isfinite(l.scale), fn, ": non-finite scale ", l.scale);
    const int64_t rows_per_launch = kMaxZ / l.rank;  // >= 32 at the largest rank
    const int64_t blocks = (n + kThreads - 1) / kThreads;
    for (int64_t r0 = 0; r0 < rows; r0 += rows_per_launch) {
        const int64_t nr = std::min(rows_per_launch, rows - r0);
        lora_kernel<<<(unsigned)blocks, kThreads, (size_t)(nr * l.rank) * sizeof(float), stream>>>(
            logits + r0 * ld, ld, n, l.b, l.z + r0 * l.rank, (int)nr, (int)l.rank, l.scale);
        STRIX_HIP_CHECK_LAUNCH("logits_lora rows=", r0, "..", r0 + nr, " of ", rows, " n=", n, " rank=", l.rank);
    }
}

}  // namespace strix::kernels
