#include "kernels/panel16.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <cstdint>

namespace faf::kernels {

namespace {

template <int BITS, int G>
__global__ void __launch_bounds__(256)
    repack_panel16_kernel(const uint8_t *src_q, const uint16_t *src_s, const uint16_t *src_m, uint8_t *dst_q,
                          uint16_t *dst_s, uint16_t *dst_m, int64_t N, int64_t K) {
    static_assert(BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8, "repack_panel16_kernel: Q4/Q5/Q6/Q8");
    constexpr int kCodesPerChunk = (BITS == 8) ? 16 : 32;
    constexpr int kTileBytes = (BITS == 6) ? 384 : (BITS == 5) ? 320 : 256;
    const int64_t p = (int64_t)blockIdx.y;
    const int64_t c = (int64_t)blockIdx.x * 16 + (int64_t)(threadIdx.x / 16);
    const int rr = (int)(threadIdx.x & 15);
    const int64_t row = p * 16 + rr;
    const int64_t KT = K / kCodesPerChunk;
    const int64_t groups = K / G;
    if (row < N && c < KT) {
        const uint8_t *rp = src_q + row * (BITS == 4 ? K / 2 : BITS == 5 ? (K / 2 + K / 8) : BITS == 6 ? 3 * K / 4 : K);
        uint8_t *tp = dst_q + (p * KT + c) * kTileBytes;
        reinterpret_cast<uint4 *>(tp)[rr] = *reinterpret_cast<const uint4 *>(rp + c * 16);
        if constexpr (BITS == 5) {
            *reinterpret_cast<uint32_t *>(tp + 256 + rr * 4) = *reinterpret_cast<const uint32_t *>(rp + K / 2 + c * 4);
        } else if constexpr (BITS == 6) {
            reinterpret_cast<uint2 *>(tp + 256)[rr] = *reinterpret_cast<const uint2 *>(rp + K / 2 + c * 8);
        }
        const int64_t k0 = c * kCodesPerChunk;
        if (k0 % G == 0) {
            const int64_t g = k0 / G;
            dst_s[(p * groups + g) * 16 + rr] = src_s[row * groups + g];
            dst_m[(p * groups + g) * 16 + rr] = src_m[row * groups + g];
        }
    }
}

template <int BITS>
void launch_repack(const uint8_t *src_q, const uint16_t *src_s, const uint16_t *src_m, uint8_t *dst_q,
                   uint16_t *dst_s, uint16_t *dst_m, int64_t N, int64_t K, int64_t G, hipStream_t stream,
                   const char *name) {
    FAF_CHECK(src_q && src_s && src_m && dst_q && dst_s && dst_m, name, ": null pointer");
    FAF_CHECK(N >= 16 && N % 16 == 0, name, ": N=", N, " must be a positive multiple of 16");
    FAF_CHECK(K >= 64 && K % 64 == 0 && K % G == 0, name, ": K=", K, " must be a multiple of 64 and G=", G);
    constexpr int kCodesPerChunk = (BITS == 8) ? 16 : 32;
    const dim3 grid((unsigned)((K / kCodesPerChunk + 15) / 16), (unsigned)(N / 16)), block(256);
    switch (G) {
        case 32: repack_panel16_kernel<BITS, 32><<<grid, block, 0, stream>>>(src_q, src_s, src_m, dst_q, dst_s, dst_m, N, K); break;
        case 64: repack_panel16_kernel<BITS, 64><<<grid, block, 0, stream>>>(src_q, src_s, src_m, dst_q, dst_s, dst_m, N, K); break;
        case 128: repack_panel16_kernel<BITS, 128><<<grid, block, 0, stream>>>(src_q, src_s, src_m, dst_q, dst_s, dst_m, N, K); break;
        default: FAF_FAIL(name, ": unsupported group size ", G);
    }
    FAF_HIP_CHECK_LAUNCH(name, " N=", N, " K=", K, " G=", G);
}

}  // namespace

void repack_q4_to_panel16(const uint8_t *src_q, const uint16_t *src_s, const uint16_t *src_m, uint8_t *dst_q,
                          uint16_t *dst_s, uint16_t *dst_m, int64_t N, int64_t K, int64_t G, hipStream_t stream) {
    launch_repack<4>(src_q, src_s, src_m, dst_q, dst_s, dst_m, N, K, G, stream, "repack_q4_to_panel16");
}

void repack_q5_to_panel16(const uint8_t *src_q, const uint16_t *src_s, const uint16_t *src_m, uint8_t *dst_q,
                          uint16_t *dst_s, uint16_t *dst_m, int64_t N, int64_t K, int64_t G, hipStream_t stream) {
    launch_repack<5>(src_q, src_s, src_m, dst_q, dst_s, dst_m, N, K, G, stream, "repack_q5_to_panel16");
}

void repack_q6_to_panel16(const uint8_t *src_q, const uint16_t *src_s, const uint16_t *src_m, uint8_t *dst_q,
                          uint16_t *dst_s, uint16_t *dst_m, int64_t N, int64_t K, int64_t G, hipStream_t stream) {
    launch_repack<6>(src_q, src_s, src_m, dst_q, dst_s, dst_m, N, K, G, stream, "repack_q6_to_panel16");
}

void repack_q8_to_panel16(const uint8_t *src_q, const uint16_t *src_s, const uint16_t *src_m, uint8_t *dst_q,
                          uint16_t *dst_s, uint16_t *dst_m, int64_t N, int64_t K, int64_t G, hipStream_t stream) {
    launch_repack<8>(src_q, src_s, src_m, dst_q, dst_s, dst_m, N, K, G, stream, "repack_q8_to_panel16");
}

}  // namespace faf::kernels
