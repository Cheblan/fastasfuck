#include "kernels/copy_pieces.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

namespace faf::kernels {

namespace {

constexpr int kThreads = 256;

// One workgroup per piece, 16 bytes per work item and round.
template <bool Gather>
__global__ void __launch_bounds__(kThreads) copy_pieces_kernel(const CopyPiece *pieces, uint8_t *buf) {
    const CopyPiece p = pieces[blockIdx.x];
    auto *at = reinterpret_cast<uint4 *>(p.at), *packed = reinterpret_cast<uint4 *>(buf + p.off);
    for (uint32_t i = threadIdx.x; i < p.bytes / 16; i += kThreads) {
        if constexpr (Gather) packed[i] = at[i];
        else at[i] = packed[i];
    }
}

}  // namespace

void copy_pieces(const CopyPiece *pieces, int64_t n, uint8_t *buf, bool gather, hipStream_t stream) {
    FAF_CHECK(pieces != nullptr && buf != nullptr, "copy_pieces: null pointer");
    FAF_CHECK(n >= 1 && n <= 1 << 24, "copy_pieces: ", n, " pieces, expected 1..", 1 << 24);
    if (gather) copy_pieces_kernel<true><<<(unsigned)n, kThreads, 0, stream>>>(pieces, buf);
    else copy_pieces_kernel<false><<<(unsigned)n, kThreads, 0, stream>>>(pieces, buf);
    FAF_HIP_CHECK_LAUNCH("copy_pieces n=", n);
}

}  // namespace faf::kernels
