#pragma once

// Gathers small pieces of device memory into one contiguous buffer, or scatters them back, in one launch. A saved
// state's K/V rows lie in thousands of pieces across the pages (runtime/kv_page_pool.cpp), and HIP turns every copy to
// ordinary host memory into a round trip to the GPU.

#include "common/hip_runtime.hpp"

#include <cstdint>

namespace faf::kernels {

struct CopyPiece {
    uint8_t *at;          // the piece
    uint32_t off, bytes;  // its place in the buffer; all three multiples of 16
};

// pieces: n of them, in device or pinned host memory. gather: pieces -> buf, else buf -> pieces.
void copy_pieces(const CopyPiece *pieces, int64_t n, uint8_t *buf, bool gather, hipStream_t stream);

}  // namespace faf::kernels
