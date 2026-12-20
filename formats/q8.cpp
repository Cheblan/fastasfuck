#include "formats/q8.hpp"

#include "formats/q_common.hpp"

namespace faf {

void check_q8(const Q8Weight &q, const char *what) {
    qfmt::check_weight(q, "Q8", what, q.K);
}

Q8Weight quantize_q8(const float *w, int64_t N, int64_t K, int64_t G) {
    return qfmt::quantize_weight<Q8Weight, 255>(w, N, K, G, K, "quantize_q8", 1, nullptr,
                                                [](uint8_t *row, int64_t, int64_t k, int code) {
                                                    row[(size_t)k] = (uint8_t)code;
                                                });
}

Q8ChunkMajor to_chunk_major(const Q8Weight &w, const char *what) {
    return qfmt::to_chunk_major_weight<Q8ChunkMajor, Q8Weight, 32>(w, "Q8", what, w.K, check_q8);
}

std::vector<float> dequantize_q8(const Q8Weight &q) {
    return qfmt::dequantize_weight(q, "dequantize_q8", q.K, check_q8,
                                   [](const uint8_t *row, int64_t, int64_t k) { return (int)row[(size_t)k]; });
}

}  // namespace faf
