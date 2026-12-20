#include "formats/q4.hpp"

#include "formats/q_common.hpp"

namespace faf {

bool q4_group_size_supported(int64_t G) { return qfmt::group_size_supported(G); }

void check_q4(const Q4Weight &q, const char *what) {
    qfmt::check_weight(q, "Q4", what, q.K / 2);
}

Q4Weight quantize_q4(const float *w, int64_t N, int64_t K, int64_t G) {
    return qfmt::quantize_weight<Q4Weight, 15>(w, N, K, G, K / 2, "quantize_q4", 1, nullptr,
                                               [](uint8_t *row, int64_t, int64_t k, int code) {
                                                   row[(size_t)(k / 2)] |= (uint8_t)(code << ((k & 1) ? 4 : 0));
                                               });
}

void append_rows_q4(Q4Weight &dst, const Q4Weight &src, const char *what) {
    qfmt::append_rows(dst, src, "Q4", what, check_q4);
}

Q4ChunkMajor to_chunk_major(const Q4Weight &w, const char *what) {
    return qfmt::to_chunk_major_weight<Q4ChunkMajor, Q4Weight, 16>(w, "Q4", what, w.K / 2, check_q4);
}

std::vector<float> dequantize_q4(const Q4Weight &q) {
    return qfmt::dequantize_weight(q, "dequantize_q4", q.K / 2, check_q4,
                                   [](const uint8_t *row, int64_t, int64_t k) {
                                       return (row[(size_t)(k / 2)] >> ((k & 1) ? 4 : 0)) & 0xF;
                                   });
}

}  // namespace faf
