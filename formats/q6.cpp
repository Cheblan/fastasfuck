#include "formats/q6.hpp"

#include "formats/q_common.hpp"

namespace faf {

void check_q6(const Q6Weight &q, const char *what) {
    qfmt::check_weight(q, "Q6", what, q6_row_bytes(q.K), 64,
                       " is not a multiple of 64 (16-byte aligned code planes)");
}

Q6Weight quantize_q6(const float *w, int64_t N, int64_t K, int64_t G) {
    return qfmt::quantize_weight<Q6Weight, 63>(w, N, K, G, q6_row_bytes(K), "quantize_q6", 64,
                                               " is not a multiple of 64 (16-byte aligned code planes)",
                                               [](uint8_t *row, int64_t K, int64_t k, int code) {
                                                   row[k / 2] |= (uint8_t)((code & 0xF) << (4 * (k % 2)));
                                                   row[K / 2 + k / 4] |= (uint8_t)(((code >> 4) & 0x3) << (2 * (k % 4)));
                                               });
}

std::vector<float> dequantize_q6(const Q6Weight &q) {
    return qfmt::dequantize_weight(q, "dequantize_q6", q6_row_bytes(q.K), check_q6, q6_code);
}

}  // namespace faf
