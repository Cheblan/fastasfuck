#include "formats/q5.hpp"

#include "formats/q_common.hpp"

namespace faf {

void check_q5(const Q5Weight &q, const char *what) {
    qfmt::check_weight(q, "Q5", what, q5_row_bytes(q.K), 128,
                       " is not a multiple of 128 (16-byte aligned code planes)");
}

Q5Weight quantize_q5(const float *w, int64_t N, int64_t K, int64_t G) {
    return qfmt::quantize_weight<Q5Weight, 31>(w, N, K, G, q5_row_bytes(K), "quantize_q5", 128,
                                               " is not a multiple of 128 (16-byte aligned code planes)",
                                               [](uint8_t *row, int64_t K, int64_t k, int code) {
                                                   row[k / 2] |= (uint8_t)((code & 0xF) << (4 * (k % 2)));
                                                   row[K / 2 + k / 8] |= (uint8_t)(((code >> 4) & 0x1) << (k % 8));
                                               });
}

std::vector<float> dequantize_q5(const Q5Weight &q) {
    return qfmt::dequantize_weight(q, "dequantize_q5", q5_row_bytes(q.K), check_q5, q5_code);
}

}  // namespace faf
