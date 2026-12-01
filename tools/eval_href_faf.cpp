// Evaluate a .faf model against an HREF v2 reference (e.g. bf16_32k.ref) over pre-tokenized int32 IDs.
#include "runtime/qwen4exp.hpp"
#include "common/check.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace strix;

namespace {

#pragma pack(push, 1)
struct HrefHeader {
    char magic[4];
    uint32_t version;
    uint32_t K;
    uint32_t vocab;
    uint64_t positions;
    uint64_t seq;
};
struct HrefRecHead {
    float nll;
    int32_t argmax;
    double tail_logp;
};
#pragma pack(pop)

void print_summary(const char *tag, int64_t n, double nll_sum, double ref_nll_sum,
                   std::vector<double> kls, int64_t top1_agree, double elapsed_s) {
    std::sort(kls.begin(), kls.end());
    double mean_kl = 0.0;
    for (double v : kls) mean_kl += v;
    mean_kl /= (double)n;
    double med_kl = kls[n / 2];
    double p95_kl = kls[(size_t)(0.95 * (double)(n - 1))];
    double max_kl = kls.back();
    double mean_nll = nll_sum / (double)n;
    double ref_mean_nll = ref_nll_sum / (double)n;
    std::cout << std::fixed << std::setprecision(6)
              << "\n=== " << tag << " (" << n << " positions, " << std::setprecision(1) << elapsed_s << " s) ===\n"
              << std::setprecision(6)
              << "  REF NLL=" << ref_mean_nll << " PPL=" << std::exp(ref_mean_nll) << "\n"
              << "  FAF NLL=" << mean_nll << " PPL=" << std::exp(mean_nll)
              << " (dPPL=" << std::showpos << (std::exp(mean_nll) - std::exp(ref_mean_nll))
              << ", " << std::setprecision(2) << ((std::exp(mean_nll) / std::exp(ref_mean_nll) - 1.0) * 100.0) << "%)"
              << std::noshowpos << "\n"
              << std::setprecision(6)
              << "  KL(REF || FAF): mean=" << mean_kl << " med=" << med_kl
              << " p95=" << p95_kl << " max=" << std::setprecision(4) << max_kl << "\n"
              << "  Top-1 agreement: " << top1_agree << "/" << n
              << " (" << std::setprecision(2) << (100.0 * (double)top1_agree / (double)n) << "%)\n"
              << std::flush;
}

}  // namespace

int main(int argc, char **argv) {
    std::string weights_path, ngram_path, ids_path, ref_path;
    int64_t seq_len = 2048;
    int64_t chunk_size = 24;
    std::string kv_str = "q8";
    std::string prec_str = "prod";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--ngram" && i + 1 < argc) ngram_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_path = argv[++i];
        else if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--seq" && i + 1 < argc) seq_len = std::stoll(argv[++i]);
        else if (a == "--chunk" && i + 1 < argc) chunk_size = std::stoll(argv[++i]);
        else if (a == "--kv" && i + 1 < argc) kv_str = argv[++i];
        else if (a == "--precision" && i + 1 < argc) prec_str = argv[++i];
    }
    STRIX_CHECK(!weights_path.empty() && !ngram_path.empty() && !ids_path.empty() && !ref_path.empty(),
                "Usage: eval_href_faf --weights W --ngram N --ids IDS.bin --ref REF.href [--seq 2048] [--chunk 24] [--kv q8|bf16] [--precision prod|exact]");

    // Read IDs
    FILE *fids = std::fopen(ids_path.c_str(), "rb");
    STRIX_CHECK(fids != nullptr, "Cannot open ids: ", ids_path);
    std::fseek(fids, 0, SEEK_END);
    long ids_bytes = std::ftell(fids);
    std::fseek(fids, 0, SEEK_SET);
    std::vector<int32_t> ids((size_t)(ids_bytes / 4));
    STRIX_CHECK(std::fread(ids.data(), 4, ids.size(), fids) == ids.size(), "Short read on ids");
    std::fclose(fids);

    // Read HREF header
    FILE *fref = std::fopen(ref_path.c_str(), "rb");
    STRIX_CHECK(fref != nullptr, "Cannot open ref: ", ref_path);
    HrefHeader hdr{};
    STRIX_CHECK(std::fread(&hdr, sizeof(hdr), 1, fref) == 1, "Short read on HREF header");
    STRIX_CHECK(hdr.magic[0] == 'H' && hdr.magic[1] == 'R' && hdr.magic[2] == 'E' && hdr.magic[3] == 'F' &&
                    hdr.version == 2,
                "Invalid HREF header");
    const int64_t K = hdr.K;
    const int64_t positions = std::min<int64_t>((int64_t)hdr.positions, (int64_t)ids.size() - 1);

    std::cout << "eval_href_faf: weights=" << weights_path << " ids=" << ids.size()
              << " ref_pos=" << positions << " seq=" << seq_len << " chunk=" << chunk_size
              << " kv=" << kv_str << " prec=" << prec_str << std::endl;

    Qwen4ExpModel model(weights_path, ngram_path, kernels::Act::BF16, false, 8388608, 1.0f, WeightPlacement::Device);
    const int64_t V = model.dims().vocab;
    STRIX_CHECK((int64_t)hdr.vocab == V, "Vocab mismatch: ref=", hdr.vocab, " model=", V);

    KvFormat kv = parse_kv_format(kv_str);
    Qwen4ExpSession session(model, seq_len + 128, seq_len + 128, PrefillMath::WmmaBf16, false, kv, 1);
    PrecisionOptions prec;
    if (prec_str == "exact") {
        prec.gdn = kernels::DrPrecision::Exact;
        prec.attention = kernels::AttnPrecision::Exact;
    } else {
        prec.gdn = kernels::DrPrecision::HalfU;
        prec.attention = kernels::AttnPrecision::Fast;
    }
    session.set_precision(prec);

    std::vector<int32_t> ref_ids((size_t)K);
    std::vector<double> ref_lp((size_t)K);
    std::vector<uint8_t> in_topk((size_t)V, 0);
    std::vector<double> all_kls;
    all_kls.reserve((size_t)positions);

    double nll_sum = 0.0, ref_nll_sum = 0.0;
    int64_t top1_agree = 0;
    bool printed_2k = false;
    auto t0 = std::chrono::steady_clock::now();

    for (int64_t w0 = 0; w0 < (int64_t)ids.size(); w0 += seq_len) {
        if (w0 > 0) session.reset();
        int64_t w1 = std::min<int64_t>((int64_t)ids.size(), w0 + seq_len);
        for (int64_t p0 = w0; p0 < w1; p0 += chunk_size) {
            int64_t cur = std::min(chunk_size, w1 - p0);
            std::vector<int32_t> chunk_ids(ids.begin() + p0, ids.begin() + p0 + cur);
            std::vector<float> logits = session.forward(chunk_ids, cur);
            STRIX_CHECK((int64_t)logits.size() == cur * V, "Logits size mismatch");

            for (int64_t li = 0; li < cur; ++li) {
                int64_t gpos = p0 + li;
                if (gpos >= positions) break;

                HrefRecHead rh{};
                STRIX_CHECK(std::fread(&rh, sizeof(rh), 1, fref) == 1, "Short read HREF rec");
                STRIX_CHECK(std::fread(ref_ids.data(), 4, (size_t)K, fref) == (size_t)K, "Short read HREF ids");
                STRIX_CHECK(std::fread(ref_lp.data(), 8, (size_t)K, fref) == (size_t)K, "Short read HREF lp");

                const float *z = logits.data() + li * V;
                float max_z = -1e30f;
                int32_t argmax_q = 0;
                for (int32_t v = 0; v < V; ++v) {
                    if (z[v] > max_z) { max_z = z[v]; argmax_q = v; }
                }

                double sum_exp = 0.0;
                for (int32_t v = 0; v < V; ++v) sum_exp += std::exp((double)z[v] - (double)max_z);
                double lse_q = (double)max_z + std::log(sum_exp);

                int32_t tgt = ids[(size_t)(gpos + 1)];
                nll_sum += -((double)z[tgt] - lse_q);
                ref_nll_sum += (double)rh.nll;
                if (argmax_q == rh.argmax) ++top1_agree;

                for (int64_t k = 0; k < K; ++k) in_topk[(size_t)ref_ids[(size_t)k]] = 1;
                float max_tail = -1e30f;
                for (int32_t v = 0; v < V; ++v) {
                    if (!in_topk[(size_t)v] && z[v] > max_tail) max_tail = z[v];
                }
                double tail_sum = 0.0;
                for (int32_t v = 0; v < V; ++v) {
                    if (!in_topk[(size_t)v]) tail_sum += std::exp((double)z[v] - (double)max_tail);
                }
                double tail_lp_q = ((double)max_tail + std::log(tail_sum)) - lse_q;
                for (int64_t k = 0; k < K; ++k) in_topk[(size_t)ref_ids[(size_t)k]] = 0;

                double kl = 0.0, p_top = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    double lpb = ref_lp[(size_t)k];
                    double pb = std::exp(lpb);
                    p_top += pb;
                    double lpq = (double)z[ref_ids[(size_t)k]] - lse_q;
                    kl += pb * (lpb - lpq);
                }
                double ptail = std::max(0.0, 1.0 - p_top);
                if (ptail > 0.0) kl += ptail * (rh.tail_logp - tail_lp_q);
                if (kl < 0.0) kl = 0.0;
                all_kls.push_back(kl);

                if (!printed_2k && (int64_t)all_kls.size() == 2047) {
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    print_summary("FAF 2K (first 2047 pos)", 2047, nll_sum, ref_nll_sum, all_kls, top1_agree, dt);
                    printed_2k = true;
                }
            }
        }
        std::cout << "  Window ending at " << w1 << " / " << ids.size() << " done ("
                  << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                  << " s)" << std::endl;
    }

    std::fclose(fref);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    print_summary("FAF FULL", (int64_t)all_kls.size(), nll_sum, ref_nll_sum, all_kls, top1_agree, dt);
    return 0;
}
