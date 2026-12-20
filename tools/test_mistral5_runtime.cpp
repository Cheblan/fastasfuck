// Runtime verification for Mistral 5:
//   1. Tekken v15 tokenizer encode/decode roundtrip and token IDs.
//   2. 4-block real-weights Mistral 5 forward (prefill vs 1-by-1 incremental decode vs snapshot restore),
//      plus optional binary logits dump for Python sim_mistral5.py comparison.

#include "common/check.hpp"
#include "runtime/mistral5.hpp"
#include "serve/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace faf;

int main(int argc, char **argv) {
    try {
        const std::string tekken_path =
            (argc > 1) ? argv[1] : "/mnt/nvme2/NemoChonk-Nano-95B-A7B-Preview/tekken.json";
        const std::string faf_path = (argc > 2) ? argv[2] : "/tmp/mistral5_4blk.faf";
        const std::string dump_path = (argc > 3) ? argv[3] : "/tmp/cpp_4blk_logits.bin";
        if (argc == 1 && (!std::filesystem::exists(tekken_path) || !std::filesystem::exists(faf_path))) {
            std::printf("[SKIP] test_mistral5_runtime: missing default tekken.json or %s\n", faf_path.c_str());
            return 0;
        }

        // 1. Tekken v15 Tokenizer test
        Tokenizer tok(tekken_path);
        FAF_CHECK(tok.is_tekken(), "expected Tekken tokenizer");
        FAF_CHECK(tok.size() == 262144, "expected vocab 262144, got ", tok.size());
        const std::vector<std::string> samples = {
            "The capital of France is",
            "2 + 2 =",
            "Hello, world! 1234567890 foo_bar(baz=42) \n\n  indented\ttext.",
            "Привет, мир! Проверка кириллицы и чисел 2026 года.",
            "[INST]Hello[THINK]hmm[/THINK]world[/INST][TOOL_CALLS]fn",
        };
        for (const auto &s : samples) {
            auto ids = tok.encode(s);
            auto dec = tok.decode(ids);
            FAF_CHECK(dec == s, "Tekken roundtrip mismatch for '", s, "' -> '", dec, "'");
            std::printf("[TEKKEN] '%s' -> %zu tokens:", s.substr(0, 32).c_str(), ids.size());
            for (int32_t id : ids) std::printf(" %d", id);
            std::printf("\n");
        }

        // 2. 4-block real-weights Mistral 5 forward
        Mistral5Model model(faf_path, kernels::Act::BF16, /*allow_truncated=*/true);
        Mistral5Session sess(model, /*capacity=*/256, /*max_chunk=*/64, /*n_seqs=*/1);

        std::vector<int32_t> prompt = {1};  // <s>
        auto p_ids = tok.encode("The capital of France is");
        prompt.insert(prompt.end(), p_ids.begin(), p_ids.end());

        // Prefill all tokens at once
        auto logits_pf = sess.forward(prompt, /*n_logits=*/1, /*seq=*/0);
        FAF_CHECK(logits_pf.size() == static_cast<size_t>(model.dims().vocab), "bad logits size");

        // Save snapshot after prompt[:-1] and test 1-by-1 incremental decode + snapshot restore
        sess.reset(0);
        Mistral5Snapshot snap = sess.make_snapshot(0);
        std::vector<float> logits_dec;
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (i + 1 == prompt.size()) sess.save_snapshot(snap, 0);
            logits_dec = sess.forward({prompt[i]}, /*n_logits=*/(i + 1 == prompt.size()) ? 1 : 0, /*seq=*/0);
        }

        // Restore snapshot before last token and re-run last token -> must be bit-identical to logits_dec!
        sess.restore_snapshot(snap, 0);
        auto logits_replay = sess.forward({prompt.back()}, /*n_logits=*/1, /*seq=*/0);

        double dot = 0.0, np = 0.0, nd = 0.0;
        float max_replay = 0.0f;
        for (size_t i = 0; i < logits_pf.size(); ++i) {
            dot += static_cast<double>(logits_pf[i]) * logits_dec[i];
            np += static_cast<double>(logits_pf[i]) * logits_pf[i];
            nd += static_cast<double>(logits_dec[i]) * logits_dec[i];
            max_replay = std::max(max_replay, std::abs(logits_dec[i] - logits_replay[i]));
        }
        double cos_pf_dec = dot / (std::sqrt(np) * std::sqrt(nd));

        auto top1 = [](const std::vector<float> &v) {
            return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
        };
        int32_t t_pf = top1(logits_pf), t_dec = top1(logits_dec), t_rep = top1(logits_replay);
        std::printf("[4BLK] prefill top1=%d ('%s'), decode top1=%d, replay top1=%d, cos(pf,dec)=%.6f, "
                    "max|dec-replay|=%.3e\n",
                    t_pf, tok.token_bytes(t_pf).c_str(), t_dec, t_rep, cos_pf_dec, max_replay);
        FAF_CHECK(cos_pf_dec > 0.999, "prefill vs decode cosine too low: ", cos_pf_dec);
        FAF_CHECK(max_replay == 0.0f, "snapshot replay not bit-identical: ", max_replay);

        if (!dump_path.empty()) {
            std::ofstream ofs(dump_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char *>(logits_pf.data()),
                      static_cast<std::streamsize>(logits_pf.size() * sizeof(float)));
        }
        std::printf("ALL MISTRAL 5 RUNTIME TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
