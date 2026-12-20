#include "formats/convert_mistral5.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr,
                     "Usage: %s <checkpoint_dir> <out.faf> [--threads N] [--max-blocks N] [--prebuilt-ht4 <dir>] "
                     "[--q8-embeddings] [--vision]\n",
                     argv[0]);
        return 2;
    }
    faf::Mistral5ConvertOptions opt;
    opt.checkpoint_dir = argv[1];
    opt.out_path = argv[2];
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) {
            opt.threads = std::atoi(argv[++i]);
        } else if (a == "--max-blocks" && i + 1 < argc) {
            opt.max_blocks = std::atoi(argv[++i]);
        } else if (a == "--prebuilt-ht4" && i + 1 < argc) {
            opt.prebuilt_ht4_dir = argv[++i];
        } else if (a == "--q8-embeddings") {
            opt.q8_embeddings = true;
        } else if (a == "--vision") {
            opt.vision = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 2;
        }
    }
    try {
        auto res = faf::convert_mistral5(opt);
        std::printf("Done: %zu tensors, %.2f GiB (%llu bytes)\n", res.tensors,
                    static_cast<double>(res.file_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(res.file_bytes));
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
