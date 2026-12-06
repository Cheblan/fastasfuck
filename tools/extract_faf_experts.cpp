// extract_faf_experts: copy the Q4 expert stacks of a .faf file out as prebuilt safetensors shards
// (.q/.scale/.minv), so a later conversion reuses the exact same expert bytes (GPTQ-calibrated once)
// instead of requantizing them. One output shard per source tensor.
//
// Usage: extract_faf_experts --faf FILE --out DIR [--suffix mlp.experts_gate_up]...

#include "formats/faf.hpp"

#include "common/check.hpp"

#include <cstdio>
#include <fstream>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strix;

namespace {

uint64_t comp_bytes(const FafTensor &t, FafRole role) {
    for (const FafComponent &c : t.components)
        if (c.role == role) return c.bytes;
    STRIX_FAIL("extract: '", t.name, "' has no ", faf_role_name(role), " component");
    return 0;
}

// One safetensors file: JSON header (data starts 8-aligned) + the components back to back.
// `names` are the prebuilt role suffixes (q/scale/minv), not faf_role_name's (which says "min").
void write_safetensors(const std::string &path, const FafTensor &t, const std::vector<FafRole> &roles,
                       const std::vector<const void *> &ptrs, const std::vector<const char *> &names,
                       const std::vector<const char *> &dtypes) {
    std::string header = "{";
    uint64_t at = 0;
    for (size_t i = 0; i < roles.size(); ++i) {
        const uint64_t nb = comp_bytes(t, roles[i]);
        // q: [N, K/2] (Q4) or [N, 5K/8] (Q5); scale/minv: [N, K/G].
        const int64_t cols = roles[i] == FafRole::Q
                                 ? (t.encoding == FafEncoding::Q5RowMajor ? (t.shape[1] * 5) / 8 : t.shape[1] / 2)
                                 : t.shape[1] / t.group_size;
        char ent[256];
        std::snprintf(ent, sizeof ent, "%s\"%s.%s\":{\"dtype\":\"%s\",\"shape\":[%lld,%lld],\"data_offsets\":[%llu,%llu]}",
                      i ? "," : "", t.name.c_str(), names[i], dtypes[i], (long long)t.shape[0],
                      (long long)cols, (unsigned long long)at, (unsigned long long)(at + nb));
        header += ent;
        at += nb;
    }
    header += "}";
    header += std::string((8 - (8 + header.size()) % 8) % 8, ' ');
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    STRIX_CHECK(f.good(), "extract: cannot write '", path, "'");
    const uint64_t l = header.size();
    f.write(reinterpret_cast<const char *>(&l), 8);
    f.write(header.data(), (std::streamsize)header.size());
    for (size_t i = 0; i < roles.size(); ++i)
        f.write(static_cast<const char *>(ptrs[i]), (std::streamsize)comp_bytes(t, roles[i]));
    STRIX_CHECK(f.good(), "extract: write failed for '", path, "'");
}

}  // namespace

int main(int argc, char **argv) {
    std::string faf_path, out_dir;
    std::vector<std::string> suffixes;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { STRIX_CHECK(i + 1 < argc, "'", a, "' needs a value"); return argv[++i]; };
        if (a == "--faf") faf_path = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--suffix") suffixes.push_back(next());
        else STRIX_FAIL("usage: extract_faf_experts --faf FILE --out DIR [--suffix NAME]...");
    }
    STRIX_CHECK(!faf_path.empty() && !out_dir.empty(), "usage: extract_faf_experts --faf FILE --out DIR [--suffix NAME]...");
    if (suffixes.empty()) suffixes = {"mlp.experts_gate_up", "mlp.experts_down"};
    fs::create_directories(out_dir);
    FafFile f(faf_path);
    int n = 0;
    double gib = 0;
    for (const FafTensor &t : f.tensors()) {
        bool match = false;
        for (const std::string &s : suffixes)
            if (t.name.size() >= s.size() && t.name.compare(t.name.size() - s.size(), s.size(), s) == 0) match = true;
        if (!match) continue;
        STRIX_CHECK(t.encoding == FafEncoding::Q4RowMajor || t.encoding == FafEncoding::Q5RowMajor,
                    "extract: '", t.name, "' is ", faf_encoding_name(t.encoding), ", expected q4 or q5 row-major");
        write_safetensors(out_dir + "/" + t.name + ".safetensors", t, {FafRole::Q, FafRole::Scale, FafRole::Min},
                          {f.data(t, FafRole::Q), f.data(t, FafRole::Scale), f.data(t, FafRole::Min)},
                          {"q", "scale", "minv"}, {"U8", "BF16", "BF16"});
        ++n;
        gib += (double)t.bytes() / (1ull << 30);
        std::printf("  %s [%lld, %lld]\n", t.name.c_str(), (long long)t.shape[0], (long long)t.shape[1]);
    }
    std::printf("extract_faf_experts: %d tensors, %.2f GiB -> %s\n", n, gib, out_dir.c_str());
    return 0;
}
