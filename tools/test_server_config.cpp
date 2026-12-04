#include "common/check.hpp"
#include "serve/server_config.hpp"

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

using namespace strix;
namespace fs = std::filesystem;

struct TempDir {
    std::string path;
    explicit TempDir(const std::string &tag) {
        path = "/var/tmp/strix_test_cfg_" + tag + "_" + std::to_string((long long)::getpid());
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_file_str(const std::string &p, const std::string &body) {
    std::ofstream f(p);
    STRIX_CHECK(f.good(), "failed to write ", p);
    f << body;
}

void test_multi_config_merge_and_precedence() {
    TempDir dir("merge");
    const std::string base = dir.path + "/base.conf";
    const std::string over = dir.path + "/my.conf";
    write_file_str(base, "port = 5300\ntotal-slots = 4\nprompt-cache = on\n");
    write_file_str(over, "port = 5399\nprompt-cache = ram\n");

    ServerSettings s(fastasfuck_server_options("/tmp/models"));
    s.load({"--config", base, "--config", over, "--total-slots", "2"});

    STRIX_CHECK(s.config_paths().size() == 2, "expected 2 config paths");
    STRIX_CHECK(s.integer("port") == 5399, "second --config must override first");
    STRIX_CHECK(s.text("prompt-cache") == "ram", "second --config must override prompt-cache");
    STRIX_CHECK(s.integer("total-slots") == 2, "CLI flag must override all config files");

    STRIX_CHECK(s.setting("port").source == "my.conf:1", "expected basename:line source for my.conf");
    STRIX_CHECK(s.setting("total-slots").source == "flag", "expected flag source for CLI override");
    std::printf("  [PASS] test_multi_config_merge_and_precedence\n");
}

void test_per_file_duplicate_still_fails() {
    TempDir dir("dup");
    const std::string bad = dir.path + "/dup.conf";
    write_file_str(bad, "port = 5300\nport = 5301\n");

    ServerSettings s(fastasfuck_server_options("/tmp/models"));
    bool threw = false;
    try {
        s.load({"--config", bad});
    } catch (const std::exception &ex) {
        threw = std::string(ex.what()).find("duplicate key") != std::string::npos;
    }
    STRIX_CHECK(threw, "duplicate key within a single config file must still throw");
    std::printf("  [PASS] test_per_file_duplicate_still_fails\n");
}

}  // namespace

int main() {
    std::printf("Running server config tests...\n");
    test_multi_config_merge_and_precedence();
    test_per_file_duplicate_still_fails();
    std::printf("All server config tests passed!\n");
    return 0;
}
