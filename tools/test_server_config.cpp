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

// lm-head-lora / lm-head-lora-scale: off and 1 unless set; a config file's adapter path is absolute like every
// path there; the strength has a range.
void test_lm_head_lora_options() {
    TempDir dir("lmlora");
    ServerSettings def(fastasfuck_server_options("/tmp/models"));
    def.load({});
    STRIX_CHECK(def.text("lm-head-lora").empty(), "lm-head-lora must default to off, got '", def.text("lm-head-lora"), "'");
    STRIX_CHECK(def.number("lm-head-lora-scale") == 1.0, "lm-head-lora-scale must default to 1");

    const std::string conf = dir.path + "/lora.conf";
    write_file_str(conf, "lm-head-lora = /models/fix-lora/peft\nlm-head-lora-scale = 0.8\n");
    ServerSettings s(fastasfuck_server_options("/tmp/models"));
    s.load({"--config", conf});
    STRIX_CHECK(s.text("lm-head-lora") == "/models/fix-lora/peft", "lm-head-lora read as '", s.text("lm-head-lora"), "'");
    STRIX_CHECK(s.number("lm-head-lora-scale") == 0.8, "lm-head-lora-scale read as ", s.number("lm-head-lora-scale"));
    ServerSettings off(fastasfuck_server_options("/tmp/models"));
    off.load({"--config", conf, "--lm-head-lora", "off"});
    STRIX_CHECK(off.text("lm-head-lora").empty(), "--lm-head-lora off must override the file");

    const auto refused = [&](const std::string &body) {
        write_file_str(conf, body);
        ServerSettings bad(fastasfuck_server_options("/tmp/models"));
        try {
            bad.load({"--config", conf});
            (void)bad.number("lm-head-lora-scale");
        } catch (const std::exception &) {
            return true;
        }
        return false;
    };
    STRIX_CHECK(refused("lm-head-lora = fix-lora/peft\n"), "a relative adapter path in a config file must be refused");
    STRIX_CHECK(refused("lm-head-lora-scale = 0\n"), "lm-head-lora-scale = 0 must be refused (off is lm-head-lora = off)");
    STRIX_CHECK(refused("lm-head-lora-scale = 100\n"), "lm-head-lora-scale = 100 must be refused");
    std::printf("  [PASS] test_lm_head_lora_options\n");
}

}  // namespace

int main() {
    std::printf("Running server config tests...\n");
    test_multi_config_merge_and_precedence();
    test_per_file_duplicate_still_fails();
    test_lm_head_lora_options();
    std::printf("All server config tests passed!\n");
    return 0;
}
