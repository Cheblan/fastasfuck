#include "common/check.hpp"
#include "common/log.hpp"
#include "serve/server_config.hpp"
#include "tools/test_support.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace faf;
namespace fs = std::filesystem;

struct TempDir : test_support::TempDir {
    explicit TempDir(const std::string &tag) : test_support::TempDir("faf_test_cfg", tag) {}
};

void write_file_str(const std::string &p, const std::string &body) {
    std::ofstream f(p);
    FAF_CHECK(f.good(), "failed to write ", p);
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

    FAF_CHECK(s.config_paths().size() == 2, "expected 2 config paths");
    FAF_CHECK(s.integer("port") == 5399, "second --config must override first");
    FAF_CHECK(s.text("prompt-cache") == "ram", "second --config must override prompt-cache");
    FAF_CHECK(s.integer("total-slots") == 2, "CLI flag must override all config files");

    FAF_CHECK(s.setting("port").source == "my.conf:1", "expected basename:line source for my.conf");
    FAF_CHECK(s.setting("total-slots").source == "flag", "expected flag source for CLI override");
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
    FAF_CHECK(threw, "duplicate key within a single config file must still throw");
    std::printf("  [PASS] test_per_file_duplicate_still_fails\n");
}

// lm-head-lora / lm-head-lora-scale: off and 1 unless set; a config file's adapter path is absolute like every
// path there; the strength has a range.
void test_lm_head_lora_options() {
    TempDir dir("lmlora");
    ServerSettings def(fastasfuck_server_options("/tmp/models"));
    def.load({});
    FAF_CHECK(def.text("lm-head-lora").empty(), "lm-head-lora must default to off, got '", def.text("lm-head-lora"), "'");
    FAF_CHECK(def.number("lm-head-lora-scale") == 1.0, "lm-head-lora-scale must default to 1");

    const std::string conf = dir.path + "/lora.conf";
    write_file_str(conf, "lm-head-lora = /models/fix-lora/peft\nlm-head-lora-scale = 0.8\n");
    ServerSettings s(fastasfuck_server_options("/tmp/models"));
    s.load({"--config", conf});
    FAF_CHECK(s.text("lm-head-lora") == "/models/fix-lora/peft", "lm-head-lora read as '", s.text("lm-head-lora"), "'");
    FAF_CHECK(s.number("lm-head-lora-scale") == 0.8, "lm-head-lora-scale read as ", s.number("lm-head-lora-scale"));
    ServerSettings off(fastasfuck_server_options("/tmp/models"));
    off.load({"--config", conf, "--lm-head-lora", "off"});
    FAF_CHECK(off.text("lm-head-lora").empty(), "--lm-head-lora off must override the file");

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
    FAF_CHECK(refused("lm-head-lora = fix-lora/peft\n"), "a relative adapter path in a config file must be refused");
    FAF_CHECK(refused("lm-head-lora-scale = 0\n"), "lm-head-lora-scale = 0 must be refused (off is lm-head-lora = off)");
    FAF_CHECK(refused("lm-head-lora-scale = 100\n"), "lm-head-lora-scale = 100 must be refused");
    std::printf("  [PASS] test_lm_head_lora_options\n");
}

// log-format goes through the same table as log-level: a default, a file key, a flag, and startup's parse naming
// the choices.
void test_log_format_option() {
    TempDir dir("logfmt");
    const std::string conf = dir.path + "/log.conf";
    write_file_str(conf, "log-level = debug\nlog-format = json\n");

    ServerSettings d(fastasfuck_server_options("/tmp/models"));
    d.load({});
    FAF_CHECK(d.text("log-format") == "text" && d.setting("log-format").source == "default", "log-format defaults to text");
    FAF_CHECK(parse_log_format(d.text("log-format")) == LogFormat::Text, "the default parses");

    ServerSettings f(fastasfuck_server_options("/tmp/models"));
    f.load({"--config", conf});
    FAF_CHECK(f.text("log-format") == "json" && f.setting("log-format").source == "log.conf:2", "log-format from a file");
    FAF_CHECK(parse_log_format(f.text("log-format")) == LogFormat::Json, "json parses");
    FAF_CHECK(parse_log_level(f.text("log-level")) == LogLevel::Debug, "log-level from the same file");

    ServerSettings c(fastasfuck_server_options("/tmp/models"));
    c.load({"--config", conf, "--log-format", "text"});
    FAF_CHECK(c.text("log-format") == "text" && c.setting("log-format").source == "flag", "the flag overrides the file");

    ServerSettings bad(fastasfuck_server_options("/tmp/models"));
    bad.load({"--log-format", "xml"});
    bool threw = false;
    try {
        parse_log_format(bad.text("log-format"));
    } catch (const std::exception &ex) {
        threw = std::string(ex.what()).find("expected text or json") != std::string::npos;
    }
    FAF_CHECK(threw, "an unknown log-format fails startup naming the choices");
    FAF_CHECK(c.usage("fastasfuck_server").find("--log-format TEXT  (default text)") != std::string::npos,
                "--help lists log-format");
    std::printf("  [PASS] test_log_format_option\n");
}

// Secrets never reach the startup config lines: the API key is masked, and any option named like a credential must
// be too (a new one fails here until config_option_secret knows it).
void test_secret_options() {
    FAF_CHECK(config_option_secret("api-key"), "api-key is a secret");
    FAF_CHECK(!config_option_secret("model-id"), "model-id is not");
    FAF_CHECK(!config_option_secret("lm-head-lora"), "lm-head-lora is a path, not a secret");
    for (const ConfigOption &o : fastasfuck_server_options("/tmp/models")) {
        const std::string &n = o.name;
        const bool looks = n.find("key") != std::string::npos || n.find("token") != std::string::npos ||
                           n.find("secret") != std::string::npos || n.find("password") != std::string::npos;
        // Token counts ("...-tokens"), paths ("tokenizer") and switches are not credentials.
        using K = ConfigOption::Kind;
        const bool plain = o.kind == K::Int || o.kind == K::Number || o.kind == K::Path || o.kind == K::OnOff;
        FAF_CHECK(!looks || plain || config_option_secret(n), "option '", n, "' looks like a credential: ",
                    "add it to config_option_secret");
    }
    std::printf("  [PASS] test_secret_options\n");
}

struct EnvGuard {
    std::string key;
    bool had = false;
    std::string prev;
    explicit EnvGuard(const char *k) : key(k) {
        if (const char *v = std::getenv(k)) had = true, prev = v;
    }
    ~EnvGuard() {
        if (had) ::setenv(key.c_str(), prev.c_str(), 1);
        else ::unsetenv(key.c_str());
    }
};

void test_tilde_path_expansion() {
    TempDir dir("tilde");
    EnvGuard home_guard("HOME");
    ::setenv("HOME", dir.path.c_str(), 1);

    const std::string conf = dir.path + "/tilde.conf";
    write_file_str(conf,
                   "weights = ~/models/w.faf\n"
                   "lm-head-lora = ~/loras/peft\n"
                   "prompt-cache-dir = ~\n"
                   "capture-dir = off\n");

    ServerSettings s(fastasfuck_server_options("/tmp/models"));
    s.load({"--config", "~/tilde.conf"});
    FAF_CHECK(s.text("weights") == dir.path + "/models/w.faf", "weights tilde expansion failed: ", s.text("weights"));
    FAF_CHECK(s.text("lm-head-lora") == dir.path + "/loras/peft", "lm-head-lora tilde expansion failed");
    FAF_CHECK(s.text("prompt-cache-dir") == dir.path, "bare ~ expansion failed: ", s.text("prompt-cache-dir"));
    FAF_CHECK(s.text("capture-dir").empty(), "capture-dir = off must stay off");

    // Trailing slash on HOME must not produce double slashes.
    const std::string home_slash = dir.path + "/";
    ::setenv("HOME", home_slash.c_str(), 1);
    ServerSettings s_slash(fastasfuck_server_options("/tmp/models"));
    s_slash.load({"--config", "~/tilde.conf"});
    FAF_CHECK(s_slash.text("weights") == dir.path + "/models/w.faf",
                "trailing-slash HOME produced bad path: ", s_slash.text("weights"));

    // CLI flags also expand ~/.
    ServerSettings cli(fastasfuck_server_options("/tmp/models"));
    cli.load({"--weights", "~/cli/w.faf", "--lm-head-lora", "off"});
    FAF_CHECK(cli.text("weights") == dir.path + "/cli/w.faf", "CLI weights tilde expansion failed");
    FAF_CHECK(cli.text("lm-head-lora").empty(), "CLI lm-head-lora = off must stay off");

    // Real relative paths and ~user syntax remain rejected in config files.
    const std::string bad_conf = dir.path + "/bad.conf";
    for (const char *bad : {"weights = models/w.faf\n", "weights = ./models/w.faf\n", "weights = ~other/w.faf\n"}) {
        write_file_str(bad_conf, bad);
        ServerSettings bad_s(fastasfuck_server_options("/tmp/models"));
        bool threw = false;
        try {
            bad_s.load({"--config", bad_conf});
        } catch (const std::exception &) {
            threw = true;
        }
        FAF_CHECK(threw, "relative/other-user path must still be rejected: ", bad);
    }

    // Unset HOME must fail cleanly when expanding ~/.
    ::unsetenv("HOME");
    write_file_str(bad_conf, "weights = ~/models/w.faf\n");
    ServerSettings no_home(fastasfuck_server_options("/tmp/models"));
    bool threw_home = false;
    try {
        no_home.load({"--config", bad_conf});
    } catch (const std::exception &ex) {
        threw_home = std::string(ex.what()).find("HOME") != std::string::npos;
    }
    FAF_CHECK(threw_home, "unset HOME must fail mentioning HOME");
    std::printf("  [PASS] test_tilde_path_expansion\n");
}

}  // namespace

// literal-tags is auto|on|off: a bad value fails at load (so --print-config refuses it too), auto resolves per model
// (off on qwen4moe / Qwen4-35B-A3B, on on qwen4exp / Flash Next), explicit on / off win over the model default, and
// every shipped deploy config leaves it on auto.
void test_literal_tags_auto() {
    TempDir dir("littags");
    const std::string conf = dir.path + "/lt.conf";

    ServerSettings d(fastasfuck_server_options("/tmp/models"));
    d.load({});
    FAF_CHECK(d.setting("literal-tags").value == "auto" && d.setting("literal-tags").source == "default",
                "literal-tags defaults to auto, got '", d.setting("literal-tags").value, "'");
    FAF_CHECK(!literal_tags_default(true) && literal_tags_default(false),
                "model defaults: off on qwen4moe, on on qwen4exp");
    FAF_CHECK(!d.auto_on("literal-tags", literal_tags_default(true)), "auto on qwen4moe resolves to off");
    FAF_CHECK(d.auto_on("literal-tags", literal_tags_default(false)), "auto on qwen4exp resolves to on");

    for (const char *v : {"on", "off"}) {
        const bool want = std::string(v) == "on";
        write_file_str(conf, std::string("literal-tags = ") + v + "\n");
        ServerSettings f(fastasfuck_server_options("/tmp/models"));
        f.load({"--config", conf});
        FAF_CHECK(f.setting("literal-tags").source == "lt.conf:1", "literal-tags from a file");
        for (bool moe : {true, false})
            FAF_CHECK(f.auto_on("literal-tags", literal_tags_default(moe)) == want, "explicit literal-tags = ", v,
                        " must win over the model default (qwen4moe=", moe, ")");
        ServerSettings c(fastasfuck_server_options("/tmp/models"));
        c.load({"--config", conf, "--literal-tags", "auto"});
        FAF_CHECK(c.setting("literal-tags").source == "flag" &&
                        !c.auto_on("literal-tags", literal_tags_default(true)) &&
                        c.auto_on("literal-tags", literal_tags_default(false)),
                    "--literal-tags auto overrides the file and resolves per model");
    }

    const auto refused = [&](const std::vector<std::string> &args, const std::string &body) {
        write_file_str(conf, body);
        ServerSettings bad(fastasfuck_server_options("/tmp/models"));
        try {
            bad.load(args);
        } catch (const std::exception &ex) {
            return std::string(ex.what()).find("expected auto, on or off") != std::string::npos;
        }
        return false;
    };
    FAF_CHECK(refused({"--config", conf}, "literal-tags = bogus\n"), "literal-tags = bogus in a file must be refused");
    FAF_CHECK(refused({"--config", conf}, "literal-tags = true\n"), "literal-tags = true must be refused");
    FAF_CHECK(refused({"--literal-tags", "yes"}, ""), "--literal-tags yes must be refused");
    FAF_CHECK(d.on("text-end-guard"), "default text-end-guard must be on");
    {
        ServerSettings off(fastasfuck_server_options("/tmp/models"));
        off.load({"--text-end-guard", "off"});
        FAF_CHECK(!off.on("text-end-guard"), "--text-end-guard off must set false");
    }
    FAF_CHECK(d.usage("fastasfuck_server").find("--literal-tags auto|on|off  (default auto)") != std::string::npos,
                "--help lists literal-tags as auto|on|off");

#ifdef STRIX_SOURCE_DIR
    FAF_CHECK(d.integer("chunk") == 8192, "default chunk must be 8192, got ", d.integer("chunk"));
    for (const char *f : {"/deploy/fastasfuck-server.conf", "/deploy/fastasfuck-server.qwen3.8-flash-next.conf",
                          "/deploy/fastasfuck-server.qwen4-35b-a3b.conf"}) {
        ServerSettings dep(fastasfuck_server_options("/tmp/models"));
        dep.load_file(std::string(STRIX_SOURCE_DIR) + f);
        FAF_CHECK(dep.setting("literal-tags").value == "auto", f, " must ship literal-tags = auto, has '",
                    dep.setting("literal-tags").value, "'");
        FAF_CHECK(dep.integer("chunk") == 8192, f, " must ship chunk = 8192, got ", dep.integer("chunk"));
    }
#endif
    std::printf("  [PASS] test_literal_tags_auto\n");
}

int main() {
    std::printf("Running server config tests...\n");
    test_multi_config_merge_and_precedence();
    test_per_file_duplicate_still_fails();
    test_lm_head_lora_options();
    test_log_format_option();
    test_secret_options();
    test_tilde_path_expansion();
    test_literal_tags_auto();
    std::printf("All server config tests passed!\n");
    return 0;
}
