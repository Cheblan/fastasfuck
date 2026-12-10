#include "serve/server_config.hpp"

#include "common/args.hpp"
#include "common/check.hpp"
#include "serve/http_server.hpp"
#include "serve/prompt_cache.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace strix {

namespace {

std::string trim(const std::string &s) {
    const char *ws = " \t\r";
    const size_t b = s.find_first_not_of(ws);
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(ws) - b + 1);
}

std::string fmt_number(double v) {
    // Whole numbers as integers (600, not 6e+02); otherwise the shortest form that reads back the same.
    char s[64];
    if (v == (double)(long long)v && v > -1e15 && v < 1e15) {
        std::snprintf(s, sizeof s, "%lld", (long long)v);
        return s;
    }
    for (int p = 1; p <= 17; ++p) {
        std::snprintf(s, sizeof s, "%.*g", p, v);
        if (std::strtod(s, nullptr) == v) break;
    }
    return s;
}

const char *placeholder(ConfigOption::Kind k) {
    switch (k) {
    case ConfigOption::Kind::Int: return "N";
    case ConfigOption::Kind::Number: return "X";
    case ConfigOption::Kind::OnOff: return "on|off";
    case ConfigOption::Kind::Path: return "PATH";
    case ConfigOption::Kind::PathOrOff: return "PATH|off";
    case ConfigOption::Kind::Text: return "TEXT";
    case ConfigOption::Kind::TextOrOff: return "TEXT|off";
    case ConfigOption::Kind::AutoOnOff: return "auto|on|off";
    }
    return "?";
}

std::string expand_tilde(const std::string &path, const std::string &where) {
    if (path != "~" && !(path.size() >= 2 && path[0] == '~' && path[1] == '/')) return path;
    const char *home = std::getenv("HOME");
    STRIX_CHECK(home != nullptr && home[0] == '/', where, ": cannot expand '~' in '", path,
                "' (HOME is unset or not an absolute path)");
    std::string h(home);
    while (h.size() > 1 && h.back() == '/') h.pop_back();
    if (path.size() == 1) return h;
    if (h == "/") return path.substr(1);
    return h + path.substr(1);
}

}  // namespace

ServerSettings::ServerSettings(std::vector<ConfigOption> options) : options_(std::move(options)) {
    STRIX_CHECK(!options_.empty(), "ServerSettings: empty option table");
    settings_.reserve(options_.size());
    for (size_t i = 0; i < options_.size(); ++i) {
        const ConfigOption &o = options_[i];
        STRIX_CHECK(!o.name.empty() && o.name.find_first_of(" \t=#") == std::string::npos && o.name.rfind("--", 0) != 0,
                    "ServerSettings: option ", i, " has a bad name '", o.name, "' (expected a flag name without --)");
        STRIX_CHECK(o.name != "config" && o.name != "print-config" && o.name != "help",
                    "ServerSettings: option name '", o.name, "' is reserved for the command line");
        for (size_t j = 0; j < i; ++j)
            STRIX_CHECK(options_[j].name != o.name, "ServerSettings: option '", o.name, "' is in the table twice");
        if (o.kind == ConfigOption::Kind::Int || o.kind == ConfigOption::Kind::Number)
            STRIX_CHECK(o.lo <= o.hi, "ServerSettings: option '", o.name, "' has range [", o.lo, ", ", o.hi, "]");
        STRIX_CHECK(!o.help.empty(), "ServerSettings: option '", o.name, "' has no help text");
        if (!o.alias_for.empty())
            STRIX_CHECK(o.alias_for != o.name, "ServerSettings: option '", o.name, "' aliases itself");
        validate(i, o.default_value, "the default of '" + o.name + "'");
        settings_.push_back({o.default_value, "default"});
    }
}

size_t ServerSettings::index(const std::string &name, const char *caller) const {
    for (size_t i = 0; i < options_.size(); ++i) {
        if (options_[i].name == name) {
            if (!options_[i].alias_for.empty()) return index(options_[i].alias_for, caller);
            return i;
        }
    }
    STRIX_FAIL("ServerSettings::", caller, ": no option '", name, "' in the table");
}

void ServerSettings::validate(size_t i, const std::string &value, const std::string &where) const {
    const ConfigOption &o = options_[i];
    const std::string what = where + ": " + o.name;
    switch (o.kind) {
    case ConfigOption::Kind::Int: parse_int(value, what, (long long)o.lo, (long long)o.hi); break;
    case ConfigOption::Kind::Number: parse_double(value, what, o.lo, o.hi); break;
    case ConfigOption::Kind::OnOff:
        STRIX_CHECK(value == "on" || value == "off", what, " = '", value, "'; expected on or off");
        break;
    case ConfigOption::Kind::AutoOnOff:
        STRIX_CHECK(value == "auto" || value == "on" || value == "off", what, " = '", value, "'; expected auto, on or off");
        break;
    case ConfigOption::Kind::Path:
    case ConfigOption::Kind::PathOrOff:
    case ConfigOption::Kind::Text:
    case ConfigOption::Kind::TextOrOff:
        STRIX_CHECK(!value.empty(), what, " is empty; expected ",
                    (o.kind == ConfigOption::Kind::Text || o.kind == ConfigOption::Kind::TextOrOff) ? "text" : o.kind == ConfigOption::Kind::Path ? "a path" : "a path or off");
        break;
    }
}

void ServerSettings::load_file(const std::string &raw_path) {
    STRIX_CHECK(!raw_path.empty(), "ServerSettings::load_file: empty path");
    const std::string path = expand_tilde(raw_path, "config file");
    std::ifstream f(path);
    STRIX_CHECK(f.good(), "config file '", path, "': can't open it for reading");
    std::vector<std::string> seen_at(options_.size());  // "LINE" where each key was set
    std::string raw;
    for (int line = 1; std::getline(f, raw); ++line) {
        const std::string where = "config file " + path + ":" + std::to_string(line);
        const size_t hash = raw.find('#');
        const std::string s = trim(hash == std::string::npos ? raw : raw.substr(0, hash));
        if (s.empty()) continue;
        const size_t eq = s.find('=');
        STRIX_CHECK(eq != std::string::npos, where, ": '", s, "' has no '='; expected key = value");
        const std::string key = trim(s.substr(0, eq)), value = trim(s.substr(eq + 1));
        STRIX_CHECK(!key.empty(), where, ": no key before '='; expected key = value");
        STRIX_CHECK(key != "mtp-vocab", where,
                    ": option 'mtp-vocab' has been removed; use 'mtp-vocab-filter' instead "
                    "(e.g. 'en', 'en+ru', 'en+eu', 'en+ja', or 'all'). See docs/CONFIGURATION.md");
        size_t i = 0;
        while (i < options_.size() && options_[i].name != key) ++i;
        STRIX_CHECK(i < options_.size(), where, ": unknown key '", key, "'",
                    key.rfind("--", 0) == 0 ? " (keys are flag names without --)" : "", "; see strix_server --help");
        const size_t target_i = options_[i].alias_for.empty() ? i : index(options_[i].alias_for, "load_file");
        STRIX_CHECK(seen_at[target_i].empty(), where, ": duplicate key '", key, "', already set on line ", seen_at[target_i]);
        STRIX_CHECK(!value.empty(), where, ": ", key, " has an empty value; expected ", placeholder(options_[target_i].kind));
        validate(target_i, value, where);
        const ConfigOption::Kind k = options_[target_i].kind;
        std::string resolved = value;
        if (k == ConfigOption::Kind::Path || (k == ConfigOption::Kind::PathOrOff && value != "off")) {
            resolved = expand_tilde(value, where + ": " + key);
            STRIX_CHECK(resolved[0] == '/', where, ": ", key, " = '", value,
                        "' is relative; expected an absolute path or ~/... (a file's paths can't depend on the working directory)");
        }
        seen_at[target_i] = std::to_string(line);
        seen_at[i] = std::to_string(line);
        const std::string base = std::filesystem::path(path).filename().string();
        settings_[target_i] = {resolved, (base.empty() ? path : base) + ":" + std::to_string(line)};
    }
    STRIX_CHECK(f.eof(), "config file '", path, "': read error");
}

void ServerSettings::load(const std::vector<std::string> &args) {
    std::vector<std::pair<size_t, std::string>> flags;
    std::vector<bool> flagged(options_.size(), false);
    config_paths_.clear();
    for (size_t a = 0; a < args.size(); ++a) {
        const std::string &k = args[a];
        if (k == "--print-config") {
            STRIX_CHECK(!print_config_, "command line: --print-config given twice");
            print_config_ = true;
            continue;
        }
        if (k == "--help") {
            help_ = true;
            continue;
        }
        STRIX_CHECK(k.rfind("--", 0) == 0 && k.size() > 2, "command line: '", k,
                    "' where an option was expected (--name value); see strix_server --help");
        STRIX_CHECK(a + 1 < args.size(), "command line: ", k, " has no value");
        const std::string &v = args[++a];
        const std::string name = k.substr(2);
        if (name == "config") {
            STRIX_CHECK(!v.empty(), "command line: --config is empty; expected a path");
            config_paths_.push_back(expand_tilde(v, "command line: --config"));
            continue;
        }
        STRIX_CHECK(name != "mtp-vocab",
                    "command line: option '--mtp-vocab' has been removed; use '--mtp-vocab-filter' instead "
                    "(e.g. 'en', 'en+ru', 'en+eu', 'en+ja', or 'all'). See docs/CONFIGURATION.md");
        size_t i = 0;
        while (i < options_.size() && options_[i].name != name) ++i;
        STRIX_CHECK(i < options_.size(), "command line: unknown option '", k, "'; see strix_server --help");
        const size_t target_i = options_[i].alias_for.empty() ? i : index(options_[i].alias_for, "load");
        STRIX_CHECK(!flagged[target_i], "command line: ", k, " given twice (or '", options_[target_i].name, "' already set)");
        validate(target_i, v, "command line");
        std::string resolved = v;
        const ConfigOption::Kind opt_kind = options_[target_i].kind;
        if (opt_kind == ConfigOption::Kind::Path || (opt_kind == ConfigOption::Kind::PathOrOff && v != "off"))
            resolved = expand_tilde(v, "command line: " + k);
        flagged[target_i] = true;
        flagged[i] = true;
        flags.emplace_back(target_i, std::move(resolved));
    }
    for (const auto &p : config_paths_) load_file(p);
    for (const auto &[i, v] : flags) settings_[i] = {v, "flag"};
}

const ConfigSetting &ServerSettings::setting(const std::string &name) const { return settings_[index(name, "setting")]; }

int64_t ServerSettings::integer(const std::string &name) const {
    const size_t i = index(name, "integer");
    STRIX_CHECK(options_[i].kind == ConfigOption::Kind::Int, "ServerSettings::integer: '", name, "' isn't an integer option");
    return parse_int(settings_[i].value, name, (long long)options_[i].lo, (long long)options_[i].hi);
}

double ServerSettings::number(const std::string &name) const {
    const size_t i = index(name, "number");
    STRIX_CHECK(options_[i].kind == ConfigOption::Kind::Number, "ServerSettings::number: '", name, "' isn't a number option");
    return parse_double(settings_[i].value, name, options_[i].lo, options_[i].hi);
}

bool ServerSettings::on(const std::string &name) const {
    const size_t i = index(name, "on");
    STRIX_CHECK(options_[i].kind == ConfigOption::Kind::OnOff, "ServerSettings::on: '", name, "' isn't an on|off option");
    return settings_[i].value == "on";
}

bool ServerSettings::auto_on(const std::string &name, bool fallback) const {
    const size_t i = index(name, "auto_on");
    STRIX_CHECK(options_[i].kind == ConfigOption::Kind::AutoOnOff, "ServerSettings::auto_on: '", name,
                "' isn't an auto|on|off option");
    const std::string &v = settings_[i].value;
    return v == "auto" ? fallback : v == "on";
}

const std::string &ServerSettings::text(const std::string &name) const {
    static const std::string none;
    const size_t i = index(name, "text");
    const ConfigOption::Kind k = options_[i].kind;
    STRIX_CHECK(k == ConfigOption::Kind::Path || k == ConfigOption::Kind::PathOrOff || k == ConfigOption::Kind::Text || k == ConfigOption::Kind::TextOrOff,
                "ServerSettings::text: '", name, "' isn't a path or text option");
    if ((k == ConfigOption::Kind::PathOrOff || k == ConfigOption::Kind::TextOrOff) && settings_[i].value == "off") return none;
    return settings_[i].value;
}

std::string ServerSettings::usage(const std::string &program) const {
    std::ostringstream u;
    u << "usage: " << program << " [--config PATH]... [--print-config] [--help] [--name VALUE]...\n"
      << "  --config PATH     settings file: key = value lines (keys: the names below), # comments\n"
      << "                    (repeatable: loaded left-to-right, later files override earlier ones)\n"
      << "  --print-config    print the effective settings in the file's syntax and exit\n"
      << "  precedence: default < config file(s) < flag\n";
    for (const ConfigOption &o : options_) {
        u << "  --" << o.name << ' ' << placeholder(o.kind);
        if (o.kind == ConfigOption::Kind::Int || o.kind == ConfigOption::Kind::Number)
            u << " [" << fmt_number(o.lo) << ", " << fmt_number(o.hi) << "]";
        if (!o.alias_for.empty()) {
            u << "  (alias for --" << o.alias_for << ")\n      " << o.help << '\n';
            continue;
        }
        u << "  (default " << o.default_value << ")\n      " << o.help << '\n';
    }
    return u.str();
}

std::string ServerSettings::render() const {
    std::ostringstream r;
    r << "# strix_server effective settings; each line's source after the value\n";
    for (size_t i = 0; i < options_.size(); ++i) {
        if (!options_[i].alias_for.empty()) continue;
        r << options_[i].name << " = " << settings_[i].value << "  # " << settings_[i].source << '\n';
    }
    return r.str();
}

std::vector<ConfigOption> strix_server_options(const std::string &models_dir) {
    STRIX_CHECK(!models_dir.empty(), "strix_server_options: empty models_dir");
    using K = ConfigOption::Kind;
    const ServerConfig server;
    const PromptCache::Options cache;
    const std::string ckpt = models_dir + "/Qwen3.8-Flash-Next";
    return {
        {"weights", K::Path, 0, 0, models_dir + "/converted/Qwen3.8-Flash-Next.U-gdn_in-g128/weights.faf",
         "converted weights (.faf); the shipping layout U - gdn_in - g128 by default"},
        {"ngram", K::Path, 0, 0, models_dir + "/converted/Qwen3.8-Flash-Next.ngram-q8/ngram.table",
         "the n-gram table (int8 rows)"},
        {"vision", K::OnOff, 0, 0, "on",
         "image input: load vision.faf or vision.strixw from the weights' directory, allow image parts "
         "(data: URLs only); off keeps image parts the 400, loads no tower, and serves no image kernels"},
        {"vision-preprocess-limit", K::Int, 1, 16, "2",
         "how many images may decode / resize / pack at once (on the request threads; each one's worst case "
         "is a few hundred MB of transient host RAM): an image request past the limit is refused with a "
         "retryable 503, never queued into a memory spike"},
        {"tokenizer", K::Path, 0, 0, ckpt + "/tokenizer.json", "tokenizer.json"},
        {"generation-config", K::Path, 0, 0, ckpt + "/generation_config.json",
         "generation_config.json: the sampling defaults (temperature, top_k, top_p)"},
        {"host", K::Text, 0, 0, server.host, "address to listen on"},
        {"port", K::Int, 1, 65535, std::to_string(server.port), "port to listen on"},
        {"request-read-timeout-s", K::Int, 1, 3600, "30",
         "seconds a connection may go silent while its request body is still arriving before the read is abandoned "
         "and a retryable 408 goes out; per-read inactivity, not total upload time (httplib's default was 5 s, too "
         "short for multi-MB histories over weak Wi-Fi - upstream #15)"},
        {"slot-capacity", K::Int, 4096, 1 << 20, "262144",
         "positions per slot/session (at most 262144 x rope-yarn-factor)"},
        {"capacity", K::Int, 4096, 1 << 20, "262144",
         "alias for slot-capacity (backward compatibility)", "slot-capacity"},
        {"total-capacity", K::Int, 0, 1 << 24, "1048576",
         "global physical capacity ceiling across all slots in tokens; 0 = unconstrained by a global ceiling"},
        {"total-slots", K::Int, 1, 8, "4",
         "conversations served at once, each its own state at the full capacity (one slot's state is ~8 GiB at 512k "
         "with 8-bit K/V); requests past them wait in arrival order. Startup refuses a count the memory doesn't hold, "
         "naming the one that fits"},
        {"kv-generations", K::Int, 0, 4096, "0",
         "K/V generations per slot (0 = auto: the most, up to 1024, that fit the slots and capacity under the 32 TiB "
         "address-space ceiling - 1024 at 1-2 slots of 512k, fewer past that; startup logs the count): when a slot switches conversations, the finished one's K/V pages leave (parked "
         "into the prompt cache, or released) and the next conversation maps at addresses the process never used "
         "(one-use addresses: re-using a released address on this GPU reads wrong memory silently). Each switch "
         "spends one slot generation and one parked generation; a conversation that continues in its slot spends "
         "none. Near the last the session is rebuilt on the loaded model and the budget starts over (kv-renew-margin); "
         "past it, the switch is refused cleanly and /metrics' generation gauges are at capacity. Address space, not RAM: "
         "each generation takes one slot's K/V carve (~8.2 GiB at 512k q8) in every slot region and in the parked "
         "region, so (total-slots + 1) x generations x the carve must fit in 32 TiB; an explicit count that doesn't "
         "fails startup, naming the most that fit"},
        {"kv-renew-margin", K::Int, 0, 1024, "0", "obsolete / ignored in flat KV"},
        {"rope-yarn-factor", K::Number, 1, 8, "1",
         "YaRN context extension: positions as trained (262144) x this; 1 = off (RoPE as trained). A change makes "
         "the prompt cache's entries from the other setting unusable (dropped at startup)"},
        {"chunk", K::Int, 1, 16384, "4096", "prefill chunk in tokens; progress and cancellation are checked per chunk"},
        {"chunk-shared", K::Int, 0, 16384, "1024",
         "prefill chunk in tokens while another slot is decoding (several slots): a slot's chunk holds the GPU, so the "
         "other slots' decode steps run only between chunks; 0 = always the full chunk"},
        {"prefill-yield", K::Int, 1, 16, "2",
         "number of decode verify batches between exclusive prefill chunks while other slots are decoding"},
        {"model-id", K::Text, 0, 0, server.model_id, "the model name the API reports"},
        {"model-aliases", K::TextOrOff, 0, 0, "off", "comma-separated model aliases for /v1/models (off = none)"},
        {"api-key", K::TextOrOff, 0, 0, "off", "optional bearer API key for authorization (off = open without auth)"},
        {"prompt-cache", K::Text, 0, 0, "on",
         "prompt cache mode: on (RAM + disk), ram (RAM only, zero disk I/O), or off (disabled without purging disk files)"},
        {"prompt-cache-dir", K::Path, 0, 0, models_dir + "/prompt-cache", "the disk prompt cache's directory"},
        {"prompt-cache-gib", K::Int, 0, 1 << 16, "128", "the disk prompt cache's cap in GiB; 0 = no prompt cache"},
        {"prompt-cache-ram-margin-gib", K::Int, 0, 1 << 12, "4",
         "RAM tier: keep MemAvailable above this many GiB"},
        {"low-memory", K::Text, 0, 0, "adapt",
         "startup memory check (serve/memory_plan.hpp): fail = refuse to start when MemAvailable after loading is short "
         "of the prompt cache's margin + one full-capacity state, naming the settings that fit; adapt = start with the "
         "RAM caches turned down, each step logged"},
        {"prompt-cache-idle-s", K::Number, 0, 1e7, "300",
         "RAM tier: an entry idle this many seconds is written to disk; 0 = evict-only (write to disk only on RAM pressure or shutdown)"},
        {"prompt-cache-write-gib-per-hour", K::Number, 0, 1e6, "48",
         "RAM tier: disk write budget in GiB per hour; 0 = no limit"},
        {"prompt-cache-disk-free-gib", K::Int, 0, 1 << 16, std::to_string(cache.disk_free_margin >> 30),
         "a cache write never leaves less than this many GiB free on the cache's filesystem"},
        {"prompt-cache-checkpoints", K::Int, 1, 1000, std::to_string(cache.checkpoints_per_chain),
         "prompt cache checkpoints kept per conversation"},
        {"prompt-cache-points", K::Int, 0, 1000, std::to_string(cache.max_points),
         "resume points kept in RAM (~0.11 GB each): a client that edits an old message resumes at the last message "
         "boundary before the edit; 0 = none"},
        {"prompt-cache-delta-max-tokens", K::Int, 0, 1 << 24, std::to_string(cache.delta_max_tokens),
         "a turn is saved as a delta on the whole entry it extends while it adds at most this many tokens (and a "
         "quarter of the base); 0 = every entry whole"},
        {"gdn-precision", K::Text, 0, 0, "half-u",
         "prefill delta rule products: half-u (F16, the state-carrying products as F16 hi + lo pairs, Q / K staged "
         "exactly; ~3% faster prefill at 120k than exact, state error ~9e-6), exact (BF16 hi + lo, near FP32), half (one "
         "F16 product, operands power-of-two scaled; state error ~4e-4) or fast (one BF16 product, state error ~3e-3)"},
        {"attention-precision", K::Text, 0, 0, "fast",
         "prefill attention's P * V: exact (P as BF16 hi + lo) or fast (P as one BF16 term, as flash attention does)"},
        {"kv-cache", K::Text, 0, 0, "q8",
         "attention K/V cache: q8 (8 bits, layout c: ~56% of bf16's memory and prompt-cache bytes) or bf16"},
        {"kv-precommit", K::OnOff, 0, 0, "on",
         "pre-commit and map the full capacity for every slot upfront at startup (eliminates mid-generation OOM and page-fault latency spikes)"},
        {"mtp", K::OnOff, 0, 0, "on", "MTP drafting"},
        // MTP defaults: chained drafts at margin 1.5 with a 65536-id draft vocabulary, 7 drafts (reasons in
        // deploy/strix-server.conf).
        {"mtp-draft", K::Int, 1, 15, "7", "MTP: most drafts per verify (the head chained)"},
        {"suffix-draft", K::OnOff, 0, 0, "on",
         "suffix drafting: verify the continuation of the context's longest earlier repeat when the MTP head's first "
         "draft agrees with it (lossless: the verify decides every token)"},
        {"suffix-draft-max", K::Int, 1, 23, "10",
         "suffix drafting: most suffix tokens per verify (the length itself follows the verify cost curve)"},
        {"suffix-min-match", K::Int, 3, 16, "4",
         "suffix drafting: minimum backward match length (tokens) to trigger a suffix draft"},
        {"mtp-escalating-margin", K::OnOff, 0, 0, "on", "escalate MTP margin with draft depth (slope 0.08 per step)"},
        {"mtp-margin-slope", K::Number, 0, 10, "0.08", "margin increase per draft step in escalating mode"},
        {"mtp-margin", K::Number, 0, 100, "1.5", "MTP: draft only while the top-1 logit margin is at least this"},
        {"mtp-gate-rule", K::Text, 0, 0, "margin", "MTP gate rule for deterministic/greedy (T = 0): margin or cost"},
        {"sampled-gate", K::Text, 0, 0, "cost", "MTP gate rule for sampling (T > 0): cost or margin"},
        {"mtp-lut-mode", K::Text, 0, 0, "auto", "MTP cost-gating acceptance model: auto (online LUT) or static (alpha/beta/bias)"},
        {"mtp-speculative", K::Text, 0, 0, "auto", "Leviathan speculative sampling at T > 0: auto (on when it applies), on, off"},
        {"mtp-calib", K::OnOff, 0, 0, "on", "MTP auto-calibration at server startup"},
        {"mtp-calib-draft-samples", K::Int, 10, 5000, "300", "number of timing samples for draft head latency"},
        {"mtp-calib-verify-samples", K::Int, 10, 500, "50", "number of timing samples for verify pass latency"},
        {"mtp-calib-warmup", K::Int, 0, 100, "15", "number of initial warmup iterations discarded before timing"},
        {"mtp-calib-tolerance-ms", K::Number, 0.001, 10.0, "0.08", "latency convergence tolerance in ms for early stopping"},
        {"mtp-calib-triplets", K::Int, 50, 10000, "1000", "number of draft/verify triplets for logistic regression"},
        {"mtp-calib-cache", K::OnOff, 0, 0, "on", "enable disk caching of calibrated MTP profiles"},
        {"mtp-calib-cache-file", K::PathOrOff, 0, 0, "off", "path to MTP calibration cache JSON file (off = automatic)"},
        {"mtp-draft-ms", K::Number, 0.0, 100.0, "1.64", "MTP: empirical draft step latency in ms"},
        {"mtp-verify-base-ms", K::Number, 0.0, 1000.0, "26.84", "MTP: base verify latency for T=1 in ms"},
        {"mtp-verify-step-ms", K::Number, 0.0, 100.0, "4.30", "MTP: marginal latency per additional draft token in ms"},
        {"mtp-verify-latencies", K::Text, 0, 0, "auto", "comma-separated list of verify latencies for T=1..8 in ms"},
        {"mtp-alpha", K::Number, 0.01, 10.0, "0.85", "MTP cost-gating sigmoid temperature scaling factor alpha"},
        {"mtp-beta", K::Number, -100.0, 100.0, "-0.04", "MTP cost-gating sigmoid step penalty factor beta"},
        {"mtp-bias", K::Number, -100.0, 100.0, "0.0", "MTP cost-gating sigmoid bias shift"},
        {"mtp-lut-step-penalty", K::Number, 0.0, 1.0, "0.015", "MTP cost-gating LUT step penalty deduction"},
        {"mtp-ema-decay", K::Number, 0.01, 1.0, "0.15", "MTP cost-gating Renewal-Reward EMA smoothing factor"},
        {"mtp-vocab-filter", K::Text, 0, 0, "en",
         "MTP draft vocabulary filter: 'en' (default, mandatory core + English/code, lossless), "
         "'+'-separated blocks with 'en' (eu, ru/cyrillic, zh/cn, ja/jp, ko/kr, ar/fa, other; e.g. en+ru, en+eu, en+ja), "
         "or 'all' (full vocab, slower drafting)"},
        {"draft-head-q4", K::OnOff, 0, 0, "on",
         "MTP draft head: quantize a Q4 copy of the draft vocabulary's LM head rows at load for faster drafting; "
         "off uses the loaded Q8 LM head directly"},
        {"draft-head-2stage", K::OnOff, 0, 0, "on",
         "Two-stage Act-PCA MTP draft head (R=512, M=512, exact Q8 gather; lossless, saves ~126 MB VRAM vs Q4; "
         "off falls back to dense Q4/Q8)"},
        {"lm-head-2stage", K::OnOff, 0, 0, "on",
         "Two-stage Act-PCA verify LM head (R=512, M=1536, exact Q8 gather; auto-fallback on top_k=0/>20, grammars, "
         "logit_bias, FP32; off forces full Q8)"},
        {"lm-head-lora", K::PathOrOff, 0, 0, "off",
         "LM-head LoRA: a PEFT adapter directory (adapter_config.json + adapter_model.safetensors, target_modules "
         "[\"lm_head\"]) whose low-rank delta is added to every logits row at run time - the quantized head is not "
         "touched, verify / decode / prefill rows and the two-stage verify head all get it, the MTP drafts don't "
         "(the verify decides every token). off = none: outputs and cost exactly as without the option"},
        {"lm-head-lora-scale", K::Number, 0.01, 8, "1",
         "LM-head LoRA strength: multiplies the adapter's own lora_alpha / r (llama.cpp's --lora-scaled value); "
         "ignored while lm-head-lora = off"},
        {"ngram-cache-rows", K::Int, 0, 1 << 26, std::to_string(kServedNgramCacheRows),
         "the n-gram table's LRU row cache in rows (320 B each, plus index); 0 = none"},
        {"log-level", K::Text, 0, 0, "info",
         "the least severe log lines printed: error, warn, info (the startup summary, a start and a done line per "
         "request) or debug (+ every setting, the memory breakdown, each request's routing / resume / sampling / MTP / "
         "PLE / cache detail and the prompt cache writer's lines)"},
        {"log-format", K::Text, 0, 0, "text",
         "log line format: text (under systemd the journal's <N> priority prefix; else a timestamp and level tag, "
         "coloured on a terminal unless NO_COLOR) or json (one object per line: ts, level, req, slot, event, fields "
         "or msg)"},
        {"capture-dir", K::PathOrOff, 0, 0, "off",
         "write each request's token ids and MTP steps here (serve/capture.hpp); off = no capture"},
        {"think-nudge", K::OnOff, 0, 0, "on",
         "the thinking nudge into a think block going in circles (serve/think_nudge.hpp); off for like-for-like comparisons"},
        {"think-end-guard", K::OnOff, 0, 0, "on",
         "no end of turn while the think block or a tool call is open (Engine::Options::think_end_guard); off for like-for-like comparisons"},
        {"literal-tags", K::AutoOnOff, 0, 0, "auto",
         "a </think> / <tool_call> / </tool_call> token not right after a newline is text (OutputParser::Config::literal_tags): auto (the model's own: off on Qwen4-35B-A3B, which emits </think><tool_call> without a newline; on on Qwen 3.8 Flash Next), on, off"},
        {"think-close-on-call", K::OnOff, 0, 0, "on",
         "a tool call begun inside the think block gets </think> fed ahead of it, so it runs (Engine::Options::think_close_on_call); off for like-for-like comparisons"},
        {"think-nudge-rate", K::Number, 0.01, 1, "0.25",
         "thinking nudge: due when this share of the last 1024 thinking tokens repeat earlier 8-grams"},
        {"think-nudge-min-tokens", K::Int, 1024, 1 << 24, "3072", "thinking nudge: no rate trigger before this many thinking tokens"},
        {"think-nudge-wording", K::Text, 0, 0, "commit",
         "thinking nudge 1's text: commit (\"... commit to the most promising approach now\") or decide (\"... state my "
         "decision and the exact next command\")"},
        {"placement", K::Text, 0, 0, "device",
         "where the weights live: device, or host-experts (the expert stacks in pinned host RAM - for GPUs too small "
         "for the model; slow, test machines only)"},
        {"thinking-cap", K::Int, 0, 1 << 20, "0",
         "a cap on thinking tokens for requests that set no budget of their own (0 = off); the thinking budget's stop "
         "closes the block and the model answers"},
        {"thinking-cap-grace", K::Int, 0, 1 << 16, "256",
         "past the thinking cap, wait at most this many more thinking tokens for a sentence end before the stop (0 = stop "
         "at the cap)"},
        {"thinking", K::OnOff, 0, 0, "on",
         "thinking for requests that don't say (enable_thinking / thinking.type / reasoning_effort / a budget); off = "
         "rendered without the think block unless the request asks"},
        {"uncensor", K::OnOff, 0, 0, "off",
         "runtime refusal-direction projection (no weight edits): loads uncensor_spec.json from the model directory "
         "or presets/qwen-uncensor-think/ (Flash Next) / presets/qwen4-35b-a3b-uncensor/ (Qwen4-35B-A3B)"},
    };
}

}  // namespace strix
