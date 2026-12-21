// faf-server: Qwen3.8-Flash-Next and Qwen4-35B-A3B behind the OpenAI / Anthropic HTTP APIs. Loads the
// converted weights, the n-gram table and the tokenizer, then serves on --host:--port (default 0.0.0.0:5300) until
// SIGINT / SIGTERM.
//
// Settings (serve/server_config.hpp): `--config PATH` reads a key = value file
// (deploy/faf-server.conf is the served one), `--name value` flags override it, `--print-config` prints the
// effective settings and exits, `--help` lists every option with its default and range.
// Default paths are under $FAF_MODELS_DIR (else ~/models/strix-infer).

#include "common/check.hpp"
#include "formats/faf.hpp"
#include "runtime/act_pca.hpp"
#include "runtime/dflash2.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qwen4exp.hpp"
#include "runtime/qwen4moe.hpp"
#include "runtime/mistral5.hpp"
#include "serve/engine.hpp"
#include "serve/http_server.hpp"
#include "serve/json.hpp"
#include "serve/lm_head_lora.hpp"
#include "serve/log.hpp"
#include "serve/memory_plan.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/qwen4exp_backend.hpp"
#include "serve/qwen4moe_backend.hpp"
#include "serve/mistral5_backend.hpp"
#include "serve/server_config.hpp"
#include "serve/tokenizer.hpp"
#include "serve/vocab_filter.hpp"
#include "serve/mtp_calib.hpp"
#include "serve/vision_request.hpp"
#include "kernels/vision.hpp"  // kernels::kMaxVisionSeq (the attention cap = the resize clamp)

#include <chrono>
#include <atomic>
#include <csignal>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <type_traits>
#include <unistd.h>

using namespace faf;

namespace {

std::string models_dir() {
    const char *env = std::getenv("FAF_MODELS_DIR");
    if (env && *env) return env;
    const char *home = std::getenv("HOME");
    FAF_CHECK(home && *home, "faf-server: neither FAF_MODELS_DIR nor HOME is set");
    return std::string(home) + "/models/strix-infer";
}

std::string fallback_cache_dir() {
    if (const char *cd = std::getenv("CACHE_DIRECTORY"); cd && *cd) {
        // systemd may pass colon-separated directories; use the first.
        std::string s(cd);
        const size_t colon = s.find(':');
        return colon != std::string::npos ? s.substr(0, colon) : s;
    }
    if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        return std::string(xdg) + "/faf";
    }
    return {};
}

// Small per-model sidecar caches (.pca_r512.bin, mtp_calib_cache.json): read from next to weights.faf if present,
// otherwise fall back to $CACHE_DIRECTORY (or $XDG_CACHE_HOME/faf) when the weights directory is read-only.
std::string resolve_sidecar_cache_path(const std::string &weights, const std::string &primary_path,
                                       const std::string &filename_suffix) {
    if (access(primary_path.c_str(), R_OK) == 0) return primary_path;
    const size_t slash = primary_path.rfind('/');
    const std::string dir = (slash != std::string::npos) ? primary_path.substr(0, slash) : std::string(".");
    if (access(dir.c_str(), W_OK | X_OK) == 0) return primary_path;
    const std::string fb_dir = fallback_cache_dir();
    if (fb_dir.empty()) {
        slog(LogLevel::Warning,
             "startup: cache dir '%s' is read-only and CACHE_DIRECTORY/XDG_CACHE_HOME is unset; %s will not persist",
             dir.c_str(), filename_suffix.c_str());
        return primary_path;
    }
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : weights) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    char tag[32];
    std::snprintf(tag, sizeof(tag), "%016llx", (unsigned long long)h);
    std::error_code ec;
    std::filesystem::create_directories(fb_dir, ec);
    if (ec) {
        slog(LogLevel::Warning, "startup: cannot create fallback cache dir '%s': %s", fb_dir.c_str(),
             ec.message().c_str());
        return primary_path;
    }
    return fb_dir + "/" + tag + "_" + filename_suffix;
}

// A model's recommended sampling (its model card), used for every sampling option the configuration leaves unset.
struct ModelSampling {
    double temperature, top_p;
    int64_t top_k;
    double min_p;
};
// Qwen 3.x / Qwen4 thinking mode: temperature 0.6, top_p 0.95, top_k 20, min_p 0.
constexpr ModelSampling kQwenSampling{0.6, 0.95, 20, 0.0};
// Mistral 5 Nano: temperature 0.6 (coding/agent default), top_p 1.0, min_p 0.005, no top_k.
constexpr ModelSampling kMistral5Sampling{0.6, 1.0, 0, 0.005};

// Sampling defaults (what a request that omits a field gets): the configuration's --temperature / --top-p / --top-k /
// --min-p where set (a file or a flag), the model's own recommendation where left at the built-in default.
SamplingParams sampling_defaults(const ServerSettings &s, const ModelSampling &m) {
    const auto given = [&](const char *k) { return s.setting(k).source != "default"; };
    SamplingParams p;
    p.temperature = given("temperature") ? s.number("temperature") : m.temperature;
    p.top_k = given("top-k") ? s.integer("top-k") : m.top_k;
    p.top_p = given("top-p") ? s.number("top-p") : m.top_p;
    p.min_p = given("min-p") ? s.number("min-p") : m.min_p;
    slog(LogLevel::Info, "startup: sampling defaults temperature=%g top_p=%g top_k=%lld min_p=%g", p.temperature,
         p.top_p, (long long)p.top_k, p.min_p);
    return p;
}

HttpServer *g_server = nullptr;
void on_signal(int) {
    if (g_server) g_server->stop();
}

// Exit status after a GpuFatalError (the GPU context is lost): non-zero, so systemd's Restart=on-failure (or any
// supervisor) starts a fresh process - the only recovery (upstream issue #6).
constexpr int kExitGpuFatal = 3;
// Exit status when the startup memory check refuses (low-memory = fail): deploy/faf-server.service names it in
// RestartPreventExitStatus - a restart would load the weights again only to refuse again.
constexpr int kExitLowMemory = 4;


void run_system_preflight_checks() {
    uint64_t vram_total = 0;
    uint64_t gtt_total = 0;
    try {
        for (int c = 0; c < 4; ++c) {
            std::string p = "/sys/class/drm/card" + std::to_string(c) + "/device/";
            std::ifstream fv(p + "mem_info_vram_total");
            if (fv.is_open()) { fv >> vram_total; }
            std::ifstream fg(p + "mem_info_gtt_total");
            if (fg.is_open()) { fg >> gtt_total; }
            if (vram_total > 0 || gtt_total > 0) break;
        }
    } catch (...) {}

    const double vram_gib = (double)vram_total / (1ull << 30);
    const double gtt_gib = (double)gtt_total / (1ull << 30);
    if (vram_total > 0 || gtt_total > 0) {
        slog(LogLevel::Debug, "preflight: detected GPU memory headroom: VRAM %.1f GiB, GTT %.1f GiB (total visible %.1f GiB)",
             vram_gib, gtt_gib, vram_gib + gtt_gib);
        if ((vram_gib + gtt_gib) < 68.0) {
            slog(LogLevel::Warning, "preflight: WARNING: Total GPU addressable space (%.1f GiB) is under 68 GiB! Weights (~65.9 GiB) + KV cache will exceed available headroom. Recommended: configure BIOS UMA Frame Buffer to 96GB OR boot kernel with amdgpu.gttsize=122880.", vram_gib + gtt_gib);
        }
    }

    try {
        std::ifstream fthp("/sys/kernel/mm/transparent_hugepage/enabled");
        if (fthp.is_open()) {
            std::string line;
            std::getline(fthp, line);
            if (line.find("[always]") != std::string::npos) {
                slog(LogLevel::Warning, "preflight: NOTICE: Transparent Huge Pages is [always]. Under heavy multi-agent concurrency, background khugepaged compaction causes memory bus stalls and ROCm SVM page faults. Recommended: 'echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled'");
            }
        }
    } catch (...) {}

    try {
        uint64_t swap_total_kb = 0;
        std::ifstream fmem("/proc/meminfo");
        if (fmem.is_open()) {
            std::string key;
            uint64_t val = 0;
            std::string unit;
            while (fmem >> key >> val >> unit) {
                if (key == "SwapTotal:") {
                    swap_total_kb = val;
                    break;
                }
            }
        }
        int swappiness = -1;
        std::ifstream fsw("/proc/sys/vm/swappiness");
        if (fsw.is_open()) fsw >> swappiness;
        if (swap_total_kb > 0 && swappiness > 10) {
            slog(LogLevel::Warning,
                 "preflight: NOTICE: Swap is active (%llu MiB, vm.swappiness=%d). On AMD Strix Halo unified memory "
                 "architecture, direct page reclaim to swap starves GPU memory controllers. Recommended: "
                 "'sudo sysctl -w vm.swappiness=1' or 'sudo swapoff -a'",
                 (unsigned long long)(swap_total_kb / 1024), swappiness);
        }
    } catch (...) {}
}

struct MtpCalibResult {
    MtpHardwareProfile hw;
    float alpha = 0.85f;
    float beta = -0.04f;
    float bias = 0.0f;
};

MtpCalibResult calibrate_mtp_profile(const ServerSettings &settings, const ServerConfig &cfg, LmBackend &backend,
                                     const Tokenizer &tok, const std::string &weights, int draft_head_bits,
                                     int64_t vocab_size, bool cal_cands, const std::string &calib_vocab_key,
                                     const std::string &gdn_precision, int grouped_min_tokens, int64_t total_slots,
                                     bool use_mtp) {
    MtpCalibResult out;
    // Hardware latency profile comes from startup calibration / mtp_calib_cache.json (struct defaults as fallback).
    const std::string v_lat_cfg = settings.text("mtp-verify-latencies");
    if (v_lat_cfg != "auto" && !v_lat_cfg.empty()) {
        std::vector<float> grid = {0.0f};
        std::stringstream ss(v_lat_cfg);
        std::string token;
        while (std::getline(ss, token, ',')) {
            try {
                grid.push_back(std::stof(token));
            } catch (...) {}
        }
        if (grid.size() >= 2) out.hw.verify_latencies = grid;
    }
    out.alpha = (float)settings.number("mtp-alpha");
    out.beta = (float)settings.number("mtp-beta");
    out.bias = (float)settings.number("mtp-bias");

    if (!use_mtp || !settings.on("mtp-calib")) return out;

    uint64_t faf_h = 0, fsize = 0;
    int64_t fmtime = 0;
    const std::string fp = compute_weights_fingerprint(
        weights, cfg.model_id, draft_head_bits, calib_vocab_key, gdn_precision, &faf_h, &fsize, &fmtime,
        grouped_min_tokens);
    std::string cache_path = settings.text("mtp-calib-cache-file");
    if (cache_path.empty() || cache_path == "off") {
        const size_t slash = weights.rfind('/');
        const std::string primary = (slash != std::string::npos ? weights.substr(0, slash) : std::string(".")) +
                                    "/mtp_calib_cache.json";
        cache_path = resolve_sidecar_cache_path(weights, primary, "mtp_calib_cache.json");
    }
    std::optional<MtpCalibratedProfile> cached_prof;
    if (settings.on("mtp-calib-cache")) cached_prof = load_cached_profile(cache_path, fp);
    if (cached_prof) {
        slog(LogLevel::Debug,
             "startup: [MTP_CALIB] loaded cached profile %s (draft=%.2f ms, solo_v[1]=%.2f ms, solo_v[4]=%.2f ms, "
             "batch_v[4]=%.2f ms, batch_v[16]=%.2f ms, alpha=%.2f, beta=%.3f, bias=%.2f)",
             fp.substr(0, 12).c_str(), cached_prof->hw.draft_step_ms, cached_prof->hw.solo_verify_latencies[1],
             cached_prof->hw.solo_verify_latencies[4], cached_prof->hw.verify_latencies[4],
             cached_prof->hw.verify_latencies[16], cached_prof->acceptance.alpha, cached_prof->acceptance.beta,
             cached_prof->acceptance.bias);
        out.hw = cached_prof->hw;
        out.alpha = cached_prof->acceptance.alpha;
        out.beta = cached_prof->acceptance.beta;
        out.bias = cached_prof->acceptance.bias;
        return out;
    }

    slog(LogLevel::Info, "startup: MTP calibration profile %s not cached: calibrating on the hardware",
         fp.substr(0, 12).c_str());
    try {
        backend.forward_rows({100}, 1, false, 0);

        std::vector<float> draft_times;
        for (int t = 0; t < 2; ++t) backend.forward_mtp_top2(100, 0);
        for (int t = 0; t < 5; ++t) {
            const auto t0 = std::chrono::steady_clock::now();
            backend.forward_mtp_top2(100, 0);
            draft_times.push_back(
                (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const float meas_draft_ms = compute_median(draft_times);
        if (meas_draft_ms > 0.1f && meas_draft_ms < 50.0f) out.hw.draft_step_ms = meas_draft_ms;

        if (total_slots >= 2) {
            std::vector<LmBackend::MtpDraftRun> batch_runs;
            for (int s = 0; s < total_slots; ++s) batch_runs.push_back({s, 100 + s, 0});
            std::vector<float> b_times;
            for (int t = 0; t < 2; ++t) backend.forward_mtp_top2_batch(batch_runs);
            for (int t = 0; t < 5; ++t) {
                const auto t0 = std::chrono::steady_clock::now();
                backend.forward_mtp_top2_batch(batch_runs);
                b_times.push_back(
                    (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            const float meas_b_draft_ms = compute_median(b_times);
            if (meas_b_draft_ms > 0.1f && meas_b_draft_ms < 50.0f) out.hw.draft_batch_step_ms = meas_b_draft_ms;
        } else {
            out.hw.draft_batch_step_ms = out.hw.draft_step_ms;
        }

        const std::string calib_text =
            "Write a robust, production-ready asynchronous task execution DAG in Python 3.12 using asyncio. "
            "Tasks are nodes with dependencies; each task has an async execute() method and a timeout. "
            "State and prove the Riemann-Lebesgue Lemma for functions in L1(R) using step functions. "
            "Explain the exact mechanical walk of a 4-level x86_64 page table lookup from VA to PA. "
            "Проанализируйте следующий фрагмент технического текста: The zero-copy Unified Memory "
            "Architecture exposes concurrent lock contention across HSA queue ringbuffers. "
            "Evaluate whether any tool call is warranted: execute_database_drop. "
            "Deficit Round Robin fairness between prefill and decode passes on AMD Strix Halo.";
        const std::vector<int32_t> calib_all = tok.encode(calib_text);
        FAF_CHECK(calib_all.size() >= 128, "Calibration corpus too short: ", calib_all.size());

        if (total_slots >= 4) {
            for (int s = 0; s < 4; ++s) {
                std::vector<int32_t> ptok(calib_all.begin() + s * 16, calib_all.begin() + (s + 1) * 16 + 48);
                backend.forward_rows(s, ptok, 1, false, 0);
            }
        } else {
            std::vector<int32_t> ptok(calib_all.begin(), calib_all.begin() + 64);
            backend.forward_rows(0, ptok, 1, false, 0);
        }

        const int64_t cal_valid = std::min<int64_t>((int64_t)tok.size(), vocab_size);
        std::vector<float> solo_grid(17, 0.0f);
        for (int k = 1; k <= 16; ++k) {
            std::vector<int32_t> test_ids(calib_all.begin(), calib_all.begin() + k);
            std::vector<LmBackend::VerifyRun> runs = {{0, test_ids, nullptr}};
            backend.verify_batch(runs, cal_cands, cal_valid);
            backend.drop_verify(0);
            std::vector<float> k_times;
            for (int t = 0; t < 5; ++t) {
                const auto t0 = std::chrono::steady_clock::now();
                backend.verify_batch(runs, cal_cands, cal_valid);
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                backend.drop_verify(0);
                k_times.push_back((float)ms);
            }
            solo_grid[k] = compute_median(k_times);
        }
        for (size_t k = 2; k < solo_grid.size(); ++k) {
            if (solo_grid[k] <= solo_grid[k - 1]) solo_grid[k] = solo_grid[k - 1] + 0.5f;
        }
        out.hw.solo_verify_latencies = solo_grid;
        out.hw.verify_base_ms = solo_grid[1];

        const std::vector<int> kNodes = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24};
        // The calibration grid goes up to 24, but a packed Mistral 5 verify can serve at most 16 rows.
        const int max_rows = static_cast<int>(std::min<int64_t>(kNodes.back(), backend.max_verify_rows()));
        std::map<int, float> node_latencies;
        for (int k : kNodes) {
            if (k > max_rows) break;
            std::vector<LmBackend::VerifyRun> runs;
            if (total_slots >= 4 && k >= 4) {
                const int base_r = k / 4, rem = k % 4;
                size_t offset = 0;
                for (int s = 0; s < 4; ++s) {
                    const int count = base_r + (s < rem ? 1 : 0);
                    if (count > 0) {
                        std::vector<int32_t> slot_ids(calib_all.begin() + offset, calib_all.begin() + offset + count);
                        runs.push_back({s, slot_ids, nullptr});
                        offset += count;
                    }
                }
            } else if (total_slots >= 4) {
                for (int s = 0; s < k; ++s) runs.push_back({s, {calib_all[s * 10]}, nullptr});
            } else {
                std::vector<int32_t> test_ids(calib_all.begin(), calib_all.begin() + k);
                runs.push_back({0, test_ids, nullptr});
            }
            backend.verify_batch(runs, cal_cands, cal_valid);
            for (const auto &r : runs) backend.drop_verify(r.seq);
            std::vector<float> k_times;
            for (int t = 0; t < 5; ++t) {
                const auto t0 = std::chrono::steady_clock::now();
                backend.verify_batch(runs, cal_cands, cal_valid);
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                for (const auto &r : runs) backend.drop_verify(r.seq);
                k_times.push_back((float)ms);
            }
            node_latencies[k] = compute_median(k_times);
        }
        backend.reset();

        std::vector<float> verify_grid(25, 0.0f);
        for (size_t i = 0; i < node_latencies.size(); ++i) {
            const int n_curr = kNodes[i];
            float lat_curr = node_latencies[n_curr];
            if (i == 0) {
                verify_grid[n_curr] = lat_curr;
            } else {
                const int n_prev = kNodes[i - 1];
                const float lat_prev = verify_grid[n_prev];
                if (lat_curr <= lat_prev) lat_curr = lat_prev + 0.5f;
                for (int j = n_prev + 1; j <= n_curr; ++j) {
                    const float frac = (float)(j - n_prev) / (float)(n_curr - n_prev);
                    verify_grid[j] = lat_prev + frac * (lat_curr - lat_prev);
                }
            }
        }
        const int last = node_latencies.rbegin()->first;
        if (last > 4 && verify_grid[1] > 1.0f) {
            // Preserve the cache format. Extend the cost curve only beyond the scheduler's row budget.
            out.hw.verify_step_ms = std::max(0.1f, (verify_grid[last] - verify_grid[4]) / (last - 4));
            for (int k = last + 1; k <= 24; ++k)
                verify_grid[k] = verify_grid[last] + (k - last) * out.hw.verify_step_ms;
            out.hw.verify_latencies = verify_grid;
        }
        slog(LogLevel::Debug,
             "startup: [MTP_CALIB] live calibration done: draft(1)=%.2f ms, draft(%d)=%.2f ms, solo_v[1]=%.2f ms, "
             "solo_v[4]=%.2f ms, batch_v[4]=%.2f ms, batch_v[%d]=%.2f ms",
             out.hw.draft_step_ms, (int)total_slots, out.hw.draft_batch_step_ms, out.hw.solo_verify_latencies[1],
             out.hw.solo_verify_latencies[4], out.hw.verify_latencies[4], last, out.hw.verify_latencies[last]);
    } catch (const std::exception &ex) {
        slog(LogLevel::Warning, "startup: [MTP_CALIB] live calibration failed (%s); using baseline", ex.what());
        backend.reset();
    }

    if (settings.on("mtp-calib-cache")) {
        MtpCalibratedProfile p_save;
        p_save.fingerprint = fp;
        p_save.model_id = cfg.model_id;
        p_save.weights_path = weights;
        p_save.weights_strix_hash = faf_h;
        p_save.weights_size = fsize;
        p_save.weights_mtime = fmtime;
        p_save.draft_head_bits = draft_head_bits;
        p_save.mtp_vocab_filter = calib_vocab_key;
        p_save.gdn_precision = gdn_precision;
        p_save.grouped_min_tokens = grouped_min_tokens;
        p_save.hw = out.hw;
        p_save.acceptance.alpha = out.alpha;
        p_save.acceptance.beta = out.beta;
        p_save.acceptance.bias = out.bias;
        p_save.acceptance.sample_count = 0;
        save_cached_profile(cache_path, p_save);
        slog(LogLevel::Debug, "startup: [MTP_CALIB] saved calibrated profile to %s", cache_path.c_str());
    }
    return out;
}

template <typename ModelT, typename BackendT, int64_t GroupedMinTokens>
int run_with_arch(const ServerSettings &settings, const std::string &weights, const std::string &ngram,
                  const std::string &tokenizer) {
    ServerConfig cfg;
    cfg.host = settings.text("host");
    cfg.port = (int)settings.integer("port");
    cfg.request_read_timeout_s = (int)settings.integer("request-read-timeout-s");
    cfg.model_id = settings.text("model-id");
    cfg.model_aliases = settings.text("model-aliases");
    cfg.api_key = settings.text("api-key");
    const int64_t slot_capacity = settings.integer("slot-capacity");
    const int64_t total_capacity = settings.integer("total-capacity");
    const int64_t total_slots = settings.integer("total-slots");
    if (total_capacity > 0) {
        FAF_CHECK(slot_capacity <= total_capacity,
                    "startup: slot-capacity (", slot_capacity, ") cannot exceed total-capacity (", total_capacity, ")");
    }
    const int64_t chunk = settings.integer("chunk");
    const int64_t chunk_shared = settings.integer("chunk-shared");
    const float yarn_factor = (float)settings.number("rope-yarn-factor");
    const std::string cache_dir = settings.text("prompt-cache-dir");
    const std::string prompt_cache_mode = settings.text("prompt-cache");
    FAF_CHECK(prompt_cache_mode == "on" || prompt_cache_mode == "ram" || prompt_cache_mode == "off",
                "faf-server: --prompt-cache '", prompt_cache_mode, "', expected on, ram or off");
    const bool prompt_cache_ram_only = (prompt_cache_mode == "ram");
    const int64_t cache_gib = prompt_cache_mode == "on" ? settings.integer("prompt-cache-gib") : 0;
    const bool use_prompt_cache = prompt_cache_ram_only || cache_gib > 0;
    PromptCache::Options cache_opts;
    cache_opts.disk = !prompt_cache_ram_only;
    cache_opts.ram_margin = (uint64_t)settings.integer("prompt-cache-ram-margin-gib") << 30;
    cache_opts.idle_seconds = settings.number("prompt-cache-idle-s");
    cache_opts.write_gib_per_hour = settings.number("prompt-cache-write-gib-per-hour");
    cache_opts.checkpoints_per_chain = (int)settings.integer("prompt-cache-checkpoints");
    cache_opts.delta_max_tokens = settings.integer("prompt-cache-delta-max-tokens");
    cache_opts.disk_free_margin = (uint64_t)settings.integer("prompt-cache-disk-free-gib") << 30;
    PrecisionOptions precision;
    precision.gdn = parse_gdn_precision(settings.text("gdn-precision"));  // an unknown value fails startup
    precision.attention = parse_attention_precision(settings.text("attention-precision"));
    const KvFormat kv_format = parse_kv_format(settings.text("kv-cache"));  // an unknown value fails startup
    cfg.chat_template = parse_chat_template(settings.text("chat-template"));
    const std::string drafter_str = settings.text("drafter");
    const std::string dflash2_weights = settings.text("dflash2-weights");
    const int64_t dflash2_block = settings.integer("dflash2-block");
    const bool dflash2_compact_head = settings.on("dflash2-compact-head");
    const std::string dflash2_gate_str = settings.text("dflash2-gate");
    const float dflash2_margin = (float)settings.number("dflash2-margin");
    FAF_CHECK(drafter_str == "mtp" || drafter_str == "dflash2" || drafter_str == "off",
              "faf-server: --drafter '", drafter_str, "', expected mtp, dflash2, or off");
    FAF_CHECK(dflash2_gate_str == "cost" || dflash2_gate_str == "margin" || dflash2_gate_str == "off",
              "faf-server: --dflash2-gate '", dflash2_gate_str, "', expected cost, margin, or off");
    const bool use_mtp = settings.on("mtp") && (drafter_str == "mtp");
    const bool draft_head_2stage = settings.on("draft-head-2stage");
    const bool lm_head_2stage = settings.on("lm-head-2stage");
    const int64_t mtp_draft = settings.integer("mtp-draft");
    const float mtp_margin = (float)settings.number("mtp-margin");
    const std::string mtp_gate_rule = settings.text("mtp-gate-rule");
    const std::string sampled_gate = settings.text("sampled-gate");
    const std::string mtp_lut_mode = settings.text("mtp-lut-mode");
    FAF_CHECK(mtp_lut_mode == "auto" || mtp_lut_mode == "static",
                "faf-server: --mtp-lut-mode '", mtp_lut_mode, "', expected auto or static");
    const std::string mtp_speculative = settings.text("mtp-speculative");
    FAF_CHECK(mtp_speculative == "auto" || mtp_speculative == "on" || mtp_speculative == "off",
                "faf-server: --mtp-speculative '", mtp_speculative, "', expected auto, on or off");
    const float mtp_lut_step_penalty = (float)settings.number("mtp-lut-step-penalty");
    const float mtp_ema_decay = (float)settings.number("mtp-ema-decay");
    const bool ngram_in_ram = settings.on("ngram-in-ram");
    const int64_t ngram_cache_rows = ngram_in_ram ? 0 : settings.integer("ngram-cache-rows");
    const std::string capture_dir = settings.text("capture-dir");  // empty: no capture
    const bool think_nudge = settings.on("think-nudge");
    const bool think_end_guard = settings.on("think-end-guard");
    const bool text_end_guard = settings.on("text-end-guard");
    const bool literal_tags =
        settings.auto_on("literal-tags", literal_tags_default(std::is_same_v<ModelT, Qwen4MoeModel>));
    const bool think_close_on_call = settings.on("think-close-on-call");
    ThinkWatch::Policy nudge_policy;
    nudge_policy.rate = settings.number("think-nudge-rate");
    nudge_policy.min_tokens = settings.integer("think-nudge-min-tokens");
    const std::string nudge_wording = settings.text("think-nudge-wording");
    think_nudge1_text(nudge_wording);  // an unknown wording fails startup, naming the choices
    cfg.thinking_default = settings.on("thinking");
    cfg.thinking_cap = settings.integer("thinking-cap");
    cfg.thinking_cap_grace = settings.integer("thinking-cap-grace");
    if (cfg.thinking_cap > 0)
        slog(LogLevel::Debug, "startup: thinking capped at %lld tokens (then up to %lld more to a sentence end)",
             (long long)cfg.thinking_cap, (long long)cfg.thinking_cap_grace);
    cfg.defaults = sampling_defaults(settings, kQwenSampling);
    const Tokenizer tok(tokenizer);
    slog(LogLevel::Debug, "startup: tokenizer %s (%d tokens)", tokenizer.c_str(), tok.size());

    // Early validation: check MTP vocabulary filter before loading weights (~50 s)
    const std::string vocab_filter_spec_raw = settings.text("mtp-vocab-filter");
    const vocab_filter::FilterSpec filter_spec = vocab_filter::parse_filter(vocab_filter_spec_raw);
    const bool is_filtered = !vocab_filter::is_all(filter_spec);

    // LM-head LoRA (lm-head-lora; off = none): read and checked before the weight load too - a wrong path or an
    // adapter that isn't an lm_head LoRA fails here, its d / vocab against the model right after the load.
    const std::string lm_head_lora_path = settings.text("lm-head-lora");  // empty: off
    const double lm_head_lora_strength = settings.number("lm-head-lora-scale");
    std::optional<LmHeadLora> lm_head_lora =  // the host copy: released once it is on the device
        lm_head_lora_path.empty() ? std::nullopt
                                  : std::optional<LmHeadLora>(load_lm_head_lora(lm_head_lora_path, lm_head_lora_strength));

    const WeightPlacement placement = parse_weight_placement(settings.text("placement"), "placement");
    // Vision: the tower file is a sibling of the served weights; the preprocessor values come
    // from the checkpoint's own files next to the tokenizer (the producer is JSON-free, this is where
    // the JSON lives). vision = off (the served default): no tower loaded, image parts stay a 400.
    const bool vision = settings.on("vision");
    const std::string vision_weights = [&] {
        if (!vision) return std::string();
        const size_t slash = weights.rfind('/');
        FAF_CHECK(slash != std::string::npos && slash > 0, "faf-server: --weights '", weights,
                    "' is not a plain path - can't find sibling vision.faf or vision.strixw");
        const std::string dir = weights.substr(0, slash);
        if (std::filesystem::exists(dir + "/vision.faf")) return dir + "/vision.faf";
        return dir + "/vision.strixw";
    }();
    // Before the ~30 s weight load: a missing tower file is a setup mistake, named with both ways out.
    if (vision) {
        const size_t ts = tokenizer.rfind('/');
        const std::string pp = ts == std::string::npos ? std::string("preprocessor_config.json")
                                                       : tokenizer.substr(0, ts) + "/preprocessor_config.json";
        for (const std::string &need : {vision_weights, pp})
            FAF_CHECK(std::filesystem::is_regular_file(need), "faf-server: vision = on but ", need,
                        " is missing - download it from the weights repo (re-running the download fetches only the new "
                        "files), or set vision = off");
    }
    // Early fail-fast before weight/table loading if ngram-in-ram = on cannot possibly fit in available RAM.
    if (ngram_in_ram && std::filesystem::is_regular_file(ngram)) {
        const NgramTableFile hdr(ngram);
        const uint64_t table_bytes = (uint64_t)hdr.info().rows * (uint64_t)hdr.info().row_bytes();
        const uint64_t aligned_bytes = NgramTableRows::align_table_bytes(table_bytes);
        const uint64_t avail = proc_mem_available();
        const uint64_t need = aligned_bytes + kLowMemoryFloor;
        if (avail < need) {
            slog(LogLevel::Error,
                 "fatal: ngram-in-ram = on requires %.2f GiB (table) + %.1f GiB (floor) = %.2f GiB, "
                 "but only %.2f GiB MemAvailable before loading weights. Set ngram-in-ram = off or free memory.",
                 (double)aligned_bytes / (double)(1ull << 30), (double)kLowMemoryFloor / (double)(1ull << 30),
                 (double)need / (double)(1ull << 30), (double)avail / (double)(1ull << 30));
            std::fflush(nullptr);
            return kExitLowMemory;
        }
    }
    ModelT model(weights, ngram, kernels::Act::BF16, /*allow_truncated=*/false, ngram_cache_rows, yarn_factor,
                 placement, vision_weights, ngram_in_ram);
    if (model.has_ngram_rows()) {
        if (const NgramTableRows *nt = dynamic_cast<const NgramTableRows *>(&model.ngram_rows()); nt && nt->in_ram()) {
            slog(LogLevel::Info,
                 "startup: PLE table resident: %.2f GiB loaded in %.2f s (ngram-in-ram = on, thp = madvise, mlock = %s)",
                 (double)nt->resident_bytes() / (double)(1ull << 30), nt->load_seconds(),
                 nt->mlock_ok() ? "ok" : "warn");
            if (!nt->mlock_ok()) {
                slog(LogLevel::Warning,
                     "startup: mlock() for resident PLE table returned errno %d (%s); continuing unlocked",
                     nt->mlock_errno(), std::strerror(nt->mlock_errno()));
            }
        }
    }
    if (placement != WeightPlacement::Device)
        slog(LogLevel::Info, "startup: placement %s (test machines only)", weight_placement_name(placement));
    if (yarn_factor > 1.0f)
        slog(LogLevel::Debug, "startup: YaRN factor %g: %lld positions (%lld trained), cos/sin factor %.4f",
             (double)yarn_factor, (long long)model.dims().max_positions(), (long long)model.dims().trained_positions,
             (double)model.rope_scale());
    if (lm_head_lora) lm_head_lora->check_model(model.dims().d, model.dims().vocab, "the loaded model (" + weights + ")");
    // MTP drafts score a compact / Q4 copy of the draft vocabulary's LM head rows (or two-stage Act-PCA built
    // below once Qwen4ExpSession is ready for calibration if cached file is absent).
    std::vector<int32_t> compact_ids;
    int64_t eu_ascii_boundary = 0;
    const bool want_draft_2s =
        ((use_mtp && model.has_mtp()) || (drafter_str == "dflash2" && dflash2_compact_head && is_filtered)) &&
        draft_head_2stage && model.lm_head().bits == 8;
    const bool want_lm_2s = lm_head_2stage && model.lm_head().bits == 8;
    if ((use_mtp && model.has_mtp()) || (drafter_str == "dflash2" && dflash2_compact_head && is_filtered)) {
        const auto t0 = std::chrono::steady_clock::now();
        if (is_filtered) {
            const int64_t max_v = std::min((int64_t)tok.size(), model.dims().vocab);
            compact_ids = vocab_filter::filter_vocabulary(tok, filter_spec, max_v, &eu_ascii_boundary);
            if (!want_draft_2s) {
                model.make_draft_head(compact_ids);
                const double dur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                slog(LogLevel::Debug,
                     "startup: MTP draft head: compact Q%d filter '%s' retained %lld / %lld tokens (%.1f%%), %.1f MB, "
                     "eu_ascii_start=%lld, made in %.2f s",
                     model.draft_head().bits, filter_spec.canonical.c_str(), (long long)compact_ids.size(),
                     (long long)model.dims().vocab, 100.0 * (double)compact_ids.size() / (double)model.dims().vocab,
                     (double)model.draft_head_bytes() / 1e6, (long long)eu_ascii_boundary, dur_s);
            }
        } else if (!want_draft_2s) {
            slog(LogLevel::Debug, "startup: MTP draft head: using loaded Q%d LM head directly", model.lm_head().bits);
            slog(LogLevel::Warning,
                 "startup: WARNING: --mtp-vocab-filter is set to 'all' (full %lld-token Q%d draft head): "
                 "MTP drafting will be slower and you are losing decode tok/s. "
                 "Read docs/CONFIGURATION.md and configure a filter for your languages (e.g. 'en', 'en+ru', 'en+eu', 'en+ja').",
                 (long long)model.dims().vocab, model.lm_head().bits);
        }
    }
    std::unique_ptr<vision::ServedVision> served_vision;
    if (vision) {
        FAF_CHECK(model.has_vision(), "faf-server: vision = on but the model loaded without a tower");
        const size_t slash = tokenizer.rfind('/');
        FAF_CHECK(slash != std::string::npos && slash > 0, "faf-server: --tokenizer '", tokenizer,
                    "' is not a plain path - can't find the checkpoint's config files");
        served_vision = std::make_unique<vision::ServedVision>(vision::load_vision_config(
            tokenizer.substr(0, slash) + "/preprocessor_config.json", tokenizer.substr(0, slash) + "/config.json",
            kernels::kMaxVisionSeq));
        // The runtime scatters the tower's merged rows at kVisionImageTokenId positions of the id stream; the
        // request path expands the checkpoint's own image_token_id. Two sources of truth - they must agree,
        // or every image forward fails later with a row-count message. Fail at startup naming both.
        FAF_CHECK(served_vision->image_token_id == kVisionImageTokenId,
                    "faf-server: config.json image_token_id = ", (int)served_vision->image_token_id,
                    ", but the runtime scatters merged image rows at id ", (int)kVisionImageTokenId,
                    " (runtime/qwen4exp.hpp kVisionImageTokenId) - this checkpoint's image token is not served");
        served_vision->vision_weights = vision_weights;
        cfg.vision = served_vision.get();
        cfg.vision_preprocess_limit = settings.integer("vision-preprocess-limit");
        slog(LogLevel::Debug, "startup: vision on - tower %s (image_token_id %d, resize clamp %lld patches, "
                     "mean %.2f/%.2f/%.2f std %.2f/%.2f/%.2f), at most %lld image preprocesses at once",
             vision_weights.c_str(), (int)served_vision->image_token_id, (long long)served_vision->cfg.max_patches,
             served_vision->cfg.mean[0], served_vision->cfg.mean[1], served_vision->cfg.mean[2],
             served_vision->cfg.std[0], served_vision->cfg.std[1], served_vision->cfg.std[2],
             (long long)cfg.vision_preprocess_limit);
    }
    const bool use_uncensor = settings.on("uncensor");
    const std::string uncensor_preset =
        std::is_same_v<ModelT, Qwen4MoeModel> ? "qwen4-35b-a3b-uncensor" : "qwen-uncensor-think";
    const std::string uncensor_spec_path =
        use_uncensor ? resolve_ablit_spec_path(weights, uncensor_preset) : std::string();
    const std::optional<AblitSpec> ablit_spec =
        use_uncensor ? std::optional<AblitSpec>(load_ablit_spec(uncensor_spec_path)) : std::nullopt;

    BackendT backend(model, slot_capacity, chunk, use_mtp, /*mtp_vocab=*/0, precision, kv_format, total_slots,
                     total_capacity);
    backend.set_draft_vocab_filter(filter_spec.canonical);
    if (ablit_spec) {
        backend.set_ablit(*ablit_spec);
        slog(LogLevel::Debug, "startup: uncensor on (%s, hidden=%lld, layers=%zu)", uncensor_spec_path.c_str(),
             (long long)ablit_spec->hidden, ablit_spec->attn_w.size());
    }
    slog(LogLevel::Debug, "startup: KV cache: statically pre-committed KvPagePool (%s pool tokens, max %s/slot, %lld slots)",
         fmt_n(total_capacity > 0 ? total_capacity : slot_capacity * total_slots).c_str(),
         fmt_n(slot_capacity).c_str(), (long long)total_slots);
    if (total_slots > 1)
        slog(LogLevel::Debug, "startup: %lld slots: %lld conversations at once, each at slot-capacity %s (total-capacity: %s)",
             (long long)total_slots, (long long)total_slots, fmt_n(slot_capacity).c_str(),
             total_capacity > 0 ? fmt_n(total_capacity).c_str() : "unconstrained");
    slog(LogLevel::Debug, "startup: KV cache: pure static flat pre-allocation (zero VMM overcommit, infinite uptime)");
    slog(LogLevel::Debug, "startup: precision %s%s", precision.describe().c_str(),
         precision.exact() ? "" : " (faster, less exact math than all-exact)");
    if (log_enabled(LogLevel::Debug)) {
        // Where the GPU memory went (all of it is system RAM here - the prompt cache's RAM tier gets what's left).
        const auto tally = GpuMemoryTally::snapshot();
        int64_t total = 0;
        for (const auto &c : tally) total += c.second;
        std::string top;
        for (size_t i = 0; i < tally.size(); ++i) {
            if (tally[i].second < (64ll << 20)) break;  // largest first: the rest is small
            char item[160];
            std::snprintf(item, sizeof item, "%s%s %.2f", i ? ", " : "", tally[i].first.c_str(),
                          (double)tally[i].second / (1ull << 30));
            top += item;
        }
        slog(LogLevel::Debug, "startup: GPU memory %.1f GiB in %zu buffer kinds; GiB per kind (>= 64 MiB): %s",
             (double)total / (1ull << 30), tally.size(), top.c_str());
    }
    std::string degraded;  // what the memory plan turned down (Engine::Options::degraded)
    {
        // The startup memory check (serve/memory_plan.hpp, upstream issue #6): every GPU buffer is allocated now.
        int64_t gpu_total = 0;
        for (const auto &c : GpuMemoryTally::snapshot()) gpu_total += c.second;
        const NgramTableRows *table =
            model.has_ngram_rows() ? dynamic_cast<const NgramTableRows *>(&model.ngram_rows()) : nullptr;
        MemoryPlanInput mi;
        mi.adapt = parse_low_memory(settings.text("low-memory"));
        mi.mem_available = proc_mem_available();
        mi.gpu_bytes = (uint64_t)gpu_total;
        mi.prompt_cache = use_prompt_cache;
        mi.ram_margin = cache_opts.ram_margin;
        mi.capacity = slot_capacity;
        mi.state_bytes = [&backend](int64_t n) { return backend.state_bytes_at(n); };
        mi.row_cache_rows = table ? table->cache_rows() : 0;
        mi.row_cache_row_bytes = table ? table->cache_bytes_per_row() : 0;
        mi.row_cache_min_rows = std::min<int64_t>(mi.row_cache_rows, NgramTableRows::kDefaultCacheRows);
        mi.ngram_in_ram = table && table->in_ram();
        mi.ngram_table_bytes = (table && table->in_ram()) ? table->resident_bytes() : 0;
        mi.ngram_table_preallocated = mi.ngram_in_ram;
        mi.slots = total_slots;
        mi.slot_bytes = backend.state_bytes_at(slot_capacity);
        const MemoryPlan plan = plan_memory(mi);
        for (const std::string &l : plan.info) slog(LogLevel::Debug, "%s", l.c_str());
        if (plan.refuse) {
            slog(LogLevel::Error, "fatal: %s", plan.refusal.c_str());
            std::fflush(nullptr);
            return kExitLowMemory;
        }
        for (const std::string &l : plan.warnings) slog(LogLevel::Warning, "startup: %s", l.c_str());
        if (plan.spares_off) cache_opts.max_spares = 0, cache_opts.prefault = false;
        if (plan.ram_tier_off) cache_opts.ram_tier = false, cache_opts.ram_margin = kLowMemoryFloor;
        if (table && plan.row_cache_rows != table->cache_rows()) {
            table->resize_cache(plan.row_cache_rows);
            slog(LogLevel::Info, "startup: memory: MemAvailable %.1f GiB after the row cache shrink",
                 (double)proc_mem_available() / (1ull << 30));
        }
        cache_opts.status_note = plan.status;
        degraded = plan.status;
    }
    std::unique_ptr<PromptCache> cache;
    if (prompt_cache_ram_only) {
        cache = std::make_unique<PromptCache>("", 0, backend.state_fingerprint(), cache_opts);
        slog(LogLevel::Debug, "startup: prompt cache: RAM-only mode (zero disk I/O), margin %.0f GiB",
             (double)cache_opts.ram_margin / (1ull << 30));
    } else if (cache_gib > 0) {
        cache = std::make_unique<PromptCache>(cache_dir, (uint64_t)cache_gib << 30, backend.state_fingerprint(), cache_opts);
        const PromptCacheStats s = cache->stats();
        slog(LogLevel::Debug, "startup: prompt cache %s: %lld entries, %.1f of %lld GiB (%lld invalid dropped)",
             cache_dir.c_str(), (long long)s.entries, (double)s.bytes / (1ull << 30), (long long)cache_gib, (long long)s.invalid);
        const std::string idle_desc =
            cache_opts.idle_seconds <= 0 ? "idle write off (evict-only)"
                                         : "idle write after " + std::to_string((long long)cache_opts.idle_seconds) + " s";
        slog(LogLevel::Debug, "startup: prompt cache RAM tier: margin %.0f GiB, %s, budget %.0f GiB/h, "
             "disk free margin %.0f GiB", (double)cache_opts.ram_margin / (1ull << 30), idle_desc.c_str(),
             cache_opts.write_gib_per_hour, (double)cache_opts.disk_free_margin / (1ull << 30));
        // Disk space (logged only; whether low space should adapt too is open): the cap is reachable when the
        // filesystem's free space minus the free margin covers what the cache doesn't hold yet. Short of it, the cache
        // stays smaller (disk_room_locked's rule) - and with no room at all, nothing is written.
        const double gib = (double)(1ull << 30);
        const uint64_t free = cache->disk_free_now(), margin = cache_opts.disk_free_margin;
        const uint64_t cap = (uint64_t)cache_gib << 30, used = (uint64_t)s.bytes;
        const uint64_t usable = used + (free > margin ? free - margin : 0);  // what the cache can grow to
        if (usable >= cap)
            slog(LogLevel::Debug, "startup: disk: %.0f GiB free on the prompt cache's filesystem; the %lld GiB cap fits "
                 "(%.1f GiB used, %.0f GiB kept free)", free / gib, (long long)cache_gib, used / gib, margin / gib);
        else
            slog(LogLevel::Warning, "startup: WARNING: disk: %.0f GiB free on the prompt cache's filesystem (%s): the "
                 "cache can grow to %.1f GiB, not its %lld GiB cap (%.1f GiB used, %.0f GiB kept free by "
                 "prompt-cache-disk-free-gib)%s - fewer conversations survive a switch or a restart. Free disk space, or "
                 "lower prompt-cache-gib / prompt-cache-disk-free-gib", free / gib, cache_dir.c_str(), usable / gib,
                 (long long)cache_gib, used / gib, margin / gib,
                 free <= margin ? "; below the free margin: no entry is written" : "");
    }
    if (want_draft_2s || want_lm_2s) {
        constexpr int64_t kPcaRank = 512;
        const auto t_2s0 = std::chrono::steady_clock::now();
        const std::string cal_text = default_act_pca_calibration_text();
        uint64_t cal_hash = 14695981039346656037ULL;
        for (unsigned char c : cal_text) {
            cal_hash ^= c;
            cal_hash *= 1099511628211ULL;
        }
        char cal_tag[48];
        std::snprintf(cal_tag, sizeof(cal_tag), "act_pca_r512_v2_%016llx", (unsigned long long)cal_hash);
        uint64_t pca_h = 0, pca_fs = 0;
        int64_t pca_mt = 0;
        const std::string pca_fp = compute_weights_fingerprint(
            weights, cfg.model_id, 8, cal_tag, settings.text("gdn-precision"), &pca_h, &pca_fs, &pca_mt,
            static_cast<int>(GroupedMinTokens));
        std::string pca_dir = weights;
        const size_t pca_slash = pca_dir.rfind('/');
        const std::string pca_primary =
            (pca_slash != std::string::npos ? pca_dir.substr(0, pca_slash) : std::string(".")) +
            "/draft2s_pca_r512.bin";
        const std::string pca_cache_path = resolve_sidecar_cache_path(weights, pca_primary, "draft2s_pca_r512.bin");
        std::vector<uint16_t> e_bf16;
        const bool pca_hit = load_act_pca_cache(pca_cache_path, pca_fp, kPcaRank, model.dims().d, e_bf16);
        if (!pca_hit) {
            const std::vector<int32_t> cal_ids = tok.encode(cal_text);
            const std::vector<uint16_t> u_cal =
                backend.session().capture_calibration_hidden_states(cal_ids, use_mtp && model.has_mtp() ? 64 : 0);
            const int64_t n_cal = (int64_t)u_cal.size() / model.dims().d;
            e_bf16 = compute_act_pca_basis_bf16(u_cal.data(), n_cal, model.dims().d, kPcaRank);
            save_act_pca_cache(pca_cache_path, pca_fp, kPcaRank, model.dims().d, e_bf16);
            slog(LogLevel::Debug, "startup: Act-PCA basis R=%lld computed from %lld hidden states and cached to %s",
                 (long long)kPcaRank, (long long)n_cal, pca_cache_path.c_str());
        }
        if (want_draft_2s) {
            model.make_draft_head_2s(e_bf16, kPcaRank, compact_ids, /*M_cand=*/512, /*cap=*/1024, /*threads=*/16);
            const double dur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_2s0).count();
            slog(LogLevel::Debug,
                 "startup: MTP draft head: two-stage Act-PCA (R=%lld, M=512, exact Q8 gather) filter '%s' "
                 "retained %lld / %lld tokens (%.1f%%), %.1f MB, %s in %.2f s",
                 (long long)kPcaRank, filter_spec.canonical.c_str(), (long long)model.draft_head_2s().V,
                 (long long)model.dims().vocab, 100.0 * (double)model.draft_head_2s().V / (double)model.dims().vocab,
                 (double)model.draft_head_2s_bytes() / 1e6, pca_hit ? "cache-hit" : "calibrated", dur_s);
        }
        if (want_lm_2s) {
            const auto t_lm0 = std::chrono::steady_clock::now();
            model.make_lm_head_2s(e_bf16, kPcaRank, /*M_cand=*/1536, /*cap=*/2048, /*threads=*/16);
            const double lm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_lm0).count();
            slog(LogLevel::Debug,
                 "startup: verify LM head: two-stage Act-PCA (R=%lld, M=1536, exact Q8 gather) %.1f MB, built in %.2f s",
                 (long long)kPcaRank, (double)model.lm_head_2s_bytes() / 1e6, lm_s);
        }
    }
    // The LM-head LoRA goes on here: after the Act-PCA calibration above (its forwards see the model without the
    // adapter, so the cached basis - and with it lm-head-lora = off - is what it was before the option existed)
    // and before the MTP calibration below (whose verify timings and acceptance fit are the adapter's own; the
    // key below gives each adapter and strength its profile and leaves the profiles without one valid).
    std::string lm_head_lora_key;
    if (lm_head_lora) {
        model.set_lm_head_lora(*lm_head_lora);
        char fp[32];
        std::snprintf(fp, sizeof fp, "+lmlora_%016llx", (unsigned long long)lm_head_lora->fingerprint);
        lm_head_lora_key = fp;
        // One info line of key=value fields (lora_A is [rank, d], lora_B [vocab, rank]; scale is the adapter's own
        // factor times the configured strength; gpu is both tensors in BF16); what it applies to at debug.
        if (log_enabled(LogLevel::Info)) {
            std::string fields;
            for (const LogField &f :
                 {log_str("source", lm_head_lora->source),
                  log_str("base", lm_head_lora->base_model.empty() ? "-" : lm_head_lora->base_model),
                  log_int("rank", (long long)lm_head_lora->rank), log_int("d", (long long)lm_head_lora->d),
                  log_int("vocab", (long long)lm_head_lora->vocab), log_num("scale", (double)lm_head_lora->scale, -1),
                  log_num("strength", lm_head_lora_strength, -1),
                  log_num("gpu", (double)model.lm_head_lora().bytes / 1e6, 1, "MB")})
                fields += ' ' + f.text;
            slog(LogLevel::Info, "startup: lm_head_lora%s", fields.c_str());
        }
        slog(LogLevel::Debug,
             "startup: LM-head LoRA: the delta is added to every verify / decode / prefill logits row%s, MTP drafts "
             "are not corrected",
             model.has_lm_head_2s() ? " (two-stage verify head: preview scores and exact candidates)" : "");
        if (lm_head_lora->rounded > 0)
            slog(LogLevel::Warning,
                 "startup: LM-head LoRA: %lld of the adapter's values aren't BF16 values and were rounded to nearest "
                 "(largest change %g) - the delta is kept in BF16",
                 (long long)lm_head_lora->rounded, (double)lm_head_lora->max_rounding);
        lm_head_lora.reset();  // both tensors are on the device now: the host copy (14.5 MB for rank 29) goes
    }
    const std::string calib_vocab_key =
        vocab_filter::cache_key(filter_spec, compact_ids) +
        (model.has_draft_head_2s() ? "+2s_r512_m512" : "") +
        (model.has_lm_head_2s() ? "+lm2s_m1536" : "") +
        lm_head_lora_key +
        "+solo16";  // the solo verify grid covers 1..16 rows (deeper MTP chains): older 1..12/1..8 caches recalibrate once

    const int draft_head_bits = (model.draft_head().bits > 0) ? model.draft_head().bits : model.lm_head().bits;
    const MtpCalibResult calib = calibrate_mtp_profile(
        settings, cfg, backend, tok, weights, draft_head_bits, model.dims().vocab, model.has_lm_head_2s(),
        calib_vocab_key, settings.text("gdn-precision"), static_cast<int>(GroupedMinTokens), total_slots, use_mtp);
    const MtpHardwareProfile &hw_prof = calib.hw;
    const float eff_alpha = calib.alpha, eff_beta = calib.beta, eff_bias = calib.bias;

    Engine::Options eng_opts;
    eng_opts.cache = cache.get();
    eng_opts.mtp_hw_profile = hw_prof;
    eng_opts.mtp_alpha = eff_alpha;
    eng_opts.mtp_beta = eff_beta;
    eng_opts.mtp_bias = eff_bias;
    if (drafter_str == "dflash2") {
        eng_opts.drafter = Engine::Options::DrafterKind::DFlash2;
        eng_opts.dflash2_block = dflash2_block;
        eng_opts.dflash2_gate = (dflash2_gate_str == "cost")   ? Engine::Options::DFlash2Gate::Cost
                              : (dflash2_gate_str == "margin") ? Engine::Options::DFlash2Gate::Margin
                                                               : Engine::Options::DFlash2Gate::Off;
        eng_opts.dflash2_margin = dflash2_margin;
        FAF_CHECK(!dflash2_weights.empty() && dflash2_weights != "off",
                  "faf-server: drafter = dflash2 requires --dflash2-weights <path>");
        slog(LogLevel::Info, "startup: loading DFlash2 weights from %s...", dflash2_weights.c_str());
        auto dflash2_model = std::make_shared<DFlash2Model>(dflash2_weights);
        backend.set_dflash2(dflash2_model, dflash2_compact_head);
        slog(LogLevel::Info,
             "startup: speculative drafter: DFlash2 (block %lld, drafts %lld, %.1f MB, %s, feature=%s, causal=%d, "
             "head=%s, gate=%s, margin=%.2f)",
             (long long)dflash2_block, (long long)dflash2_block - 1,
             (double)dflash2_model->device_bytes() / (1024.0 * 1024.0), dflash2_model->layout().c_str(),
             dflash2_model->config().use_hc_mixed ? "hc_mixed" : "stream_mean",
             dflash2_model->config().is_causal ? 1 : 0,
             (dflash2_compact_head && model.has_draft_head_2s()) ? "draft2s_compact" : "lm_head_2s",
             dflash2_gate_str.c_str(), (double)dflash2_margin);
    } else if (drafter_str == "off" || !use_mtp) {
        eng_opts.drafter = Engine::Options::DrafterKind::Off;
        slog(LogLevel::Info, "startup: speculative drafter: off");
    } else {
        eng_opts.drafter = Engine::Options::DrafterKind::Mtp;
    }
    eng_opts.mtp_margin = mtp_margin;
    eng_opts.mtp_draft = mtp_draft;
    eng_opts.suffix_draft = settings.on("suffix-draft");
    eng_opts.suffix_draft_max = settings.integer("suffix-draft-max");
    eng_opts.suffix_min_match = (int)settings.integer("suffix-min-match");
    eng_opts.mtp_escalating_margin = settings.on("mtp-escalating-margin");
    eng_opts.mtp_margin_slope = (float)settings.number("mtp-margin-slope");
    eng_opts.set_mtp_gate_rule(mtp_gate_rule);
    eng_opts.set_sampled_gate(sampled_gate);
    eng_opts.set_mtp_lut_mode(mtp_lut_mode);
    eng_opts.set_mtp_speculative(mtp_speculative);
    eng_opts.mtp_lut_step_penalty = mtp_lut_step_penalty;
    eng_opts.mtp_ema_decay = mtp_ema_decay;
    slog(LogLevel::Debug, "startup: MTP gate rule greedy=%s, sampled=%s, lut_mode=%s (step_penalty=%.3f, ema_decay=%.2f)",
         eng_opts.mtp_gate_rule_str().c_str(), eng_opts.sampled_gate_str().c_str(),
         eng_opts.mtp_lut_mode_str().c_str(), eng_opts.mtp_lut_step_penalty, eng_opts.mtp_ema_decay);
    slog(LogLevel::Debug, "startup: MTP speculative sampling (T > 0): %s", eng_opts.mtp_speculative_str().c_str());
    eng_opts.think_nudge = think_nudge;
    eng_opts.think_nudge_policy = nudge_policy;
    eng_opts.think_nudge_wording = nudge_wording;
    eng_opts.think_end_guard = think_end_guard;
    eng_opts.text_end_guard = text_end_guard;
    eng_opts.literal_tags = literal_tags;
    eng_opts.think_close_on_call = think_close_on_call;
    eng_opts.shared_chunk = chunk_shared;
    eng_opts.prefill_yield_batches = settings.integer("prefill-yield");
    eng_opts.degraded = degraded;
    slog(LogLevel::Info, "startup: think-block / tool-call guard %s, text guard %s, literal tags %s%s, think close before a call %s",
         think_end_guard ? "on" : "off", text_end_guard ? "on" : "off", literal_tags ? "on" : "off",
         settings.setting("literal-tags").value == "auto" ? " (auto)" : "", think_close_on_call ? "on" : "off");
    if (think_nudge)
        slog(LogLevel::Debug, "startup: thinking nudge on: %.0f%% self-copy over %lld tokens past %lld, wording %s",
             100.0 * nudge_policy.rate, (long long)nudge_policy.window, (long long)nudge_policy.min_tokens,
             nudge_wording.c_str());
    else
        slog(LogLevel::Debug, "startup: thinking nudge off");
    slog(LogLevel::Debug, "startup: thinking %s for requests that don't say", cfg.thinking_default ? "on" : "off");
    if (!capture_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(capture_dir, ec);
        FAF_CHECK(!ec, "--capture-dir ", capture_dir, ": ", ec.message());
        eng_opts.capture_dir = capture_dir;
        slog(LogLevel::Info, "startup: capturing every request's tokens and MTP steps to %s", capture_dir.c_str());
    }
    std::atomic<bool> gpu_fatal{false};
    HttpServer *server_ptr = nullptr;  // set before serving; on_fatal only runs once a request did
    eng_opts.on_fatal = [&](const std::string &) {
        gpu_fatal = true;
        if (server_ptr) server_ptr->stop();
    };
    Engine engine(backend, tok, eng_opts);
    HttpServer server(engine, tok, cfg);
    const int port = server.bind();
    server_ptr = &server;
    g_server = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    slog(LogLevel::Debug, "startup: %s", backend.describe().c_str());
    // The startup summary: what serves, in what memory, with which features, where. The detail behind each line -
    // every setting, the GPU memory per buffer kind, the memory plan, the draft heads, the calibration - is debug.
    // A log line never stops the server: a field that throws (a missing key, /proc unreadable) leaves a warning.
    if (log_enabled(LogLevel::Info)) try {
        const double gib = (double)(1ull << 30);
        const auto &meta = model.weights().file().meta();
        const std::string layout = meta.count("layout") ? meta.at("layout") : "?";
        int64_t gpu_total = 0;
        for (const auto &c : GpuMemoryTally::snapshot()) gpu_total += c.second;
        slog(LogLevel::Info, "startup: model %s: %s, %lld layers, layout %s, %.1f GiB of weights loaded in %.1f s (%s)",
             cfg.model_id.c_str(), std::is_same_v<ModelT, Qwen4MoeModel> ? "qwen4moe" : "qwen4exp",
             (long long)model.dims().layers, layout.c_str(),
             (double)model.weights().data_bytes() / gib, model.weights().load_seconds(), weights.c_str());
        const std::string total_cap = total_capacity > 0 ? ", total-capacity " + fmt_n(total_capacity) : std::string();
        slog(LogLevel::Info, "startup: memory: GPU %.1f GiB, MemAvailable %.1f GiB; KV %s, %lld slot%s x %s tokens%s, pre-committed; "
             "precision %s", (double)gpu_total / gib, (double)proc_mem_available() / gib, kv_format_name(kv_format),
             (long long)total_slots, total_slots == 1 ? "" : "s", fmt_n(slot_capacity).c_str(), total_cap.c_str(),
             precision.describe().c_str());
        const std::string mtp = use_mtp && model.has_mtp()
                                    ? "on (draft " + std::to_string((long long)mtp_draft) + ", vocab " +
                                          filter_spec.canonical + (model.has_draft_head_2s() ? ", two-stage head" : "") + ")"
                                    : std::string("off");
        std::string pc = "off";
        if (cache && prompt_cache_ram_only) {
            pc = "ram-only";
        } else if (cache) {
            const PromptCacheStats cs = cache->stats();
            char buf[96];
            std::snprintf(buf, sizeof buf, "on (%lld entries, %.1f of %lld GiB on disk)", (long long)cs.entries,
                          (double)cs.bytes / gib, (long long)cache_gib);
            pc = buf;
        }
        slog(LogLevel::Info, "startup: features: mtp %s, suffix-draft %s, vision %s, prompt-cache %s, thinking %s%s%s",
             mtp.c_str(), eng_opts.suffix_draft ? "on" : "off", vision ? "on" : "off", pc.c_str(),
             cfg.thinking_default ? "on" : "off", ablit_spec ? ", uncensor on" : "",
             lm_head_lora_key.empty() ? "" : ", lm-head-lora on");
    } catch (const std::exception &e) {
        slog(LogLevel::Warning, "startup: summary incomplete: %s", e.what());
    }
    slog(LogLevel::Info, "startup: serving %s on %s:%d (log-level %s, log-format %s)", cfg.model_id.c_str(),
         cfg.host.c_str(), port, settings.text("log-level").c_str(), settings.text("log-format").c_str());
    server.serve();
    g_server = nullptr;
    if (gpu_fatal) {
        // No destructors past this point: the backend's would call HIP on the lost context (and may hang there). The
        // prompt cache is host memory only: its shutdown rule still writes the RAM entries before the exit.
        slog(LogLevel::Error, "fatal: the GPU context is lost (%s); exiting with status %d for a restart",
             engine.fatal_error().c_str(), kExitGpuFatal);
        cache.reset();
        std::fflush(nullptr);
        std::_Exit(kExitGpuFatal);
    }
    slog(LogLevel::Info, "stopped");
    return 0;
}

int run_mistral5(const ServerSettings &settings, const std::string &weights, const std::string &tokenizer_in) {
    ServerConfig cfg;
    cfg.host = settings.text("host");
    cfg.port = (int)settings.integer("port");
    cfg.request_read_timeout_s = (int)settings.integer("request-read-timeout-s");
    cfg.model_id = settings.setting("model-id").source == "default" ? "mistral-5-nano" : settings.text("model-id");
    cfg.model_aliases = settings.text("model-aliases");
    cfg.api_key = settings.text("api-key");
    const int64_t slot_capacity = settings.integer("slot-capacity");
    const int64_t total_capacity = settings.integer("total-capacity");
    const int64_t chunk = settings.integer("chunk");
    const int64_t chunk_shared = settings.integer("chunk-shared");
    const int64_t total_slots = settings.integer("total-slots");
    if (total_capacity > 0) {
        FAF_CHECK(slot_capacity <= total_capacity,
                    "startup: slot-capacity (", slot_capacity, ") cannot exceed total-capacity (", total_capacity, ")");
    }
    const std::string cache_dir = settings.text("prompt-cache-dir");
    const std::string prompt_cache_mode = settings.text("prompt-cache");
    FAF_CHECK(prompt_cache_mode == "on" || prompt_cache_mode == "ram" || prompt_cache_mode == "off",
                "faf-server: --prompt-cache '", prompt_cache_mode, "', expected on, ram or off");
    const bool prompt_cache_ram_only = (prompt_cache_mode == "ram");
    const int64_t cache_gib = prompt_cache_mode == "on" ? settings.integer("prompt-cache-gib") : 0;
    const bool use_prompt_cache = prompt_cache_ram_only || cache_gib > 0;
    PromptCache::Options cache_opts;
    cache_opts.disk = !prompt_cache_ram_only;
    cache_opts.ram_margin = (uint64_t)settings.integer("prompt-cache-ram-margin-gib") << 30;
    cache_opts.idle_seconds = settings.number("prompt-cache-idle-s");
    cache_opts.write_gib_per_hour = settings.number("prompt-cache-write-gib-per-hour");
    cache_opts.checkpoints_per_chain = (int)settings.integer("prompt-cache-checkpoints");
    cache_opts.delta_max_tokens = settings.integer("prompt-cache-delta-max-tokens");
    cache_opts.disk_free_margin = (uint64_t)settings.integer("prompt-cache-disk-free-gib") << 30;

    std::string resolved_tok = tokenizer_in;
    if (!std::filesystem::is_regular_file(resolved_tok)) {
        const auto p_dir = std::filesystem::path(tokenizer_in).parent_path();
        const auto w_dir = std::filesystem::path(weights).parent_path();
        if (std::filesystem::is_regular_file(p_dir / "tekken.json")) resolved_tok = (p_dir / "tekken.json").string();
        else if (std::filesystem::is_regular_file(w_dir / "tekken.json")) resolved_tok = (w_dir / "tekken.json").string();
    }
    const Tokenizer tok(resolved_tok);
    slog(LogLevel::Debug, "startup: tokenizer %s (%d tokens, tekken=%s)", resolved_tok.c_str(), tok.size(),
         tok.is_tekken() ? "yes" : "no");

    if (settings.setting("chat-template").source == "default") {
        cfg.chat_template = ChatTemplate::Mistral5;
    } else {
        cfg.chat_template = parse_chat_template(settings.text("chat-template"));
    }

    cfg.defaults = sampling_defaults(settings, kMistral5Sampling);

    cfg.thinking_default = settings.on("thinking");
    cfg.thinking_cap = settings.integer("thinking-cap");
    cfg.thinking_cap_grace = settings.integer("thinking-cap-grace");

    const WeightPlacement placement = parse_weight_placement(settings.text("placement"), "placement");
    const bool want_vision = settings.on("vision");
    std::string vision_weights;
    if (want_vision) {
        const auto w_dir = std::filesystem::path(weights).parent_path();
        const std::string cand = (w_dir / "vision.faf").string();
        if (std::filesystem::is_regular_file(cand)) {
            vision_weights = cand;
        } else if (settings.setting("vision").source != "default") {
            FAF_FAIL("faf-server: vision = on but ", cand, " is missing");
        } else {
            slog(LogLevel::Warning, "startup: %s not found; falling back to vision = off", cand.c_str());
        }
    }
    std::optional<vision::ServedVision> served_vision;
    if (!vision_weights.empty()) {
        vision::ServedVision sv;
        sv.cfg = vision::PreprocConfig::pixtral_default();
        sv.vision_weights = vision_weights;
        FafFile vf(vision_weights);
        auto meta_i32 = [&](const char *k, int32_t def) -> int32_t {
            auto it = vf.meta().find(k);
            return it == vf.meta().end() ? def : std::stoi(it->second);
        };
        sv.image_token_id = meta_i32("image_token_id", 10);
        sv.image_break_token_id = meta_i32("image_break_token_id", 12);
        sv.image_end_token_id = meta_i32("image_end_token_id", 13);
        served_vision = std::move(sv);
    }
    cfg.vision_preprocess_limit = settings.integer("vision-preprocess-limit");
    cfg.vision = served_vision ? &*served_vision : nullptr;

    const std::string drafter_str = settings.text("drafter");
    const bool use_mtp = settings.on("mtp") && (drafter_str == "mtp");
    const bool draft_head_2stage = settings.on("draft-head-2stage");
    const bool lm_head_2stage = settings.on("lm-head-2stage");
    const int64_t mtp_draft = settings.integer("mtp-draft");
    const std::string vocab_filter_spec_raw = settings.text("mtp-vocab-filter");
    const vocab_filter::FilterSpec filter_spec = vocab_filter::parse_filter(vocab_filter_spec_raw);
    const bool is_filtered = !vocab_filter::is_all(filter_spec);

    Mistral5Model model(weights, kernels::Act::BF16, /*allow_truncated=*/false, placement, vision_weights);

    std::vector<int32_t> compact_ids;
    int64_t eu_ascii_boundary = 0;
    const bool want_draft_2s = use_mtp && model.has_mtp() && draft_head_2stage && model.lm_head().bits == 8;
    const bool want_lm_2s = lm_head_2stage && model.lm_head().bits == 8;
    if (use_mtp && model.has_mtp()) {
        if (is_filtered) {
            const int64_t max_v = std::min<int64_t>(tok.size(), model.dims().vocab);
            compact_ids = vocab_filter::filter_vocabulary(tok, filter_spec, max_v, &eu_ascii_boundary);
            if (!want_draft_2s) {
                model.make_draft_head(compact_ids);
                slog(LogLevel::Debug, "startup: MTP draft head: compact Q8 filter '%s' retained %zu / %lld tokens",
                     filter_spec.canonical.c_str(), compact_ids.size(), (long long)model.dims().vocab);
            }
        }
    }

    const KvFormat kv_format = parse_kv_format(settings.text("kv-cache"));
    const bool kv_q8 = (kv_format == KvFormat::Q8);
    const kernels::AttnPrecision attn_prec = parse_attention_precision(settings.text("attention-precision"));
    const kernels::GdpPrecision gdp_prec = parse_gdp_precision(settings.text("gdp-precision"));
    const bool use_uncensor = settings.on("uncensor");
    const std::string uncensor_spec_path =
        use_uncensor ? resolve_ablit_spec_path(weights, "mistral5-nano-uncensor") : std::string();
    const std::optional<AblitSpec> ablit_spec =
        use_uncensor ? std::optional<AblitSpec>(load_ablit_spec(uncensor_spec_path)) : std::nullopt;
    Mistral5Backend backend(model, slot_capacity, chunk, use_mtp, total_slots, total_capacity, kv_q8);
    backend.set_precision(attn_prec, gdp_prec);
    backend.set_draft_vocab_filter(filter_spec.canonical);
    if (ablit_spec) {
        backend.set_ablit(*ablit_spec);
        slog(LogLevel::Debug, "startup: uncensor on (%s, hidden=%lld, layers=%zu)", uncensor_spec_path.c_str(),
             (long long)ablit_spec->hidden, ablit_spec->attn_w.size());
    }
    slog(LogLevel::Debug, "startup: KV cache: statically pre-committed KvPagePool (%s, %s pool tokens, max %s/slot, %lld slots)",
         kv_q8 ? "q8" : "bf16",
         fmt_n(total_capacity > 0 ? total_capacity : slot_capacity * total_slots).c_str(),
         fmt_n(slot_capacity).c_str(), (long long)total_slots);

    std::string degraded;
    {
        int64_t gpu_total = 0;
        for (const auto &c : GpuMemoryTally::snapshot()) gpu_total += c.second;
        MemoryPlanInput mi;
        mi.adapt = parse_low_memory(settings.text("low-memory"));
        mi.mem_available = proc_mem_available();
        mi.gpu_bytes = (uint64_t)gpu_total;
        mi.prompt_cache = use_prompt_cache;
        mi.ram_margin = cache_opts.ram_margin;
        mi.capacity = slot_capacity;
        mi.state_bytes = [&backend](int64_t n) { return backend.state_bytes_at(n); };
        mi.slots = total_slots;
        mi.slot_bytes = backend.state_bytes_at(slot_capacity);
        const MemoryPlan plan = plan_memory(mi);
        for (const std::string &l : plan.info) slog(LogLevel::Debug, "%s", l.c_str());
        if (plan.refuse) {
            slog(LogLevel::Error, "fatal: %s", plan.refusal.c_str());
            std::fflush(nullptr);
            return kExitLowMemory;
        }
        for (const std::string &l : plan.warnings) slog(LogLevel::Warning, "startup: %s", l.c_str());
        if (plan.spares_off) cache_opts.max_spares = 0, cache_opts.prefault = false;
        if (plan.ram_tier_off) cache_opts.ram_tier = false, cache_opts.ram_margin = kLowMemoryFloor;
        cache_opts.status_note = plan.status;
        degraded = plan.status;
    }
    std::unique_ptr<PromptCache> cache;
    if (prompt_cache_ram_only) {
        cache = std::make_unique<PromptCache>("", 0, backend.state_fingerprint(), cache_opts);
        slog(LogLevel::Debug, "startup: prompt cache: RAM-only mode (zero disk I/O), margin %.0f GiB",
             (double)cache_opts.ram_margin / (1ull << 30));
    } else if (cache_gib > 0) {
        cache = std::make_unique<PromptCache>(cache_dir, (uint64_t)cache_gib << 30, backend.state_fingerprint(), cache_opts);
        const PromptCacheStats s = cache->stats();
        slog(LogLevel::Debug, "startup: prompt cache %s: %lld entries, %.1f of %lld GiB (%lld invalid dropped)",
             cache_dir.c_str(), (long long)s.entries, (double)s.bytes / (1ull << 30), (long long)cache_gib, (long long)s.invalid);
    }

    if (want_draft_2s || want_lm_2s) {
        constexpr int64_t kPcaRank = 512;
        const auto t_2s0 = std::chrono::steady_clock::now();
        const std::string cal_text = default_act_pca_calibration_text();
        uint64_t cal_hash = 14695981039346656037ULL;
        for (unsigned char c : cal_text) {
            cal_hash ^= c;
            cal_hash *= 1099511628211ULL;
        }
        char cal_tag[48];
        std::snprintf(cal_tag, sizeof(cal_tag), "act_pca_r512_v2_%016llx", (unsigned long long)cal_hash);
        uint64_t pca_h = 0, pca_fs = 0;
        int64_t pca_mt = 0;
        const std::string pca_fp = compute_weights_fingerprint(
            weights, cfg.model_id, 8, cal_tag, "exact", &pca_h, &pca_fs, &pca_mt, 8);
        const std::string pca_cache_path =
            resolve_sidecar_cache_path(weights, weights + ".pca_r512.bin", "pca_r512.bin");
        std::vector<uint16_t> e_bf16;
        const bool pca_hit = load_act_pca_cache(pca_cache_path, pca_fp, kPcaRank, model.dims().d, e_bf16);
        if (!pca_hit) {
            const std::vector<int32_t> cal_ids = tok.encode(cal_text);
            const std::vector<uint16_t> u_cal =
                backend.session().capture_calibration_hidden_states(cal_ids, use_mtp && model.has_mtp() ? 64 : 0);
            const int64_t n_cal = static_cast<int64_t>(u_cal.size()) / model.dims().d;
            e_bf16 = compute_act_pca_basis_bf16(u_cal.data(), n_cal, model.dims().d, kPcaRank);
            save_act_pca_cache(pca_cache_path, pca_fp, kPcaRank, model.dims().d, e_bf16);
            slog(LogLevel::Debug, "startup: Act-PCA basis R=%lld computed from %lld hidden states and cached to %s",
                 (long long)kPcaRank, (long long)n_cal, pca_cache_path.c_str());
        }
        if (want_draft_2s) {
            model.make_draft_head_2s(e_bf16, kPcaRank, compact_ids, /*M_cand=*/512, /*cap=*/1024, /*threads=*/16);
            const double dur_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_2s0).count();
            slog(LogLevel::Info,
                 "startup: MTP draft head: two-stage Act-PCA (R=%lld, M=512, exact Q8 gather) filter '%s' "
                 "retained %lld / %lld tokens (%.1f%%), %.1f MB, %s in %.2f s",
                 (long long)kPcaRank, filter_spec.canonical.c_str(), (long long)model.draft_head_2s().V,
                 (long long)model.dims().vocab, 100.0 * (double)model.draft_head_2s().V / (double)model.dims().vocab,
                 (double)model.draft_head_2s_bytes() / 1e6, pca_hit ? "cache-hit" : "calibrated", dur_s);
        }
        if (want_lm_2s) {
            const auto t_lm0 = std::chrono::steady_clock::now();
            model.make_lm_head_2s(e_bf16, kPcaRank, /*M_cand=*/1536, /*cap=*/2048, /*threads=*/16);
            const double lm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_lm0).count();
            slog(LogLevel::Info,
                 "startup: verify LM head: two-stage Act-PCA (R=%lld, M=1536, exact Q8 gather) %.1f MB, built in %.2f s",
                 (long long)kPcaRank, (double)model.lm_head_2s_bytes() / 1e6, lm_s);
        }
    }

    const std::string calib_vocab_key =
        vocab_filter::cache_key(filter_spec, compact_ids) +
        (model.has_draft_head_2s() ? "+2s_r512_m512" : "") +
        (model.has_lm_head_2s() ? "+lm2s_m1536" : "") +
        (kv_q8 ? "+kvq8" : "") +
        (use_uncensor ? "+uncensor" : "") +
        "+mistral5_solo16_batch16";

    const int draft_head_bits = (model.draft_head().bits > 0) ? model.draft_head().bits : model.lm_head().bits;
    const MtpCalibResult calib = calibrate_mtp_profile(
        settings, cfg, backend, tok, weights, draft_head_bits, model.dims().vocab, model.has_lm_head_2s(),
        calib_vocab_key, "exact", 8, total_slots, use_mtp && model.has_mtp());
    const MtpHardwareProfile &hw_prof = calib.hw;
    const float eff_alpha = calib.alpha, eff_beta = calib.beta, eff_bias = calib.bias;

    const std::string capture_dir = settings.text("capture-dir");
    ThinkWatch::Policy nudge_policy;
    nudge_policy.rate = settings.number("think-nudge-rate");
    nudge_policy.min_tokens = settings.integer("think-nudge-min-tokens");
    const std::string nudge_wording = settings.text("think-nudge-wording");
    think_nudge1_text(nudge_wording);

    Engine::Options eng_opts;
    eng_opts.mtp_hw_profile = hw_prof;
    eng_opts.mtp_alpha = eff_alpha;
    eng_opts.mtp_beta = eff_beta;
    eng_opts.mtp_bias = eff_bias;
    if (drafter_str == "dflash2") {
        FAF_FAIL("faf-server: DFlash2 is currently wired for Qwen4-MoE (qwen4moe) and Qwen4-Exp (qwen4exp)");
    } else if (drafter_str == "off" || !use_mtp) {
        eng_opts.drafter = Engine::Options::DrafterKind::Off;
    } else {
        eng_opts.drafter = Engine::Options::DrafterKind::Mtp;
    }
    eng_opts.mtp_margin = (float)settings.number("mtp-margin");
    eng_opts.mtp_draft = mtp_draft;
    eng_opts.suffix_draft = settings.on("suffix-draft");
    eng_opts.suffix_draft_max = settings.integer("suffix-draft-max");
    eng_opts.suffix_min_match = (int)settings.integer("suffix-min-match");
    eng_opts.mtp_escalating_margin = settings.on("mtp-escalating-margin");
    eng_opts.mtp_margin_slope = (float)settings.number("mtp-margin-slope");
    eng_opts.set_mtp_gate_rule(settings.text("mtp-gate-rule"));
    eng_opts.set_sampled_gate(settings.text("sampled-gate"));
    eng_opts.set_mtp_lut_mode(settings.text("mtp-lut-mode"));
    eng_opts.set_mtp_speculative(settings.text("mtp-speculative"));
    eng_opts.mtp_lut_step_penalty = (float)settings.number("mtp-lut-step-penalty");
    eng_opts.mtp_ema_decay = (float)settings.number("mtp-ema-decay");
    eng_opts.think_nudge = settings.on("think-nudge");
    eng_opts.think_nudge_policy = nudge_policy;
    eng_opts.think_nudge_wording = nudge_wording;
    eng_opts.think_end_guard = settings.on("think-end-guard");
    eng_opts.text_end_guard = settings.on("text-end-guard");
    eng_opts.literal_tags = false;
    eng_opts.think_close_on_call = false;  // Mistral 5 can rehearse [TOOL_CALLS] inside [THINK] before closing [/THINK]
    eng_opts.shared_chunk = chunk_shared;
    eng_opts.prefill_yield_batches = settings.integer("prefill-yield");
    eng_opts.cache = cache.get();
    eng_opts.degraded = degraded;
    if (!capture_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(capture_dir, ec);
        FAF_CHECK(!ec, "--capture-dir ", capture_dir, ": ", ec.message());
        eng_opts.capture_dir = capture_dir;
        slog(LogLevel::Info, "startup: capturing every request's tokens and MTP steps to %s", capture_dir.c_str());
    }

    std::atomic<bool> gpu_fatal{false};
    HttpServer *server_ptr = nullptr;
    eng_opts.on_fatal = [&](const std::string &) {
        gpu_fatal = true;
        if (server_ptr) server_ptr->stop();
    };
    Engine engine(backend, tok, eng_opts);
    HttpServer server(engine, tok, cfg);
    const int port = server.bind();
    server_ptr = &server;
    g_server = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    const double gib = (double)(1ull << 30);
    const auto &meta = model.weights().file().meta();
    const std::string pack = meta.count("pack") ? meta.at("pack") : "near-native";
    slog(LogLevel::Info, "startup: model %s: mistral5 (%s), %lld blocks, %.1f GiB loaded in %.1f s (%s)",
         cfg.model_id.c_str(), pack.c_str(), (long long)model.dims().n_blocks,
         (double)model.weights().data_bytes() / gib, model.weights().load_seconds(), weights.c_str());
    slog(LogLevel::Info, "startup: features: mtp %s, draft-2s %s, lm-2s %s, suffix-draft %s, thinking %s, vision %s%s",
         (use_mtp && model.has_mtp()) ? "on" : "off", model.has_draft_head_2s() ? "on" : "off",
         model.has_lm_head_2s() ? "on" : "off", eng_opts.suffix_draft ? "on" : "off",
         cfg.thinking_default ? "on" : "off", model.has_vision() ? "on" : "off",
         ablit_spec ? ", uncensor on" : "");
    slog(LogLevel::Info, "startup: serving %s on %s:%d", cfg.model_id.c_str(), cfg.host.c_str(), port);
    server.serve();
    g_server = nullptr;
    if (gpu_fatal) {
        cache.reset();
        std::fflush(nullptr);
        std::_Exit(kExitGpuFatal);
    }
    slog(LogLevel::Info, "stopped");
    return 0;
}

int run(int argc, char **argv) {
    ServerSettings settings(faf_server_options(models_dir()));
    settings.load(std::vector<std::string>(argv + 1, argv + argc));
    if (settings.help()) {
        std::fputs(settings.usage("faf-server").c_str(), stdout);
        return 0;
    }
    if (settings.print_config()) {
        std::fputs(settings.render().c_str(), stdout);
        return 0;
    }
    // First: every line below is filtered and formatted by them.
    set_log_level(parse_log_level(settings.text("log-level")));
    set_log_format(parse_log_format(settings.text("log-format")));
    run_system_preflight_checks();
    std::string cfg_list;
    for (const std::string &p : settings.config_paths()) {
        if (!cfg_list.empty()) cfg_list += ", ";
        cfg_list += p;
    }
    slog(LogLevel::Info, "startup: config file(s) %s",
         cfg_list.empty() ? "none (defaults and flags only)" : cfg_list.c_str());
    // The settings that differ from their defaults (info); every one with its source at debug. A secret's value
    // (config_option_secret: the API key) prints as *** - logs travel (journal, json to an aggregator).
    for (const ConfigOption &o : settings.options()) {
        if (!o.alias_for.empty()) continue;  // the canonical option carries the value
        const ConfigSetting &s = settings.setting(o.name);
        const bool overridden = s.source != "default" && s.value != o.default_value;
        const bool masked = config_option_secret(o.name) && s.value != "off";
        if (overridden || log_enabled(LogLevel::Debug))
            slog(overridden ? LogLevel::Info : LogLevel::Debug, "startup: config %s = %s (%s)", o.name.c_str(),
                 masked ? "***" : s.value.c_str(), s.source.c_str());
    }
    const std::string weights = settings.text("weights"), ngram = settings.text("ngram");
    const std::string tokenizer = settings.text("tokenizer");
    const std::string arch = FafFile(weights).meta("arch");
    if (arch == "mistral5")
        return run_mistral5(settings, weights, tokenizer);
    if (arch == "qwen4moe")
        return run_with_arch<Qwen4MoeModel, Qwen4MoeBackend, Qwen4MoeSession::kGroupedMinTokens>(
            settings, weights, ngram, tokenizer);
    return run_with_arch<Qwen4ExpModel, Qwen4ExpBackend, Qwen4ExpSession::kGroupedMinTokens>(
        settings, weights, ngram, tokenizer);
}

}  // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        slog(LogLevel::Error, "fatal: %s", e.what());
        return 1;
    }
}
