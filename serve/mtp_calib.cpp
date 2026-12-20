#include "serve/mtp_calib.hpp"
#include "formats/faf.hpp"
#include "serve/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace faf {

float compute_median(std::vector<float> values) {
    if (values.empty()) return 0.0f;
    std::sort(values.begin(), values.end());
    size_t n = values.size();
    if (n % 2 == 1) return values[n / 2];
    return 0.5f * (values[n / 2 - 1] + values[n / 2]);
}

std::string compute_weights_fingerprint(
    const std::string& weights_path,
    const std::string& model_id,
    int draft_head_bits,
    const std::string& mtp_vocab_filter,
    const std::string& gdn_precision,
    uint64_t* out_strix_hash,
    uint64_t* out_file_size,
    int64_t* out_mtime,
    int grouped_min_tokens
) {
    struct stat st;
    uint64_t file_size = 0;
    int64_t mtime_ns = 0;
    uint64_t header_index_hash = 0;

    if (::stat(weights_path.c_str(), &st) == 0) {
        file_size = static_cast<uint64_t>(st.st_size);
        mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
    }

    int fd = ::open(weights_path.c_str(), O_RDONLY);
    if (fd >= 0) {
        uint8_t hdr[128];
        ssize_t rd = ::read(fd, hdr, sizeof(hdr));
        if (rd == 128 && (std::memcmp(hdr, "FASTASFK", 8) == 0 || std::memcmp(hdr, "STRIXWT\0", 8) == 0)) {
            std::memcpy(&header_index_hash, hdr + 48, sizeof(uint64_t));
        }
        ::close(fd);
    }

    if (out_strix_hash) *out_strix_hash = header_index_hash;
    if (out_file_size) *out_file_size = file_size;
    if (out_mtime) *out_mtime = mtime_ns;

    std::ostringstream ss;
    ss << model_id << "|"
       << weights_path << "|"
       << "0x" << std::hex << header_index_hash << "|" << std::dec
       << file_size << "|"
       << mtime_ns << "|"
       << "q" << draft_head_bits << "|"
       << mtp_vocab_filter << "|"
       << gdn_precision << "|"
       << "grp" << grouped_min_tokens;

    std::string desc = ss.str();
    uint64_t h1 = faf_hash64(desc.data(), desc.size());
    std::string desc_rev = desc;
    std::reverse(desc_rev.begin(), desc_rev.end());
    uint64_t h2 = faf_hash64(desc_rev.data(), desc_rev.size());

    std::ostringstream out;
    out << std::hex << std::setfill('0')
        << std::setw(16) << h1
        << std::setw(16) << h2;
    return out.str();
}

std::optional<MtpCalibratedProfile> load_cached_profile(
    const std::string& cache_file,
    const std::string& fingerprint
) {
    std::ifstream f(cache_file);
    if (!f.is_open()) return std::nullopt;

    std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    try {
        json::Value root = json::Value::parse(content);
        if (!root.is_object()) return std::nullopt;

        const json::Value *profiles = root.find("profiles");
        if (!profiles || !profiles->is_object()) return std::nullopt;

        const json::Value *prof = profiles->find(fingerprint);
        if (!prof || !prof->is_object()) return std::nullopt;

        MtpCalibratedProfile res;
        res.fingerprint = fingerprint;

        const json::Value *hw = prof->find("hardware_latencies");
        if (!hw || !hw->is_object()) return std::nullopt;

        const json::Value *v_draft = hw->find("draft_step_ms");
        if (v_draft) res.hw.draft_step_ms = static_cast<float>(v_draft->as_double("draft_step_ms"));

        const json::Value *v_draft_b = hw->find("draft_batch_step_ms");
        if (v_draft_b) res.hw.draft_batch_step_ms = static_cast<float>(v_draft_b->as_double("draft_batch_step_ms"));
        else res.hw.draft_batch_step_ms = res.hw.draft_step_ms;

        const json::Value *v_base = hw->find("verify_base_ms");
        if (v_base) res.hw.verify_base_ms = static_cast<float>(v_base->as_double("verify_base_ms"));

        const json::Value *v_step = hw->find("verify_step_ms");
        if (v_step) res.hw.verify_step_ms = static_cast<float>(v_step->as_double("verify_step_ms"));

        const json::Value *grid = hw->find("verify_ms_grid");
        if (grid && grid->is_array()) {
            res.hw.verify_latencies.clear();
            for (const auto &item : grid->as_array("verify_ms_grid")) {
                res.hw.verify_latencies.push_back(static_cast<float>(item.as_double("grid_item")));
            }
        }
        if (res.hw.verify_latencies.size() < 25) return std::nullopt;

        const json::Value *solo_grid = hw->find("solo_verify_ms_grid");
        if (solo_grid && solo_grid->is_array()) {
            res.hw.solo_verify_latencies.clear();
            for (const auto &item : solo_grid->as_array("solo_verify_ms_grid")) {
                res.hw.solo_verify_latencies.push_back(static_cast<float>(item.as_double("grid_item")));
            }
        }
        // The fingerprint's "+solo16" segment is what invalidates older grids; this is only the indexing floor
        // (get_verify_cost reads [1] and [4], the startup log prints 1 and 4). A 9-point grid still extrapolates
        // correctly, so do not reject it here.
        if (res.hw.solo_verify_latencies.size() < 9) return std::nullopt;

        const json::Value *acc = prof->find("acceptance_model");
        if (acc && acc->is_object()) {
            const json::Value *v_alpha = acc->find("alpha");
            if (v_alpha) res.acceptance.alpha = static_cast<float>(v_alpha->as_double("alpha"));

            const json::Value *v_beta = acc->find("beta");
            if (v_beta) res.acceptance.beta = static_cast<float>(v_beta->as_double("beta"));

            const json::Value *v_bias = acc->find("bias");
            if (v_bias) res.acceptance.bias = static_cast<float>(v_bias->as_double("bias"));

            const json::Value *v_cnt = acc->find("triplets_count");
            if (v_cnt) res.acceptance.sample_count = static_cast<int>(v_cnt->as_int("triplets_count"));
        }

        const json::Value *meta = prof->find("metadata");
        if (meta && meta->is_object()) {
            const json::Value *v_bits = meta->find("draft_head_bits");
            if (v_bits) {
                res.draft_head_bits = static_cast<int>(v_bits->as_int("draft_head_bits"));
            } else {
                const json::Value *v_q4 = meta->find("draft_head_q4");
                if (v_q4) {
                    res.draft_head_bits = v_q4->as_bool("draft_head_q4") ? 4 : 8;
                }
            }
            const json::Value *v_grp = meta->find("grouped_min_tokens");
            if (v_grp) {
                res.grouped_min_tokens = static_cast<int>(v_grp->as_int("grouped_min_tokens"));
            }
        }

        return res;
    } catch (...) {
        return std::nullopt;
    }
}

bool save_cached_profile(
    const std::string& cache_file,
    const MtpCalibratedProfile& profile
) {
    json::Value root = json::Value::object();
    std::ifstream in(cache_file);
    if (in.is_open()) {
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        try {
            root = json::Value::parse(text);
        } catch (...) {
            root = json::Value::object();
        }
        in.close();
    }

    if (!root.is_object()) root = json::Value::object();
    const json::Value *existing_profiles = root.find("profiles");
    json::Value profiles = (existing_profiles && existing_profiles->is_object()) ? *existing_profiles : json::Value::object();

    json::Value p = json::Value::object();
    json::Value meta = json::Value::object();
    meta.set("model_id", json::Value::string(profile.model_id));
    meta.set("weights_file", json::Value::string(profile.weights_path));
    meta.set("weights_strix_hash", json::Value::integer(profile.weights_strix_hash));
    meta.set("weights_size", json::Value::integer(profile.weights_size));
    meta.set("weights_mtime", json::Value::integer(profile.weights_mtime));
    meta.set("draft_head_bits", json::Value::integer(profile.draft_head_bits));
    meta.set("mtp_vocab_filter", json::Value::string(profile.mtp_vocab_filter));
    meta.set("gdn_precision", json::Value::string(profile.gdn_precision));
    meta.set("grouped_min_tokens", json::Value::integer(profile.grouped_min_tokens));
    p.set("metadata", meta);

    json::Value hw = json::Value::object();
    hw.set("draft_step_ms", json::Value::number(profile.hw.draft_step_ms));
    hw.set("draft_batch_step_ms", json::Value::number(profile.hw.draft_batch_step_ms));
    hw.set("verify_base_ms", json::Value::number(profile.hw.verify_base_ms));
    hw.set("verify_step_ms", json::Value::number(profile.hw.verify_step_ms));
    json::Value grid = json::Value::array();
    for (float v : profile.hw.verify_latencies) {
        grid.push(json::Value::number(v));
    }
    hw.set("verify_ms_grid", grid);

    json::Value solo_grid = json::Value::array();
    for (float v : profile.hw.solo_verify_latencies) {
        solo_grid.push(json::Value::number(v));
    }
    hw.set("solo_verify_ms_grid", solo_grid);
    p.set("hardware_latencies", hw);

    json::Value acc = json::Value::object();
    acc.set("alpha", json::Value::number(profile.acceptance.alpha));
    acc.set("beta", json::Value::number(profile.acceptance.beta));
    acc.set("bias", json::Value::number(profile.acceptance.bias));
    acc.set("triplets_count", json::Value::integer(profile.acceptance.sample_count));
    p.set("acceptance_model", acc);

    profiles.set(profile.fingerprint, p);
    root.set("profiles", profiles);
    root.set("version", json::Value::integer(2));

    std::ofstream out(cache_file);
    if (!out.is_open()) return false;
    out << root.dump();
    return true;
}

OnlineMtpLut::OnlineMtpLut(PriorMode mode) : prior_mode_(mode) {
    reset();
}

void OnlineMtpLut::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    static constexpr float kRegimeScale[kRegimes] = {1.0f, 0.92f, 0.85f, 0.80f};
    const float prior_trials = (prior_mode_ == PriorMode::Leviathan) ? kLeviathanPriorTrials : kPriorTrials;
    for (int r = 0; r < kRegimes; ++r) {
        for (int k = 0; k < kMaxK; ++k) {
            const float step_decay = std::pow(0.95f, static_cast<float>(k));
            for (int b = 0; b < kBins; ++b) {
                const float bin_mid = (static_cast<float>(b) + 0.5f) / static_cast<float>(kBins);
                const float p0 = (prior_mode_ == PriorMode::Leviathan)
                    ? std::clamp((0.30f + 0.65f * bin_mid) * step_decay, 0.15f, 0.98f)
                    : std::clamp(bin_mid * step_decay * kRegimeScale[r], 0.05f, 0.98f);
                cells_[r][k][b].hits = prior_trials * p0;
                cells_[r][k][b].trials = prior_trials;
                // No seen mass: expected_option_value falls back to the optimistic estimate until the step has
                // kMinSeen of real observations. A pre-seeded uniform distribution made the fallback unreachable
                // and priced every unseen step as if 8/16 bins had already rejected it.
                seen_bins_[r][k][b] = 0.0f;
            }
            recompute_pava_locked(r, k);
        }
    }
    updates_total_ = 0;
}

int OnlineMtpLut::regime_for_temp(double temp) {
    if (temp <= 1e-6) return 0;
    if (temp <= 0.4) return 1;
    if (temp <= 0.8) return 2;
    return 3;
}

int OnlineMtpLut::bin_for_prob(float p_top1) {
    const float u = std::clamp(p_top1, 0.0f, 0.999999f);
    return std::clamp(static_cast<int>(u * static_cast<float>(kBins)), 0, kBins - 1);
}

int OnlineMtpLut::bin_for_delta_logits(float delta_logits) {
    const float clamped = std::clamp(delta_logits, 0.0f, 20.0f);
    const float sig = 1.0f / (1.0f + std::exp(-clamped));
    const float u = std::clamp((sig - 0.5f) * 2.0f, 0.0f, 0.999999f);
    return std::clamp(static_cast<int>(u * static_cast<float>(kBins)), 0, kBins - 1);
}

void OnlineMtpLut::recompute_pava_locked(int regime, int step) {
    float blk_hits[kBins];
    float blk_trials[kBins];
    int blk_len[kBins];
    int n_blk = 0;

    for (int b = 0; b < kBins; ++b) {
        blk_hits[n_blk] = cells_[regime][step][b].hits;
        blk_trials[n_blk] = std::max(1e-6f, cells_[regime][step][b].trials);
        blk_len[n_blk] = 1;
        ++n_blk;

        while (n_blk >= 2) {
            const float prev_h = blk_hits[n_blk - 2];
            const float prev_t = blk_trials[n_blk - 2];
            const float curr_h = blk_hits[n_blk - 1];
            const float curr_t = blk_trials[n_blk - 1];
            if (prev_h * curr_t <= curr_h * prev_t) break;
            blk_hits[n_blk - 2] += curr_h;
            blk_trials[n_blk - 2] += curr_t;
            blk_len[n_blk - 2] += blk_len[n_blk - 1];
            --n_blk;
        }
    }

    int idx = 0;
    for (int i = 0; i < n_blk; ++i) {
        const float p = std::clamp(blk_hits[i] / blk_trials[i], kProbMin, kProbMax);
        for (int j = 0; j < blk_len[i]; ++j) {
            prob_mono_[regime][step][idx++] = p;
        }
    }
}

float OnlineMtpLut::cond_prob(int regime, int64_t step, int bin) const {
    const int r = std::clamp(regime, 0, kRegimes - 1);
    const int k = static_cast<int>(std::clamp<int64_t>(step, 0, kMaxK - 1));
    const int b = std::clamp(bin, 0, kBins - 1);
    std::lock_guard<std::mutex> lock(mu_);
    return prob_mono_[r][k][b];
}

void OnlineMtpLut::observe_seen(int regime, int64_t step, int bin) {
    const int r = std::clamp(regime, 0, kRegimes - 1);
    const int k = static_cast<int>(std::clamp<int64_t>(step, 0, kMaxK - 1));
    const int b = std::clamp(bin, 0, kBins - 1);
    std::lock_guard<std::mutex> lock(mu_);
    for (int i = 0; i < kBins; ++i) {
        seen_bins_[r][k][i] *= kSeenGamma;
    }
    seen_bins_[r][k][b] += 1.0f;
}

float OnlineMtpLut::expected_option_value(int regime, int64_t step, float p_cum, float tau_global,
                                          float delta_verify, float rollback_ms) const {
    const int r = std::clamp(regime, 0, kRegimes - 1);
    const int k = static_cast<int>(std::clamp<int64_t>(step, 0, kMaxK - 1));
    std::lock_guard<std::mutex> lock(mu_);
    float total = 0.0f;
    float ev_sum = 0.0f;
    for (int b = 0; b < kBins; ++b) {
        const float w = seen_bins_[r][k][b];
        total += w;
        const float pb = prob_mono_[r][k][b];
        // Marginal rollback cost for rejecting at step k is p_cum * (1 - pb) * rollback_ms;
        // telescoping sum over k=0..d-1 equals (1 - P_accept_all(d)) * rollback_ms. Dropped bins clamp to 0.
        ev_sum += w * std::max(0.0f, p_cum * tau_global * pb - delta_verify - p_cum * (1.0f - pb) * rollback_ms);
    }
    return (total >= kMinSeen) ? (ev_sum / total) : std::max(0.0f, p_cum * tau_global - delta_verify);
}

void OnlineMtpLut::update(int regime, const DraftObs* obs, size_t count, int accepted, bool ended_or_cut) {
    if (!obs || count == 0) return;
    const int r = std::clamp(regime, 0, kRegimes - 1);
    const int n = static_cast<int>(count);
    const int a = std::clamp(accepted, 0, n);

    bool dirty[kMaxK]{};
    std::lock_guard<std::mutex> lock(mu_);

    for (int i = 0; i < a; ++i) {
        const int k = std::clamp(obs[i].step, 0, kMaxK - 1);
        const int b = std::clamp(obs[i].bin, 0, kBins - 1);
        Cell &c = cells_[r][k][b];
        c.hits = kGamma * c.hits + 1.0f;
        c.trials = kGamma * c.trials + 1.0f;
        dirty[k] = true;
    }

    // Only mark step `a` rejected when verification actually tested and rejected it (not stop/length/budget cut).
    // Strictly skip censored steps k > a.
    if (!ended_or_cut && a < n) {
        const int k = std::clamp(obs[a].step, 0, kMaxK - 1);
        const int b = std::clamp(obs[a].bin, 0, kBins - 1);
        Cell &c = cells_[r][k][b];
        c.hits = kGamma * c.hits;
        c.trials = kGamma * c.trials + 1.0f;
        dirty[k] = true;
    }

    for (int k = 0; k < kMaxK; ++k) {
        if (dirty[k]) recompute_pava_locked(r, k);
    }
    ++updates_total_;
}

uint64_t OnlineMtpLut::updates_total() const {
    std::lock_guard<std::mutex> lock(mu_);
    return updates_total_;
}

OnlineMtpLut::Cell OnlineMtpLut::cell(int regime, int step, int bin) const {
    const int r = std::clamp(regime, 0, kRegimes - 1);
    const int k = std::clamp(step, 0, kMaxK - 1);
    const int b = std::clamp(bin, 0, kBins - 1);
    std::lock_guard<std::mutex> lock(mu_);
    return cells_[r][k][b];
}

OnlineDraftTempTuner::OnlineDraftTempTuner() {
    reset();
}

void OnlineDraftTempTuner::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto &row : buckets_) {
        for (auto &b : row) b = Bucket{};
    }
    updates_total_ = 0;
}

int OnlineDraftTempTuner::step_group_for(int64_t step) {
    if (step <= 0) return 0;
    if (step == 1) return 1;
    return 2;
}

int OnlineDraftTempTuner::max_scales_for(int regime, int step_group) {
    // Allow T_draft > T (scale 1.15) ONLY at step 0 of high-T decoding (T > 0.8), where a slightly
    // hotter start broadens q over multi-way forks without exploding downstream variance.
    return (regime >= 3 && step_group == 0) ? kScales : (kScales - 1);
}

float OnlineDraftTempTuner::default_scale_for_temp(double temp) {
    return static_cast<float>(std::clamp(1.15 - 0.45 * temp, 0.55, 1.0));
}

float OnlineDraftTempTuner::scale_for(double temp, int64_t step) const {
    const int r = OnlineMtpLut::regime_for_temp(temp);
    const int sg = step_group_for(step);
    const int n_scales = max_scales_for(r, sg);
    std::lock_guard<std::mutex> lock(mu_);
    const Bucket &b = buckets_[r][sg];
    if (b.obs < kWarmupObs || b.active_idx < 0 || b.active_idx >= n_scales) {
        return default_scale_for_temp(temp);
    }
    return kScaleGrid[b.active_idx];
}

void OnlineDraftTempTuner::update(int regime, int64_t step, const float overlaps[kScales]) {
    if (!overlaps) return;
    const int r = std::clamp(regime, 0, kRegimes - 1);
    const int sg = step_group_for(step);
    const int n_scales = max_scales_for(r, sg);
    std::lock_guard<std::mutex> lock(mu_);
    Bucket &b = buckets_[r][sg];
    if (b.obs < kWarmupObs) {
        const float n1 = static_cast<float>(b.obs + 1);
        for (int s = 0; s < kScales; ++s) {
            b.ema[s] += (overlaps[s] - b.ema[s]) / n1;
        }
        ++b.obs;
        if (b.obs == kWarmupObs) {
            int best = 0;
            for (int s = 1; s < n_scales; ++s) {
                if (b.ema[s] > b.ema[best]) best = s;
            }
            b.active_idx = best;
        }
    } else {
        for (int s = 0; s < kScales; ++s) {
            b.ema[s] = (1.0f - kEmaAlpha) * b.ema[s] + kEmaAlpha * overlaps[s];
        }
        ++b.obs;
        int best = 0;
        for (int s = 1; s < n_scales; ++s) {
            if (b.ema[s] > b.ema[best]) best = s;
        }
        if (b.active_idx < 0 || b.active_idx >= n_scales) {
            b.active_idx = best;
        } else if (best != b.active_idx && b.ema[best] > b.ema[b.active_idx] + kHysteresis) {
            b.active_idx = best;
        }
    }
    ++updates_total_;
}

uint64_t OnlineDraftTempTuner::updates_total() const {
    std::lock_guard<std::mutex> lock(mu_);
    return updates_total_;
}

int OnlineDraftTempTuner::active_scale_idx(int regime, int step_group) const {
    const int r = std::clamp(regime, 0, kRegimes - 1);
    const int sg = std::clamp(step_group, 0, kStepGroups - 1);
    std::lock_guard<std::mutex> lock(mu_);
    return buckets_[r][sg].active_idx;
}

int OnlineDraftTempTuner::obs_count(int regime, int step_group) const {
    const int r = std::clamp(regime, 0, kRegimes - 1);
    const int sg = std::clamp(step_group, 0, kStepGroups - 1);
    std::lock_guard<std::mutex> lock(mu_);
    return buckets_[r][sg].obs;
}

float OnlineDraftTempTuner::ema_overlap(int regime, int step_group, int scale_idx) const {
    const int r = std::clamp(regime, 0, kRegimes - 1);
    const int sg = std::clamp(step_group, 0, kStepGroups - 1);
    const int s = std::clamp(scale_idx, 0, kScales - 1);
    std::lock_guard<std::mutex> lock(mu_);
    return buckets_[r][sg].ema[s];
}

} // namespace faf
