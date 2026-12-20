#pragma once

#include "serve/openai.hpp"
#include "serve/vision_request.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace faf::api_json {

[[noreturn]] inline void bad_req(const std::string &param, const std::string &msg, const std::string &code = {}) {
    throw ApiError(400, msg, param, "invalid_request_error", code);
}

inline const json::Value *find_field(const json::Value &o, const char *name) {
    const json::Value *v = o.is_object() ? o.find(name) : nullptr;
    return v && !v->is_null() ? v : nullptr;
}

inline bool get_bool(const json::Value &v, const char *name) {
    if (!v.is_bool()) bad_req(name, std::string("'") + name + "' must be a boolean, got " + json::type_name(v.type()));
    return v.as_bool(name);
}

inline double get_number(const json::Value &v, const char *name) {
    if (!v.is_number()) bad_req(name, std::string("'") + name + "' must be a number, got " + json::type_name(v.type()));
    return v.as_double(name);
}

inline int64_t get_int(const json::Value &v, const char *name) {
    if (v.is_number() && !v.is_int()) {
        const double d = v.as_double(name);
        if (d == std::floor(d) && std::fabs(d) < 9e15) return (int64_t)d;
    }
    if (!v.is_int()) bad_req(name, std::string("'") + name + "' must be an integer, got " + json::type_name(v.type()));
    try {
        return v.as_int(name);
    } catch (const Error &) {
        bad_req(name, std::string("'") + name + "' is out of range");
    }
}

inline const std::string &get_string(const json::Value &v, const std::string &path) {
    if (!v.is_string()) bad_req(path, "'" + path + "' must be a string, got " + json::type_name(v.type()));
    return v.as_string(path);
}

inline std::string random_id(const char *prefix) {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    static const char *kAlnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string s = prefix;
    for (int k = 0; k < 24; ++k) s += kAlnum[rng() % 62];
    return s;
}

inline void parse_stop_strings(const json::Value &body, std::vector<std::string> &out) {
    const json::Value *v = find_field(body, "stop");
    if (!v) return;
    if (v->is_string()) out.push_back(v->as_string("stop"));
    else if (v->is_array())
        for (const json::Value &s : v->as_array("stop")) out.push_back(get_string(s, "stop"));
    else bad_req("stop", "'stop' must be a string or an array of strings");
    if (out.size() > 16) bad_req("stop", "at most 16 stop strings");
    for (const std::string &s : out)
        if (s.empty()) bad_req("stop", "stop strings must be non-empty");
}

inline std::shared_ptr<LogitBias> parse_logit_bias(const json::Value &body,
                                                   std::vector<std::string> *sampling_asked = nullptr) {
    const json::Value *v = find_field(body, "logit_bias");
    if (!v) return {};
    if (!v->is_object()) bad_req("logit_bias", "'logit_bias' must be an object mapping token ids to biases");
    std::vector<std::pair<int32_t, float>> entries;
    for (const auto &[key, value] : v->as_object("logit_bias")) {
        const bool digits = !key.empty() && key.size() <= 9 &&
                            std::all_of(key.begin(), key.end(), [](char c) { return c >= '0' && c <= '9'; }) &&
                            (key.size() == 1 || key[0] != '0');
        if (!digits)
            bad_req("logit_bias", "'logit_bias' keys must be token ids in decimal (\"1234\"), got \"" +
                                      key.substr(0, 32) + (key.size() > 32 ? "..." : "") + "\"");
        const double b = get_number(value, "logit_bias");
        if (!(std::isfinite(b) && b >= -LogitBias::kMax && b <= LogitBias::kMax))
            bad_req("logit_bias", "'logit_bias' of token " + key + " must be in [-100, 100]");
        if (b != 0) entries.push_back({(int32_t)std::stol(key), (float)b});
    }
    std::sort(entries.begin(), entries.end());
    auto bias = std::make_shared<LogitBias>();
    for (const auto &[id, b] : entries) bias->id.push_back(id), bias->v.push_back(b);
    if (sampling_asked) sampling_asked->push_back("logit_bias");
    return bias->empty() ? std::shared_ptr<LogitBias>{} : bias;
}

inline void parse_sampling_params(const json::Value &body, SamplingParams &s, bool *seeded = nullptr,
                                  std::vector<std::string> *sampling_asked = nullptr) {
    const auto asked = [&](const char *k) {
        if (sampling_asked) sampling_asked->push_back(k);
    };
    if (const json::Value *v = find_field(body, "temperature")) {
        s.temperature = get_number(*v, "temperature");
        asked("temperature");
        if (!(s.temperature >= 0 && s.temperature <= 2)) bad_req("temperature", "'temperature' must be in [0, 2]");
    }
    if (const json::Value *v = find_field(body, "top_p")) {
        s.top_p = get_number(*v, "top_p");
        asked("top_p");
        if (!(s.top_p > 0 && s.top_p <= 1)) bad_req("top_p", "'top_p' must be in (0, 1]");
    }
    if (const json::Value *v = find_field(body, "top_k")) {
        s.top_k = get_int(*v, "top_k");
        asked("top_k");
        if (s.top_k < 0) bad_req("top_k", "'top_k' must be >= 0 (0 = off)");
    }
    if (const json::Value *v = find_field(body, "seed")) {
        s.seed = (uint64_t)get_int(*v, "seed");
        if (seeded) *seeded = true;
        asked("seed");
    }
    if (const json::Value *v = find_field(body, "min_p")) {
        s.min_p = get_number(*v, "min_p");
        asked("min_p");
        if (!(std::isfinite(s.min_p) && s.min_p >= 0.0 && s.min_p <= 1.0))
            bad_req("min_p", "'min_p' must be in [0, 1]");
    }
    if (const json::Value *v = find_field(body, "presence_penalty")) {
        s.presence_penalty = get_number(*v, "presence_penalty");
        asked("presence_penalty");
        if (!(std::isfinite(s.presence_penalty) && s.presence_penalty >= -2.0 && s.presence_penalty <= 2.0))
            bad_req("presence_penalty", "'presence_penalty' must be in [-2, 2]");
    }
    if (const json::Value *v = find_field(body, "frequency_penalty")) {
        s.frequency_penalty = get_number(*v, "frequency_penalty");
        asked("frequency_penalty");
        if (!(std::isfinite(s.frequency_penalty) && s.frequency_penalty >= -2.0 && s.frequency_penalty <= 2.0))
            bad_req("frequency_penalty", "'frequency_penalty' must be in [-2, 2]");
    }
    if (const json::Value *v = find_field(body, "repetition_penalty")) {
        s.repetition_penalty = get_number(*v, "repetition_penalty");
        asked("repetition_penalty");
        if (!(std::isfinite(s.repetition_penalty) && s.repetition_penalty > 0.0 && s.repetition_penalty <= 2.0))
            bad_req("repetition_penalty", "'repetition_penalty' must be in (0, 2]");
    }
}

inline vision::ParsedImage extract_image_data_url(const json::Value &part, const std::string &path,
                                                  const char *missing_msg) {
    const json::Value *iu = part.find("image_url"), *im = part.find("image");
    std::string url;
    if (im && im->is_string()) url = im->as_string(path + ".image");
    else if (iu && iu->is_object() && iu->find("url") && iu->find("url")->is_string())
        url = iu->find("url")->as_string(path + ".image_url.url");
    else if (iu && iu->is_string())
        url = iu->as_string(path + ".image_url");
    else
        bad_req(path, missing_msg);
    try {
        return vision::parse_data_url(url, path);
    } catch (const Error &e) {
        bad_req(path, e.what());
    }
}

}  // namespace faf::api_json
