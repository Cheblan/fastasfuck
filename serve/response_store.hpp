#pragma once

#include "serve/json.hpp"

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix {

// One session image's bytes as the client sent them (PNG / JPEG, already compressed). A continuation's prompt
// carries the stored turn's expanded image_pad runs in its tokens; these bytes are what re-attach the real
// pixels when a cold prefill (slot evicted) reaches those rows - the vision path's contract with the engine
// (serve/vision_request.hpp). The store's byte budget covers them, so the LRU prunes image weight like tokens.
struct StoredImage {
    std::vector<uint8_t> bytes;
    std::string mime;
};

struct StoredResponse {
    std::string id;
    std::vector<int32_t> tokens;        // the session's cache-key stream (what sl.seq holds): image blocks are
                                        // pseudo-id runs, never pads - the resume / prompt-cache matching space
    std::vector<int32_t> prompt_tokens; // the same session's real ids (what forwards consume): expanded pads
                                        // where the images sit. A continuation splices on this; == tokens for
                                        // a text session.
    std::vector<StoredImage> images;    // every image of the session, stream order (empty: a text session)
    std::optional<std::string> instructions;
    std::optional<json::Value> tools;
    uint64_t config_hash = 0;
    int64_t created_at = 0;
    std::string response_json;
};

class ResponseStore {
public:
    explicit ResponseStore(size_t max_entries = 256, size_t max_bytes = 256ull << 20);

    void put(StoredResponse resp);
    std::optional<StoredResponse> get(const std::string &id);
    bool erase(const std::string &id);
    void clear();
    size_t size() const;
    size_t bytes() const;

private:
    void prune_locked();

    size_t max_entries_;
    size_t max_bytes_;
    size_t current_bytes_ = 0;

    mutable std::mutex mu_;
    std::deque<std::string> lru_;  // oldest at front, newest at back
    std::unordered_map<std::string, StoredResponse> entries_;
};

}  // namespace strix
