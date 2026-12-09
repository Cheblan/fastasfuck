#include "common/check.hpp"
#include "serve/engine.hpp"
#include "serve/prompt_cache.hpp"
#include "serve/server_config.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strix;
namespace fs = std::filesystem;

struct TempDir {
    std::string path;
    explicit TempDir(const std::string &tag) {
        path = "/var/tmp/strix_test_pcache_" + tag + "_" + std::to_string((long long)::getpid());
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        ::chmod(path.c_str(), 0755);
        fs::remove_all(path, ec);
    }
};

std::vector<int32_t> make_tokens(int64_t n, int32_t seed = 100) {
    std::vector<int32_t> t((size_t)n);
    for (int64_t i = 0; i < n; ++i) t[(size_t)i] = seed + (int32_t)i;
    return t;
}

HostBuffer make_state(size_t bytes, uint8_t fill) {
    HostBuffer b(bytes);
    std::memset(b.data(), fill, bytes);
    return b;
}

// Regression test for Bug #1:
// Base B is evicted from RAM (drop_ram = true) and queued to write_entry(), which fails (EACCES on dir).
// write_entry()'s catch(...) used to call release_locked(B) which cleared B.drop_ram = false, so writer()'s
// catch skipped remove_locked(B), leaving B alive with neither RAM nor disk file while delta D still referenced B.
void test_bug1_write_failure_drops_base_and_delta() {
    TempDir dir("bug1");
    std::atomic<uint64_t> fake_avail{1ull << 30};

    PromptCache::Options opts;
    opts.ram_margin = 100ull << 20;
    opts.idle_seconds = 3600;
    opts.write_gib_per_hour = 0;
    opts.disk_free_margin = 0;
    opts.prefault = false;
    opts.max_spares = 0;
    opts.room_wait_seconds = 0.2;
    opts.mem_available = [&] { return fake_avail.load(); };
    opts.disk_free = [] { return 100ull << 30; };

    PromptCache cache(dir.path, 64ull << 20, "test-fp-bug1", opts);
    const std::vector<int32_t> base_tok = make_tokens(500, 10);
    const std::vector<int32_t> delta_tok = make_tokens(600, 10);  // extends base_tok

    STRIX_CHECK(cache.put(base_tok, PromptCache::Kind::System, make_state(256 << 10, 0x11)), "put base failed");
    STRIX_CHECK(cache.put(delta_tok, PromptCache::Kind::Turn, make_state(64 << 10, 0x22), false, 500),
                "put delta failed");

    // Make directory read-only so write_entry() fails on open(partial, O_CREAT).
    STRIX_CHECK(::chmod(dir.path.c_str(), 0555) == 0, "chmod 0555 failed");

    // Trigger RAM eviction of base_tok (and/or delta_tok).
    fake_avail.store(50ull << 20);
    (void)cache.make_room_for(128 << 10);
    cache.flush();

    ::chmod(dir.path.c_str(), 0755);
    fake_avail.store(1ull << 30);

    const PromptCacheStats st = cache.stats();
    STRIX_CHECK(st.write_failures >= 1, "expected at least 1 write failure, got ", st.write_failures);
    STRIX_CHECK(!cache.contains(base_tok.data(), (int64_t)base_tok.size()),
                "zombie base still in cache after eviction write failure");
    STRIX_CHECK(!cache.contains(delta_tok.data(), (int64_t)delta_tok.size()),
                "orphaned delta still in cache after base write failure");

    // Subsequent operations must not crash.
    cache.write_idle();
    cache.flush();
    std::printf("  [PASS] test_bug1_write_failure_drops_base_and_delta\n");
}

// Regression test for Bug #2:
// Base B has drop_ram = true (evicted from RAM while queued/writing) AND readers > 0 (a concurrent with_state
// holds its RAM). Once B finishes writing to disk, disk_room_locked() evicts B's file from disk while B->readers > 0.
// When the reader exits, release_locked(B) must remove B (and cascade to D) instead of dropping RAM and leaving
// a zombie base in entries_.
void test_bug2_disk_evict_with_deferred_drop_ram() {
    TempDir dir("bug2");
    std::atomic<uint64_t> fake_avail{1ull << 30};

    PromptCache::Options opts;
    opts.ram_margin = 100ull << 20;
    opts.idle_seconds = 0.02;
    opts.write_gib_per_hour = 0;
    opts.disk_free_margin = 0;
    opts.prefault = false;
    opts.max_spares = 0;
    opts.room_wait_seconds = 0.05;
    opts.mem_available = [&] { return fake_avail.load(); };
    opts.disk_free = [] { return 100ull << 30; };

    // Small 2.2 MiB disk cap so a newer 1.2 MiB entry evicts B (1 MiB) from disk.
    PromptCache cache(dir.path, (2200ull << 10), "test-fp-bug2", opts);

    // Slow entry S_slow (1.5 MiB) queued ahead of B keeps the writer busy while we pin B in with_state().
    // Wait: S_slow would also consume disk cap, so keep S_slow smaller or let S_slow be 1 MiB and B be 1 MiB,
    // and let X be 1.5 MiB so X evicts both S_slow and B!
    const std::vector<int32_t> slow_tok = make_tokens(400, 10000);
    const std::vector<int32_t> base_tok = make_tokens(500, 10);
    const std::vector<int32_t> delta_tok = make_tokens(600, 10);
    const std::vector<int32_t> newer_tok = make_tokens(700, 20000);

    STRIX_CHECK(cache.put(slow_tok, PromptCache::Kind::System, make_state(1 << 20, 0x01)), "put slow failed");
    STRIX_CHECK(cache.put(base_tok, PromptCache::Kind::System, make_state(1 << 20, 0x11)), "put base failed");
    STRIX_CHECK(cache.put(delta_tok, PromptCache::Kind::Turn, make_state(128 << 10, 0x22), false, 500),
                "put delta failed");

    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    cache.write_idle();  // queues slow_tok, base_tok, delta_tok

    bool hit = cache.with_state(base_tok, (int64_t)base_tok.size(), [&](const HostBuffer &, int64_t, int64_t) {
        // B is now pinned with readers >= 1. Mark B for drop_ram while it's queued/writing, then flush to disk.
        fake_avail.store(50ull << 20);
        (void)cache.make_room_for(64 << 10);
        cache.flush();
        fake_avail.store(1ull << 30);

        // Now put a newer 1.5 MiB entry and write it to disk, forcing disk_room_locked to evict B.
        STRIX_CHECK(cache.put(newer_tok, PromptCache::Kind::System, make_state(1536 << 10, 0x33)), "put newer failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        cache.write_idle();
        cache.flush();
    });
    STRIX_CHECK(hit, "expected with_state(base_tok) to hit");

    // Regardless of whether B was still queued when make_room_for ran or was evicted directly,
    // B must never be left in a zombie state (neither in RAM nor on disk) with D still in the cache.
    const bool has_b = cache.contains(base_tok.data(), (int64_t)base_tok.size());
    const bool has_d = cache.contains(delta_tok.data(), (int64_t)delta_tok.size());
    if (has_b) {
        STRIX_CHECK(cache.in_ram(base_tok.data(), (int64_t)base_tok.size()) ||
                        cache.on_disk(base_tok.data(), (int64_t)base_tok.size()),
                    "zombie base left in cache after reader release");
    } else {
        STRIX_CHECK(!has_d, "orphaned delta left in cache after base removal");
    }
    cache.write_idle();
    cache.flush();
    std::printf("  [PASS] test_bug2_disk_evict_with_deferred_drop_ram\n");
}

void test_ram_only_mode() {
    std::atomic<uint64_t> fake_avail{1ull << 30};

    PromptCache::Options opts;
    opts.disk = false;
    opts.ram_margin = 100ull << 20;
    opts.idle_seconds = 0.01;
    opts.prefault = false;
    opts.max_spares = 0;
    opts.room_wait_seconds = 0.05;
    opts.mem_available = [&] { return fake_avail.load(); };

    // Empty dir and 0 max_bytes must be accepted in RAM-only mode without touching any filesystem.
    PromptCache cache("", 0, "test-fp-ram", opts);
    const std::vector<int32_t> base_tok = make_tokens(500, 10);
    const std::vector<int32_t> delta_tok = make_tokens(600, 10);

    STRIX_CHECK(cache.put(base_tok, PromptCache::Kind::System, make_state(256 << 10, 0x11)), "put base failed");
    STRIX_CHECK(cache.put(delta_tok, PromptCache::Kind::Turn, make_state(64 << 10, 0x22), false, 500),
                "put delta failed");

    bool from_ram = false;
    bool hit = cache.with_state(delta_tok, (int64_t)delta_tok.size(),
                                [&](const HostBuffer &, int64_t, int64_t) {}, &from_ram);
    STRIX_CHECK(hit && from_ram, "expected RAM hit in RAM-only mode");

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cache.write_idle();
    cache.flush();
    PromptCacheStats st = cache.stats();
    STRIX_CHECK(st.writes == 0 && st.disk_entries == 0 && st.bytes == 0,
                "RAM-only mode must never write to disk");

    // Evict from RAM under memory pressure -> dropped cleanly without disk writes.
    fake_avail.store(50ull << 20);
    (void)cache.make_room_for(64 << 10);
    cache.flush();
    st = cache.stats();
    STRIX_CHECK(st.ram_only_dropped >= 1 && st.writes == 0,
                "RAM-only eviction should drop entries without disk writes");
    std::printf("  [PASS] test_ram_only_mode\n");
}

void test_evict_only_mode() {
    TempDir dir("evict_only");
    std::atomic<uint64_t> fake_avail{1ull << 30};

    PromptCache::Options opts;
    opts.disk = true;
    opts.ram_margin = 100ull << 20;
    opts.idle_seconds = 0;  // evict-only: never write on idle timer
    opts.write_gib_per_hour = 0;
    opts.disk_free_margin = 0;
    opts.prefault = false;
    opts.max_spares = 0;
    opts.room_wait_seconds = 0.5;
    opts.mem_available = [&] { return fake_avail.load(); };
    opts.disk_free = [] { return 100ull << 30; };

    PromptCache cache(dir.path, 64ull << 20, "test-fp-evict-only", opts);
    const std::vector<int32_t> tok = make_tokens(500, 77);
    STRIX_CHECK(cache.put(tok, PromptCache::Kind::System, make_state(256 << 10, 0x44)), "put failed");

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cache.write_idle();
    cache.flush();
    STRIX_CHECK(cache.stats().writes == 0 && !cache.on_disk(tok.data(), (int64_t)tok.size()),
                "evict-only mode must not write on idle");

    fake_avail.store(50ull << 20);
    (void)cache.make_room_for(64 << 10);
    cache.flush();
    const PromptCacheStats st = cache.stats();
    STRIX_CHECK(st.writes_evict >= 1 && cache.on_disk(tok.data(), (int64_t)tok.size()),
                "evict-only mode must write on RAM eviction");
    std::printf("  [PASS] test_evict_only_mode\n");
}

void test_config_options() {
    ServerSettings s(fastasfuck_server_options("/tmp/models"));
    STRIX_CHECK(s.text("prompt-cache") == "on", "default prompt-cache should be 'on'");
    STRIX_CHECK(s.number("prompt-cache-idle-s") == 300.0, "default prompt-cache-idle-s should be 300");

    s.load({"--prompt-cache", "ram", "--prompt-cache-idle-s", "0"});
    STRIX_CHECK(s.text("prompt-cache") == "ram", "expected prompt-cache=ram");
    STRIX_CHECK(s.number("prompt-cache-idle-s") == 0.0, "expected prompt-cache-idle-s=0");
    std::printf("  [PASS] test_config_options\n");
}

void test_slot_lru_scoring() {
    // 1. Small 16k (idle 20s, heat 1) vs large 500k (idle 60s, heat 1): 16k has higher eff_idle -> evicted first.
    const double s_16k = slot_evict_effective_idle(20.0, 16384, 1.0);
    const double s_500k = slot_evict_effective_idle(60.0, 500000, 1.0);
    STRIX_CHECK(s_16k > s_500k, "16k idle 20s should evict before 500k idle 60s");

    // 2. 3x 500k (idle 120s, heat 1) vs active 250k (idle 30s, heat 6): 500k evicted first.
    const double s_500k_120 = slot_evict_effective_idle(120.0, 500000, 1.0);
    const double s_250k_hot = slot_evict_effective_idle(30.0, 250000, 6.0);
    STRIX_CHECK(s_500k_120 > s_250k_hot, "stale 500k should evict before active hot 250k");

    // 3. Anti-stickiness: abandoned hot 250k (idle 900s, heat 10) vs fresh 32k (idle 60s, heat 1): 250k evicted first.
    const double s_250k_abandoned = slot_evict_effective_idle(900.0, 250000, 10.0);
    const double s_32k_fresh = slot_evict_effective_idle(60.0, 32768, 1.0);
    STRIX_CHECK(s_250k_abandoned > s_32k_fresh, "abandoned hot 250k must not stick forever");

    // 4. Equal freshness & heat: 250k vs 500k (both idle 30s, heat 3): 250k evicted first.
    const double s_250k_eq = slot_evict_effective_idle(30.0, 250000, 3.0);
    const double s_500k_eq = slot_evict_effective_idle(30.0, 500000, 3.0);
    STRIX_CHECK(s_250k_eq > s_500k_eq, "equal freshness & heat should evict smaller 250k before 500k");
    std::printf("  [PASS] test_slot_lru_scoring\n");
}

void test_ram_only_evicts_turn_before_system() {
    std::atomic<uint64_t> fake_avail{2ull << 30};
    PromptCache::Options opts;
    opts.disk = false;
    opts.ram_margin = 500ull << 20;
    opts.ram_watch_headroom = 0;
    opts.mem_available = [&] { return fake_avail.load(); };

    PromptCache cache("", 0, "test-fp-turn-vs-sys", opts);
    const std::vector<int32_t> sys_tok = make_tokens(200, 1);
    std::vector<int32_t> turn_tok = sys_tok;
    for (int i = 0; i < 40; ++i) turn_tok.push_back(1000 + i);

    STRIX_CHECK(cache.put(sys_tok, PromptCache::Kind::System, make_state(1 << 20, 0x11)), "put sys failed");
    STRIX_CHECK(cache.put(turn_tok, PromptCache::Kind::Turn, make_state(4 << 20, 0x22)), "put turn failed");

    // Pressure enough to evict one entry (System is older by last_used, but Turn must die first).
    fake_avail.store(498ull << 20);
    (void)cache.make_room_for(0);

    bool sys_hit = cache.with_state(sys_tok, (int64_t)sys_tok.size(), [&](const HostBuffer &) {});
    bool turn_hit = cache.with_state(turn_tok, (int64_t)turn_tok.size(), [&](const HostBuffer &) {});
    STRIX_CHECK(sys_hit, "System entry must survive RAM pressure while Turn is evicted first");
    STRIX_CHECK(!turn_hit, "Turn entry should have been evicted first");
    std::printf("  [PASS] test_ram_only_evicts_turn_before_system\n");
}

void test_write_fail_sets_no_room() {
    if (::geteuid() == 0) {
        std::printf("  [SKIP] test_write_fail_sets_no_room (running as root)\n");
        return;
    }
    TempDir dir("noroom");
    std::atomic<uint64_t> fake_avail{2ull << 30};
    PromptCache::Options opts;
    opts.disk = true;
    opts.idle_seconds = 0.01;
    opts.ram_margin = 100ull << 20;
    opts.disk_free_margin = 1ull << 20;
    opts.mem_available = [&] { return fake_avail.load(); };
    opts.disk_free = [] { return 10ull << 30; };

    PromptCache cache(dir.path, 64ull << 20, "test-fp-noroom", opts);
    const std::vector<int32_t> tok = make_tokens(300, 55);
    STRIX_CHECK(cache.put(tok, PromptCache::Kind::System, make_state(256 << 10, 0x33)), "put failed");

    STRIX_CHECK(::chmod(dir.path.c_str(), 0555) == 0, "chmod failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cache.write_idle();
    cache.flush();
    const int64_t fails_after_first = cache.stats().write_failures;
    STRIX_CHECK(fails_after_first == 1, "expected 1 write failure on read-only dir");

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    cache.write_idle();
    cache.flush();
    STRIX_CHECK(cache.stats().write_failures == fails_after_first,
                "failed write must mark no_room=true so idle scan does not retry endlessly");
    ::chmod(dir.path.c_str(), 0755);
    std::printf("  [PASS] test_write_fail_sets_no_room\n");
}

void test_readonly_dir_fails_fast() {
    if (::geteuid() == 0) {
        std::printf("  [SKIP] test_readonly_dir_fails_fast (running as root)\n");
        return;
    }
    TempDir dir("roprobe");
    STRIX_CHECK(::chmod(dir.path.c_str(), 0555) == 0, "chmod failed");
    PromptCache::Options opts;
    opts.disk = true;
    opts.mem_available = [] { return 2ull << 30; };
    opts.disk_free = [] { return 10ull << 30; };

    bool threw = false;
    try {
        PromptCache cache(dir.path, 64ull << 20, "test-fp-ro", opts);
    } catch (const std::exception &ex) {
        threw = std::string(ex.what()).find("not writable") != std::string::npos;
    }
    ::chmod(dir.path.c_str(), 0755);
    STRIX_CHECK(threw, "PromptCache ctor must throw with 'not writable' on read-only dir");
    std::printf("  [PASS] test_readonly_dir_fails_fast\n");
}

// Resume points. Which ones a full cache keeps: the expected lists below follow from the rule in the header comment.
PromptCache::Options point_options(int max_points) {
    PromptCache::Options opts;
    opts.disk = false;
    opts.max_points = max_points;
    opts.ram_margin = 1ull << 20;
    opts.ram_watch_seconds = 60;  // the watch must not take points on its own
    opts.mem_available = [] { return 1ull << 40; };
    return opts;
}

void add_point(PromptCache &c, const std::vector<int32_t> &path, int64_t n) {
    const std::vector<int32_t> tokens(path.begin(), path.begin() + n);
    STRIX_CHECK(c.put_point(tokens, make_state(4096, 1)), "put_point failed");
}

// The lengths (multiples of 50) at which the cache holds a point of `path`.
void expect_points(const PromptCache &c, const std::vector<int32_t> &path, const std::string &want,
                   const std::string &what) {
    std::string got;
    for (int64_t n = 50; n <= (int64_t)path.size(); n += 50)
        if (c.best_point(path, n) == n) got += (got.empty() ? "" : " ") + std::to_string(n);
    STRIX_CHECK(got == want, what, ": points at [", got, "], expected [", want, "]");
}

void test_points_log_spaced_on_a_long_chain() {
    PromptCache cache("", 0, "test-fp-points-chain", point_options(8));
    const std::vector<int32_t> conv = make_tokens(4000, 1);
    for (int64_t n = 100; n <= 4000; n += 100) add_point(cache, conv, n);
    expect_points(cache, conv, "2000 3000 3300 3600 3700 3800 3900 4000", "40 points into 8");
    // What that is for: an edit at e re-prefills no more than it is deep (one point's spacing near the end).
    for (int64_t e = 2000; e <= 4000; e += 50) {
        const int64_t redo = e - cache.best_point(conv, e);
        STRIX_CHECK(redo <= std::max<int64_t>(100, 4000 - e), "an edit at ", e, " re-prefills ", redo, " tokens");
    }
    STRIX_CHECK(cache.stats().points_dropped == 32, "dropped ", cache.stats().points_dropped, ", expected 32");
    std::printf("  [PASS] test_points_log_spaced_on_a_long_chain\n");
}

// A conversation nobody saved or resumed for max_points puts and hits goes first, whatever its spacing says.
void test_points_of_a_stale_chain_go_first() {
    const std::vector<int32_t> a = make_tokens(300, 1), b = make_tokens(1200, 500000);
    {
        PromptCache cache("", 0, "test-fp-points-stale", point_options(6));
        for (int64_t n = 100; n <= 300; n += 100) add_point(cache, a, n);
        for (int64_t n = 100; n <= 500; n += 100) add_point(cache, b, n);
        expect_points(cache, a, "100 200 300", "a, 5 operations idle");
        expect_points(cache, b, "300 400 500", "b thinned while a is current");
        add_point(cache, b, 600);  // a's last use is now max_points operations back
        expect_points(cache, a, "200 300", "a stale: its least recently used goes");
        expect_points(cache, b, "300 400 500 600", "b kept");
        add_point(cache, b, 700);
        add_point(cache, b, 800);
        expect_points(cache, a, "", "all of a gone before b is touched");
        expect_points(cache, b, "300 400 500 600 700 800", "b kept");
    }
    // A hit, and a put of a point already held, are uses: a stays current for max_points operations more.
    for (const bool hit : {true, false}) {
        PromptCache cache("", 0, "test-fp-points-used", point_options(6));
        for (int64_t n = 100; n <= 300; n += 100) add_point(cache, a, n);
        for (int64_t n = 100; n <= 500; n += 100) add_point(cache, b, n);
        if (hit)
            STRIX_CHECK(cache.with_point(a, 300, [](const HostBuffer &) {}), "with_point missed");
        else
            add_point(cache, a, 300);
        for (int64_t n = 600; n <= 1000; n += 100) add_point(cache, b, n);
        expect_points(cache, a, "200 300", hit ? "a, hit 5 operations ago" : "a, re-put 5 operations ago");
        add_point(cache, b, 1100);
        add_point(cache, b, 1200);
        expect_points(cache, a, "", "a stale again");
    }
    std::printf("  [PASS] test_points_of_a_stale_chain_go_first\n");
}

// The client rewrites its history at 250: two branches off the point at 200. Spacing is judged across both, and the
// branch no one uses any more turns stale on its own.
void test_points_branch_after_an_edit() {
    PromptCache cache("", 0, "test-fp-points-branch", point_options(7));
    const std::vector<int32_t> old = make_tokens(400, 1);
    std::vector<int32_t> now = make_tokens(1350, 1);
    for (size_t i = 250; i < now.size(); ++i) now[i] += 100000;
    for (int64_t n = 100; n <= 400; n += 100) add_point(cache, old, n);
    for (int64_t n = 350; n <= 550; n += 100) add_point(cache, now, n);
    STRIX_CHECK(cache.best_point(now, 340) == 200, "the edited history resumes at the shared point before the edit");
    add_point(cache, now, 650);
    expect_points(cache, now, "200 350 450 550 650", "100 first");
    add_point(cache, now, 750);
    expect_points(cache, now, "350 450 550 650 750", "then the shared 200");
    expect_points(cache, old, "300 400", "the old branch is its own chain now");
    add_point(cache, now, 850);
    expect_points(cache, now, "350 550 650 750 850", "then 450");
    add_point(cache, now, 950);
    expect_points(cache, old, "400", "the old branch is stale");
    add_point(cache, now, 1050);
    expect_points(cache, old, "", "the old branch is gone");
    expect_points(cache, now, "350 550 650 750 850 950 1050", "the live branch");
    // A point put again below longer ones (a client going back): it takes its place in the chain, and the densest of
    // the others leaves for it.
    add_point(cache, now, 450);
    expect_points(cache, now, "350 450 650 750 850 950 1050", "550 goes, not the point just put");
    add_point(cache, now, 1150);
    expect_points(cache, now, "350 650 750 850 950 1050 1150", "then 450, the densest by now");
    add_point(cache, now, 1250);
    add_point(cache, now, 1350);
    expect_points(cache, now, "350 650 850 1050 1150 1250 1350", "two more");
    std::printf("  [PASS] test_points_branch_after_an_edit\n");
}

// The dead end an edit leaves is stale on its own, though its conversation is in use: every edit near the tip leaves
// one, and nothing ever extends it.
void test_points_of_a_left_branch_go_stale() {
    PromptCache cache("", 0, "test-fp-points-left", point_options(6));
    const std::vector<int32_t> live = make_tokens(1600, 1);
    std::vector<int32_t> left = make_tokens(850, 1);
    for (size_t i = 800; i < left.size(); ++i) left[i] += 100000;
    for (int64_t n = 100; n <= 800; n += 100) add_point(cache, live, n);
    add_point(cache, left, 850);
    for (int64_t n = 900; n <= 1300; n += 100) add_point(cache, live, n);
    STRIX_CHECK(cache.best_point(left, 850) == 850, "5 operations on: still held");
    add_point(cache, live, 1400);
    expect_points(cache, left, "400", "6 operations on: gone, before any live point");
    add_point(cache, live, 1500);
    add_point(cache, live, 1600);
    expect_points(cache, live, "400 900 1200 1400 1500 1600", "the live conversation keeps its deep point");
    std::printf("  [PASS] test_points_of_a_left_branch_go_stale\n");
}

PromptCache::Options squeezable_options(int max_points, std::atomic<int> &short_reads) {
    PromptCache::Options opts = point_options(max_points);
    opts.mem_available = [&] { return short_reads.fetch_sub(1) > 0 ? (1ull << 20) - 1 : 1ull << 40; };
    return opts;
}

// make_room_for reads memory twice before it evicts: both short by a byte, so exactly one point goes.
void press(PromptCache &cache, std::atomic<int> &short_reads) {
    short_reads = 2;
    STRIX_CHECK(cache.make_room_for(1), "no room after a point left");
}

// Under the RAM rule points leave in the same order as over the limit.
void test_points_under_memory_pressure() {
    std::atomic<int> short_reads{0};
    PromptCache cache("", 0, "test-fp-points-ram", squeezable_options(6, short_reads));
    const std::vector<int32_t> a = make_tokens(1300, 1), x = make_tokens(700, 500000);
    add_point(cache, x, 700);
    for (const int64_t n : {1300, 100, 1200, 1000, 1100}) add_point(cache, a, n);  // any order
    add_point(cache, a, 1300);  // held already: still an operation, x is 6 back
    press(cache, short_reads);
    expect_points(cache, x, "", "the stale chain first");
    press(cache, short_reads);
    expect_points(cache, a, "100 1000 1200 1300", "then the densest, not the oldest");
    press(cache, short_reads);
    expect_points(cache, a, "1000 1200 1300", "then 100");
    press(cache, short_reads);
    expect_points(cache, a, "1200 1300", "then 1000");
    press(cache, short_reads);
    expect_points(cache, a, "1300", "ties: least recently used");
    const PromptCacheStats s = cache.stats();
    STRIX_CHECK(s.points == 1 && s.points_evicted == 5 && s.points_dropped == 0 && s.ram_bytes == s.point_bytes,
                "after pressure: ", s.points, " points, ", s.points_evicted, " evicted, ", s.points_dropped,
                " dropped, ", s.ram_bytes, " RAM bytes, ", s.point_bytes, " point bytes");
    std::printf("  [PASS] test_points_under_memory_pressure\n");
}

// The point just put or hit is never the one dropped while another is held, over the limit and under the RAM rule: by
// spacing alone a point saved between longer ones would leave in its own put.
void test_points_newest_is_kept() {
    const std::vector<int32_t> a = make_tokens(1300, 1);
    {
        PromptCache cache("", 0, "test-fp-points-newest", point_options(4));
        for (const int64_t n : {100, 1000, 1200, 1300, 1100}) add_point(cache, a, n);
        expect_points(cache, a, "1000 1100 1200 1300", "the densest, just put: another goes");
    }
    std::atomic<int> short_reads{0};
    PromptCache cache("", 0, "test-fp-points-newest-ram", squeezable_options(6, short_reads));
    for (const int64_t n : {100, 1000, 1200, 1300, 1100}) add_point(cache, a, n);
    press(cache, short_reads);
    expect_points(cache, a, "1000 1100 1200 1300", "1100, just put, outlasts 100");
    STRIX_CHECK(cache.with_point(a, 1200, [](const HostBuffer &) {}), "with_point missed");
    press(cache, short_reads);
    expect_points(cache, a, "1000 1200 1300", "no longer the newest, 1100 goes");
    STRIX_CHECK(cache.with_point(a, 1000, [](const HostBuffer &) {}), "with_point missed");
    press(cache, short_reads);
    expect_points(cache, a, "1000 1200", "1000, just hit, stays");
    press(cache, short_reads);
    expect_points(cache, a, "1000", "and is the last");
    press(cache, short_reads);
    expect_points(cache, a, "", "held alone, it goes too");
    std::printf("  [PASS] test_points_newest_is_kept\n");
}

void test_prefault_watch_margin_no_oscillation() {
    PromptCache::Options opts;
    opts.disk = false;
    opts.ram_tier = true;
    opts.ram_margin = 2ull << 30;
    opts.ram_watch_seconds = 0.02;
    opts.ram_watch_headroom = 1ull << 30;
    opts.prefault = true;
    opts.max_spares = 2;
    opts.mem_available = [] { return 4500ull << 20; };

    PromptCache cache("", 1ull << 30, "test-fp-osc", opts);
    STRIX_CHECK(cache.put(make_tokens(100, 77), PromptCache::Kind::Turn, make_state(4 << 20, 0x44), true),
                "put failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const int64_t pref = cache.stats().prefaulted;
    STRIX_CHECK(pref <= 2, "prefault must not oscillate with watch_margin (prefaulted=", pref, ")");
    std::printf("  [PASS] test_prefault_watch_margin_no_oscillation (prefaulted=%lld)\n", (long long)pref);
}

}  // namespace

int main() {
    std::printf("Running prompt cache & slot LRU tests...\n");
    test_bug1_write_failure_drops_base_and_delta();
    test_bug2_disk_evict_with_deferred_drop_ram();
    test_ram_only_mode();
    test_evict_only_mode();
    test_config_options();
    test_slot_lru_scoring();
    test_points_log_spaced_on_a_long_chain();
    test_points_of_a_stale_chain_go_first();
    test_points_branch_after_an_edit();
    test_points_of_a_left_branch_go_stale();
    test_points_under_memory_pressure();
    test_points_newest_is_kept();
    test_ram_only_evicts_turn_before_system();
    test_write_fail_sets_no_room();
    test_readonly_dir_fails_fast();
    test_prefault_watch_margin_no_oscillation();
    std::printf("All prompt cache & slot LRU tests passed!\n");
    return 0;
}
