// common/log.hpp, host only: level filtering, the text prefix (journal / timestamp + tag / colour), the request
// context (req=<id> slot=<n>, slot=-), structured events and the json format (escaping, field shape), and whole
// lines under concurrent writers. The process's own stderr is captured into a file for the slog / emit cases.

#include "common/check.hpp"
#include "common/log.hpp"
#include "serve/engine.hpp"
#include "serve/json.hpp"
#include "serve/tokenizer.hpp"
#include "serve/unicode.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strix;
using Clock = std::chrono::system_clock;

// 2026-12-06 14:03:11.123 UTC (TZ=UTC is set in main).
const Clock::time_point kT = Clock::from_time_t(1796565791) + std::chrono::milliseconds(123);

// stderr into a file for the scope; text() is what was written.
struct CaptureStderr {
    std::string path;
    int saved = -1;
    CaptureStderr() {
        path = "/tmp/strix_test_log_" + std::to_string((long long)::getpid()) + ".txt";
        std::fflush(stderr);
        saved = ::dup(2);
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        STRIX_CHECK(saved >= 0 && fd >= 0, "CaptureStderr: dup/open failed");
        ::dup2(fd, 2);
        ::close(fd);
    }
    std::string text() {
        std::fflush(stderr);
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    }
    ~CaptureStderr() {
        std::fflush(stderr);
        ::dup2(saved, 2);
        ::close(saved);
        std::remove(path.c_str());
    }
};

std::vector<std::string> lines_of(const std::string &s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    for (std::string l; std::getline(ss, l);) out.push_back(l);
    return out;
}

bool starts_with(const std::string &s, const std::string &p) { return s.rfind(p, 0) == 0; }

void expect_eq(const std::string &got, const std::string &want, const char *what) {
    STRIX_CHECK(got == want, what, ":\n  got  [", got, "]\n  want [", want, "]");
}

const LogStyle kText{LogFormat::Text, false, false};
const LogStyle kTextColor{LogFormat::Text, false, true};
const LogStyle kJournal{LogFormat::Text, true, false};
const LogStyle kJson{LogFormat::Json, false, false};
const LogStyle kJsonJournal{LogFormat::Json, true, false};

void test_parse_names() {
    STRIX_CHECK(parse_log_level("debug") == LogLevel::Debug && parse_log_level("warn") == LogLevel::Warning, "levels");
    STRIX_CHECK(parse_log_format("text") == LogFormat::Text && parse_log_format("json") == LogFormat::Json, "formats");
    bool threw = false;
    try {
        parse_log_format("xml");
    } catch (const std::exception &e) {
        threw = std::string(e.what()).find("expected text or json") != std::string::npos;
    }
    STRIX_CHECK(threw, "parse_log_format must reject 'xml' naming the choices");
    threw = false;
    try {
        parse_log_level("verbose");
    } catch (const std::exception &) {
        threw = true;
    }
    STRIX_CHECK(threw, "parse_log_level must reject 'verbose'");
    std::printf("  [PASS] test_parse_names\n");
}

void test_text_prefixes() {
    const LogContext req{12, 1}, queued{13, -1}, worker{0, 2}, none{};
    expect_eq(detail::render_message(kText, LogLevel::Info, none, nullptr, "startup: hello", kT),
              "2026-12-06 14:03:11.123 INF startup: hello\n", "text, no context");
    expect_eq(detail::render_message(kText, LogLevel::Warning, req, "resume", "lost 10 tokens", kT),
              "2026-12-06 14:03:11.123 WRN req=12 slot=1 resume  lost 10 tokens\n", "text, request + event");
    expect_eq(detail::render_message(kText, LogLevel::Error, queued, "failed", "x", kT),
              "2026-12-06 14:03:11.123 ERR req=13 slot=- failed  x\n", "text, request without a slot");
    expect_eq(detail::render_message(kText, LogLevel::Debug, worker, nullptr, "idle drain", kT),
              "2026-12-06 14:03:11.123 DBG slot=2 idle drain\n", "text, slot without a request");
    // Journal: the priority prefix, no timestamp or tag (journald has both).
    expect_eq(detail::render_message(kJournal, LogLevel::Info, req, "start", "POST", kT), "<6>req=12 slot=1 start   POST\n",
              "journal info");
    expect_eq(detail::render_message(kJournal, LogLevel::Debug, none, nullptr, "d", kT), "<7>d\n", "journal debug");
    expect_eq(detail::render_message(kJournal, LogLevel::Error, none, nullptr, "e", kT), "<3>e\n", "journal error");
    // Colour: a dim timestamp and a coloured tag; nothing else changes.
    expect_eq(detail::render_message(kTextColor, LogLevel::Info, none, nullptr, "m", kT),
              "\x1b[2m2026-12-06 14:03:11.123\x1b[0m \x1b[32mINF\x1b[0m m\n", "colour info");
    STRIX_CHECK(detail::render_message(kTextColor, LogLevel::Error, none, nullptr, "m", kT).find("\x1b[1;31mERR\x1b[0m") !=
                    std::string::npos,
                "colour error tag");
    STRIX_CHECK(detail::render_message(kText, LogLevel::Error, none, nullptr, "m", kT).find('\x1b') == std::string::npos,
                "no colour: no escape codes");
    // A newline or control character inside a message stays on its line.
    expect_eq(detail::render_message(kJournal, LogLevel::Info, none, nullptr, "a\nb\rc\x1b[31m", kT),
              "<6>a\\nb\\rc\\x1b[31m\n", "text message escapes");
    // An event with nothing after it: no trailing padding.
    expect_eq(detail::render_message(kJournal, LogLevel::Info, req, "done", "", kT), "<6>req=12 slot=1 done\n",
              "bare event");
    std::printf("  [PASS] test_text_prefixes\n");
}

void test_log_scope() {
    STRIX_CHECK(log_context().req == 0 && log_context().slot == -1, "fresh thread: no context");
    log_context().slot = 4;
    {
        const LogScope scope(77, 4);
        STRIX_CHECK(log_context().req == 77 && log_context().slot == 4, "scope sets req and slot");
        {
            const LogScope inner(78, -1);
            STRIX_CHECK(log_context().req == 78 && log_context().slot == -1, "inner scope");
        }
        STRIX_CHECK(log_context().req == 77, "inner scope restores");
    }
    STRIX_CHECK(log_context().req == 0 && log_context().slot == 4, "scope restores the worker's slot-only context");
    log_context() = {};
    std::printf("  [PASS] test_log_scope\n");
}

void test_event_text() {
    set_log_level(LogLevel::Info);
    LogEvent start(LogLevel::Info, "start", 12, 1);
    start.add({log_word("method", "POST"), log_word("path", "/v1/chat/completions"), log_flag("stream", true)})
        .num("prompt", 3379LL)
        .num("cached", 0LL)
        .num("max", 1024LL)
        .num("T", 0.0, -1);
    expect_eq(start.render(kJournal, kT), "<6>req=12 slot=1 start   POST /v1/chat/completions stream=1 prompt=3379 cached=0 max=1024 T=0\n",
              "start line");
    LogEvent done(LogLevel::Info, "done", 12, 1);
    done.word("finish", "stop")
        .num("total", 6.681, 2, "s")
        .num("ttft", 1.269, 2, "s")
        .num("prefill", 2669.4, 0, "t/s")
        .rate("gen", 464, 85.53, 1)
        .num("mtp", 78.43, 1, "%");
    expect_eq(done.render(kText, kT),
              "2026-12-06 14:03:11.123 INF req=12 slot=1 done    stop total=6.68s ttft=1.27s prefill=2669t/s "
              "gen=464tok@85.5t/s mtp=78.4%\n",
              "done line");
    // Values that aren't one plain word are quoted (logfmt), with the JSON escapes.
    LogEvent err(LogLevel::Error, "failed", 350, -1);
    err.word("method", "POST").str("from", "127.0.0.1").str("err", "bad \"x\"=1\nnext").str("empty", "");
    expect_eq(err.render(kJournal, kT),
              "<3>req=350 slot=- failed  POST from=127.0.0.1 err=\"bad \\\"x\\\"=1\\nnext\" empty=\"\"\n", "quoting");
    // One generated token has no decode rate: "-" in text, null in JSON (not 0.0t/s).
    expect_eq(LogEvent(LogLevel::Info, "done", 3, 0).rate("gen", 1, std::nan(""), 1).render(kJournal, kT),
              "<6>req=3 slot=0 done    gen=1tok@-t/s\n", "unknown rate");
    // A seed past 2^63 stays unsigned.
    expect_eq(LogEvent(LogLevel::Info, "x", 3, 0).add(log_uint("seed", 18446744073709551615ull)).render(kJournal, kT),
              "<6>req=3 slot=0 x       seed=18446744073709551615\n", "uint64 seed");
    // Disabled: no fields kept, nothing rendered by emit.
    set_log_level(LogLevel::Warning);
    LogEvent off(LogLevel::Info, "start", 1, 0);
    off.num("prompt", 5LL);
    STRIX_CHECK(!off.on(), "an info event under warn is off");
    set_log_level(LogLevel::Info);
    std::printf("  [PASS] test_event_text\n");
}

json::Value parse_json_line(const std::string &line, bool journal) {
    STRIX_CHECK(!line.empty() && line.back() == '\n', "a json line ends with a newline: [", line, "]");
    std::string body = line.substr(0, line.size() - 1);
    if (journal) {
        STRIX_CHECK(starts_with(body, "<6>") || starts_with(body, "<4>") || starts_with(body, "<3>") ||
                        starts_with(body, "<7>"),
                    "json under the journal keeps the <N> prefix: [", body, "]");
        body = body.substr(3);
    }
    STRIX_CHECK(body.find('\n') == std::string::npos, "one object per line");
    return json::Value::parse(body);
}

void test_json() {
    LogEvent done(LogLevel::Info, "done", 12, 1);
    done.word("finish", "stop").num("total", 6.681, 2, "s").rate("gen", 464, 85.53, 1).num("mtp", 78.43, 1, "%").num(
        "calls", 2LL);
    done.flag("stream", false).str("err", "quote \" backslash \\ tab \t ctl \x01 bad \xff\xfe utf8 Привет");
    const std::string line = done.render(kJson, kT);
    const json::Value v = parse_json_line(line, false);
    STRIX_CHECK(starts_with(line, "{\"ts\":\"2026-12-06T14:03:11.123+00:00\",\"level\":\"info\",\"req\":12,\"slot\":1,"
                                  "\"event\":\"done\","),
                "json fixed members first, in order: ", line);
    STRIX_CHECK(v.find("ts")->as_string("ts") == "2026-12-06T14:03:11.123+00:00", "ts");
    STRIX_CHECK(v.find("level")->as_string("level") == "info", "level");
    STRIX_CHECK(v.find("req")->as_int("req") == 12 && v.find("slot")->as_int("slot") == 1, "req / slot");
    STRIX_CHECK(v.find("event")->as_string("event") == "done", "event");
    STRIX_CHECK(v.find("finish")->as_string("finish") == "stop", "a bare word is a string member");
    STRIX_CHECK(std::abs(v.find("total_s")->as_double("total_s") - 6.68) < 1e-9, "total_s: the unit in the key");
    STRIX_CHECK(v.find("gen_tok")->as_int("gen_tok") == 464, "gen_tok");
    STRIX_CHECK(std::abs(v.find("gen_tps")->as_double("gen_tps") - 85.5) < 1e-9, "gen_tps");
    STRIX_CHECK(std::abs(v.find("mtp_pct")->as_double("mtp_pct") - 78.4) < 1e-9, "mtp_pct");
    STRIX_CHECK(v.find("calls")->as_int("calls") == 2, "calls");
    STRIX_CHECK(v.find("stream")->is_bool() && !v.find("stream")->as_bool("stream"), "a flag is a bool");
    STRIX_CHECK(v.find("err")->as_string("err") ==
                    "quote \" backslash \\ tab \t ctl \x01 bad \xef\xbf\xbd\xef\xbf\xbd utf8 Привет",
                "escapes round-trip; bytes that aren't UTF-8 become U+FFFD");
    // No slot yet: "slot":null. No request: neither member.
    const json::Value q = parse_json_line(LogEvent(LogLevel::Info, "queued", 13, -1).num("ahead", 3LL).render(kJson, kT), false);
    STRIX_CHECK(q.find("req")->as_int("req") == 13 && q.find("slot")->is_null(), "slot null before a slot");
    const json::Value plain = parse_json_line(detail::render_message(kJsonJournal, LogLevel::Warning, LogContext{}, nullptr,
                                                                     "prompt cache: \"x\"\nmore", kT),
                                              true);
    STRIX_CHECK(plain.find("req") == nullptr && plain.find("slot") == nullptr && plain.find("event") == nullptr,
                "a plain line has no req / slot / event");
    STRIX_CHECK(plain.find("level")->as_string("level") == "warn", "warn level name");
    STRIX_CHECK(plain.find("msg")->as_string("msg") == "prompt cache: \"x\"\nmore", "msg round-trips");
    const json::Value ev = parse_json_line(
        detail::render_message(kJson, LogLevel::Debug, LogContext{5, 0}, "resume", "1,000 of 2,000 tokens", kT), false);
    STRIX_CHECK(ev.find("event")->as_string("event") == "resume" && ev.find("slot")->as_int("slot") == 0 &&
                    ev.find("msg")->as_string("msg") == "1,000 of 2,000 tokens",
                "a named prose line");
    // A non-finite number never breaks the object.
    const json::Value nan = parse_json_line(
        LogEvent(LogLevel::Info, "x", 1, 0).num("rate", std::nan(""), 1, "t/s").render(kJson, kT), false);
    STRIX_CHECK(nan.find("rate_tps")->is_null(), "NaN is null");
    const json::Value one = parse_json_line(
        LogEvent(LogLevel::Info, "done", 1, 0).rate("gen", 1, std::nan(""), 1).render(kJson, kT), false);
    STRIX_CHECK(one.find("gen_tok")->as_int("gen_tok") == 1 && one.find("gen_tps")->is_null(), "unknown rate is null");
    // Truncated UTF-8 at the end of a string.
    std::string out;
    detail::json_escape(out, std::string("ab\xd0", 3));
    expect_eq(out, "ab\\ufffd", "truncated sequence");
    out.clear();
    detail::json_escape(out, "\xed\xa0\x80\xf4\x90\x80\x80\xc0\xaf");  // a surrogate, past U+10FFFF, an overlong
    STRIX_CHECK(out.find("\\ufffd") != std::string::npos && out.find('\xed') == std::string::npos &&
                    out.find('\xf4') == std::string::npos && out.find('\xc0') == std::string::npos,
                "ill-formed sequences are replaced: ", out);
    std::printf("  [PASS] test_json\n");
}

// slog / slog_event / LogEvent::emit through the process's stderr: the filter, the thread's context, the style
// ($JOURNAL_STREAM unset and stderr a file: text with a timestamp, no colour).
void test_emit_and_filter() {
    CaptureStderr cap;
    set_log_format(LogFormat::Text);
    set_log_level(LogLevel::Info);
    slog(LogLevel::Debug, "hidden %d", 1);
    slog(LogLevel::Info, "shown %d", 2);
    {
        const LogScope scope(42, 3);
        slog_event(LogLevel::Debug, "resume", "hidden too");
        slog_event(LogLevel::Warning, "resume", "lost %s tokens", "1,234");
        LogEvent(LogLevel::Info, "done").word("finish", "length").num("total", 1.5, 2, "s").emit();
    }
    set_log_level(LogLevel::Error);
    slog(LogLevel::Warning, "hidden under error");
    slog(LogLevel::Error, "an error");
    set_log_level(LogLevel::Debug);
    set_log_format(LogFormat::Json);
    slog_event(LogLevel::Debug, "cache", "json now");
    set_log_format(LogFormat::Text);
    set_log_level(LogLevel::Info);
    const std::vector<std::string> l = lines_of(cap.text());
    STRIX_CHECK(l.size() == 5, "5 lines expected, got ", l.size(), ":\n", cap.text());
    // "2026-12-06 14:03:11.123 INF " - 24 characters of timestamp and a space, then the tag.
    for (size_t i = 0; i < 4; ++i)
        STRIX_CHECK(l[i].size() > 28 && l[i][4] == '-' && l[i][10] == ' ' && l[i][19] == '.' && l[i][23] == ' ',
                    "a text line starts with the timestamp: [", l[i], "]");
    STRIX_CHECK(l[0].substr(24) == "INF shown 2", "plain info: [", l[0], "]");
    STRIX_CHECK(l[1].substr(24) == "WRN req=42 slot=3 resume  lost 1,234 tokens", "event in scope: [", l[1], "]");
    STRIX_CHECK(l[2].substr(24) == "INF req=42 slot=3 done    length total=1.50s", "LogEvent in scope: [", l[2], "]");
    STRIX_CHECK(l[3].substr(24) == "ERR an error", "after the scope: no context: [", l[3], "]");
    const json::Value j = json::Value::parse(l[4]);
    STRIX_CHECK(j.find("event")->as_string("event") == "cache" && j.find("level")->as_string("level") == "debug",
                "the json switch applies to the next line");
    std::printf("  [PASS] test_emit_and_filter\n");
}

// Lines from many threads at once: every line whole (one write each), every thread's context its own.
void test_concurrent_lines() {
    CaptureStderr cap;
    set_log_level(LogLevel::Info);
    set_log_format(LogFormat::Json);
    constexpr int kThreads = 8, kLines = 200;
    std::vector<std::thread> th;
    for (int t = 0; t < kThreads; ++t)
        th.emplace_back([t] {
            const LogScope scope(1000 + t, t);
            const std::string pad(150 + 37 * t, (char)('a' + t));
            for (int i = 0; i < kLines; ++i)
                LogEvent(LogLevel::Info, "done").num("i", (long long)i).str("pad", pad).emit();
        });
    for (auto &x : th) x.join();
    set_log_format(LogFormat::Text);
    const std::vector<std::string> l = lines_of(cap.text());
    STRIX_CHECK(l.size() == (size_t)kThreads * kLines, "every line written: ", l.size());
    std::vector<int> next(kThreads, 0);
    for (const std::string &s : l) {
        const json::Value v = json::Value::parse(s);  // a torn line would not parse
        const int t = (int)v.find("slot")->as_int("slot");
        STRIX_CHECK(t >= 0 && t < kThreads && v.find("req")->as_int("req") == 1000 + t, "context per thread");
        STRIX_CHECK(v.find("pad")->as_string("pad") == std::string(150 + 37 * t, (char)('a' + t)), "pad intact");
        STRIX_CHECK(v.find("i")->as_int("i") == next[(size_t)t]++, "a thread's lines in its order");
    }
    std::printf("  [PASS] test_concurrent_lines\n");
}

void test_peer_overlap_formatting() {
    // 1. record_peer: ignores invalid ids / empty phases, preserves order, merges phases on duplicate req.
    std::vector<PeerOverlap> peers;
    record_peer(peers, 0, 0, true, false);
    record_peer(peers, -5, 1, false, true);
    record_peer(peers, 10, 0, false, false);
    STRIX_CHECK(peers.empty(), "invalid/empty peers ignored");

    record_peer(peers, 10, 0, true, false);
    record_peer(peers, 11, 1, false, true);
    record_peer(peers, 12, 2, true, false);
    record_peer(peers, 12, 99, false, true);  // merges decode into existing req=12, keeps slot=2
    STRIX_CHECK(peers.size() == 3, "merged duplicate peer: ", peers.size());
    STRIX_CHECK(peers[0].req == 10 && peers[0].slot == 0 && peers[0].prefill && !peers[0].decode, "peer 0");
    STRIX_CHECK(peers[1].req == 11 && peers[1].slot == 1 && !peers[1].prefill && peers[1].decode, "peer 1");
    STRIX_CHECK(peers[2].req == 12 && peers[2].slot == 2 && peers[2].prefill && peers[2].decode, "peer 2 merged");

    // 2. Empty peers produce an empty LogField, omitted cleanly in both text and json.
    const LogField empty_f = log_peers_field({});
    STRIX_CHECK(empty_f.text.empty() && empty_f.json.empty(), "empty peers field is empty");
    {
        const LogScope scope(5, 0);
        LogEvent ev(LogLevel::Info, "done");
        ev.word("finish", "stop").add(empty_f);
        const std::string t = ev.render({LogFormat::Text, false, false}, kT);
        STRIX_CHECK(t == "2026-12-06 14:03:11.123 INF req=5 slot=0 done    stop\n", "empty peers text: [", t, "]");
        const std::string j = ev.render({LogFormat::Json, false, false}, kT);
        const json::Value v = json::Value::parse(j);
        STRIX_CHECK(v.find("peers") == nullptr && v.find("req")->as_int("req") == 5, "empty peers json: [", j, "]");
    }

    // 3. Single and multi-peer formatting in text and json, plus reqlog.sh prefix isolation.
    const LogField one_p = log_peers_field({{10, 0, true, false}});
    const LogField one_d = log_peers_field({{11, 1, false, true}});
    const LogField one_pd = log_peers_field({{12, 2, true, true}});
    STRIX_CHECK(one_p.text == "with=req10(p)", "one p: ", one_p.text);
    STRIX_CHECK(one_d.text == "with=req11(d)", "one d: ", one_d.text);
    STRIX_CHECK(one_pd.text == "with=req12(p+d)", "one p+d: ", one_pd.text);

    {
        const LogScope scope(11, 1);
        LogEvent ev(LogLevel::Info, "done");
        ev.word("finish", "stop").add(log_peers_field(peers));
        const std::string t = ev.render({LogFormat::Text, false, false}, kT);
        STRIX_CHECK(t == "2026-12-06 14:03:11.123 INF req=11 slot=1 done    stop with=req10(p),req11(d),req12(p+d)\n",
                    "multi peer text: [", t, "]");
        const std::string j = ev.render({LogFormat::Json, false, false}, kT);
        const json::Value v = json::Value::parse(j);
        STRIX_CHECK(v.find("req")->as_int("req") == 11 && v.find("slot")->as_int("slot") == 1, "req/slot");
        const auto &arr = v.find("peers")->as_array("peers");
        STRIX_CHECK(arr.size() == 3, "3 peers in json");
        STRIX_CHECK(arr[0].find("req")->as_int("req") == 10 && arr[0].find("slot")->as_int("slot") == 0 &&
                        arr[0].find("phase")->as_string("phase") == "prefill", "json peer 0");
        STRIX_CHECK(arr[1].find("req")->as_int("req") == 11 && arr[1].find("slot")->as_int("slot") == 1 &&
                        arr[1].find("phase")->as_string("phase") == "decode", "json peer 1");
        STRIX_CHECK(arr[2].find("req")->as_int("req") == 12 && arr[2].find("slot")->as_int("slot") == 2 &&
                        arr[2].find("phase")->as_string("phase") == "prefill+decode", "json peer 2");
    }
    std::printf("  [PASS] test_peer_overlap_formatting\n");
}

// Minimal byte-level BPE tokenizer.json on disk for Engine host tests (RAII cleanup).
struct TempTokenizerFile {
    std::string path;
    TempTokenizerFile() {
        path = "/tmp/strix_test_tok_" + std::to_string((long long)::getpid()) + ".json";
        // GPT-2 byte -> Unicode code point mapping (same as serve/tokenizer.cpp).
        std::vector<uint32_t> b2c(256);
        uint32_t next = 256;
        for (uint32_t b = 0; b < 256; ++b) {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            b2c[b] = printable ? b : next++;
        }
        auto cp_utf8 = [](uint32_t cp) {
            std::string s;
            if (cp < 0x80) {
                s += (char)cp;
            } else if (cp < 0x800) {
                s += (char)(0xC0 | (cp >> 6));
                s += (char)(0x80 | (cp & 0x3F));
            } else {
                s += (char)(0xE0 | (cp >> 12));
                s += (char)(0x80 | ((cp >> 6) & 0x3F));
                s += (char)(0x80 | (cp & 0x3F));
            }
            return s;
        };
        auto json_esc = [](std::string_view in) {
            std::string out = "\"";
            for (unsigned char c : in) {
                if (c == '"') out += "\\\"";
                else if (c == '\\') out += "\\\\";
                else out += (char)c;
            }
            out += '"';
            return out;
        };
        std::ofstream f(path);
        STRIX_CHECK(f.good(), "TempTokenizerFile open failed");
        f << "{\n"
          << "  \"model\": {\"type\": \"BPE\", \"unk_token\": null, \"byte_fallback\": false, "
             "\"ignore_merges\": false, \"continuing_subword_prefix\": \"\", \"end_of_word_suffix\": \"\", "
             "\"dropout\": null, \"vocab\": {\n";
        for (int b = 0; b < 256; ++b)
            f << "    " << json_esc(cp_utf8(b2c[(size_t)b])) << ": " << b << (b < 255 ? "," : "") << "\n";
        f << "  }, \"merges\": []},\n"
          << "  \"normalizer\": {\"type\": \"NFC\"},\n"
          << "  \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [\n"
          << "    {\"type\": \"Split\", \"pattern\": {\"Regex\": "
             "\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{L}\\\\p{M}]+|\\\\p{N}| "
             "?[^\\\\s\\\\p{L}\\\\p{M}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"}, "
             "\"behavior\": \"Isolated\", \"invert\": false},\n"
          << "    {\"type\": \"ByteLevel\"}\n"
          << "  ]},\n"
          << "  \"decoder\": {\"type\": \"ByteLevel\"},\n"
          << "  \"added_tokens\": [\n";
        const char *added[] = {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "</think>", "<tool_call>", "</tool_call>"};
        for (int i = 0; i < 6; ++i) {
            f << "    {\"id\": " << (256 + i) << ", \"content\": \"" << added[i]
              << "\", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false}"
              << (i < 5 ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
    }
    ~TempTokenizerFile() { std::remove(path.c_str()); }
};

class FakeMultiSlotBackend : public LmBackend {
public:
    FakeMultiSlotBackend(int64_t vocab, int32_t emit_tok, int32_t b_prompt_tok)
        : vocab_(vocab), emit_tok_(emit_tok), b_prompt_tok_(b_prompt_tok) {}
    int n_seqs() const override { return 2; }
    int64_t capacity() const override { return 4096; }
    int64_t max_chunk() const override { return 512; }
    int64_t logits_row() const override { return vocab_; }
    int64_t pos() const override { return pos(0); }
    int64_t pos(int seq) const override {
        check_seq(seq, "pos");
        std::lock_guard<std::mutex> lk(mu_);
        return (int64_t)ctx_[(size_t)seq].size();
    }
    void reset() override {
        std::lock_guard<std::mutex> lk(mu_);
        for (int s = 0; s < 2; ++s) ctx_[(size_t)s].clear(), snaps_[(size_t)s].clear();
    }
    void reset(int seq) override {
        check_seq(seq, "reset");
        std::lock_guard<std::mutex> lk(mu_);
        ctx_[(size_t)seq].clear();
        snaps_[(size_t)seq].clear();
    }
    std::vector<float> forward(const std::vector<int32_t> &ids, bool want_logits) override {
        return forward_seq_raw(0, ids, want_logits ? 1 : 0);
    }
    LogitRows forward_rows(int seq, const std::vector<int32_t> &ids, int64_t n_logits, bool, int64_t,
                           const LogitMasks * = nullptr) override {
        check_seq(seq, "forward_rows");
        return LogitRows::from_full(forward_seq_raw(seq, ids, n_logits), vocab_);
    }
    std::vector<float> forward_seq_raw(int seq, const std::vector<int32_t> &ids, int64_t n_logits) {
        std::lock_guard<std::mutex> lk(mu_);
        auto &c = ctx_[(size_t)seq];
        c.insert(c.end(), ids.begin(), ids.end());
        if ((int64_t)ids.size() > 1 && ids[0] == b_prompt_tok_) {
            if (++b_prefill_calls >= 2) b_prefill_cv.notify_all();
        }
        std::vector<float> out((size_t)(n_logits * vocab_), 0.0f);
        for (int64_t r = 0; r < n_logits; ++r) out[(size_t)(r * vocab_ + emit_tok_)] = 10.0f;
        return out;
    }
    std::vector<LogitRows> verify_batch(const std::vector<VerifyRun> &runs, bool, int64_t) override {
        std::lock_guard<std::mutex> lk(mu_);
        max_verify_batch_runs = std::max(max_verify_batch_runs, runs.size());
        std::vector<LogitRows> out;
        for (const VerifyRun &run : runs) {
            check_seq(run.seq, "verify_batch");
            auto &c = ctx_[(size_t)run.seq];
            pending_prev_pos_[(size_t)run.seq] = (int64_t)c.size();
            c.insert(c.end(), run.ids.begin(), run.ids.end());
            std::vector<float> full((size_t)(run.ids.size() * (size_t)vocab_), 0.0f);
            for (size_t r = 0; r < run.ids.size(); ++r) full[r * (size_t)vocab_ + (size_t)emit_tok_] = 10.0f;
            out.push_back(LogitRows::from_full(std::move(full), vocab_));
        }
        return out;
    }
    void keep_verify(int seq, int64_t rows, int32_t) override {
        check_seq(seq, "keep_verify");
        std::lock_guard<std::mutex> lk(mu_);
        ctx_[(size_t)seq].resize((size_t)(pending_prev_pos_[(size_t)seq] + rows));
    }
    void drop_verify(int seq) override {
        check_seq(seq, "drop_verify");
        std::lock_guard<std::mutex> lk(mu_);
        ctx_[(size_t)seq].resize((size_t)pending_prev_pos_[(size_t)seq]);
    }
    void save_snapshot(int slot) override { save_snapshot(0, slot); }
    void save_snapshot(int seq, int slot) override {
        check_seq(seq, "save_snapshot");
        std::lock_guard<std::mutex> lk(mu_);
        snaps_[(size_t)seq][slot] = ctx_[(size_t)seq];
    }
    int64_t snapshot_pos(int slot) const override { return snapshot_pos(0, slot); }
    int64_t snapshot_pos(int seq, int slot) const override {
        check_seq(seq, "snapshot_pos");
        std::lock_guard<std::mutex> lk(mu_);
        auto it = snaps_[(size_t)seq].find(slot);
        return it == snaps_[(size_t)seq].end() ? -1 : (int64_t)it->second.size();
    }
    bool can_restore_snapshot(int slot) const override { return can_restore_snapshot(0, slot); }
    bool can_restore_snapshot(int seq, int slot) const override {
        check_seq(seq, "can_restore_snapshot");
        std::lock_guard<std::mutex> lk(mu_);
        return snaps_[(size_t)seq].count(slot) != 0;
    }
    void restore_snapshot(int slot) override { restore_snapshot(0, slot); }
    void restore_snapshot(int seq, int slot) override {
        check_seq(seq, "restore_snapshot");
        std::lock_guard<std::mutex> lk(mu_);
        ctx_[(size_t)seq] = snaps_[(size_t)seq].at(slot);
    }
    void export_snapshot(int, HostBuffer &, int64_t) override { STRIX_FAIL("no export"); }
    uint64_t snapshot_bytes(int, int64_t) const override { return 0; }
    void import_state(const HostBuffer &, int64_t, int64_t) override { STRIX_FAIL("no import"); }
    std::string state_fingerprint() const override { return "fake-multi"; }
    std::string describe() const override { return "fake 2-slot backend"; }

    void wait_b_prefill(int min_calls) {
        std::unique_lock<std::mutex> lk(mu_);
        b_prefill_cv.wait_for(lk, std::chrono::seconds(5), [&] { return b_prefill_calls >= min_calls; });
    }
    void reset_counters() {
        std::lock_guard<std::mutex> lk(mu_);
        b_prefill_calls = 0;
        max_verify_batch_runs = 0;
    }
    size_t max_verify_batch() const {
        std::lock_guard<std::mutex> lk(mu_);
        return max_verify_batch_runs;
    }

private:
    int64_t vocab_;
    int32_t emit_tok_;
    int32_t b_prompt_tok_;
    mutable std::mutex mu_;
    std::condition_variable b_prefill_cv;
    int b_prefill_calls = 0;
    size_t max_verify_batch_runs = 0;
    std::vector<int32_t> ctx_[2];
    int64_t pending_prev_pos_[2] = {};
    std::map<int, std::vector<int32_t>> snaps_[2];
};

struct TestSink : public GenerationSink {
    std::promise<GenerationResult> done;
    std::function<void()> on_first_token;
    bool fired = false;
    void on_start() override {}
    void on_events(std::vector<OutputEvent> &) override {
        if (!fired) {
            fired = true;
            if (on_first_token) on_first_token();
        }
    }
    void on_done(const GenerationResult &r) override { done.set_value(r); }
    bool cancelled() override { return false; }
};

void test_engine_concurrent_peers_and_shared_chunks() {
    TempTokenizerFile tok_file;
    const Tokenizer tok(tok_file.path);
    const int32_t tok_a = tok.encode("a").at(0);
    const int32_t tok_b = tok.encode("b").at(0);

    auto run_mode = [&](LogFormat fmt) {
        FakeMultiSlotBackend be(tok.size(), tok_a, tok_b);
        Engine::Options opts;
        opts.shared_chunk = 128;  // < max_chunk (512) so concurrent prefill clamps
        opts.think_nudge = false;

        set_log_level(LogLevel::Debug);
        set_log_format(fmt);
        CaptureStderr cap;
        GenerationResult res_solo, res_a, res_b;
        {
            Engine engine(be, tok, opts);

            // Subcase A: solo request (no peers, no shared chunks).
            {
                GenerationRequest req;
                req.id = 101;
                req.stream = true;
                req.prompt.assign(16, tok_a);
                req.max_tokens = 4;
                req.sampling.temperature = 0.0, req.sampling.top_k = 1, req.sampling.top_p = 1.0;
                req.log.route = {log_word("method", "POST"), log_word("path", "/v1/chat/completions"),
                                 log_flag("stream", true)};
                auto sink = std::make_shared<TestSink>();
                auto fut = sink->done.get_future();
                engine.submit(req, sink);
                res_solo = fut.get();
                STRIX_CHECK(res_solo.error.empty(), "solo error: ", res_solo.error);
                STRIX_CHECK(res_solo.concurrent_peers.empty(), "solo has no concurrent peers");
                STRIX_CHECK(res_solo.shared_prefill_chunks == 0, "solo has 0 shared chunks");
            }

            // Subcase B: Req 201 decodes on slot 0 while Req 202 prefills 600 tokens on slot 1.
            be.reset_counters();
            std::promise<void> a_decoding;
            auto a_decoding_fut = a_decoding.get_future();

            auto sink_a = std::make_shared<TestSink>();
            sink_a->on_first_token = [&] {
                a_decoding.set_value();
                // Hold Req 201 in decode outside GpuArbiter lock until Req 202 runs >= 2 clamped prefill chunks.
                be.wait_b_prefill(2);
            };
            auto fut_a = sink_a->done.get_future();

            GenerationRequest req_a;
            req_a.id = 201;
            req_a.stream = true;
            req_a.prompt.assign(16, tok_a);
            req_a.max_tokens = 12;
            req_a.sampling.temperature = 0.0, req_a.sampling.top_k = 1, req_a.sampling.top_p = 1.0;
            req_a.log.route = {log_word("method", "POST"), log_word("path", "/v1/chat/completions"),
                               log_flag("stream", true)};
            engine.submit(req_a, sink_a);

            a_decoding_fut.get();  // Req 201 is now actively decoding on slot 0

            auto sink_b = std::make_shared<TestSink>();
            auto fut_b = sink_b->done.get_future();
            GenerationRequest req_b;
            req_b.id = 202;
            req_b.stream = true;
            req_b.prompt.assign(600, tok_b);
            req_b.max_tokens = 6;
            req_b.sampling.temperature = 0.0, req_b.sampling.top_k = 1, req_b.sampling.top_p = 1.0;
            req_b.log.route = {log_word("method", "POST"), log_word("path", "/v1/chat/completions"),
                               log_flag("stream", true)};
            engine.submit(req_b, sink_b);

            res_a = fut_a.get();
            res_b = fut_b.get();
        }

        STRIX_CHECK(res_a.error.empty() && res_b.error.empty(), "concurrent errors: ", res_a.error, " / ", res_b.error);
        STRIX_CHECK(res_b.shared_prefill_chunks >= 2, "expected shared_prefill_chunks >= 2, got ",
                    res_b.shared_prefill_chunks);
        bool b_saw_a_dec = false;
        for (const PeerOverlap &p : res_b.concurrent_peers)
            if (p.req == 201 && p.decode) b_saw_a_dec = true;
        STRIX_CHECK(b_saw_a_dec, "req 202 should record req 201 decoding");
        bool a_saw_b_pre = false;
        for (const PeerOverlap &p : res_a.concurrent_peers)
            if (p.req == 202 && p.prefill) a_saw_b_pre = true;
        STRIX_CHECK(a_saw_b_pre, "req 201 should record req 202 prefilling");

        const std::vector<std::string> lines = lines_of(cap.text());
        if (fmt == LogFormat::Text) {
            bool saw_solo_done = false, saw_b_start = false, saw_b_prefill = false, saw_b_done = false, saw_a_done = false;
            for (const std::string &ln : lines) {
                if (ln.find("req=101 ") != std::string::npos) {
                    STRIX_CHECK(ln.find("with=") == std::string::npos, "solo text must not have with=: ", ln);
                    STRIX_CHECK(ln.find("shared_chunks=") == std::string::npos, "solo text must not have shared_chunks: ", ln);
                    if (ln.find("done ") != std::string::npos) saw_solo_done = true;
                }
                if (ln.find("req=202 ") != std::string::npos) {
                    if (ln.find("start ") != std::string::npos && ln.find("with=req201(d)") != std::string::npos)
                        saw_b_start = true;
                    if (ln.find("prefill ") != std::string::npos && ln.find("shared_chunks=") != std::string::npos)
                        saw_b_prefill = true;
                    if (ln.find("done ") != std::string::npos && ln.find("with=req201(d)") != std::string::npos)
                        saw_b_done = true;
                }
                if (ln.find("req=201 ") != std::string::npos && ln.find("done ") != std::string::npos &&
                    ln.find("with=req202(p") != std::string::npos) {
                    saw_a_done = true;
                }
            }
            STRIX_CHECK(saw_solo_done && saw_b_start && saw_b_prefill && saw_b_done && saw_a_done,
                        "missing expected text log lines");
        } else {
            bool saw_solo_done = false, saw_b_start = false, saw_b_prefill = false, saw_b_done = false, saw_a_done = false;
            for (const std::string &ln : lines) {
                const json::Value v = json::Value::parse(ln);  // every line must be valid JSON
                const json::Value *req_v = v.find("req");
                if (!req_v) continue;
                const int64_t r = req_v->as_int("req");
                const std::string ev = v.find("event") ? v.find("event")->as_string("event") : "";
                if (r == 101) {
                    STRIX_CHECK(v.find("peers") == nullptr && v.find("shared_chunks") == nullptr,
                                "solo json must not have peers/shared_chunks: ", ln);
                    if (ev == "done") saw_solo_done = true;
                } else if (r == 202) {
                    if (ev == "start" && v.find("peers")) {
                        const auto &arr = v.find("peers")->as_array("peers");
                        if (arr.size() == 1 && arr[0].find("req")->as_int("req") == 201 &&
                            arr[0].find("slot")->as_int("slot") >= 0 &&
                            arr[0].find("phase")->as_string("phase") == "decode")
                            saw_b_start = true;
                    }
                    if (ev == "prefill" && v.find("shared_chunks") &&
                        v.find("shared_chunks")->as_int("shared_chunks") >= 2)
                        saw_b_prefill = true;
                    if (ev == "done" && v.find("peers")) {
                        const auto &arr = v.find("peers")->as_array("peers");
                        if (arr.size() == 1 && arr[0].find("req")->as_int("req") == 201 &&
                            arr[0].find("phase")->as_string("phase") == "decode")
                            saw_b_done = true;
                    }
                } else if (r == 201 && ev == "done" && v.find("peers")) {
                    const auto &arr = v.find("peers")->as_array("peers");
                    for (const auto &el : arr) {
                        if (el.find("req")->as_int("req") == 202 &&
                            el.find("phase")->as_string("phase").find("prefill") != std::string::npos)
                            saw_a_done = true;
                    }
                }
            }
            STRIX_CHECK(saw_solo_done && saw_b_start && saw_b_prefill && saw_b_done && saw_a_done,
                        "missing expected json log lines");
        }
    };

    run_mode(LogFormat::Text);
    run_mode(LogFormat::Json);
    set_log_level(LogLevel::Info);
    set_log_format(LogFormat::Text);
    std::printf("  [PASS] test_engine_concurrent_peers_and_shared_chunks\n");
}

void test_ar_multislot_batching_and_drr() {
    TempTokenizerFile tok_file;
    const Tokenizer tok(tok_file.path);
    const int32_t tok_a = tok.encode("a").at(0);
    const int32_t tok_b = tok.encode("b").at(0);

    FakeMultiSlotBackend be(tok.size(), tok_a, tok_b);
    STRIX_CHECK(!be.has_mtp(), "FakeMultiSlotBackend must have has_mtp() == false for AR test");
    Engine::Options opts;
    opts.shared_chunk = 256;  // > 128 so prefill chunks run as GpuArbiter::Kind::Prefill and exercise DRR yield
    opts.think_nudge = false;

    Engine engine(be, tok, opts);

    be.reset_counters();
    std::promise<void> a_decoding;
    auto a_decoding_fut = a_decoding.get_future();
    auto sink_a = std::make_shared<TestSink>();
    sink_a->on_first_token = [&] {
        a_decoding.set_value();
        be.wait_b_prefill(2);
    };
    auto fut_a = sink_a->done.get_future();

    GenerationRequest req_a;
    req_a.id = 301;
    req_a.stream = true;
    req_a.prompt.assign(16, tok_a);
    req_a.max_tokens = 24;
    req_a.sampling.temperature = 0.0, req_a.sampling.top_k = 1, req_a.sampling.top_p = 1.0;
    engine.submit(req_a, sink_a);

    a_decoding_fut.get();

    auto sink_b = std::make_shared<TestSink>();
    auto fut_b = sink_b->done.get_future();
    GenerationRequest req_b;
    req_b.id = 302;
    req_b.stream = true;
    req_b.prompt.assign(600, tok_b);
    req_b.max_tokens = 24;
    req_b.sampling.temperature = 0.0, req_b.sampling.top_k = 1, req_b.sampling.top_p = 1.0;
    engine.submit(req_b, sink_b);

    const GenerationResult res_a = fut_a.get();
    const GenerationResult res_b = fut_b.get();
    STRIX_CHECK(res_a.error.empty() && res_b.error.empty(), "AR multislot errors: ", res_a.error, " / ", res_b.error);
    STRIX_CHECK(res_b.shared_prefill_chunks >= 2, "expected shared_prefill_chunks >= 2, got ",
                res_b.shared_prefill_chunks);
    STRIX_CHECK(be.max_verify_batch() == 2, "expected batched 2-slot AR verify (overlap=2), got ",
                be.max_verify_batch());
    std::printf("  [PASS] test_ar_multislot_batching_and_drr\n");
}

}  // namespace

int main() {
    ::setenv("TZ", "UTC", 1);
    ::tzset();
    ::unsetenv("JOURNAL_STREAM");  // before the first line: log_to_journal() caches
    std::printf("Running log tests...\n");
    test_parse_names();
    test_text_prefixes();
    test_log_scope();
    test_event_text();
    test_json();
    test_emit_and_filter();
    test_concurrent_lines();
    test_peer_overlap_formatting();
    test_engine_concurrent_peers_and_shared_chunks();
    test_ar_multislot_batching_and_drr();
    std::printf("All log tests passed!\n");
    return 0;
}
