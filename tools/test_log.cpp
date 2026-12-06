// common/log.hpp, host only: level filtering, the text prefix (journal / timestamp + tag / colour), the request
// context (req=<id> slot=<n>, slot=-), structured events and the json format (escaping, field shape), and whole
// lines under concurrent writers. The process's own stderr is captured into a file for the slog / emit cases.

#include "common/check.hpp"
#include "common/log.hpp"
#include "serve/json.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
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
    std::printf("All log tests passed!\n");
    return 0;
}
