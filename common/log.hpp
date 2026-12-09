#pragma once

// Log lines for the server and the libraries it runs (serve/, runtime/): one line per event, written whole (one
// fwrite on unbuffered stderr - stdio locks the stream for the call), so lines from concurrent threads never mix.
//
// Levels (most to least severe): error, warn, info, debug. The log-level setting filters at the source: a line less
// severe than it isn't formatted or printed (log_enabled is the early-out; a caller that builds strings for a line
// puts that work behind it too). info: the startup summary and two lines per request (start, done); debug adds the
// detail - the full config, the memory breakdown, a request's routing, resume, sampling, MTP / suffix / PLE, cache
// saves - and the prompt cache writer's lines. serve/log.hpp has the number formats on top.
//
// Request context: a slot's worker sets LogContext (request id, slot) for the request it runs, and every line that
// thread logs meanwhile - here, in the prompt cache, in the runtime - starts "req=<id> slot=<n>", so one request's
// lines read apart however many slots interleave (tools/reqlog.sh <id>). A line about a request from another
// thread (queued, refused before the engine) names it explicitly, with slot=- (no slot yet; json "slot":null).
//
// Format (log-format): text (the default) or json.
//   text under systemd (stderr is the journal: $JOURNAL_STREAM names stderr's device:inode - a terminal started from
//        a desktop session inherits the variable, so it alone isn't enough): "<N>" then the line. journald strips
//        the syslog priority prefix and stores it as the entry's priority - journalctl colours errors and warnings,
//        `journalctl -p info` hides debug, and it keeps its own timestamp.
//   text anywhere else: "2026-12-06 14:03:11.123 INF " then the line (INF / WRN / ERR / DBG); the tag is coloured
//        when stderr is a terminal and NO_COLOR is unset (no-color.org).
//   json: one object per line, {"ts":"2026-12-06T14:03:11.123+01:00","level":"info","req":12,"slot":1,
//        "event":"done", then the fields or "msg":"..."}; req / slot / event only when the line has them. Under
//        systemd the "<N>" prefix stays, so the journal's priority still works and its MESSAGE is the bare object.
//
// Three ways to log: slog(level, printf...) - a plain line ("msg"); slog_event(level, "resume", printf...) - a named
// line of prose ("event":"resume","msg":...); LogEvent - a named line of key=value fields (a request's start and
// done): text "req=12 slot=1 done    stop total=6.68s ttft=1.27s", json typed members ("total_s":6.68).

#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <string_view>
#include <vector>

#include "common/check.hpp"

namespace strix {

enum class LogLevel { Error = 3, Warning = 4, Info = 6, Debug = 7 };  // the values are the syslog priorities
enum class LogFormat { Text = 0, Json = 1 };

// The least severe level printed (log-level; default info). Set once at startup, read by every thread.
inline std::atomic<int> &log_threshold() {
    static std::atomic<int> t{(int)LogLevel::Info};
    return t;
}
inline bool log_enabled(LogLevel level) { return (int)level <= log_threshold().load(std::memory_order_relaxed); }
inline void set_log_level(LogLevel level) {
    STRIX_CHECK(level == LogLevel::Error || level == LogLevel::Warning || level == LogLevel::Info || level == LogLevel::Debug,
                "set_log_level: level ", (int)level, " is not one of 3 / 4 / 6 / 7");
    log_threshold().store((int)level, std::memory_order_relaxed);
}

// "error" / "warn" / "info" / "debug" (log-level's values) and back.
inline LogLevel parse_log_level(const std::string &name) {
    if (name == "error") return LogLevel::Error;
    if (name == "warn") return LogLevel::Warning;
    if (name == "info") return LogLevel::Info;
    if (name == "debug") return LogLevel::Debug;
    STRIX_FAIL("parse_log_level: log-level '", name, "', expected error, warn, info or debug");
}
inline const char *log_level_name(LogLevel level) {
    switch (level) {
    case LogLevel::Error: return "error";
    case LogLevel::Warning: return "warn";
    case LogLevel::Info: return "info";
    case LogLevel::Debug: return "debug";
    }
    STRIX_FAIL("log_level_name: level ", (int)level, " is not one of 3 / 4 / 6 / 7");
}

// The line format (log-format; default text). Set once at startup, before the first line.
inline std::atomic<int> &log_format_setting() {
    static std::atomic<int> f{(int)LogFormat::Text};
    return f;
}
inline LogFormat log_format() { return (LogFormat)log_format_setting().load(std::memory_order_relaxed); }
inline void set_log_format(LogFormat format) {
    STRIX_CHECK(format == LogFormat::Text || format == LogFormat::Json, "set_log_format: format ", (int)format,
                " is not text (0) or json (1)");
    log_format_setting().store((int)format, std::memory_order_relaxed);
}
// "text" / "json" (log-format's values) and back.
inline LogFormat parse_log_format(const std::string &name) {
    if (name == "text") return LogFormat::Text;
    if (name == "json") return LogFormat::Json;
    STRIX_FAIL("parse_log_format: log-format '", name, "', expected text or json");
}
inline const char *log_format_name(LogFormat format) { return format == LogFormat::Json ? "json" : "text"; }

inline bool log_to_journal() {
    static const bool on = [] {
        const char *js = std::getenv("JOURNAL_STREAM");
        unsigned long long dev = 0, ino = 0;
        struct stat st {};
        return js && std::sscanf(js, "%llu:%llu", &dev, &ino) == 2 && ::fstat(2, &st) == 0 &&
               (unsigned long long)st.st_dev == dev && (unsigned long long)st.st_ino == ino;
    }();
    return on;
}

// The text format's level tag in colour: stderr is a terminal, NO_COLOR unset or empty, TERM not "dumb", and not the
// journal (journalctl colours by priority itself).
inline bool log_color() {
    static const bool on = [] {
        const char *no_color = std::getenv("NO_COLOR"), *term = std::getenv("TERM");
        return !log_to_journal() && ::isatty(2) == 1 && !(no_color && *no_color) &&
               !(term && std::strcmp(term, "dumb") == 0);
    }();
    return on;
}

// How a line renders: the format, the journal's "<N>" prefix (instead of the timestamp and tag), the colour.
struct LogStyle {
    LogFormat format = LogFormat::Text;
    bool journal = false;
    bool color = false;
};
inline LogStyle log_style() { return {log_format(), log_to_journal(), log_color()}; }

// The request a thread's lines are about: req 0 = none, slot -1 = none (with a request: not on a slot yet).
struct LogContext {
    int64_t req = 0;
    int slot = -1;
};
inline LogContext &log_context() {
    thread_local LogContext c;
    return c;
}
// The thread's context for a scope (a request running on its slot); the one before comes back at the end.
class LogScope {
public:
    LogScope(int64_t req, int slot) : saved_(log_context()) { log_context() = {req, slot}; }
    ~LogScope() { log_context() = saved_; }
    LogScope(const LogScope &) = delete;
    LogScope &operator=(const LogScope &) = delete;

private:
    LogContext saved_;
};

namespace detail {

// The length of the well-formed UTF-8 sequence at s[i] (2-4), 0 if it isn't one (Unicode Table 3-7: no overlongs, no
// surrogates, nothing past U+10FFFF).
inline size_t utf8_len(std::string_view s, size_t i) {
    const auto at = [&](size_t k) -> unsigned { return i + k < s.size() ? (unsigned char)s[i + k] : 0u; };
    const auto cont = [&](size_t k, unsigned lo, unsigned hi) { return at(k) >= lo && at(k) <= hi; };
    const unsigned c = at(0);
    if (c >= 0xc2 && c <= 0xdf) return cont(1, 0x80, 0xbf) ? 2 : 0;
    if (c >= 0xe0 && c <= 0xef)
        return cont(1, c == 0xe0 ? 0xa0 : 0x80, c == 0xed ? 0x9f : 0xbf) && cont(2, 0x80, 0xbf) ? 3 : 0;
    if (c >= 0xf0 && c <= 0xf4)
        return cont(1, c == 0xf0 ? 0x90 : 0x80, c == 0xf4 ? 0x8f : 0xbf) && cont(2, 0x80, 0xbf) && cont(3, 0x80, 0xbf)
                   ? 4
                   : 0;
    return 0;
}

// A JSON string's body: quotes, backslashes and control characters escaped, a byte that isn't well-formed UTF-8
// (a truncated line, raw bytes from a client) as U+FFFD - the object stays valid for any parser.
inline void json_escape(std::string &out, std::string_view s) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        if (c >= 0x80) {
            const size_t n = utf8_len(s, i);
            if (n == 0) out += "\\ufffd", ++i;
            else out.append(s.data() + i, n), i += n;
            continue;
        }
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20 || c == 0x7f) out += "\\u00", out += hex[c >> 4], out += hex[c & 15];
            else out += (char)c;
        }
        ++i;
    }
}
inline std::string json_string(std::string_view s) {
    std::string out = "\"";
    json_escape(out, s);
    return out + '"';
}

// A text-format value: as is when it is one plain word, else quoted with the JSON escapes (empty, spaces, '=', '"',
// '\', control characters) - so `key=value` pairs split on spaces and a value never breaks the line.
inline void text_value(std::string &out, std::string_view s) {
    bool plain = !s.empty();
    for (const unsigned char c : s) plain = plain && c > 0x20 && c != 0x7f && c != '"' && c != '=' && c != '\\';
    if (plain) {
        out.append(s);
        return;
    }
    out += '"';
    json_escape(out, s);
    out += '"';
}

// A text-format message: as is, but a control character (a newline in an exception's text) escaped - one event,
// one line.
inline void text_message(std::string &out, std::string_view s) {
    static const char hex[] = "0123456789abcdef";
    for (const char ch : s) {
        const unsigned char c = (unsigned char)ch;
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if ((c < 0x20 && c != '\t') || c == 0x7f) out += "\\x", out += hex[c >> 4], out += hex[c & 15];
        else out += ch;
    }
}

// Local time with milliseconds: "2026-12-06 14:03:11.123" (text) or "2026-12-06T14:03:11.123+01:00" (json, RFC 3339).
inline void append_timestamp(std::string &out, std::chrono::system_clock::time_point tp, bool iso) {
    const long long ms_total = std::chrono::duration_cast<std::chrono::milliseconds>(tp.time_since_epoch()).count();
    std::time_t secs = (std::time_t)(ms_total / 1000);
    int ms = (int)(ms_total % 1000);
    if (ms < 0) ms += 1000, --secs;
    std::tm tm{};
    ::localtime_r(&secs, &tm);
    char buf[64];
    size_t n = std::strftime(buf, sizeof buf, iso ? "%Y-%m-%dT%H:%M:%S" : "%Y-%m-%d %H:%M:%S", &tm);
    n += (size_t)std::snprintf(buf + n, sizeof buf - n, ".%03d", ms);
    out.append(buf, n);
    if (!iso) return;
    char z[16];
    if (std::strftime(z, sizeof z, "%z", &tm) == 5) out.append(z, 3), out += ':', out.append(z + 3, 2);  // +0100 -> +01:00
    else out += 'Z';
}

inline const char *level_tag(LogLevel level) {
    return level == LogLevel::Error ? "ERR" : level == LogLevel::Warning ? "WRN" : level == LogLevel::Info ? "INF" : "DBG";
}
inline const char *level_color(LogLevel level) {
    return level == LogLevel::Error     ? "\x1b[1;31m"  // bold red
           : level == LogLevel::Warning ? "\x1b[33m"    // yellow
           : level == LogLevel::Info    ? "\x1b[32m"    // green
                                        : "\x1b[90m";   // grey
}

// The text format's event column: names up to 7 characters line up ("start   POST", "done    stop").
constexpr size_t kEventWidth = 7;

// One whole line, newline included. text: what follows the request prefix and the event (text format); json: the
// object's members after the fixed ones ("\"k\":v,..." or empty; json format). Only the one the style uses is read.
inline std::string render_line(const LogStyle &st, LogLevel level, const LogContext &ctx, const char *event,
                               std::string_view text, std::string_view json, std::chrono::system_clock::time_point tp) {
    std::string out;
    out.reserve(96 + (st.format == LogFormat::Json ? json.size() : text.size()));
    if (st.journal) out += '<', out += std::to_string((int)level), out += '>';
    const bool has_event = event != nullptr && *event != '\0';
    if (st.format == LogFormat::Json) {
        out += "{\"ts\":\"";
        append_timestamp(out, tp, /*iso=*/true);
        out += "\",\"level\":\"", out += log_level_name(level), out += '"';
        if (ctx.req > 0) out += ",\"req\":", out += std::to_string(ctx.req);
        if (ctx.req > 0 || ctx.slot >= 0) out += ",\"slot\":", out += ctx.slot >= 0 ? std::to_string(ctx.slot) : "null";
        if (has_event) out += ",\"event\":", out += json_string(event);
        if (!json.empty()) out += ',', out += json;
        out += "}\n";
        return out;
    }
    if (!st.journal) {
        if (st.color) out += "\x1b[2m";
        append_timestamp(out, tp, /*iso=*/false);
        if (st.color) out += "\x1b[0m";
        out += ' ';
        if (st.color) out += level_color(level);
        out += level_tag(level);
        if (st.color) out += "\x1b[0m";
        out += ' ';
    }
    if (ctx.req > 0)
        out += "req=", out += std::to_string(ctx.req), out += " slot=", out += ctx.slot >= 0 ? std::to_string(ctx.slot) : "-",
            out += ' ';
    else if (ctx.slot >= 0)
        out += "slot=", out += std::to_string(ctx.slot), out += ' ';
    if (has_event) {
        const size_t n = std::strlen(event);
        out += event;
        out.append(n < kEventWidth ? kEventWidth - n : 0, ' ');
        out += ' ';
    }
    out += text;
    while (!out.empty() && out.back() == ' ') out.pop_back();  // an event with nothing after it
    out += '\n';
    return out;
}

// A plain or named message line in the style's format.
inline std::string render_message(const LogStyle &st, LogLevel level, const LogContext &ctx, const char *event,
                                  std::string_view msg, std::chrono::system_clock::time_point tp) {
    std::string body;
    body.reserve(msg.size() + 16);
    if (st.format == LogFormat::Json) {
        body += "\"msg\":\"";
        json_escape(body, msg);
        body += '"';
        return render_line(st, level, ctx, event, {}, body, tp);
    }
    text_message(body, msg);
    return render_line(st, level, ctx, event, body, {}, tp);
}

inline void write_line(const std::string &line) { std::fwrite(line.data(), 1, line.size(), stderr); }

inline void vlog(LogLevel level, const char *event, const char *fmt, va_list ap) {
    char buf[2048];
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    write_line(render_message(log_style(), level, log_context(), event, buf, std::chrono::system_clock::now()));
}

// "total" + "s" -> "total_s"; "t/s" -> "_tps", "%" -> "_pct": a json key carries the unit the text value shows.
inline std::string json_key(std::string_view key, std::string_view unit) {
    std::string k(key);
    if (unit.empty()) return k;
    k += '_';
    for (const char c : unit) k += c == '%' ? std::string("pct") : c == '/' ? std::string("p") : std::string(1, (char)std::tolower((unsigned char)c));
    return k;
}
inline std::string fixed(double v, int decimals) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*f", decimals, v);
    return buf;
}

}  // namespace detail

// printf-style; one line.
#if defined(__GNUC__)
__attribute__((format(printf, 2, 3)))
#endif
inline void slog(LogLevel level, const char *fmt, ...) {
    if (!log_enabled(level)) return;
    va_list ap;
    va_start(ap, fmt);
    detail::vlog(level, nullptr, fmt, ap);
    va_end(ap);
}

// A named line of prose: "req=12 slot=1 resume  3,379 of 3,401 tokens from ..." / "event":"resume","msg":"...".
#if defined(__GNUC__)
__attribute__((format(printf, 3, 4)))
#endif
inline void slog_event(LogLevel level, const char *event, const char *fmt, ...) {
    if (!log_enabled(level)) return;
    va_list ap;
    va_start(ap, fmt);
    detail::vlog(level, event, fmt, ap);
    va_end(ap);
}

// One field of a structured line, rendered for both formats: `text` - "total=6.68s" (or a bare word: "POST") - and
// `json` - its object member(s): "\"total_s\":6.68".
struct LogField {
    std::string text, json;
};

// A bare word in text ("POST", "stop"), "key":"word" in json.
inline LogField log_word(const char *key, std::string_view v) {
    LogField f;
    detail::text_value(f.text, v);
    f.json = detail::json_string(key) + ':' + detail::json_string(v);
    return f;
}
inline LogField log_str(const char *key, std::string_view v) {
    LogField f{std::string(key) + '=', detail::json_string(key) + ':' + detail::json_string(v)};
    detail::text_value(f.text, v);
    return f;
}
inline LogField log_int(const char *key, long long v) {
    const std::string n = std::to_string(v);
    return {std::string(key) + '=' + n, detail::json_string(key) + ':' + n};
}
inline LogField log_uint(const char *key, unsigned long long v) {  // a full-range uint64 (a seed) stays unsigned
    const std::string n = std::to_string(v);
    return {std::string(key) + '=' + n, detail::json_string(key) + ':' + n};
}
// A measurement with `decimals` and its unit: ("total", 6.681, 2, "s") -> total=6.68s / "total_s":6.68. %g when
// decimals < 0 (T=0.7, T=0).
inline LogField log_num(const char *key, double v, int decimals, const char *unit = "") {
    if (!std::isfinite(v)) return {std::string(key) + "=-", detail::json_string(detail::json_key(key, unit)) + ":null"};
    char g[32];
    if (decimals < 0) std::snprintf(g, sizeof g, "%g", v);
    const std::string n = decimals < 0 ? std::string(g) : detail::fixed(v, decimals);
    return {std::string(key) + '=' + n + unit, detail::json_string(detail::json_key(key, unit)) + ':' + n};
}
// A count and its rate: ("gen", 464, 85.53, 1) -> gen=464tok@85.5t/s / "gen_tok":464,"gen_tps":85.5.
inline LogField log_rate(const char *key, long long n, double per_s, int decimals) {
    const std::string c = std::to_string(n);
    const std::string r = std::isfinite(per_s) ? detail::fixed(per_s, decimals) : std::string("null");
    return {std::string(key) + '=' + c + "tok@" + (r == "null" ? "-" : r) + "t/s",
            detail::json_string(detail::json_key(key, "tok")) + ':' + c + ',' +
                detail::json_string(detail::json_key(key, "t/s")) + ':' + r};
}
inline LogField log_flag(const char *key, bool v) {
    return {std::string(key) + (v ? "=1" : "=0"), detail::json_string(key) + (v ? ":true" : ":false")};
}

// A structured line: the event, then fields, then emit(). The request context is the thread's unless given. Built
// only when its level is enabled - every add is a no-op otherwise; arguments that cost something to compute still
// belong behind log_enabled(level) at the call site.
class LogEvent {
public:
    LogEvent(LogLevel level, const char *event) : LogEvent(level, event, log_context()) {}
    LogEvent(LogLevel level, const char *event, int64_t req, int slot) : LogEvent(level, event, LogContext{req, slot}) {}

    bool on() const { return on_; }
    LogEvent &add(LogField f) {
        if (on_) fields_.push_back(std::move(f));
        return *this;
    }
    LogEvent &add(const std::vector<LogField> &fs) {
        if (on_) fields_.insert(fields_.end(), fs.begin(), fs.end());
        return *this;
    }
    LogEvent &word(const char *key, std::string_view v) { return on_ ? add(log_word(key, v)) : *this; }
    LogEvent &str(const char *key, std::string_view v) { return on_ ? add(log_str(key, v)) : *this; }
    LogEvent &num(const char *key, long long v) { return on_ ? add(log_int(key, v)) : *this; }
    LogEvent &num(const char *key, double v, int decimals, const char *unit = "") {
        return on_ ? add(log_num(key, v, decimals, unit)) : *this;
    }
    LogEvent &rate(const char *key, long long n, double per_s, int decimals) {
        return on_ ? add(log_rate(key, n, per_s, decimals)) : *this;
    }
    LogEvent &flag(const char *key, bool v) { return on_ ? add(log_flag(key, v)) : *this; }

    // The line in a style (tests; emit uses the process's).
    std::string render(const LogStyle &st, std::chrono::system_clock::time_point tp) const {
        std::string body;
        for (const LogField &f : fields_) {
            const std::string &part = st.format == LogFormat::Json ? f.json : f.text;
            if (part.empty()) continue;
            if (!body.empty()) body += st.format == LogFormat::Json ? ',' : ' ';
            body += part;
        }
        return st.format == LogFormat::Json ? detail::render_line(st, level_, ctx_, event_, {}, body, tp)
                                            : detail::render_line(st, level_, ctx_, event_, body, {}, tp);
    }
    void emit() {
        if (!on_) return;
        on_ = false;  // once
        detail::write_line(render(log_style(), std::chrono::system_clock::now()));
    }

private:
    LogEvent(LogLevel level, const char *event, LogContext ctx)
        : level_(level), event_(event), ctx_(ctx), on_(log_enabled(level)) {}

    LogLevel level_;
    const char *event_;
    LogContext ctx_;
    bool on_;
    std::vector<LogField> fields_;
};

}  // namespace strix
