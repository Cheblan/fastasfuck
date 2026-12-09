#pragma once

// Number formats for the server's log prose (the debug detail lines): counts and rates with comma thousands
// separators - "286,816", "1,485.4" - so long numbers read at a glance. Always commas, never the locale's separator
// (setlocale would hijack printf's "%'ld" and is absent on some systems anyway): the journal stays grep-able on any
// machine. The key=value fields of structured lines (LogEvent) stay plain numbers ("prompt=3379"), for parsers.
//
// The levels, the formats, the request context and the line prefixes: common/log.hpp.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "common/check.hpp"
#include "common/log.hpp"

namespace strix {

namespace detail {

// Inserts a comma every 3 digits: "1234567" -> "1,234,567". `digits` is plain digits; `negative` re-prepends the sign.
inline std::string group_thousands(const std::string &digits, bool negative) {
    STRIX_CHECK(!digits.empty() && digits.find_first_not_of("0123456789") == std::string::npos,
                "group_thousands: not plain digits: '", digits, "'");
    std::string out = negative ? "-" : "";
    for (size_t i = 0; i < digits.size();) {
        const size_t chunk = i == 0 ? (digits.size() % 3 ? digits.size() % 3 : 3) : 3;
        if (i) out += ',';
        out.append(digits, i, chunk);
        i += chunk;
    }
    return out;
}

}  // namespace detail

// A count: 286816 -> "286,816", -1234567 -> "-1,234,567".
inline std::string fmt_n(long long count) {
    char buf[32];
    const int n = std::snprintf(buf, sizeof buf, "%lld", count);
    STRIX_CHECK(n > 0 && n < (int)sizeof buf, "fmt_n: formatting ", count, " failed");
    const bool neg = buf[0] == '-';
    return detail::group_thousands(neg ? buf + 1 : buf, neg);
}

// A rate: `decimals` fixed decimals, comma-grouped whole part: (1485.4, 1) -> "1,485.4".
inline std::string fmt_rate(double value, int decimals) {
    STRIX_CHECK(decimals >= 0 && decimals <= 9, "fmt_rate: decimals ", decimals, ", expected 0-9");
    STRIX_CHECK(std::isfinite(value), "fmt_rate: value ", value, " isn't finite");
    char buf[512];
    const int n = std::snprintf(buf, sizeof buf, "%.*f", decimals, value);
    STRIX_CHECK(n > 0 && n < (int)sizeof buf, "fmt_rate: formatting ", value, " failed");
    const std::string s = buf;
    const bool neg = s[0] == '-';
    const size_t dot = s.find('.');
    const size_t whole_begin = neg ? 1 : 0;
    const std::string whole = dot == std::string::npos ? s.substr(whole_begin) : s.substr(whole_begin, dot - whole_begin);
    const std::string frac = dot == std::string::npos ? "" : s.substr(dot);
    return detail::group_thousands(whole, neg) + frac;
}

}  // namespace strix
