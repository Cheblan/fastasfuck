#!/usr/bin/env bash
# One request's lines out of the server log: every line whose request prefix is req=<id> - log-format text
# ("req=347 slot=1 start   ...", behind the journal's metadata or a timestamp + level tag) or json ("req":347).
# Lines from all slots interleave in the log; each carries its request, so this pulls one request back out.
# At log-level info that is its start and done lines (plus queued / wait / failed, warnings); debug adds the detail.
#
#   tools/reqlog.sh 347                        # the journal of the systemd user unit $FAF_UNIT (fastasfuck-server)
#   FAF_UNIT=faf-prod tools/reqlog.sh 347      # another unit (the dev box's production server, AGENTS.md section 6)
#   tools/reqlog.sh 347 --since today          # more journalctl arguments
#   tools/reqlog.sh 347 < /tmp/faf_exp.log     # a log file on stdin (a manual run's stderr)
#   ssh aislop cat /tmp/faf_exp.log | tools/reqlog.sh 347 -     # a pipe: name it with "-"
#   FAF_LOG=/tmp/faf_exp.log tools/reqlog.sh 347
# Exits 1, with a hint on stderr, when no line carries the request.
set -euo pipefail

usage() {
    echo "usage: $0 <request id> [- | journalctl args...]" >&2
    echo "  reads the journal of the user unit \$FAF_UNIT (default fastasfuck-server; e.g. FAF_UNIT=faf-prod)," >&2
    echo "  a log file on stdin, a pipe named with -, or the file \$FAF_LOG" >&2
    exit 2
}
[[ $# -ge 1 && $1 =~ ^[0-9]+$ ]] || usage
id=$1
shift

# Anchored on the line's prefix (common/log.hpp), never on prose that mentions a request: the request fields come
# first after the line start, the journal's "<N>", journalctl's "host unit[pid]: ", or the level tag (colored or not).
esc=$'\e'
lead="(^|^<[0-7]>|\]: )"
text="(${lead}|(INF|WRN|ERR|DBG)(${esc}\[0m)? )req=${id} slot="
json="${lead}\{\"ts\":\"[^\"]*\",\"level\":\"[a-z]+\",\"req\":${id}[,}]"
pattern="${text}|${json}"

unit=${FAF_UNIT:-fastasfuck-server}
if [[ -n ${FAF_LOG:-} ]]; then
    source="$FAF_LOG"
    grep -E -- "$pattern" "$FAF_LOG" && exit 0
elif [[ ${1:-} == - || -f /dev/stdin ]]; then  # not just "stdin isn't a terminal": under ssh it never is
    source="stdin"
    grep -E -- "$pattern" && exit 0
else
    source="the journal of user unit $unit"
    journalctl --user -u "$unit" -o "${FAF_JOURNAL_OUTPUT:-short-iso-precise}" --no-pager "$@" |
        grep -E -- "$pattern" && exit 0
fi
echo "reqlog: no lines for req=$id in $source - wrong unit (FAF_UNIT=faf-prod?), a --since window that misses it," \
     "or a rotated log; at log-level info a request has only its start / done lines" >&2
exit 1
