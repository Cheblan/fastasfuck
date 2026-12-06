#!/usr/bin/env python3
"""Slot-routing test for the dispatcher's user-turn match (serve/engine.cpp: user_pos / exporting).

Run on aislop under the wrapper (it stops prod, starts the binary on :5300, captures the log, restores prod):
    ssh aislop '~/bin/faf-run-exp <bin> <conf> "python3 tools/test_slot_routing.py" 600'

Four cases, each asserting on the server log (/tmp/faf_exp.log). The conf must set log-level = debug: the
assertions read the debug "slot" / "resume" lines (why a slot was picked, where the resume came from). Either
log-format works - text or json lines are normalized to "req=<id> slot=<n> <event> k=v ... <msg>" first.
  1. Two tail mutations of the last user message in a row: both turns stay on the slot whose kUserSlot
     snapshot sits at the user-turn start (VRAM resume, no cache load); turn 4 exercises ust == start.
  2. A rewrite sent while the slot still exports its states: "waits for slot ... rewrote ... last user
     message", then a VRAM resume (the export window of a whole ~48k-token snapshot must catch it).
  3. Two parallel 2-message subagents sharing a system prompt: neither waits (ust > sys guard).
  4. A sidebar fork sent while the conversation's slot is still decoding: it takes another slot and
     finishes before the decode it could have waited for (exporting gate).
"""
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = os.environ.get("FAF_URL", "http://127.0.0.1:5300")
LOG = os.environ.get("FAF_LOG", "/tmp/faf_exp.log")
# A text line's request prefix (after the journal's <N> or a timestamp + level tag): "req=12 slot=1 ...".
TEXT_REQ = re.compile(r"(?:^|[ >])(req=(\d+) slot=(\S+) .*)$")
DONE = re.compile(r"^req=\d+ slot=\S+ done\b")
START = re.compile(r"^req=\d+ slot=\S+ start\b", re.M)
REQUEST = re.compile(r"^req=\d+ slot=\S+ request\b", re.M)
WAIT = re.compile(r"^req=\d+ slot=\S+ wait\s+for_slot=\d+", re.M)

WORDS = ("alpha brisk cedar delta ember flint grain harbor ivory jagged kettle lunar mango nimbus onyx "
         "prism quartz ripple solar tundra umber velvet walnut xenon yonder zephyr").split()

def filler(n, seed=0):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) + "-" + str(i) for i in range(n))


# Unique per run: the on-disk prompt cache outlives the server, and a deterministic prompt would hit its
# own entry from an earlier run - a disk entry longer than the kUserSlot snapshot legitimately wins the
# resume, which is right for production and wrong for a test that wants to see the VRAM path.
SALT = str(random.randrange(10 ** 9))
SYS = "You are a precise test assistant for run " + SALT + ". " + filler(150, 1)


def read_log(pos):
    try:
        size = os.path.getsize(LOG)
    except OSError:
        return "", pos
    if size < pos:
        pos = 0  # the log was replaced (a server restart)
    with open(LOG, "rb") as f:
        f.seek(pos)
        b = f.read()
    return b.decode("utf-8", "replace"), pos + len(b)


def normalize(line):
    """(request id or None, the line as "req=<id> slot=<n> <event> k=v ... <msg>"), for both log formats."""
    s = re.sub(r"^<\d>", "", line.rstrip("\r"))
    if s.startswith("{"):
        try:
            d = json.loads(s)
        except ValueError:
            return None, s
        req, slot = d.pop("req", None), d.pop("slot", None)
        d.pop("ts", None), d.pop("level", None)
        event, message = d.pop("event", ""), d.pop("msg", "")
        parts = ["req=%s slot=%s" % (req, "-" if slot is None else slot)] if req is not None else []
        parts += [event] if event else []
        parts += ["%s=%s" % (k, v) for k, v in d.items()]
        parts += [message] if message else []
        return req, " ".join(parts)
    m = TEXT_REQ.search(s)
    return (int(m.group(2)), m.group(1)) if m else (None, s)


def chat(messages, max_tokens=40, on_first=None):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    parts, first = [], None
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                d = json.loads(payload)
                ch = d.get("choices") or []
                if not ch:
                    continue
                c = (ch[0].get("delta") or {}).get("content")
                if c:
                    if first is None:
                        first = time.time() - t0
                        if on_first:
                            on_first()
                    parts.append(c)
    except urllib.error.HTTPError as e:
        sys.exit("HTTP %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:400]))
    return "".join(parts), t0, first, time.time()


class LogWatcher:
    def __init__(self):
        _, self.pos = read_log(0)
        self.partial = ""  # a line still being written
        self.by_req = {}   # request id -> its normalized lines so far

    def lines(self):
        """The whole lines written since the last call, normalized: [(request id or None, text)]."""
        text, self.pos = read_log(self.pos)
        *whole, self.partial = (self.partial + text).split("\n")
        out = [normalize(l) for l in whole if l.strip()]
        for req, t in out:
            if req is not None:
                self.by_req.setdefault(req, []).append(t)
        return out

    def delta(self):
        return "\n".join(t for _, t in self.lines())

    def block_for(self, must_contain="", timeout=30.0):
        """The lines of the last request finished (its done line written) since this call began whose lines
        contain must_contain. Lines interleave across slots; each carries req=<id>."""
        deadline = time.time() + timeout
        finished = []
        while time.time() < deadline:
            finished += [req for req, t in self.lines() if req is not None and DONE.match(t)]
            for req in reversed(finished):
                b = "\n".join(self.by_req[req])
                if must_contain in b:
                    return b
            time.sleep(0.05)
        return None


def msg(role, content):
    return {"role": role, "content": content}


def wait_line(text, pattern, timeout=30.0, watcher=None):
    """Poll the log (or a given text, normalized) for a one-off line (a wait line comes from the HTTP thread)."""
    deadline = time.time() + timeout
    seen = text
    while time.time() < deadline:
        if re.search(pattern, seen, re.M):
            return re.search(pattern, seen, re.M).group(0)
        if watcher:
            seen += "\n" + watcher.delta()  # whole normalized lines: keep them apart for ^
        else:
            time.sleep(0.05)
    return None


FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (("  | " + detail) if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def case_1(w):
    print("== case 1: two tail mutations, VRAM resume (turn 4 = ust == start)")
    sysm = SYS
    u1 = "Summarize these notes in one short sentence: " + filler(200, 2)
    def user2(tail):
        return "Now the real task, one sentence: what is a page-table walk? " + tail
    tails = [filler(120, 3), filler(120, 4), filler(120, 5)]
    a1, _, _, _ = chat([msg("system", sysm), msg("user", u1)])
    w.block_for()  # drain turn 1's lines
    a2, _, _, _ = chat([msg("system", sysm), msg("user", u1), msg("assistant", a1), msg("user", user2(tails[0]))])
    b2 = w.block_for()
    check("1.2 first user2 turn extends the session", b2 and "continues its live conversation" in b2, (b2 or "")[:300])
    for turn, tail in ((3, tails[1]), (4, tails[2])):  # a rewrite drops the reply to the rewritten message
        a, _, _, _ = chat([msg("system", sysm), msg("user", u1), msg("assistant", a1), msg("user", user2(tail))])
        b = w.block_for()
        tag = "1.%d tail mutation resumes from the user-turn GPU snapshot" % turn
        check(tag, b and "continues its live conversation" in b
              and "GPU snapshot at the start of the previous prompt's last user message" in b, (b or "<no block>")[:400])
        check("1.%d no prompt-cache load" % turn, b and "prompt cache's" not in b, (b or "")[:300])


def case_2(w):
    print("== case 2: rewrite sent inside the export window -> waits for slot")
    sysm = SYS
    big = "Read these logs and answer OK: " + filler(8000, 42)  # ~48k tokens ("word-N" ids cost ~6 each): a whole snapshot to export
    def user2(tail):
        return "Now the real task, one sentence: what is a page-table walk? " + tail
    msgs = [msg("system", sysm), msg("user", big), msg("assistant", "OK"), msg("user", user2(filler(120, 3)))]
    _, _, _, t_end = chat(msgs, max_tokens=30)
    msgs2 = [msg("system", sysm), msg("user", big), msg("assistant", "OK"), msg("user", user2(filler(120, 6)))]
    t = threading.Thread(target=lambda: chat(msgs2, max_tokens=30))
    t.start()
    line = wait_line(w.delta(), r"^req=\d+ slot=\S+ wait\s+for_slot=\d+ behind=\d+ why=rewrite-user\b", 15.0, w)
    check("2 waits-for-slot line during the whole export", line is not None, "no waits line before turn 2 ran")
    t.join()
    b = w.block_for()
    check("2 rewrite resumes from the user-turn GPU snapshot",
          b and "GPU snapshot at the start of the previous prompt's last user message" in b, (b or "<no block>")[:400])


def case_3(w):
    print("== case 3: two parallel 2-message subagents (ust == sys guard) neither waits")
    sysm = SYS
    out = {}
    def run(k, q):
        out[k] = chat([msg("system", sysm), msg("user", q)])[0]
    th = [threading.Thread(target=run, args=("a", "Question A: " + filler(100, 7))),
          threading.Thread(target=run, args=("b", "Question B: " + filler(100, 8)))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    d = w.delta()
    check("3 neither subagent waits", not WAIT.search(d), [l for l in d.splitlines() if WAIT.match(l)][:3])
    n = len(START.findall(d))
    check("3 both subagents ran", n >= 2, "start lines seen: %d" % n)


def case_4(w):
    print("== case 4: sidebar fork during a long decode takes another slot, does not wait")
    sysm = SYS
    u1 = "Summarize these notes in one short sentence: " + filler(200, 2)
    def user2(tail):
        return "Explain in full detail how unified memory affects scheduling, covering every aspect: " + tail
    tail = filler(120, 3)
    msgs = [msg("system", sysm), msg("user", u1), msg("assistant", "Noted."), msg("user", user2(tail))]
    fork = [msg("system", sysm), msg("user", u1), msg("assistant", "Noted."),
            msg("user", user2(filler(120, 9)))]
    t_fork = {}
    def on_first():
        time.sleep(0.3)
        t_fork["b"] = chat(fork, max_tokens=20)[3]
    _, _, _, t_a = chat(msgs, max_tokens=600, on_first=on_first)
    d = w.delta()
    check("4 fork does not wait for the decoding slot", not WAIT.search(d),
          [l for l in d.splitlines() if WAIT.match(l)][:3])
    check("4 fork finished before the decode", "b" in t_fork and t_fork["b"] < t_a,
          "fork end %s vs decode end %s" % (t_fork.get("b"), t_a))


def main():
    w = LogWatcher()
    # warmup ping (AGENTS.md 4.4.2): JIT/allocator steady state before timing-sensitive cases
    chat([msg("user", "ping")], max_tokens=5)
    # The cases read debug lines (slot / resume); without them every check fails for the wrong reason.
    b = w.block_for(timeout=10.0)
    if b is None or not REQUEST.search(b):
        sys.exit("%s: no debug \"request\" line for the warmup in %s - the conf needs log-level = debug "
                 "(and FAF_LOG must name the server's log)" % ("no done line" if b is None else "info only", LOG))
    case_1(w)
    case_2(w)
    case_3(w)
    case_4(w)
    print("== %d failure(s)" % len(FAILURES))
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
