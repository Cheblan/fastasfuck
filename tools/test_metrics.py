#!/usr/bin/env python3
"""Verification of the four-class /metrics (wall / agg / turn / raw + prompt_cache).

Run on aislop under the wrapper (it stops prod, starts the binary on :5300, restores prod):
    ssh aislop '~/bin/faf-run-exp <bin> <conf> "python3 test_metrics.py" 900'

Checks:
  1. Format: every sample line parses, values finite, one # TYPE per name, histogram buckets cumulative with
     _count == the +Inf bucket.
  2. Time contract: ttft_seconds_total == queue + cache_load + vision + prefill (the phases are contiguous).
  3. One active slot (of 4): agg_decode_tps == raw_decode_tps{slot} == wall_decode_tps; live_tokens_avg == total.
  4. Two parallel slots: wall_decode_tps == agg_decode_tps * wall_decode_concurrency (ratio-of-sums identity).
  5. A tail mutation of the last user message resumes from its snapshot: resume_total{source="vram_user"} grows.
  6. MTP verify steps: per-step ticks reach the lifetime counters, grow monotonically, tokens/step in [1, 8].
"""
import json
import random
import re
import sys
import threading
import urllib.request

BASE = "http://127.0.0.1:5300"
WORDS = ("alpha brisk cedar delta ember flint grain harbor ivory jagged kettle lunar mango nimbus onyx "
         "prism quartz ripple solar tundra umber velvet walnut xenon yonder zephyr").split()


def filler(n, seed=0):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) + "-" + str(i) for i in range(n))


SALT = str(random.randrange(10 ** 9))  # the on-disk prompt cache outlives the server: keep prompts fresh
SYS = "You are a test assistant for run " + SALT + ". " + filler(150, 1)

FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (("  | " + detail) if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def chat(messages, max_tokens=40):
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    parts = []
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
            if ch:
                c = (ch[0].get("delta") or {}).get("content")
                if c:
                    parts.append(c)
    return "".join(parts)


def metrics_text():
    with urllib.request.urlopen(BASE + "/metrics", timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def parse(text):
    samples, types = {}, {}
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            _, _, name, typ = line.split(None, 3)
            types[name] = typ
        elif line.startswith("#"):
            continue
        elif line.strip():
            key, _, val = line.rpartition(" ")
            samples[key] = float(val)
    return samples, types


def get(samples, name, **labels):
    lbl = "".join('%s="%s",' % (k, v) for k, v in labels.items())
    key = name + ("{" + lbl.rstrip(",") + "}" if lbl else "")
    return samples.get(key)


def check_format(samples, types):
    bad = [k for k in samples if not re.match(r"^[a-zA-Z_:][a-zA-Z0-9_:]*(\{.*\})?$", k)]
    check("format: names parse", not bad, str(bad[:3]))
    nonfinite = [k for k, v in samples.items() if v != v or v in (float("inf"), float("-inf"))]
    check("format: no NaN/Inf", not nonfinite, str(nonfinite[:3]))
    # Every sample's base name has a TYPE (histogram families: the base is typed, samples carry _bucket/_sum/_count).
    missing = {n for n in {k.split("{")[0] for k in samples}
               if n not in types and not any(t == "histogram" and n.startswith(p + "_") for p, t in types.items())}
    check("format: every name typed", not missing, str(sorted(missing)[:3]))
    for fam in ("strix_agg_ttft_seconds", "strix_agg_turn_seconds"):
        buckets = [(le, v) for k, v in samples.items()
                   if (m := re.match(re.escape(fam) + r"_bucket\{le=\"([^\"]+)\"\}$", k)) and (le := m.group(1))]
        cum = [v for le, v in sorted(buckets, key=lambda x: float("inf") if x[0] == "+Inf" else float(x[0]))]
        check("format: %s cumulative" % fam, all(b >= a for a, b in zip(cum, cum[1:])), str(cum))
        check("format: %s _count == +Inf" % fam, samples.get(fam + "_count") == cum[-1],
              "%s vs %s" % (samples.get(fam + "_count"), cum[-1]))


def main():
    # Warmup ping (AGENTS.md 4.4.2) - and case A's conversation: turn 2 extends it, so one slot stays populated.
    a1 = chat([{"role": "user", "content": "ping"}], max_tokens=5)
    s0, t0 = parse(metrics_text())
    check_format(s0, t0)
    check("format: no legacy names", not any(k.startswith(("strix_kv_", "strix_mtp_tuner", "strix_cluster_tau",
                                                           "strix_verify_", "strix_draft_")) for k in s0))

    # --- case A: one active slot (extends the warmup conversation) ---
    big = "Summarize these notes in one short sentence: " + filler(600, 2)  # > 1024 new tokens
    chat([{"role": "user", "content": "ping"}, {"role": "assistant", "content": a1},
          {"role": "user", "content": big}], max_tokens=150)
    s, _ = parse(metrics_text())
    populated = get(s, "strix_agg_populated_slots")
    check("A: one populated slot", populated == 1, "populated=%s" % populated)
    agg_tps = get(s, "strix_agg_decode_tokens_per_second")
    wall_tps = get(s, "strix_wall_decode_tokens_per_second")
    raw_tps = get(s, "strix_raw_decode_tokens_per_second", slot="0")
    check("A: agg == raw{0} == wall decode tps",
          abs(agg_tps - raw_tps) < 1e-6 * max(agg_tps, 1) and abs(agg_tps - wall_tps) < 1e-6 * max(agg_tps, 1),
          "agg %s raw %s wall %s" % (agg_tps, raw_tps, wall_tps))
    check("A: live_tokens_avg == total",
          get(s, "strix_agg_live_tokens_avg") == get(s, "strix_agg_live_tokens_total"))
    ttft = get(s, "strix_agg_ttft_seconds_total")
    parts = sum(get(s, "strix_agg_" + n + "_seconds_total")
                for n in ("queue", "cache_load", "vision", "prefill"))
    check("A: ttft == queue+load+vision+prefill", abs(ttft - parts) < 0.05, "ttft %s parts %s" % (ttft, parts))
    check("A: 60s window live", get(s, "strix_agg_decode_tokens_per_second_60s") > 0)
    check("A: requests_total == hist _count",
          sum(get(s, "strix_agg_requests_total", outcome=o) for o in ("ok", "error", "cancelled"))
          == get(s, "strix_agg_turn_seconds_count"))
    # Two sequential requests ran on slot 0 (warmup + this turn): the per-step verify tick must reach the
    # lifetime counters (not just the ring), grow monotonically, and stay in the physical 1..8 band.
    vs, vs0 = get(s, "strix_agg_mtp_verify_steps_total"), get(s0, "strix_agg_mtp_verify_steps_total")
    check("A: verify_steps counted", vs > 0, "vs=%s" % vs)
    check("A: verify_steps monotonic", vs > vs0, "%s -> %s" % (vs0, vs))
    for name in ("strix_agg_mtp_tokens_per_step", "strix_agg_mtp_tokens_per_step_60s"):
        v = get(s, name)
        check("A: %s in [1, 8]" % name, v is not None and 1.0 <= v <= 8.0, "value=%s" % v)

    # --- case B: two parallel conversations on two slots ---
    out = {}
    def run(k, seed):
        out[k] = chat([{"role": "system", "content": SYS + " " + str(seed)},
                       {"role": "user", "content": "Explain in detail: " + filler(800, seed)}], max_tokens=400)
    th = [threading.Thread(target=run, args=(k, s_)) for k, s_ in (("a", 7), ("b", 8))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    s, _ = parse(metrics_text())
    wall_tps = get(s, "strix_wall_decode_tokens_per_second")
    conc = get(s, "strix_wall_turn_concurrency")
    agg_tps = get(s, "strix_agg_decode_tokens_per_second")
    check("B: wall_decode_tps == agg_tps * decode_concurrency",
          abs(wall_tps - agg_tps * get(s, "strix_wall_decode_concurrency")) < 0.02 * wall_tps,
          "wall %s vs %s*%s" % (wall_tps, agg_tps, get(s, "strix_wall_decode_concurrency")))
    check("B: turn concurrency grew past one slot", conc > 1.2, "conc=%s" % conc)

    # --- case C: a tail mutation resumes from the user-turn snapshot ---
    def user2(tail):
        return "One sentence: what is a page-table walk? " + tail
    msgs = lambda tail: [{"role": "system", "content": SYS},
                         {"role": "user", "content": "Summarize: " + filler(300, 3)},
                         {"role": "assistant", "content": "Noted."},
                         {"role": "user", "content": user2(tail)}]
    chat(msgs(filler(120, 4)), max_tokens=30)
    before = get(parse(metrics_text())[0], "strix_agg_resume_total", source="vram_user")
    chat(msgs(filler(120, 5)), max_tokens=30)  # same history, rewritten tail: divergence at ust
    after = get(parse(metrics_text())[0], "strix_agg_resume_total", source="vram_user")
    check("C: vram_user resume counted", after > before, "%s -> %s" % (before, after))

    text = metrics_text()
    idx = {p: text.find("strix_" + p) for p in ("wall_", "agg_", "turn_", "raw_", "prompt_cache_")}
    check("format: class order wall<agg<turn<raw<cache",
          all(0 <= idx[a] < idx[b] for a, b in zip(list(idx), list(idx)[1:])), str(idx))

    print("== %d failure(s)" % len(FAILURES))
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
