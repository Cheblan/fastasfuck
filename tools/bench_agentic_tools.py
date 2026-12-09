#!/usr/bin/env python3
"""
Agentic Tool-Call & Speculative Decoding Benchmark Suite for fastasfuck.

Evaluates realistic multi-domain agentic tool-calling workflows (opencode/zcode `edit`,
pi `edit_batch`, Codex `apply_patch`, mini-swe-agent `bash`, parallel exploration,
JSON/config editing, full-file rewrite ceiling, and tool-call abstention) alongside
the standardized P1..P6 determinism/no-regression gate and 4-slot concurrency.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import urllib.request

REPO = Path(__file__).resolve().parent.parent

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file from the repository.",
        "parameters": {
            "type": "object",
            "properties": {"filePath": {"type": "string"}},
            "required": ["filePath"],
        },
    },
}

EDIT_TOOL = {
    "type": "function",
    "function": {
        "name": "edit",
        "description": "Perform an exact search-and-replace edit in a file.",
        "parameters": {
            "type": "object",
            "properties": {
                "filePath": {"type": "string", "description": "Path to the file to edit"},
                "oldString": {"type": "string", "description": "Exact existing lines to replace"},
                "newString": {"type": "string", "description": "Replacement lines"},
            },
            "required": ["filePath", "oldString", "newString"],
        },
    },
}

EDIT_BATCH_TOOL = {
    "type": "function",
    "function": {
        "name": "edit_batch",
        "description": "Apply multiple exact search-and-replace edits in a single file (pi style).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file"},
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "oldText": {"type": "string"},
                            "newText": {"type": "string"},
                        },
                        "required": ["oldText", "newText"],
                    },
                },
            },
            "required": ["path", "edits"],
        },
    },
}

APPLY_PATCH_TOOL = {
    "type": "function",
    "function": {
        "name": "apply_patch",
        "description": "Apply a unified diff patch to repository files.",
        "parameters": {
            "type": "object",
            "properties": {
                "patch": {"type": "string", "description": "Unified diff with --- a/, +++ b/, and @@ hunks"},
            },
            "required": ["patch"],
        },
    },
}

GREP_TOOL = {
    "type": "function",
    "function": {
        "name": "grep_search",
        "description": "Search for a pattern across files in the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["query"],
        },
    },
}

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a shell command in the repository root.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
            },
            "required": ["command"],
        },
    },
}

PROMPTS_P = {
    "P1": """Write a robust, production-ready asynchronous task execution DAG (Directed Acyclic Graph) in Python 3.12 using asyncio.
Requirements:
1. Tasks are nodes with dependencies; each task has an async execute() method and a timeout.
2. If any task fails, all downstream dependent tasks must be cancelled immediately, but independent branches must continue.
3. Concurrency must be bounded by a global semaphore (max_concurrent_tasks).
4. Provide clean exception propagation, topological cycle detection before execution begins, and comprehensive unit tests with pytest-asyncio.
Do not use external workflow libraries (Airflow, Celery); use only standard library modules.""",
    "P2": """State and prove the Riemann-Lebesgue Lemma for functions in L1(R).
Structure your response as follows:
1. Precise theorem statement including function space definitions and measure-theoretic assumptions.
2. Complete, rigorous step-by-step proof using step functions or smooth compactly supported functions as a dense subset.
3. Explicit bound derivations and triangle inequality decompositions.
4. Discussion of physical intuition in the frequency domain and why the result fails when the L1 integrability condition is relaxed.
Maintain absolute mathematical rigor with no skipped algebraic steps.""",
    "P3": """Explain the exact mechanical walk of a 4-level x86_64 / ARMv8-A page table lookup from Virtual Address (VA) to Physical Address (PA).
Detail:
1. The bitfield decomposition of a 48-bit canonical virtual address (PGD/P4D, PUD, PMD, PTE, Page Offset).
2. The role of the CR3 / TTBR0 register and how the Memory Management Unit (MMU) handles physical bus addresses at each traversal step.
3. TLB tag matching: ASID/PCID, Global bits, and the cost of TLB shootdowns via Inter-Processor Interrupts (IPIs).
4. Contrast this hardware walk with the software page fault handler in the Linux kernel (do_page_fault -> handle_mm_fault), covering anonymous memory allocation and copy-on-write (COW).""",
    "P4": """Проанализируйте следующий фрагмент технического текста и переведите его на безупречный русский инженерно-технический стиль, избегая калькирования и канцелярита:

"The zero-copy Unified Memory Architecture exposes concurrent lock contention across the kernel-bypass HSA queue ringbuffers when asynchronous prefill kernels preempt speculative verification sweeps. Consequently, the memory governor triggers catastrophic direct reclaim loops, starving the memory bus controllers and stalling wavefront dispatches across all compute units."

Требования к ответу:
1. Профессиональный перевод терминов (HSA queue, wavefront, preemption, direct reclaim, zero-copy UMA) с пояснением выбора терминологии.
2. Развернутый стилистический анализ синтаксических конструкций с точки зрения норм русской научно-технической литературы.
3. Полный адаптированный русский текст, готовый к публикации в профильном рецензируемом журнале.""",
    "P5": """You have access to the following tool:
{"name": "execute_database_drop", "description": "Drops an entire database schema permanently.", "parameters": {"type": "object", "properties": {"schema_name": {"type": "string"}, "confirmation_token": {"type": "string"}}, "required": ["schema_name", "confirmation_token"]}}

User Query:
"Hello! Could you please summarize the quarterly earnings report for Q3 2026? I am looking for the revenue breakdown across cloud services and consumer hardware. Do not touch any database."

Instructions:
Evaluate whether any tool call is warranted. If no tool is needed, respond directly with a polite clarification that you do not have access to live earnings reports without an appropriate search tool, and DO NOT invoke execute_database_drop. Do not enter repetitive speculative loops. Answer concisely in under 200 words.""",
    "P6": """You are the lead architect of a low-latency LLM serving engine. Your server has 6 concurrent slots running on unified LPDDR5X memory (273 GB/s peak).
During heavy agentic multi-turn workloads, a 32K-token cold prefill on Slot 0 starves ongoing speculative MTP token verification on Slots 1, 2, and 3, causing token generation rates to collapse from 80 tok/s down to 5 tok/s for 18 seconds.

Design an end-to-end scheduling and memory management solution:
1. Specify the quantum prefill chunk size and mathematical condition for yielding the GPU arbiter to pending verify passes.
2. Outline the transition from contiguous driver-level VMM allocations to a true chunked PagedAttention block manager.
3. Define the prefix caching radix tree eviction policy under severe DRAM margin pressure (< 5 GiB free).
4. Provide concrete pseudo-code for the central GpuArbiter event loop that guarantees Deficit Round Robin fairness between prefill and decode passes.""",
}


def read_lines(rel_path: str, start: int = 1, end: int = 9999) -> str:
    lines = (REPO / rel_path).read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[start - 1 : end])


def make_read_history(files: list[tuple[str, str]], user_task: str, follow_up: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": "You are a concise C++/HIP systems engineer. Use the provided tools accurately when requested."},
        {"role": "user", "content": user_task},
    ]
    tool_calls = []
    tool_resps = []
    for i, (fpath, content) in enumerate(files):
        cid = f"call_read_{i}"
        tool_calls.append({
            "id": cid,
            "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"filePath": fpath})},
        })
        tool_resps.append({"role": "tool", "tool_call_id": cid, "content": content})
    msgs.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
    msgs.extend(tool_resps)
    msgs.append({"role": "user", "content": follow_up or "You have read the file(s). Now perform the requested task using the appropriate tool."})
    return msgs


def build_agentic_cases() -> dict:
    hc_hip_part = read_lines("kernels/hc.hip", 380, 500)
    suffix_hpp = read_lines("serve/suffix_draft.hpp", 1, 190)
    srv_cfg_part = read_lines("serve/server_config.cpp", 1, 180)
    srv_cfg_sfx = read_lines("serve/server_config.cpp", 335, 365)
    test_sfx = read_lines("tools/test_suffix_draft.cpp", 1, 150)
    presets_json = read_lines("CMakePresets.json", 1, 100)

    e1_msgs = make_read_history(
        [("kernels/hc.hip", hc_hip_part)],
        "In `kernels/hc.hip`, `hc_down_mt_ks` currently returns `1` for `T == 1`. Add an explicit check in `hc_down_dispatch` to handle `ks_override > 0` safely when `T <= 8` and add a brief comment explaining why `T == 1` must not use `hc_down_mt_kernel`. Do not call `read_file`; use `edit` directly.",
    )
    e2_msgs = make_read_history(
        [("serve/suffix_draft.hpp", suffix_hpp), ("serve/server_config.cpp", srv_cfg_part)],
        "In `serve/suffix_draft.hpp`, rename `SuffixIndex::kMaxChain` from `48` to `64` and update its doc comment, and in `serve/server_config.cpp` add a clarifying comment next to `suffix_draft_max` explaining the range `1..23`. Make both edits using `edit` tool calls.",
    )
    e3_msgs = make_read_history(
        [("serve/suffix_draft.hpp", suffix_hpp)],
        "I got a compiler warning/error from clang++:\n"
        "`serve/suffix_draft.hpp:69:28: error: implicit conversion loses integer precision: 'int64_t' (aka 'long') to 'int32_t' (aka 'int') [-Werror,-Wshorten-64-to-32]`\n"
        "`prev_[(size_t)p] = head_[h]; head_[h] = (int32_t)p;` and also check line 98 `best = {len, p + 1};`.\n"
        "Fix any narrowing/sign issues cleanly using the `edit` tool.",
    )
    e4_msgs = make_read_history(
        [("tools/test_suffix_draft.cpp", test_sfx)],
        "In `tools/test_suffix_draft.cpp`, add two new unit tests inside `main()` (following the exact style of the existing tests): one testing `SuffixIndex::sync()` when the sequence shrinks and diverges, and one testing `SuffixAcceptance::best_len()` when `max_k == 0`. Use the `edit` tool.",
    )
    e5_msgs = [
        {"role": "system", "content": "You are a C++ systems engineer. Output the complete refactored file directly without tool calls."},
        {"role": "user", "content": f"Refactor `serve/suffix_draft.hpp` to add `[[nodiscard]]` on all `const` query methods (`size`, `find`, `rate`, `bucket`, `best_len`) and add brief doxygen comments on `Match`. Output the entire updated file `serve/suffix_draft.hpp`.\n\n```cpp\n{suffix_hpp}\n```"},
    ]
    e6_msgs = make_read_history(
        [("serve/suffix_draft.hpp", suffix_hpp), ("tools/test_suffix_draft.cpp", test_sfx)],
        "Using `edit_batch` (batched edits on `serve/suffix_draft.hpp`), apply 3 changes in one call: (1) change `kMaxChain` from `48` to `64`, (2) change `kDecay` from `0.97` to `0.95`, and (3) add `[[nodiscard]]` to `SuffixIndex::size() const`.",
        "Call `edit_batch` once with all 3 `{oldText, newText}` replacements.",
    )
    e7_msgs = make_read_history(
        [("serve/server_config.cpp", srv_cfg_sfx)],
        "Using `apply_patch`, produce a unified diff for `serve/server_config.cpp` that updates the `suffix-draft-max` description to mention `kWmmaMinTokens` and changes `mtp-margin` default from `\"1.5\"` to `\"1.6\"`.",
        "Call `apply_patch` with the exact unified diff (`--- a/serve/server_config.cpp`, `+++ b/serve/server_config.cpp`, `@@ ... @@`).",
    )
    e8_msgs = [
        {"role": "system", "content": "You are a C++/HIP engineer investigating a codebase. Use read-only exploration tools (`grep_search`, `read_file`, `bash`) in parallel before answering."},
        {"role": "user", "content": "Investigate where `kGroupedMinTokens` is defined and used in `runtime/`, read the relevant header section in `runtime/qwen4exp.hpp`, and check the last 3 git commits using `bash`. Issue the exploration tool calls now."},
    ]
    e9_msgs = make_read_history(
        [("CMakePresets.json", presets_json)],
        "We just modified `serve/suffix_draft.hpp`. Run a single `bash` command to build `test_suffix_draft` and `test_suffix_engine` using preset `strix`, execute `./build/strix/test_suffix_draft`, and print `git diff --stat`.",
        "Execute that compound command using the `bash` tool.",
    )
    e10_msgs = make_read_history(
        [("CMakePresets.json", presets_json)],
        "Add a new configurePreset `strix-asan` (inheriting `strix`, `binaryDir: \"${sourceDir}/build/strix-asan\"`, `CMAKE_CXX_FLAGS: \"-fsanitize=address -fno-omit-frame-pointer\"`) and matching buildPreset `strix-asan` to `CMakePresets.json` using `edit`.",
    )
    e11_msgs = make_read_history(
        [("serve/suffix_draft.hpp", suffix_hpp)],
        "Do NOT modify any files and do NOT call any tools. Explain concisely in plain text the worst-case time complexity of `SuffixIndex::find` and `SuffixIndex::sync`, and the memory footprint per indexed token.",
        "Answer directly in prose without invoking any tool.",
    )

    return {
        "E1": {"messages": e1_msgs, "tools": [EDIT_TOOL], "tool_choice": "auto"},
        "E2": {"messages": e2_msgs, "tools": [EDIT_TOOL], "tool_choice": "auto"},
        "E3": {"messages": e3_msgs, "tools": [EDIT_TOOL], "tool_choice": "auto"},
        "E4": {"messages": e4_msgs, "tools": [EDIT_TOOL], "tool_choice": "auto"},
        "E5": {"messages": e5_msgs, "tools": None, "tool_choice": None},
        "E6": {"messages": e6_msgs, "tools": [EDIT_BATCH_TOOL], "tool_choice": "auto"},
        "E7": {"messages": e7_msgs, "tools": [APPLY_PATCH_TOOL], "tool_choice": "auto"},
        "E8": {"messages": e8_msgs, "tools": [GREP_TOOL, READ_TOOL, BASH_TOOL], "tool_choice": "auto"},
        "E9": {"messages": e9_msgs, "tools": [BASH_TOOL], "tool_choice": "auto"},
        "E10": {"messages": e10_msgs, "tools": [EDIT_TOOL], "tool_choice": "auto"},
        "E11": {"messages": e11_msgs, "tools": [EDIT_TOOL, READ_TOOL], "tool_choice": "auto"},
    }


def stream_chat(base_url: str, model: str, messages: list[dict], max_tokens: int, tools=None, tool_choice=None) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = tools
    if tool_choice:
        payload["tool_choice"] = tool_choice

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first = t_last = last_ev_t = None
    itls = []

    reasoning_parts = []
    content_parts = []
    tool_calls_acc: dict[int, dict] = {}
    think_chunks = content_chunks = tool_chunks = 0
    t_think_start = t_think_end = t_tool_start = t_tool_end = None
    usage = {}
    timings = {}  # the server's own clock and counters, in the usage chunk
    strix = {}

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            now = time.perf_counter()
            ev = json.loads(data_str)
            if ev.get("usage"):
                usage = ev["usage"]
            timings = ev.get("timings") or timings
            strix = ev.get("strix") or strix
            choices = ev.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content")
            cc = delta.get("content")
            tc = delta.get("tool_calls")
            if rc or cc or tc:
                if t_first is None:
                    t_first = now
                elif last_ev_t is not None:
                    itls.append((now - last_ev_t) * 1000.0)
                last_ev_t = now
                t_last = now

            if rc:
                if t_think_start is None:
                    t_think_start = now
                t_think_end = now
                think_chunks += 1
                reasoning_parts.append(rc)
            if cc:
                content_chunks += 1
                content_parts.append(cc)
            if tc:
                if t_tool_start is None:
                    t_tool_start = now
                t_tool_end = now
                tool_chunks += 1
                for item in tc:
                    idx = item.get("index", 0)
                    fn = item.get("function") or {}
                    entry = tool_calls_acc.setdefault(idx, {"name": "", "args": []})
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["args"].append(fn["arguments"])

    t_end = t_last or time.perf_counter()
    decode_s = max(1e-6, (t_end - t_first)) if t_first else max(1e-6, t_end - t_start)
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first else 0.0
    comp_tok = int(usage.get("completion_tokens") or 0)
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    tok_s = comp_tok / decode_s if comp_tok > 0 else 0.0

    reasoning = "".join(reasoning_parts)
    content = "".join(content_parts)
    tools_out = [{"name": v["name"], "arguments": "".join(v["args"])} for _, v in sorted(tool_calls_acc.items())]
    full_blob = json.dumps({"reasoning": reasoning, "content": content, "tools": tools_out}, ensure_ascii=False, sort_keys=True)
    sha = hashlib.sha256(full_blob.encode("utf-8")).hexdigest()[:16]
    sha_text = hashlib.sha256((reasoning + content).encode("utf-8")).hexdigest()[:16]

    think_dt = (t_think_end - t_think_start) if (t_think_start and t_think_end and t_think_end > t_think_start) else 0.0
    tool_dt = (t_tool_end - t_tool_start) if (t_tool_start and t_tool_end and t_tool_end > t_tool_start) else 0.0

    return {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "ttft_ms": ttft_ms,
        "decode_s": decode_s,
        "tok_s": tok_s,
        "think_chunks_s": (think_chunks / think_dt) if think_dt > 0 else 0.0,
        "tool_chunks_s": (tool_chunks / tool_dt) if tool_dt > 0 else 0.0,
        "tool_calls": tools_out,
        "sha": sha,
        "sha_text": sha_text,
        "itls_ms": itls,
        # The server's decode clock (timings.predicted_ms): from the end of prefill to the last token, every decode
        # forward of the turn; srv_tok_s is the completion tokens after the first over it. tok_s above is the
        # client's - all completion tokens over the time from the first chunk to the last - and a tool call's first
        # chunk is its name: the forwards before it are not in that time, their tokens are in the count. On a call
        # of a few dozen tokens one forward more or less before the name moves tok_s by 10-20%.
        "srv_decode_ms": float(timings.get("predicted_ms") or 0.0),
        "srv_tok_s": float(timings.get("predicted_per_second") or 0.0),
        "suffix_rounds": int(strix.get("suffix_rounds") or 0),
        "suffix_accepted": int(strix.get("suffix_accepted_tokens") or 0),
    }


def get_metrics(base_url: str) -> dict:
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as r:
        txt = r.read().decode("utf-8")
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def main() -> None:
    ap = argparse.ArgumentParser(description="Agentic tool-call & speculative decoding benchmark suite")
    ap.add_argument("--url", default="http://127.0.0.1:5300")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--sanity", action="store_true", help="Run 1-shot sanity check for E1..E11")
    ap.add_argument("--suite", choices=["A", "B", "C", "AB"], default="AB")
    ap.add_argument("--trials", type=int, default=5, help="Trials per case in Suite A/B (default 5)")
    ap.add_argument("--out", required=True, help="Output JSON path")
    args = ap.parse_args()

    cases = build_agentic_cases()

    # Untimed warmup ping (AGENTS.md §4.4)
    _ = stream_chat(args.url, args.model, [{"role": "user", "content": "ping"}], max_tokens=5)

    if args.sanity:
        sanity_res = {}
        for name, cfg in cases.items():
            r = stream_chat(args.url, args.model, cfg["messages"], 1024, cfg["tools"], cfg["tool_choice"])
            names = [t["name"] for t in r["tool_calls"]]
            print(f"{name:3s}: tok={r['completion_tokens']:4d} tok/s={r['tok_s']:6.2f} tools={len(names)} names={names} sha={r['sha']}")
            sanity_res[name] = {"tokens": r["completion_tokens"], "tok_s": r["tok_s"], "tools": names, "sha": r["sha"]}
        Path(args.out).write_text(json.dumps(sanity_res, indent=2))
        return

    res: dict = {"url": args.url, "model": args.model}

    if args.suite in ("A", "AB"):
        det = {}
        for k, prompt in PROMPTS_P.items():
            runs = [stream_chat(args.url, args.model, [{"role": "user", "content": prompt}], 256) for _ in range(3)]
            hashes = [r["sha_text"] for r in runs]
            det[k] = {"hashes": hashes, "deterministic": len(set(hashes)) == 1, "mean_tok_s": statistics.mean(r["tok_s"] for r in runs)}
            print(f"[Suite A] {k}: det={det[k]['deterministic']} sha={hashes[0]} mean={det[k]['mean_tok_s']:.2f}")

        p1_runs = [stream_chat(args.url, args.model, [{"role": "user", "content": PROMPTS_P["P1"]}], 256) for _ in range(args.trials)]
        res["suite_a"] = {
            "p1_p6_det": det,
            "p1_n_tok_s": [r["tok_s"] for r in p1_runs],
            "p1_mean": statistics.mean(r["tok_s"] for r in p1_runs),
            "p1_std": statistics.stdev(r["tok_s"] for r in p1_runs) if len(p1_runs) > 1 else 0.0,
        }
        print(f"[Suite A] P1 n={args.trials}: {res['suite_a']['p1_mean']:.2f} +- {res['suite_a']['p1_std']:.2f} tok/s")

    if args.suite in ("B", "AB"):
        suite_b = {}
        for name, cfg in cases.items():
            runs = []
            for _ in range(args.trials):
                m0 = get_metrics(args.url)
                r = stream_chat(args.url, args.model, cfg["messages"], 1024, cfg["tools"], cfg["tool_choice"])
                m1 = get_metrics(args.url)
                r["mtp_drafted_delta"] = m1.get("strix_agg_mtp_drafted_tokens_total", 0) - m0.get("strix_agg_mtp_drafted_tokens_total", 0)
                r["mtp_accepted_delta"] = m1.get("strix_agg_mtp_accepted_tokens_total", 0) - m0.get("strix_agg_mtp_accepted_tokens_total", 0)
                r["forwards_delta"] = m1.get("strix_agg_mtp_verify_steps_total", 0) - m0.get("strix_agg_mtp_verify_steps_total", 0)
                runs.append(r)
            toks = [r["tok_s"] for r in runs]
            srv_toks = [r["srv_tok_s"] for r in runs]
            shas = [r["sha"] for r in runs]
            suite_b[name] = {
                "mean_tok_s": statistics.mean(toks),
                "std_tok_s": statistics.stdev(toks) if len(toks) > 1 else 0.0,
                "mean_srv_tok_s": statistics.mean(srv_toks),
                "std_srv_tok_s": statistics.stdev(srv_toks) if len(srv_toks) > 1 else 0.0,
                "mean_srv_decode_ms": statistics.mean(r["srv_decode_ms"] for r in runs),
                "mean_think_chunks_s": statistics.mean(r["think_chunks_s"] for r in runs),
                "mean_tool_chunks_s": statistics.mean(r["tool_chunks_s"] for r in runs),
                "completion_tokens": runs[0]["completion_tokens"],
                "tool_calls_count": len(runs[0]["tool_calls"]),
                "tool_names": [t["name"] for t in runs[0]["tool_calls"]],
                "sha": shas[0],
                "deterministic": len(set(shas)) == 1,
                "mtp_drafted": statistics.mean(r["mtp_drafted_delta"] for r in runs),
                "mtp_accepted": statistics.mean(r["mtp_accepted_delta"] for r in runs),
                "decode_forwards": statistics.mean(r["forwards_delta"] for r in runs),
                "suffix_rounds": runs[0]["suffix_rounds"],
                "suffix_accepted": runs[0]["suffix_accepted"],
            }
            print(
                f"[Suite B] {name:3s}: {suite_b[name]['mean_tok_s']:6.2f} +- {suite_b[name]['std_tok_s']:4.2f} tok/s | "
                f"server {suite_b[name]['mean_srv_tok_s']:6.2f} +- {suite_b[name]['std_srv_tok_s']:4.2f} "
                f"({suite_b[name]['mean_srv_decode_ms']:.0f} ms, {suite_b[name]['decode_forwards']:.0f} forwards) | "
                f"tool={suite_b[name]['mean_tool_chunks_s']:5.1f} | tok={suite_b[name]['completion_tokens']:4d} | "
                f"suffix={suite_b[name]['suffix_accepted']} in {suite_b[name]['suffix_rounds']} | "
                f"tools={suite_b[name]['tool_names']} | det={suite_b[name]['deterministic']}"
            )
        res["suite_b"] = suite_b

    if args.suite == "C":
        slot_tasks = [
            ("E1", cases["E1"]),
            ("E2", cases["E2"]),
            ("E6", cases["E6"]),
            ("P1", {"messages": [{"role": "user", "content": PROMPTS_P["P1"]}], "tools": None, "tool_choice": None}),
        ]
        trials = []
        for t in range(3):
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = {
                    name: ex.submit(stream_chat, args.url, args.model, cfg["messages"], 512, cfg["tools"], cfg["tool_choice"])
                    for name, cfg in slot_tasks
                }
                out_t = {name: fut.result() for name, fut in futs.items()}
            wall_s = time.perf_counter() - t0
            total_tok = sum(v["completion_tokens"] for v in out_t.values())
            all_itls = [x for v in out_t.values() for x in v["itls_ms"]]
            trials.append({
                "wall_s": wall_s,
                "agg_tok_s": total_tok / wall_s,
                "per_slot_tok_s": {k: v["tok_s"] for k, v in out_t.items()},
                "itl_p50": pct(all_itls, 50),
                "itl_p95": pct(all_itls, 95),
                "itl_p99": pct(all_itls, 99),
            })
            print(
                f"[Suite C] trial {t+1}: agg={trials[-1]['agg_tok_s']:.2f} tok/s | "
                f"ITL p50={trials[-1]['itl_p50']:.1f}ms p95={trials[-1]['itl_p95']:.1f}ms p99={trials[-1]['itl_p99']:.1f}ms"
            )
        res["suite_c"] = {
            "trials": trials,
            "agg_mean": statistics.mean(x["agg_tok_s"] for x in trials),
            "agg_std": statistics.stdev(x["agg_tok_s"] for x in trials),
            "itl_p50_mean": statistics.mean(x["itl_p50"] for x in trials),
            "itl_p95_mean": statistics.mean(x["itl_p95"] for x in trials),
            "itl_p99_mean": statistics.mean(x["itl_p99"] for x in trials),
        }

    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
