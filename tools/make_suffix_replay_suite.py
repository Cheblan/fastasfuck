#!/usr/bin/env python3
"""Suite B of tools/bench_agentic_tools.py (E1..E11) as replay turns for tools/bench_suffix_replay.

The prompts are the suite's own - its messages and tools, with the repository files it reads taken at REV -
rendered as serve/chat_template.cpp renders them with thinking off (the published runs show no reasoning). The
answers are not a model's, none were published: they are written here to the tool names and token counts of
docs/benchmarks/1.7.x, so a turn's copy structure (what repeats the prompt, where it leaves it) is the suite's and
its wording is not. Where the two models answer differently (E3, E7: the 125B reads the file again, the 35B edits)
both answers are turns, and so are the forms a short answer takes in agent traffic: a sentence before the call, a
call that leaves the earlier one after its path.

One JSON object per line, as tools/make_suffix_replay_corpus.py writes them ("kind" names the answer's form).

Usage: make_suffix_replay_suite.py [--repo DIR] [--out suite.jsonl]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_agentic_tools as suite  # noqa: E402 - the suite's messages and tools

# serve/chat_template.cpp: kToolsIntro, kToolsFormat, the generation prompt with thinking off.
TOOLS_INTRO = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
TOOLS_FORMAT = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified "
    "format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in "
    "natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer "
    "the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)
NO_THINK = "<think>\n\n</think>\n\n"
# main at the gfx1151 A/B of PR #35: the files the suite read there, and the lines the answers below quote.
REV = "01e25c4"


def call(name, *params):
    """A tool call as the template writes it: [plain, text] parts, the values plain."""
    parts = [[0, f"<tool_call>\n<function={name}>\n"]]
    for key, value in params:
        parts += [[0, f"<parameter={key}>\n"], [1, value], [0, "\n</parameter>\n"]]
    return parts + [[0, "</function>\n</tool_call>"]]


def render(messages, tools):
    """serve/chat_template.cpp render_chat for the suite's message shapes, up to the generation prompt."""
    parts = [[0, "<|im_start|>system\n"]]
    if tools:
        parts += [[0, TOOLS_INTRO]]
        for tool in tools:
            parts += [[0, "\n"], [1, json.dumps(tool, ensure_ascii=False)]]
        parts += [[0, "\n</tools>" + TOOLS_FORMAT + "\n\n"]]
    parts += [[1, messages[0]["content"].strip()], [0, "<|im_end|>\n"]]
    for k, m in enumerate(messages[1:], 1):
        if m["role"] == "user":
            parts += [[0, "<|im_start|>user\n"], [1, m["content"].strip()], [0, "<|im_end|>\n"]]
        elif m["role"] == "assistant":
            parts += [[0, "<|im_start|>assistant\n" + NO_THINK]]
            for j, c in enumerate(m["tool_calls"]):
                args = json.loads(c["function"]["arguments"])
                parts += ([[0, "\n"]] if j else []) + call(c["function"]["name"], *args.items())
            parts += [[0, "<|im_end|>\n"]]
        else:  # tool: a run of them is one user turn
            if messages[k - 1]["role"] != "tool":
                parts += [[0, "<|im_start|>user"]]
            parts += [[0, "\n<tool_response>\n"], [1, m["content"].strip()], [0, "\n</tool_response>"]]
            if k + 1 == len(messages) or messages[k + 1]["role"] != "tool":
                parts += [[0, "<|im_end|>\n"]]
    return parts + [[0, "<|im_start|>assistant\n" + NO_THINK]]


def grab(text, first, last):
    """The lines of text from the one holding `first` through the next one holding `last`."""
    lines = text.split("\n")
    i = next(k for k, line in enumerate(lines) if first in line)
    j = next(k for k in range(i, len(lines)) if last in lines[k])
    return "\n".join(lines[i:j + 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default="-")
    a = ap.parse_args()

    def read_lines(rel_path, start=1, end=9999):
        text = subprocess.run(["git", "-C", a.repo, "show", f"{REV}:{rel_path}"], check=True,
                              stdout=subprocess.PIPE).stdout.decode("utf-8")
        return "\n".join(text.splitlines()[start - 1:end])

    suite.read_lines = read_lines
    cases = suite.build_agentic_cases()
    files = {e: [m["content"] for m in c["messages"] if m["role"] == "tool"] for e, c in cases.items()}
    out = []

    def add(turn_id, kind, answer):
        e = turn_id.split("-")[0]
        out.append({"id": turn_id, "kind": kind, "prompt": render(cases[e]["messages"], cases[e]["tools"]),
                    "output": answer + [[0, "<|im_end|>"]], "lookup": files[e]})

    hc, sfx, cfg, presets = files["E1"][0], files["E2"][0], files["E7"][0], files["E10"][0]
    read_sfx = ("filePath", "serve/suffix_draft.hpp")
    read_cfg = ("filePath", "serve/server_config.cpp")

    # E1 (125B 257 tokens, 35B 261): one edit in kernels/hc.hip.
    old = grab(hc, "const int waves = kThreads / device_warp_size(kThreads);",
               "dim3 grid_mt((unsigned)((R + waves - 1) / waves), 1), block_mt(kThreads);")
    new = old.replace(
        "    if (ks_override <= 0 && T >= 2 && T <= 8",
        "    // T == 1 must not use hc_down_mt_kernel: hc_down_mt_ks returns 1 there, the single-token path splits K.\n"
        "    STRIX_CHECK(ks_override <= 0 || T > 8 || ks_override <= 2, fn, \": ks_override \", ks_override, "
        "\" with T = \", T);\n"
        "    if (ks_override <= 0 && T >= 2 && T <= 8")
    add("E1-edit", "edit", call("edit", ("filePath", "kernels/hc.hip"), ("oldString", old), ("newString", new)))

    # E2 (both 99): one edit of one line; also behind a sentence.
    old = "    static constexpr int kMaxChain = 48;  // candidates examined per query (newest first)"
    e2 = call("edit", read_sfx, ("oldString", old), ("newString", old.replace("48", "64")))
    add("E2-edit", "edit", e2)
    for v, say in enumerate(["I'll start with the constant in `serve/suffix_draft.hpp`.",
                             "First the `kMaxChain` change, then the comment in the server config."]):
        add(f"E2-say{v}", "say+edit", [[1, say + "\n\n"]] + e2)

    # E3 (125B 58: read_file again; 35B ~250: an edit) and E7 (125B 54: read_file; 35B: apply_patch). The 125B's
    # calls stream twice the tool chunks of E4's bare one: a line range, or the like, after the path.
    ranges = [(("startLine", "60"), ("endLine", "100")), (("offset", "60"), ("limit", "45")),
              (("start_line", "65"), ("end_line", "100"))]
    says = {"E3": ["I need to see the exact lines 69 and 98 of the file to fix the narrowing issues correctly. "
                   "Let me read the file first.",
                   "The file content shown does not include the lines the compiler reports, so I'll read "
                   "`serve/suffix_draft.hpp` again before editing.",
                   "Let me look at the current state of `serve/suffix_draft.hpp` around "
                   "`prev_[(size_t)p] = head_[h];` before making the edit."],
            "E7": ["I need to see the full file to produce an exact unified diff with the correct context lines.",
                   "To write the patch against the right lines, I'll read `serve/server_config.cpp` first.",
                   "Let me read the file to get the exact text of the `suffix-draft-max` and `mtp-margin` entries."]}
    for e, path, again in (("E3", read_sfx, ranges[0]), ("E7", read_cfg, (("offset", "335"), ("limit", "40")))):
        for v in range(3):
            add(f"{e}-read+2.{v}", "read+2", call("read_file", path, *ranges[v]))
            add(f"{e}-say+read{v}", "say+read", [[1, says[e][v] + "\n\n"]] + call("read_file", path))
            add(f"{e}-say+read+2.{v}", "say+rd2", [[1, says[e][v] + "\n\n"]] + call("read_file", path, *again))
    old = grab(sfx, "const uint32_t h = hash(&tok_[(size_t)(p + 1 - kMinMatch)]);", "head_[h] = (int32_t)p;")
    new = old.replace("prev_[(size_t)p] = head_[h];", "prev_[static_cast<size_t>(p)] = head_[h];").replace(
        "head_[h] = (int32_t)p;",
        "STRIX_CHECK(p <= INT32_MAX, \"SuffixIndex: position \", p, \" does not fit the 32-bit chains\");\n"
        "        head_[h] = static_cast<int32_t>(p);")
    add("E3-edit", "edit", call("edit", read_sfx, ("oldString", old), ("newString", new)))
    diff = ["--- a/serve/server_config.cpp", "+++ b/serve/server_config.cpp", "@@ -341,13 +341,14 @@"]
    for line in cfg.split("\n")[6:19]:
        if '"suffix drafting: most suffix tokens per verify' in line:
            diff += ["-" + line, "+" + line.replace("(the length itself follows the verify cost curve)\"},",
                                                    "(the length itself follows the verify cost curve; rows past \""),
                     "+         \"kWmmaMinTokens take the WMMA verify path)\"},"]
        elif '{"mtp-margin", K::Number' in line:
            diff += ["-" + line, "+" + line.replace('"1.5"', '"1.6"')]
        else:
            diff.append(" " + line)
    add("E7-patch", "patch", call("apply_patch", ("patch", "\n".join(diff))))

    # E4 (125B 30): the earlier read_file call again, token for token.
    add("E4-read", "read", call("read_file", ("filePath", "tools/test_suffix_draft.cpp")))

    # E5 (both 1024, the suite's max_tokens): the file again with small changes, cut about where 1024 tokens end.
    new = sfx.replace("    struct Match {",
                      "    /// A backward match of the history's suffix against an earlier occurrence.\n"
                      "    /// `len` tokens matched; the continuation starts at `next`.\n    struct Match {")
    for query in ("int64_t size() const {", "int32_t token(int64_t q) const {", "Match find_against(", "Match find("):
        new = new.replace("    " + query, "    [[nodiscard]] " + query)
    kept = []
    for line in new.split("\n"):
        if sum(len(k) + 1 for k in kept) + len(line) > 3300:
            break
        kept.append(line)
    add("E5-rewrite", "rewrite", [[0, "```cpp\n"], [1, "\n".join(kept)]])

    # E6 (125B 169, 35B 162): edit_batch with three replacements.
    edits = json.dumps([
        {"oldText": "    static constexpr int kMaxChain = 48;", "newText": "    static constexpr int kMaxChain = 64;"},
        {"oldText": "    static constexpr double kDecay = 0.97;",
         "newText": "    static constexpr double kDecay = 0.95;"},
        {"oldText": "    int64_t size() const { return (int64_t)tok_.size(); }",
         "newText": "    [[nodiscard]] int64_t size() const { return (int64_t)tok_.size(); }"}], ensure_ascii=False)
    add("E6-batch", "batch", call("edit_batch", ("path", "serve/suffix_draft.hpp"), ("edits", edits)))

    # E8 (125B 104, 35B 117): three exploration calls.
    add("E8-calls", "calls", call("grep_search", ("query", "kGroupedMinTokens"), ("path", "runtime/")) + [[0, "\n"]]
        + call("read_file", ("filePath", "runtime/qwen4exp.hpp")) + [[0, "\n"]]
        + call("bash", ("command", "git log --oneline -3")))

    # E9 (125B 54, 35B 60): one bash call.
    add("E9-bash", "bash", call("bash", ("command", "cmake --build --preset strix --target test_suffix_draft "
                                         "test_suffix_engine && ./build/strix/test_suffix_draft && git diff --stat")))

    # E10 (125B 262, 35B 264): one edit in CMakePresets.json.
    old = "    {\n" + grab(presets, '"name": "strix",', '"binaryDir": "${sourceDir}/build/strix"') + "\n    }\n  ],"
    new = old.replace("\n    }\n  ],", "\n    },\n    {\n      \"name\": \"strix-asan\",\n"
                      "      \"displayName\": \"AddressSanitizer build (gfx1151, Release)\",\n"
                      "      \"inherits\": \"strix\",\n      \"binaryDir\": \"${sourceDir}/build/strix-asan\",\n"
                      "      \"cacheVariables\": {\n"
                      "        \"CMAKE_CXX_FLAGS\": \"-fsanitize=address -fno-omit-frame-pointer\"\n"
                      "      }\n    }\n  ],")
    add("E10-edit", "edit", call("edit", ("filePath", "CMakePresets.json"), ("oldString", old), ("newString", new)))

    # E11 (125B 381): prose, no tool.
    add("E11-prose", "prose", [[1, (
        "**`SuffixIndex::find`** walks the hash chain of the history's last `kMinMatch`-gram, newest first, and "
        "examines at most `kMaxChain` (48) candidates. For each candidate it measures the backward match length, "
        "which is capped "
        "at `kMaxMatch` (64) tokens. The worst case is therefore O(`kMaxChain` × `kMaxMatch`) = O(48 × 64) token "
        "comparisons per query, a constant bound that does not depend on the history length. Hash collisions do not "
        "change this: a colliding candidate measures a match length of 0 after one comparison.\n\n"
        "**`SuffixIndex::sync`** first finds the common prefix of the indexed tokens and the new sequence, which is "
        "O(min(n, m)) comparisons for an index of n tokens and a sequence of m tokens. It then truncates the index to "
        "that prefix, undoing the appends newest first at O(1) per removed token (`head_[h] = prev_[p]`), and appends "
        "the rest of the sequence at O(1) per token. The worst case is O(n + m): the whole index is undone and the "
        "whole sequence is appended, which happens when the first token differs.\n\n"
        "**Memory per indexed token** is 8 bytes: 4 bytes for the token id in `tok_` and 4 bytes for the chain link in "
        "`prev_`. On top of that the index holds a fixed head table of 2^`kHashBits` = 2^20 entries of 4 bytes each, "
        "which is 4 MiB regardless of how many tokens are indexed.\n\n"
        "In short: `find` is bounded by a constant (at most 48 candidates of at most 64 tokens each), `sync` is linear "
        "in the tokens that changed plus the common prefix scan, and the footprint is 8 bytes per token plus the 4 MiB "
        "head table.")]])

    f = sys.stdout if a.out == "-" else open(a.out, "w", encoding="utf-8")
    for c in out:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(out)} turns", file=sys.stderr)


if __name__ == "__main__":
    main()
