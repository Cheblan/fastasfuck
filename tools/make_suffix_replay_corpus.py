#!/usr/bin/env python3
"""Cut a replay corpus for tools/bench_suffix_replay out of a git history: real edits as agent turns.

Every modified text file of a commit becomes agent turns whose answer is known - the commit's own result - so a
drafting policy can be replayed on them with no model:

  rewrite  the old file in the prompt, the new file as the answer (full-file output)
  edit     read_file's numbered output in the prompt, one `edit` call (old_string / new_string) per hunk
  patch    the same prompt, one `apply_patch` call holding the commit's unified diff
  fresh    no file in the prompt, the new file as the answer (control: nothing to copy from)

One JSON object per line: {"id", "kind", "prompt": [[plain, text], ...], "output": [[plain, text], ...],
"lookup": [text, ...]}. plain = 1 marks file / tool text, where an added token's spelling ("<|im_end|>" inside a
source file) is ordinary text; "lookup" holds the tool responses the server would index with their line numbers
stripped (serve/http_server.cpp collect_suffix_lookup_tokens).

Usage: make_suffix_replay_corpus.py [--repo DIR] [--max-cases N] [--out corpus.jsonl]
"""
import argparse
import json
import subprocess
import sys

EXTS = (".cpp", ".hpp", ".hip", ".h", ".c", ".py", ".rs", ".go", ".js", ".ts", ".tsx", ".java", ".md", ".rst",
        ".conf", ".toml", ".yml", ".yaml", ".txt", ".json", ".sh", ".html", ".css")
SYSTEM = (
    "You are a coding agent. Use the tools to read and change files.\n\n"
    "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "</function>\n</tool_call>"
)


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True).stdout


def text_of(repo, rev, path):
    try:
        return git(repo, "show", f"{rev}:{path}").decode("utf-8")
    except (subprocess.CalledProcessError, UnicodeDecodeError):
        return None


def hunks_of(diff):
    """[(old_text, new_text)] of a unified diff's hunks (context lines in both)."""
    out, old, new = [], None, None
    for line in diff.split("\n"):
        if line.startswith("@@"):
            if old is not None:
                out.append(("\n".join(old), "\n".join(new)))
            old, new = [], []
        elif old is None or line.startswith("\\"):
            continue
        elif line.startswith("-"):
            old.append(line[1:])
        elif line.startswith("+"):
            new.append(line[1:])
        else:
            old.append(line[1:]), new.append(line[1:])
    if old is not None:
        out.append(("\n".join(old), "\n".join(new)))
    return out


def turn(role, *parts):
    return [[0, f"<|im_start|>{role}\n"], *parts, [0, "<|im_end|>\n"]]


def call(name, *params):
    parts = [[0, f"<tool_call>\n<function={name}>\n"]]
    for key, value in params:
        parts += [[0, f"<parameter={key}>\n"], [1, value], [0, "\n</parameter>\n"]]
    return parts + [[0, "</function>\n</tool_call>"]]


def cases_of(repo, commit, subject, path, max_hunks):
    old, new = text_of(repo, commit + "^", path), text_of(repo, commit, path)
    if old is None or new is None:
        return
    diff = git(repo, "diff", "-U3", commit + "^", commit, "--", path).decode("utf-8", "replace")
    diff = diff[diff.index("--- "):] if "--- " in diff else ""
    hunks = hunks_of(diff)
    if not hunks:
        return
    task = f"{subject}\n\nApply this change to {path}."
    numbered = "\n".join(f"{i + 1:6d}\t{line}" for i, line in enumerate(old.split("\n")))
    read = (
        turn("system", [0, SYSTEM]) + turn("user", [1, task]) + turn("assistant", *call("read_file", ("path", path)))
        + turn("user", [0, "<tool_response>\n"], [1, numbered], [0, "\n</tool_response>"])
        + [[0, "<|im_start|>assistant\n"]]
    )
    end = [[0, "<|im_end|>"]]
    base = f"{commit[:9]}:{path}"
    yield {"id": base + ":rewrite", "kind": "rewrite", "lookup": [],
           "prompt": turn("system", [0, SYSTEM]) + turn("user", [1, f"{task}\n\n{path}:\n```\n{old}\n```"])
           + [[0, "<|im_start|>assistant\n"]],
           "output": [[0, "```\n"], [1, new], [0, "\n```"]] + end}
    edits = []
    for i, (h_old, h_new) in enumerate(hunks[:max_hunks]):
        edits += ([[0, "\n"]] if i else []) + call("edit", ("path", path), ("old_string", h_old), ("new_string", h_new))
    yield {"id": base + ":edit", "kind": "edit", "lookup": [numbered], "prompt": read, "output": edits + end}
    yield {"id": base + ":patch", "kind": "patch", "lookup": [numbered], "prompt": read,
           "output": call("apply_patch", ("patch", diff.rstrip("\n"))) + end}
    yield {"id": base + ":fresh", "kind": "fresh", "lookup": [],
           "prompt": turn("system", [0, SYSTEM]) + turn("user", [1, f"{subject}\n\nWrite {path}."])
           + [[0, "<|im_start|>assistant\n"]],
           "output": [[0, "```\n"], [1, new], [0, "\n```"]] + end}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--max-cases", type=int, default=150, help="file changes taken (4 turns each)")
    ap.add_argument("--min-bytes", type=int, default=1500)
    ap.add_argument("--max-bytes", type=int, default=24000, help="largest old file taken")
    ap.add_argument("--max-changed", type=int, default=120, help="most changed lines of a file change")
    ap.add_argument("--max-hunks", type=int, default=8)
    ap.add_argument("--out", default="-")
    a = ap.parse_args()

    log = git(a.repo, "log", "--no-merges", "--diff-filter=M", "--numstat", "--format=C %H %s", a.rev).decode(
        "utf-8", "replace")
    picks, commit, subject = [], None, None
    for line in log.split("\n"):
        if line.startswith("C "):
            commit, _, subject = line[2:].partition(" ")
            continue
        f = line.split("\t")
        if len(f) != 3 or not f[0].isdigit() or not f[2].endswith(EXTS):
            continue
        if 1 <= int(f[0]) + int(f[1]) <= a.max_changed:
            picks.append((commit, subject, f[2]))
    # Spread over the whole history rather than the newest commits only.
    stride = max(1, len(picks) // max(1, 2 * a.max_cases))
    out = sys.stdout if a.out == "-" else open(a.out, "w", encoding="utf-8")
    n = 0
    for commit, subject, path in picks[::stride]:
        if n >= a.max_cases:
            break
        try:
            size = int(git(a.repo, "cat-file", "-s", f"{commit}^:{path}"))
        except subprocess.CalledProcessError:
            continue
        if not a.min_bytes <= size <= a.max_bytes:
            continue
        made = list(cases_of(a.repo, commit, subject, path, a.max_hunks))
        for case in made:
            out.write(json.dumps(case, ensure_ascii=False) + "\n")
        n += bool(made)
    print(f"{n} file changes, {4 * n} turns", file=sys.stderr)


if __name__ == "__main__":
    main()
