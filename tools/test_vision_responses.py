#!/usr/bin/env python3
"""Verification of vision input on /v1/responses (input_image parts).

Run on aislop under the wrapper (it stops prod, starts the binary on :5300, restores prod):
    ssh aislop '~/bin/faf-run-exp <bin> <conf> "python3 tools/test_vision_responses.py" 900'

Checks:
  1. Cold response with an input_image part: the model sees the pixels (solid red PNG -> "red").
  2. An image inside a function_call_output's output parts reaches the prompt.
  3. Turn 1 with an image -> the slot evicted (4 filler conversations on 4 slots) -> a text-only
     continuation through previous_response_id: the stored turn's pad rows re-forward real pixels
     (the answer is still "red"), never bare pads.
  4. A file part and a remote http(s) URL are honest 400s, not silent drops.
  5. A continuation whose input lists [message, function_call_output] but renders tool outputs first:
     each image keeps its own pixels (different sizes, so swapped merged counts fail too).
  6. A fixed text-only conversation hashes its output (bit-identity vs the previous binary -
     the hash prints; compare by hand, never hardcoded here).
"""
import base64
import hashlib
import json
import random
import struct
import sys
import urllib.error
import urllib.request
import zlib

BASE = "http://127.0.0.1:5300"
SALT = str(random.randrange(10 ** 9))  # the on-disk prompt cache outlives the server: keep prompts fresh
FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (("  | " + detail) if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def png_solid(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


RED_URL = "data:image/png;base64," + base64.b64encode(png_solid(224, 224, (255, 0, 0))).decode()
GREEN_URL = "data:image/png;base64," + base64.b64encode(png_solid(224, 224, (0, 200, 0))).decode()
GREEN_BIG_URL = "data:image/png;base64," + base64.b64encode(png_solid(336, 336, (0, 200, 0))).decode()


def responses(body):
    body = dict(body)
    body.setdefault("model", "test")
    body.setdefault("reasoning", {"effort": "none"})
    body.setdefault("temperature", 0)
    body.setdefault("stream", False)
    req = urllib.request.Request(BASE + "/v1/responses", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def text_of(j):
    out = []
    for item in j.get("output", []):
        for part in item.get("content", []) or []:
            if isinstance(part, dict) and part.get("text"):
                out.append(part["text"])
    return "".join(out)


def resp_id(j):
    return j.get("id", "")


def user_img(url, ask):
    return {"role": "user", "content": [{"type": "input_image", "image_url": url},
                                        {"type": "text", "text": ask}]}


def main():
    # --- 1. cold response with an image ---
    st, j = responses({"instructions": "You are a terse test assistant. " + SALT,
                       "input": [user_img(RED_URL, "What color is this image? Answer in one word.")],
                       "max_output_tokens": 32})
    t1 = text_of(j)
    check("1: cold image 200", st == 200, "status %s %s" % (st, json.dumps(j)[:200]))
    check("1: sees red", "red" in t1.lower(), repr(t1[:120]))

    # --- 2. an image inside a function_call_output ---
    st, j = responses({"instructions": "You are a terse test assistant. " + SALT,
                       "input": [{"type": "function_call", "call_id": "c1", "name": "look", "arguments": "{}"},
                                 {"type": "function_call_output", "call_id": "c1",
                                  "output": [{"type": "output_text", "text": "camera frame: "},
                                             {"type": "input_image", "image_url": GREEN_URL}]},
                                 {"role": "user", "content": "What color was the tool's image? One word."}],
                       "max_output_tokens": 32})
    t2 = text_of(j)
    check("2: tool-output image 200", st == 200, "status %s %s" % (st, json.dumps(j)[:200]))
    check("2: sees green", "green" in t2.lower(), repr(t2[:120]))

    # --- 3. eviction between an image turn and a text-only continuation ---
    st, j = responses({"instructions": "You are a terse test assistant. " + SALT,
                       "input": [user_img(RED_URL, "What color is this image? Remember it.")],
                       "max_output_tokens": 32})
    rid = resp_id(j)
    check("3: image turn 200", st == 200 and rid, "status %s" % st)
    words = ("alpha brisk cedar delta ember flint grain harbor ivory jagged kettle lunar mango nimbus onyx "
             "prism quartz ripple solar tundra umber velvet walnut xenon yonder zephyr").split()
    r_ = random.Random(7)
    for k in range(4):  # one conversation per slot: the image slot goes LRU
        filler = " ".join(r_.choice(words) + "-" + str(i) for i in range(300))
        responses({"instructions": "Filler %d %s" % (k, SALT),
                   "input": [{"role": "user", "content": "Summarize in one short sentence: " + filler}],
                   "max_output_tokens": 16})
    st, j = responses({"previous_response_id": rid,
                       "input": [{"role": "user",
                                  "content": "What color was the image I showed you? One word."}],
                       "max_output_tokens": 32})
    t3 = text_of(j)
    check("3: continuation 200", st == 200, "status %s %s" % (st, json.dumps(j)[:200]))
    check("3: pixels survived the cold prefill", "red" in t3.lower(), repr(t3[:120]))

    # --- 4. honest 400s ---
    st, j = responses({"input": [{"role": "user",
                                  "content": [{"type": "file", "file_id": "file-abc"},
                                              {"type": "text", "text": "read this"}]}]})
    check("4: file part 400", st == 400, "status %s" % st)
    st, j = responses({"input": [{"role": "user",
                                  "content": [{"type": "input_image", "image_url": "https://x.test/a.png"},
                                              {"type": "text", "text": "what color?"}]}]})
    check("4: remote URL 400", st == 400, "status %s" % st)

    # --- 5. continuation: input lists the message first, but the renderer emits tool outputs first ---
    st, j = responses({"instructions": "You are a terse test assistant. " + SALT,
                       "input": [{"role": "user", "content": "Reply with the single word: ready"}],
                       "max_output_tokens": 16})
    rid = resp_id(j)
    check("5: setup turn 200", st == 200 and rid, "status %s" % st)
    st, j = responses({"previous_response_id": rid,
                       "input": [{"role": "user", "content": [
                           {"type": "input_image", "image_url": RED_URL},
                           {"type": "text", "text": "This image is in my message. Answer in the exact form "
                                                     "TOOL=<color> MESSAGE=<color>: the color of the image in "
                                                     "the tool_response block, then the color of this image."}]},
                                  {"type": "function_call_output", "call_id": "c9",
                                   "output": [{"type": "input_image", "image_url": GREEN_BIG_URL},
                                              {"type": "output_text", "text": "camera frame"}]}],
                       "max_output_tokens": 48})
    norm = text_of(j).lower().replace(" ", "")
    check("5: mixed-order continuation 200", st == 200, "status %s %s" % (st, json.dumps(j)[:200]))
    check("5: tool image green, message image red",
          "tool=green" in norm and "message=red" in norm, repr(text_of(j)[:160]))

    # --- 6. text-only bit-identity hash (compare against the previous binary by hand) ---
    conv = [{"role": "user", "content": "Name the planet fourth from the Sun in one word."},
            {"role": "assistant", "content": "Mars."},
            {"role": "user", "content": "And the third? One word."}]
    st, j = responses({"instructions": "Terse. " + SALT, "input": conv, "max_output_tokens": 16})
    h = hashlib.sha256(text_of(j).encode()).hexdigest()
    print("HASH text-only continuation: %s  (text=%r)" % (h, text_of(j)[:60]))
    check("6: text-only 200", st == 200, "status %s" % st)

    print("== %d failure(s)" % len(FAILURES))
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
