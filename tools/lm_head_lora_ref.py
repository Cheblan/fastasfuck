#!/usr/bin/env python3
"""An independent NumPy evaluation of an LM-head LoRA's logits delta, for tools/test_lm_head_lora.

Reads a PEFT adapter directory (adapter_config.json + adapter_model.safetensors) with its own few lines of
safetensors parsing - nothing of the C++ reader - draws `rows` hidden rows (seeded, rounded to BF16 values like
a BF16 run's), and writes

    "LMLORAR1", int64 rows / d / vocab / rank, float64 strength,
    float32 h [rows, d], z [rows, rank] = A h, delta [rows, vocab] = strength * (lora_alpha / r) * B z

with z and delta evaluated in float64 and rounded once. The C++ test loads the same adapter at the same
strength, runs the runtime's reference arithmetic on h and compares.

    python3 -I tools/lm_head_lora_ref.py ADAPTER_DIR OUT.bin [--rows 4] [--strength 1.0] [--seed 1]
    test_lm_head_lora --adapter ADAPTER_DIR --d <hidden size> --ref OUT.bin
"""
import argparse
import json
import math
import os
import struct

import numpy as np


def read_tensor(path, leaf):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        names = [k for k in header if k != "__metadata__" and (k == "lm_head." + leaf or k.endswith(".lm_head." + leaf))]
        if len(names) != 1:
            raise SystemExit(f"{path}: expected one lm_head.{leaf}, found {names}")
        t = header[names[0]]
        begin, end = t["data_offsets"]
        f.seek(8 + n + begin)
        raw = f.read(end - begin)
    shape = t["shape"]
    if t["dtype"] == "BF16":  # the upper half of an FP32
        v = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    elif t["dtype"] in ("F16", "F32"):
        v = np.frombuffer(raw, dtype="<f2" if t["dtype"] == "F16" else "<f4")
    else:
        raise SystemExit(f"{path}: {names[0]} is {t['dtype']}")
    return v.astype(np.float64).reshape(shape)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter_dir")
    ap.add_argument("out")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    with open(os.path.join(args.adapter_dir, "adapter_config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    r, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    factor = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    st = os.path.join(args.adapter_dir, "adapter_model.safetensors")
    a = read_tensor(st, "lora_A.weight")  # [r, d]
    b = read_tensor(st, "lora_B.weight")  # [vocab, r]
    if a.shape[0] != r or b.shape[1] != r:
        raise SystemExit(f"{st}: A {a.shape}, B {b.shape}, config r {r}")
    d, vocab = a.shape[1], b.shape[0]

    # Hidden rows: N(0, 2^2), rounded to nearest-even BF16 values.
    h = (np.random.default_rng(args.seed).standard_normal((args.rows, d)) * 2.0).astype(np.float32)
    bits = h.view(np.uint32).astype(np.uint64)
    bits = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    h = bits.astype(np.uint32).view(np.float32).reshape(args.rows, d)

    z = h.astype(np.float64) @ a.T                       # [rows, r]
    delta = (args.strength * factor) * (z @ b.T)         # [rows, vocab]
    with open(args.out, "wb") as f:
        f.write(b"LMLORAR1")
        f.write(struct.pack("<4q", args.rows, d, vocab, r))
        f.write(struct.pack("<d", args.strength))
        f.write(h.astype("<f4").tobytes())
        f.write(z.astype("<f4").tobytes())
        f.write(delta.astype("<f4").tobytes())
    zero_rows = int((np.abs(b).max(axis=1) == 0).sum())
    print(f"{args.adapter_dir}: A [{r}, {d}], B [{vocab}, {r}] (values {b.min():g} .. {b.max():g}, {zero_rows} all-zero "
          f"rows), factor {factor:g} x strength {args.strength:g}; {args.rows} rows: max |z| {np.abs(z).max():.4g}, "
          f"max |delta| {np.abs(delta).max():.4g} -> {args.out}")


if __name__ == "__main__":
    main()
