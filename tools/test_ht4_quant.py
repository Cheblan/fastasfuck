#!/usr/bin/env python3
"""Equivalence test: ht4_quant_lib.quant_ht4 + dequant_ht4 vs the validated scratch sim reference.

Same seed name, same Hessian, same codebook -> the packed q/su/sv dequantized through the kernel's math
must reproduce sim_qwen_qtip_ldlq.quant_qtip_ldlq_ht4's fake-quant weight (up to its BF16 rounding)."""
import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import sys

import numpy as np
import torch

TOOLS = os.path.dirname(os.path.abspath(__file__))
SCRATCH = "/home/cheblan/.gemini/antigravity/brain/2db43efb-0097-4015-bf58-dedb55fd8ccc/scratch"
sys.path.insert(0, TOOLS)
sys.path.insert(0, SCRATCH)

import ht4_quant_lib as hq
import sim_qwen_qtip_ldlq as sqtl

REPO = os.path.dirname(TOOLS)
SO_NEW = os.path.join(REPO, "build", "strix", "libht_trellis_hip.so")
SO_SCRATCH = os.path.join(SCRATCH, "libht_trellis_hip.so")


def main():
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.5, dev)
    lib_new, cb_np, cb_dev = hq.load_ht4_hip(dev, SO_NEW)
    lib_ref, _, _ = hq.load_ht4_hip(dev, SO_SCRATCH)
    h128 = hq.build_hadamard_128(dev)

    torch.manual_seed(11)
    for (n, k) in ((256, 256), (128, 640)):
        w = (torch.randn(n, k, dtype=torch.float64) * 0.02).to(dev).float()
        x = torch.randn(4096, k, dtype=torch.float64)
        H = (x.T @ x / 4096.0).cpu()
        ref = sqtl.quant_qtip_ldlq_ht4(w, H, f"test.{n}x{k}", h128, lib_ref, cb_np, cb_dev)
        q, su, sv = hq.quant_ht4(w, H, f"test.{n}x{k}", h128, lib_new, cb_np, cb_dev)
        assert q.shape == (n // 16, k // 16, 128) and su.shape == (k,) and sv.shape == (n,)
        wp = hq.dequant_ht4(q, su, sv, h128, cb_np)
        dmax = float((ref.float() - wp).abs().max().item())
        rms = float(((ref.float() - wp).pow(2).mean().sqrt() / w.pow(2).mean().sqrt()).item())
        qerr = float(((wp - w).norm() / w.norm()).item())
        print(f"  [{n}x{k}] max|dequant-ref|={dmax:.2e} (bf16 ref rounding) rel_rms={rms:.2e} quant_err={qerr*100:.2f}%")
        assert rms < 2e-3, f"dequant diverges from sim reference: rel_rms={rms}"
        assert 0.005 < qerr < 0.10, f"HT4 quant error out of range: {qerr}"
    print("ALL PASS: test_ht4_quant")


if __name__ == "__main__":
    main()
