#!/usr/bin/env python3
"""
GPU HT4-LDLQ quantizer for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) Pack 2 (speedy-ht4).
Quantizes all 40 blocks' body projections (GDP in/wo, DSA qkv/wo, Dense w1/w2, MoE shared w1/w2)
using cached 32k Hessians and libht_trellis_hip.so, saving resumable per-block safetensors shards
under exact .faf base tensor names ({faf_name}.{q,su,sv}).
"""
import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import argparse
import json
import struct
import sys
import time

import torch

TOOLS = os.path.dirname(os.path.abspath(__file__))
PLAYGROUND = os.path.dirname(os.path.dirname(TOOLS))
MISTRAL5_EVAL = os.path.join(PLAYGROUND, "mistral5_eval")
sys.path.insert(0, TOOLS)
sys.path.insert(0, MISTRAL5_EVAL)

import ht4_quant_lib as hq
import sim_mistral5 as sm
from quantize_qwen4moe_gptq import write_safetensors


def build_index(out_dir: str):
    wm, total = {}, 0
    for shard in sorted(os.listdir(out_dir)):
        if not shard.endswith(".safetensors"):
            continue
        with open(os.path.join(out_dir, shard), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            wm[k] = shard
            total += v["data_offsets"][1] - v["data_offsets"][0]
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": wm}, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/nvme2/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--hessians", default="/mnt/nvme2/NemoChonk-Nano-95B-A7B-Preview/eval_cache/hessians_32768")
    ap.add_argument("--out", default="/mnt/nvme2/NemoChonk-Nano-95B-A7B-ht4")
    ap.add_argument("--so", default=os.path.join(PLAYGROUND, "faf", "build", "strix", "libht_trellis_hip.so"))
    ap.add_argument("--beam", type=int, default=128)
    ap.add_argument("--damp", type=float, default=0.01)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda:0")
    _ = torch.zeros(1, device=dev)
    torch.cuda.synchronize()

    params = json.load(open(os.path.join(args.src, "params.json")))
    blocks = sm.parse_blocks(params["hybrid_layer_pattern"])
    reader = sm.SafetensorsReader(args.src)
    ht_lib, cb_np, cb_dev = hq.load_ht4_hip(dev, args.so)
    h128 = hq.build_hadamard_128(dev)

    t0 = time.time()
    for bi, blk in enumerate(blocks):
        shard_path = os.path.join(args.out, f"block_{bi:02d}.safetensors")
        if os.path.exists(shard_path):
            print(f"[{bi + 1}/{len(blocks)}] resumed {shard_path}", flush=True)
            continue

        tl = time.time()
        h_dict = torch.load(os.path.join(args.hessians, f"block_{bi:02d}.pt"), map_location="cpu", weights_only=True)
        out = {}

        def add_ht4(faf_name: str, w_bf16: torch.Tensor, H_cpu: torch.Tensor):
            q, su, sv = hq.quant_ht4(w_bf16, H_cpu.to(torch.float64), faf_name, h128, ht_lib, cb_np, cb_dev,
                                     beam=args.beam, damp=args.damp)
            out[faf_name + ".q"] = torch.from_numpy(q)
            out[faf_name + ".su"] = torch.from_numpy(su)
            out[faf_name + ".sv"] = torch.from_numpy(sv)

        mp = f"layers.{blk['sublayer']}."
        bp = f"blk.{bi}."
        if blk["mixer"] == "gdp":
            w_in = torch.cat([
                reader.read_tensor(mp + "attention.wq.weight", dev, torch.bfloat16),
                reader.read_tensor(mp + "attention.wk.weight", dev, torch.bfloat16),
                reader.read_tensor(mp + "attention.wv.weight", dev, torch.bfloat16),
                reader.read_tensor(mp + "attention.wo_gate.weight", dev, torch.bfloat16),
            ], dim=0)
            add_ht4(bp + "gdp_in_proj", w_in, h_dict["mixer_in"])
            del w_in
            w_wo = reader.read_tensor(mp + "attention.wo.weight", dev, torch.bfloat16)
            add_ht4(bp + "gdp_wo", w_wo, h_dict["mixer_out"])
            del w_wo
        else:
            w_qkv = torch.cat([
                reader.read_tensor(mp + "attention.wq.weight", dev, torch.bfloat16),
                reader.read_tensor(mp + "attention.wk.weight", dev, torch.bfloat16),
                reader.read_tensor(mp + "attention.wv.weight", dev, torch.bfloat16),
            ], dim=0)
            add_ht4(bp + "attn_qkv", w_qkv, h_dict["mixer_in"])
            del w_qkv
            w_wo = reader.read_tensor(mp + "attention.wo.weight", dev, torch.bfloat16)
            add_ht4(bp + "attn_wo", w_wo, h_dict["mixer_out"])
            del w_wo

        if blk["ffn"] == "dense":
            fp = f"layers.{blk['ffn_sublayer']}."
            w1 = reader.read_tensor(fp + "ffn.ffn.w1.weight", dev, torch.bfloat16)
            add_ht4(bp + "ffn_w1", w1, h_dict["dense_w1"])
            del w1
            w2 = reader.read_tensor(fp + "ffn.ffn.w2.weight", dev, torch.bfloat16)
            add_ht4(bp + "ffn_w2", w2, h_dict["dense_w2"])
            del w2
        elif blk["ffn"] == "moe":
            fp = f"layers.{blk['ffn_sublayer']}."
            sw1 = reader.read_tensor(fp + "shared_experts.w1.weight", dev, torch.bfloat16)
            add_ht4(bp + "shared_w1", sw1, h_dict["sh_w1"])
            del sw1
            sw2 = reader.read_tensor(fp + "shared_experts.w2.weight", dev, torch.bfloat16)
            add_ht4(bp + "shared_w2", sw2, h_dict["sh_w2"])
            del sw2

        nbytes = write_safetensors(shard_path, out)
        print(f"[{bi + 1}/{len(blocks)}] {blk['mixer']}{blk['ffn'] or ' '} -> {shard_path} "
              f"({nbytes / (1024**2):.1f} MiB, {time.time() - tl:.1f}s)", flush=True)

    build_index(args.out)
    print(f"Done in {time.time() - t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
