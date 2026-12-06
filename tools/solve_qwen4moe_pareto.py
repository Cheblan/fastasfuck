#!/usr/bin/env python3
"""
3-Stage KLD x Speed Pareto Solver for Qwen4-35B-A3B.

Stage 1: Exact 40-layer single-piece ablations (6 dense classes x 5 calibrated formats + 6 expert tiers).
Stage 2: Exhaustive enumeration of all 6^6 * 7 = 326,592 combinations using hw_latency.json + Stage 1 deltas
         to extract the top 20 diverse Pareto-optimal candidates.
Stage 3: Exact 40-layer KLD verification of the top 20 Pareto candidates.

Usage:
  python3 -u tools/solve_qwen4moe_pareto.py --stage 1 --pareto-dir /mnt/nvme2/tmp-qwen4-35b-pareto
  python3 -u tools/solve_qwen4moe_pareto.py --stage 2 --pareto-dir /mnt/nvme2/tmp-qwen4-35b-pareto
  python3 -u tools/solve_qwen4moe_pareto.py --stage 3 --pareto-dir /mnt/nvme2/tmp-qwen4-35b-pareto
"""
import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import argparse
import itertools
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

TOOLS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TOOLS)
BF16_EVAL = os.path.join(os.path.dirname(REPO), "bf16_eval")
sys.path.insert(0, TOOLS)
sys.path.insert(0, BF16_EVAL)

import sim_qwen4moe_quant as sq
import ht4_quant_lib as hq
import faf_io
from quantize_qwen4moe_pareto_gptq import dequant_by_bits

NUM_LAYERS = 40
D_MODEL = 2048
HC_STREAMS = 4
N4 = HC_STREAMS * D_MODEL
NUM_EXPERTS = 256
TOP_K = 8
MOE_INTER = 512
EOS_ID = 248044

DENSE_CLASSES = ("gdn_in", "gdn_out", "attn_qkv", "attn_o", "sh_gu", "sh_down")
CALIB_DENSE_FMTS = ("ht4", "gptq_q4g32", "gptq_q4g64", "gptq_q5g64", "gptq_q6g64")
ALL_DENSE_FMTS = ("ht4", "gptq_q4g32", "gptq_q4g64", "gptq_q5g64", "gptq_q6g64", "q8g64")

EXP_TIERS = (
    ("Exp_Q5g64",            "gptq_q5g64", "gptq_q5g64"),
    ("Exp_GU_Q4g64_DN_Q5g64","gptq_q4g64", "gptq_q5g64"),
    ("Exp_GU_Q4g32_DN_Q5g64","gptq_q4g32", "gptq_q5g64"),
    ("Exp_GU_Q5g64_DN_Q4g32","gptq_q5g64", "gptq_q4g32"),
    ("Exp_Q4g64",            "gptq_q4g64", "gptq_q4g64"),
    ("Exp_GU_Q4g64_DN_Q4g32","gptq_q4g64", "gptq_q4g32"),
    ("Exp_Q4g32",            "gptq_q4g32", "gptq_q4g32"),
)

# Bytes-per-weight (approx) for disk GiB estimation
BPW = {
    "ht4": 4.00,
    "gptq_q4g32": 5.00,
    "gptq_q4g64": 4.50,
    "q4g32": 5.00,
    "q4g64": 4.50,
    "gptq_q5g64": 5.50,
    "q5g64": 5.50,
    "gptq_q6g64": 6.50,
    "q6g64": 6.50,
    "q8g64": 8.50,
}

DENSE_ELEMS = {
    "gdn_in": 30 * 12352 * 2048,
    "gdn_out": 30 * 2048 * 4096,
    "attn_qkv": 10 * 9856 * 2048,
    "attn_o": 10 * 2048 * 4096,
    "sh_gu": 40 * 1024 * 2048,
    "sh_down": 40 * 2048 * 512,
}
EXP_ELEMS = {
    "exp_gu": 40 * 256 * 1024 * 2048,
    "exp_down": 40 * 256 * 2048 * 512,
}
# Fixed overhead in weights.faf (BF16 embed + Q8 lm_head + Q8 hc + Q8 ple + routers/norms)
FIXED_OVERHEAD_GIB = 2.15


def fmt_to_hw(fmt: str) -> str:
    return fmt[5:] if fmt.startswith("gptq_") else fmt


def fmt_bits_G(fmt: str):
    hw = fmt_to_hw(fmt)
    if hw == "q4g32":
        return 4, 32
    if hw == "q4g64":
        return 4, 64
    if hw == "q5g64":
        return 5, 64
    if hw == "q6g64":
        return 6, 64
    raise ValueError(f"Not a packed GPTQ fmt: {fmt}")


def read_faf_q5_expert_chunk(faf_f, t_info: faf_io.FafTensorInfo, c0: int, cnt: int, rows_per_exp: int, dev: torch.device):
    _, K = t_info.shape
    G = t_info.group_size
    r0, rn = c0 * rows_per_exp, cnt * rows_per_exp
    q_rb = (K * 5) // 8
    g_pr = K // G
    q_off, _ = t_info.components[faf_io.ROLE_Q]
    s_off, _ = t_info.components[faf_io.ROLE_SCALE]
    m_off, _ = t_info.components[faf_io.ROLE_MIN]
    faf_f.seek(q_off + r0 * q_rb)
    q_raw = np.frombuffer(faf_f.read(rn * q_rb), dtype=np.uint8).copy()
    faf_f.seek(s_off + r0 * g_pr * 2)
    s_raw = np.frombuffer(faf_f.read(rn * g_pr * 2), dtype=np.uint16).copy()
    faf_f.seek(m_off + r0 * g_pr * 2)
    m_raw = np.frombuffer(faf_f.read(rn * g_pr * 2), dtype=np.uint16).copy()
    return dequant_by_bits(
        torch.from_numpy(q_raw).view(rn, q_rb).to(dev),
        torch.from_numpy(s_raw).view(torch.bfloat16).view(rn, g_pr).to(dev),
        torch.from_numpy(m_raw).view(torch.bfloat16).view(rn, g_pr).to(dev),
        bits=5, G=64,
    ).to(torch.bfloat16).reshape(cnt, rows_per_exp, K)


def read_gptq_exp_chunk(reader: sq.SafetensorsReader, key: str, c0: int, cnt: int, rows_per_exp: int, bits: int, G: int, dev: torch.device):
    r0 = c0 * rows_per_exp
    q_u8 = reader.read_slice_dim0(key + ".q", r0, cnt * rows_per_exp, dev, torch.uint8)
    s_bf16 = reader.read_slice_dim0(key + ".scale", r0, cnt * rows_per_exp, dev, torch.bfloat16)
    m_bf16 = reader.read_slice_dim0(key + ".minv", r0, cnt * rows_per_exp, dev, torch.bfloat16)
    return dequant_by_bits(q_u8, s_bf16, m_bf16, bits=bits, G=G).to(torch.bfloat16).reshape(cnt, rows_per_exp, -1)


def load_dense_weight(fmt: str, cls_name: str, key: str, w_bf16_f32: torch.Tensor, ht4_readers, gptq_readers, h128, cb_np, slice_rows=None):
    cpu = torch.device("cpu")
    dev = w_bf16_f32.device
    if fmt == "ht4":
        r = ht4_readers[cls_name]
        w = hq.dequant_ht4(
            r.read_tensor(key + ".q", cpu, torch.uint8).numpy(),
            r.read_tensor(key + ".su", cpu, torch.float32).numpy(),
            r.read_tensor(key + ".sv", cpu, torch.float32).numpy(),
            h128, cb_np,
        ).to(torch.bfloat16)
    elif fmt.startswith("gptq_"):
        bits, G = fmt_bits_G(fmt)
        r = gptq_readers[(fmt, cls_name)]
        w = dequant_by_bits(
            r.read_tensor(key + ".q", dev, torch.uint8),
            r.read_tensor(key + ".scale", dev, torch.bfloat16),
            r.read_tensor(key + ".minv", dev, torch.bfloat16),
            bits=bits, G=G,
        ).to(torch.bfloat16)
    else:
        w = sq.fake_quant(w_bf16_f32, fmt)
    if slice_rows is not None:
        w = w[:slice_rows]
    return w


def run_eval_recipes(recipes, src_dir, faf_path, ht4_dir, pareto_dir, expert_chunk=64):
    """
    recipes: list of dicts {"name": str, "dense": {cls: fmt}, "exp_gu": str, "exp_down": str}
    """
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.75, dev)
    _ = torch.zeros(1, device=dev)
    torch.cuda.synchronize()
    cpu = torch.device("cpu")

    src = sq.SafetensorsReader(src_dir)
    ht4_readers = {c: sq.SafetensorsReader(os.path.join(ht4_dir, c)) for c in DENSE_CLASSES}
    gptq_readers = {}
    for fn in ("gptq_q4g32", "gptq_q4g64", "gptq_q5g64", "gptq_q6g64"):
        for c in DENSE_CLASSES:
            p = os.path.join(pareto_dir, fn, c)
            if os.path.exists(os.path.join(p, "model.safetensors.index.json")):
                gptq_readers[(fn, c)] = sq.SafetensorsReader(p)
    exp_gptq_readers = {}
    for fn in ("gptq_q4g32", "gptq_q4g64"):
        for c in ("exp_gu", "exp_down"):
            p = os.path.join(pareto_dir, fn, c)
            if os.path.exists(os.path.join(p, "model.safetensors.index.json")):
                exp_gptq_readers[(fn, c)] = sq.SafetensorsReader(p)

    _, faf_tensors = faf_io.parse_faf_index(faf_path)
    faf_f = open(faf_path, "rb")

    h128 = hq.build_hadamard_128(dev)
    cb_np = hq.build_codebook()

    tok_path = os.path.join(src_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        tok_path = os.path.join(os.path.dirname(faf_path), "tokenizer.json")
    tok = sq.QwenTokenizer(tok_path)
    ids = tok.encode(sq.CALIB_DOC)
    T = len(ids)
    ids_t = torch.tensor(ids, device=dev, dtype=torch.long)
    target_eval = ids_t[1:]
    cos_e, sin_e = sq.build_qwen_rope(T, dev, torch.bfloat16)

    lm = "model.language_model."
    with open(os.path.join(src_dir, "config.json")) as f:
        tc = json.load(f)
        tc = tc.get("text_config", tc)
    layer_types = tc.get("layer_types")
    n_layers = tc["num_hidden_layers"]

    print(f"Running 40-layer eval: T_eval={T}, {len(recipes)} recipes (+ BF16 ref)", flush=True)
    t0 = time.time()

    with torch.no_grad():
        emb_e = src.read_tensor(lm + "embed_tokens.weight", dev, torch.bfloat16)[ids_t]
        x0 = emb_e.unsqueeze(1).expand(T, HC_STREAMS, D_MODEL).contiguous()
        del emb_e
        state_names = ["BF16"] + [r["name"] for r in recipes]
        states = {name: x0.clone() for name in state_names}
        del x0

        for L in range(n_layers):
            tl = time.time()
            P = f"{lm}layers.{L}."
            is_attn = (layer_types[L] == "full_attention") if layer_types is not None else ((L + 1) % 4 == 0)

            if (P + "ple.key_proj.weight") in src.wm:
                ple_p = P + "ple."
                mult = src.read_tensor(ple_p + "ple_embedding.layer_multipliers", cpu).tolist()
                vsz = src.read_tensor(ple_p + "ple_embedding.ngram_heads_vocab_sizes", cpu).tolist()
                offs = src.read_tensor(ple_p + "ple_embedding.ngram_heads_offsets", cpu).tolist()
                ur_e, mi_e = sq.ple_ngram_ids_py(mult, vsz, offs, ids, eos=EOS_ID)
                ple_e = src.gather_ple_rows(ple_p, ur_e, dev)[torch.tensor(mi_e, device=dev, dtype=torch.long)].reshape(T, D_MODEL)
                w_ple = torch.cat([
                    src.read_tensor(ple_p + "key_proj.weight", dev, torch.bfloat16),
                    src.read_tensor(ple_p + "value_proj.weight", dev, torch.bfloat16),
                ], dim=0)
                ple_cw = src.read_tensor(ple_p + "conv1d.weight", dev, torch.float32)
                ple_nk = src.read_tensor(ple_p + "norm_key.weight", dev, torch.float32)
                ple_nq = src.read_tensor(ple_p + "norm_query.weight", dev, torch.float32)
                ple_nc = src.read_tensor(ple_p + "norm_conv.weight", dev, torch.float32)
                for name in state_names:
                    states[name] = sq.ple_forward(states[name], ple_e, w_ple, ple_cw, ple_nk, ple_nq, ple_nc)
                del ple_e, w_ple, ple_cw, ple_nk, ple_nq, ple_nc

            ahc = P + "attn_hyper_connection."
            a_wd = src.read_tensor(ahc + "input_mix_weight_down.weight", dev, torch.float32)
            a_wi = src.read_tensor(ahc + "block_inject_weight.weight", dev, torch.float32)
            a_wu = src.read_tensor(ahc + "input_mix_weight_up.weight", dev, torch.float32)
            a_hn = src.read_tensor(ahc + "hc_norm.weight", dev, torch.float32)
            a_wdf = a_wd * (1.0 + a_hn.unsqueeze(0))
            a_wif = a_wi * (1.0 + a_hn.unsqueeze(0))
            del a_wd, a_wi
            ahcd_bf16 = (a_wdf.to(torch.bfloat16), a_wif.to(torch.bfloat16))
            ahcu_bf16 = a_wu.to(torch.bfloat16)
            ahcd_q8 = (sq.fake_quant(a_wdf, "q8g64"), sq.fake_quant(a_wif, "q8g64"))
            ahcu_q8 = sq.fake_quant(a_wu, "q8g64")
            del a_wdf, a_wif, a_wu

            if not is_attn:
                gp = P + "linear_attn."
                w_in_f = torch.cat([
                    src.read_tensor(gp + "in_proj_qkv.weight", dev, torch.float32),
                    src.read_tensor(gp + "in_proj_z.weight", dev, torch.float32),
                    src.read_tensor(gp + "in_proj_b.weight", dev, torch.float32),
                    src.read_tensor(gp + "in_proj_a.weight", dev, torch.float32),
                ], dim=0)
                w_out_f = src.read_tensor(gp + "out_proj.weight", dev, torch.float32)
                cw = src.read_tensor(gp + "conv1d.weight", dev, torch.float32)
                A_log = src.read_tensor(gp + "A_log", dev, torch.float32)
                dt_bias = src.read_tensor(gp + "dt_bias", dev, torch.float32)
                gnorm = src.read_tensor(gp + "norm.weight", dev, torch.float32)

                in_fmts = {"bf16": w_in_f.to(torch.bfloat16)}
                out_fmts = {"bf16": w_out_f.to(torch.bfloat16)}
                for fmt in {r["dense"]["gdn_in"] for r in recipes}:
                    in_fmts[fmt] = load_dense_weight(fmt, "gdn_in", P + "linear_attn.in_proj", w_in_f, ht4_readers, gptq_readers, h128, cb_np, slice_rows=12352)
                for fmt in {r["dense"]["gdn_out"] for r in recipes}:
                    out_fmts[fmt] = load_dense_weight(fmt, "gdn_out", P + "linear_attn.out_proj.weight", w_out_f, ht4_readers, gptq_readers, h128, cb_np)
                del w_in_f, w_out_f

                u_e, win_e = sq.hc_mix_down_up(states["BF16"], *ahcd_bf16, ahcu_bf16, a_hn, inject=True)
                ym = sq.gdn_forward(u_e, in_fmts["bf16"], out_fmts["bf16"], cw, A_log, dt_bias, gnorm)
                states["BF16"] = (states["BF16"].float() + win_e.unsqueeze(-1) * ym.float().unsqueeze(1)).to(torch.bfloat16)
                del u_e, win_e, ym
                for r in recipes:
                    name = r["name"]
                    u_e, win_e = sq.hc_mix_down_up(states[name], *ahcd_q8, ahcu_q8, a_hn, inject=True)
                    ym = sq.gdn_forward(u_e, in_fmts[r["dense"]["gdn_in"]], out_fmts[r["dense"]["gdn_out"]], cw, A_log, dt_bias, gnorm)
                    states[name] = (states[name].float() + win_e.unsqueeze(-1) * ym.float().unsqueeze(1)).to(torch.bfloat16)
                    del u_e, win_e, ym
                del in_fmts, out_fmts, cw, A_log, dt_bias, gnorm
            else:
                ap = P + "self_attn."
                w_qkv_f = torch.cat([
                    src.read_tensor(ap + "q_proj.weight", dev, torch.float32),
                    src.read_tensor(ap + "k_proj.weight", dev, torch.float32),
                    src.read_tensor(ap + "v_proj.weight", dev, torch.float32),
                ], dim=0)
                w_ao_f = src.read_tensor(ap + "o_proj.weight", dev, torch.float32)
                qn = src.read_tensor(ap + "q_norm.weight", dev, torch.float32)
                kn = src.read_tensor(ap + "k_norm.weight", dev, torch.float32)

                qkv_fmts = {"bf16": w_qkv_f.to(torch.bfloat16)}
                ao_fmts = {"bf16": w_ao_f.to(torch.bfloat16)}
                for fmt in {r["dense"]["attn_qkv"] for r in recipes}:
                    qkv_fmts[fmt] = load_dense_weight(fmt, "attn_qkv", P + "self_attn.qkv", w_qkv_f, ht4_readers, gptq_readers, h128, cb_np, slice_rows=9216)
                for fmt in {r["dense"]["attn_o"] for r in recipes}:
                    ao_fmts[fmt] = load_dense_weight(fmt, "attn_o", P + "self_attn.o_proj.weight", w_ao_f, ht4_readers, gptq_readers, h128, cb_np)
                del w_qkv_f, w_ao_f

                u_e, win_e = sq.hc_mix_down_up(states["BF16"], *ahcd_bf16, ahcu_bf16, a_hn, inject=True)
                ym = sq.full_attn_forward(u_e, qkv_fmts["bf16"], ao_fmts["bf16"], qn, kn, cos_e, sin_e)
                states["BF16"] = (states["BF16"].float() + win_e.unsqueeze(-1) * ym.float().unsqueeze(1)).to(torch.bfloat16)
                del u_e, win_e, ym
                for r in recipes:
                    name = r["name"]
                    u_e, win_e = sq.hc_mix_down_up(states[name], *ahcd_q8, ahcu_q8, a_hn, inject=True)
                    ym = sq.full_attn_forward(u_e, qkv_fmts[r["dense"]["attn_qkv"]], ao_fmts[r["dense"]["attn_o"]], qn, kn, cos_e, sin_e)
                    states[name] = (states[name].float() + win_e.unsqueeze(-1) * ym.float().unsqueeze(1)).to(torch.bfloat16)
                    del u_e, win_e, ym
                del qkv_fmts, ao_fmts, qn, kn
            del a_hn, ahcd_bf16, ahcu_bf16, ahcd_q8, ahcu_q8

            # MLP Hyper-Connection Mix
            mhc = P + "mlp_hyper_connection."
            m_wd = src.read_tensor(mhc + "input_mix_weight_down.weight", dev, torch.float32)
            m_wi = src.read_tensor(mhc + "block_inject_weight.weight", dev, torch.float32)
            m_wu = src.read_tensor(mhc + "input_mix_weight_up.weight", dev, torch.float32)
            m_hn = src.read_tensor(mhc + "hc_norm.weight", dev, torch.float32)
            m_wdf = m_wd * (1.0 + m_hn.unsqueeze(0))
            m_wif = m_wi * (1.0 + m_hn.unsqueeze(0))
            del m_wd, m_wi
            mhcd_bf16 = (m_wdf.to(torch.bfloat16), m_wif.to(torch.bfloat16))
            mhcu_bf16 = m_wu.to(torch.bfloat16)
            mhcd_q8 = (sq.fake_quant(m_wdf, "q8g64"), sq.fake_quant(m_wif, "q8g64"))
            mhcu_q8 = sq.fake_quant(m_wu, "q8g64")
            del m_wdf, m_wif, m_wu

            mp = P + "mlp."
            w_router_all = torch.cat([
                src.read_tensor(mp + "gate.weight", dev, torch.bfloat16),
                src.read_tensor(mp + "shared_expert_gate.weight", dev, torch.bfloat16),
            ], dim=0)
            w_sh_gu_f = torch.cat([
                src.read_tensor(mp + "shared_expert.gate_proj.weight", dev, torch.float32),
                src.read_tensor(mp + "shared_expert.up_proj.weight", dev, torch.float32),
            ], dim=0)
            w_sh_d_f = src.read_tensor(mp + "shared_expert.down_proj.weight", dev, torch.float32)

            sh_gu_fmts = {"bf16": w_sh_gu_f.to(torch.bfloat16)}
            sh_dn_fmts = {"bf16": w_sh_d_f.to(torch.bfloat16)}
            for fmt in {r["dense"]["sh_gu"] for r in recipes}:
                sh_gu_fmts[fmt] = load_dense_weight(fmt, "sh_gu", mp + "shared_expert.gate_up", w_sh_gu_f, ht4_readers, gptq_readers, h128, cb_np)
            for fmt in {r["dense"]["sh_down"] for r in recipes}:
                sh_dn_fmts[fmt] = load_dense_weight(fmt, "sh_down", mp + "shared_expert.down_proj.weight", w_sh_d_f, ht4_readers, gptq_readers, h128, cb_np)
            del w_sh_gu_f, w_sh_d_f

            u_mlp, win_mlp, routes, sh_outs = {}, {}, {}, {}
            for name in state_names:
                hd = mhcd_bf16 if name == "BF16" else mhcd_q8
                hu = mhcu_bf16 if name == "BF16" else mhcu_q8
                u_m, wm = sq.hc_mix_down_up(states[name], *hd, hu, m_hn, inject=True)
                u_mlp[name] = u_m
                win_mlp[name] = wm
                routes[name] = sq.moe_route_qwen(u_m, w_router_all)

            g_s = F.linear(u_mlp["BF16"], sh_gu_fmts["bf16"])
            h_s = F.silu(g_s[:, :MOE_INTER]) * g_s[:, MOE_INTER:]
            sh_outs["BF16"] = F.linear(h_s, sh_dn_fmts["bf16"]).float() * routes["BF16"][2].unsqueeze(-1)
            del g_s, h_s
            for r in recipes:
                name = r["name"]
                g_s = F.linear(u_mlp[name], sh_gu_fmts[r["dense"]["sh_gu"]])
                h_s = F.silu(g_s[:, :MOE_INTER]) * g_s[:, MOE_INTER:]
                sh_outs[name] = F.linear(h_s, sh_dn_fmts[r["dense"]["sh_down"]]).float() * routes[name][2].unsqueeze(-1)
                del g_s, h_s
            del m_hn, mhcd_bf16, mhcu_bf16, mhcd_q8, mhcu_q8, w_router_all, sh_gu_fmts, sh_dn_fmts

            # Routed experts: load only the formats needed by recipes
            needed_gu = {r["exp_gu"] for r in recipes}
            needed_dn = {r["exp_down"] for r in recipes}
            routed_acc = {name: torch.zeros((T, D_MODEL), device=dev, dtype=torch.float32) for name in state_names}
            slot_buf = torch.zeros((T, TOP_K, D_MODEL), device=dev, dtype=torch.float32)
            gu_name = mp + "experts.gate_up_proj"
            dn_name = mp + "experts.down_proj"
            faf_gu_info = faf_tensors[mp + "experts_gate_up"]
            faf_dn_info = faf_tensors[mp + "experts_down"]

            for c0 in range(0, NUM_EXPERTS, expert_chunk):
                cnt = min(expert_chunk, NUM_EXPERTS - c0)
                c1 = c0 + cnt
                gu_bank = {"bf16": src.read_slice_dim0(gu_name, c0, cnt, dev, torch.bfloat16)}
                dn_bank = {"bf16": src.read_slice_dim0(dn_name, c0, cnt, dev, torch.bfloat16)}
                for ef in needed_gu:
                    if ef == "gptq_q5g64":
                        gu_bank[ef] = read_faf_q5_expert_chunk(faf_f, faf_gu_info, c0, cnt, 2 * MOE_INTER, dev)
                    else:
                        bits, G = fmt_bits_G(ef)
                        gu_bank[ef] = read_gptq_exp_chunk(exp_gptq_readers[(ef, "exp_gu")], mp + "experts_gate_up", c0, cnt, 2 * MOE_INTER, bits, G, dev)
                for ef in needed_dn:
                    if ef == "gptq_q5g64":
                        dn_bank[ef] = read_faf_q5_expert_chunk(faf_f, faf_dn_info, c0, cnt, D_MODEL, dev)
                    else:
                        bits, G = fmt_bits_G(ef)
                        dn_bank[ef] = read_gptq_exp_chunk(exp_gptq_readers[(ef, "exp_down")], mp + "experts_down", c0, cnt, D_MODEL, bits, G, dev)

                for r in [{"name": "BF16", "exp_gu": "bf16", "exp_down": "bf16"}] + recipes:
                    name = r["name"]
                    tidx, tw, _ = routes[name]
                    in_chunk = (tidx >= c0) & (tidx < c1)
                    if not in_chunk.any():
                        continue
                    tok_pos, slot_pos = torch.nonzero(in_chunk, as_tuple=True)
                    loc_e = tidx[tok_pos, slot_pos] - c0
                    order = torch.argsort(loc_e, stable=True)
                    tok_sorted = tok_pos[order]
                    slot_sorted = slot_pos[order]
                    w_sorted = tw[tok_pos, slot_pos][order].unsqueeze(-1)
                    uniq_e, counts_e = torch.unique_consecutive(loc_e[order], return_counts=True)

                    wgu_c = gu_bank[r["exp_gu"]]
                    wdn_c = dn_bank[r["exp_down"]]
                    x_hits = u_mlp[name][tok_sorted]
                    outs = torch.empty_like(x_hits)
                    pos = 0
                    for le_i, cnt_i in zip(uniq_e.tolist(), counts_e.tolist()):
                        xs = x_hits[pos : pos + cnt_i]
                        gue = F.linear(xs, wgu_c[le_i])
                        hs = F.silu(gue[:, :MOE_INTER]) * gue[:, MOE_INTER:]
                        outs[pos : pos + cnt_i] = F.linear(hs, wdn_c[le_i])
                        pos += cnt_i
                    slot_buf.zero_()
                    slot_buf[tok_sorted, slot_sorted] = outs.float() * w_sorted
                    routed_acc[name].add_(slot_buf.sum(dim=1))
                del gu_bank, dn_bank

            for name in state_names:
                y_moe = (routed_acc[name] + sh_outs[name]).to(torch.bfloat16)
                states[name] = (states[name].float() + win_mlp[name].unsqueeze(-1) * y_moe.float().unsqueeze(1)).to(torch.bfloat16)
            del u_mlp, win_mlp, routes, routed_acc, sh_outs, slot_buf
            torch.cuda.empty_cache()
            print(f"  [Layer {L:2d}/{n_layers-1}] t={time.time()-tl:4.1f}s ({time.time()-t0:5.1f}s)", flush=True)

        # Final HC mixer -> LM head
        fhc = lm + "hyper_connection_mixer."
        f_wd = src.read_tensor(fhc + "input_mix_weight_down.weight", dev, torch.float32)
        f_wu = src.read_tensor(fhc + "input_mix_weight_up.weight", dev, torch.float32)
        f_hn = src.read_tensor(fhc + "hc_norm.weight", dev, torch.float32)
        f_wdf = f_wd * (1.0 + f_hn.unsqueeze(0))
        del f_wd
        dummy_inj = torch.zeros((HC_STREAMS, N4), device=dev, dtype=torch.float32)

        lm_w = src.read_tensor("lm_head.weight", dev, torch.bfloat16)
        qlm_q8 = sq.fake_quant_rows(lm_w, "q8g64")
        fhcd_q8 = sq.fake_quant(f_wdf, "q8g64")
        fhcu_q8 = sq.fake_quant(f_wu, "q8g64")

        f_bf16_u, _ = sq.hc_mix_down_up(states["BF16"], f_wdf.to(torch.bfloat16), dummy_inj, f_wu.to(torch.bfloat16), f_hn, inject=False)
        n_eval = T - 1
        TOK_CHUNK = 256
        ref_lps = []
        bf16_nll_sum = 0.0
        for s0 in range(0, n_eval, TOK_CHUNK):
            s1 = min(s0 + TOK_CHUNK, n_eval)
            lgt = F.linear(f_bf16_u[s0:s1], lm_w).float()
            lp = F.log_softmax(lgt, dim=-1)
            ref_lps.append(lp.cpu())
            bf16_nll_sum += F.nll_loss(lp, target_eval[s0:s1], reduction="sum").item()
            del lgt, lp
        bf16_ppl = math.exp(bf16_nll_sum / float(n_eval))
        del f_bf16_u, lm_w

        rows = []
        for r in recipes:
            name = r["name"]
            u_cand, _ = sq.hc_mix_down_up(states[name], fhcd_q8, dummy_inj, fhcu_q8, f_hn, inject=False)
            kld_parts = []
            nll_sum, t1_hits, t5_hits = 0.0, 0, 0
            for ci, s0 in enumerate(range(0, n_eval, TOK_CHUNK)):
                s1 = min(s0 + TOK_CHUNK, n_eval)
                ref_lp = ref_lps[ci].to(dev)
                ref_p = ref_lp.exp()
                q_lgt = F.linear(u_cand[s0:s1], qlm_q8).float()
                q_lp = F.log_softmax(q_lgt, dim=-1)
                kld_parts.append((ref_p * (ref_lp - q_lp)).sum(dim=-1).clamp_min(0.0))
                nll_sum += F.nll_loss(q_lp, target_eval[s0:s1], reduction="sum").item()
                ref_top1 = ref_lp.argmax(dim=-1)
                q_top5 = q_lgt.topk(5, dim=-1).indices
                t1_hits += (q_top5[:, 0] == ref_top1).sum().item()
                t5_hits += (q_top5 == ref_top1.unsqueeze(-1)).any(dim=-1).sum().item()
                del ref_lp, ref_p, q_lgt, q_lp
            kld_all = torch.cat(kld_parts)
            ppl = math.exp(nll_sum / float(n_eval))
            rows.append({
                "variant": name,
                "dense": r["dense"],
                "exp_gu": r["exp_gu"],
                "exp_down": r["exp_down"],
                "mean_kld": round(float(kld_all.mean().item()), 6),
                "median_kld": round(float(kld_all.median().item()), 6),
                "p95_kld": round(float(torch.quantile(kld_all, 0.95).item()), 6),
                "ppl": round(ppl, 4),
                "dppl": round(ppl - bf16_ppl, 4),
                "top1_pct": round(100.0 * t1_hits / float(n_eval), 2),
                "top5_pct": round(100.0 * t5_hits / float(n_eval), 2),
            })
            del u_cand

    faf_f.close()
    src.close()
    for r in list(ht4_readers.values()) + list(gptq_readers.values()) + list(exp_gptq_readers.values()):
        r.close()
    return {"t_eval": T, "bf16_ppl": round(bf16_ppl, 4), "elapsed_s": round(time.time() - t0, 1), "results": rows}


def run_stage1(args):
    q8_dense = {c: "q8g64" for c in DENSE_CLASSES}
    recipes = [
        {"name": "Q8_Dense_ExpQ5", "dense": dict(q8_dense), "exp_gu": "gptq_q5g64", "exp_down": "gptq_q5g64"},
        {"name": "Prod_Current",   "dense": {"gdn_in": "q5g64", "gdn_out": "q6g64", "attn_qkv": "q6g64", "attn_o": "q8g64", "sh_gu": "q8g64", "sh_down": "q8g64"}, "exp_gu": "gptq_q5g64", "exp_down": "gptq_q5g64"},
    ]
    for ename, egu, edn in EXP_TIERS[1:]:
        recipes.append({"name": ename, "dense": dict(q8_dense), "exp_gu": egu, "exp_down": edn})
    for cls in DENSE_CLASSES:
        for fmt in CALIB_DENSE_FMTS:
            d = dict(q8_dense)
            d[cls] = fmt
            recipes.append({"name": f"Only_{cls}_{fmt}", "dense": d, "exp_gu": "gptq_q5g64", "exp_down": "gptq_q5g64"})

    out = run_eval_recipes(recipes, args.src, args.faf, args.ht4_dir, args.pareto_dir, expert_chunk=args.expert_chunk)
    out_path = os.path.join(args.pareto_dir, "stage1_ablations.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[STAGE 1 DONE] saved -> {out_path}", flush=True)


def compute_hw_metrics(dense_cfg, exp_gu, exp_dn, hw):
    """Compute exact 40-layer linear+MoE latency (ms) at M=1,4,8,4096 and Disk GiB."""
    ms = {}
    for M_str in ("1", "4", "8", "4096"):
        total_us = 0.0
        for cls in DENSE_CLASSES:
            layers = hw["dense"][cls]["layers"]
            hw_fmt = fmt_to_hw(dense_cfg[cls])
            total_us += layers * hw["dense"][cls]["lat_us"][M_str][hw_fmt]
        total_us += 40 * hw["moe"]["exp_gu"]["lat_us"][M_str][fmt_to_hw(exp_gu)]
        total_us += 40 * hw["moe"]["exp_down"]["lat_us"][M_str][fmt_to_hw(exp_dn)]
        ms[M_str] = round(total_us / 1000.0, 3)

    bits_bytes = 0.0
    for cls in DENSE_CLASSES:
        bits_bytes += DENSE_ELEMS[cls] * BPW[dense_cfg[cls]] / 8.0
    bits_bytes += EXP_ELEMS["exp_gu"] * BPW[exp_gu] / 8.0
    bits_bytes += EXP_ELEMS["exp_down"] * BPW[exp_dn] / 8.0
    disk_gib = round(FIXED_OVERHEAD_GIB + bits_bytes / (1024.0 ** 3), 2)
    return ms, disk_gib


def run_stage2(args):
    with open(os.path.join(args.pareto_dir, "hw_latency.json")) as f:
        hw = json.load(f)
    with open(os.path.join(args.pareto_dir, "stage1_ablations.json")) as f:
        s1 = json.load(f)

    res_map = {r["variant"]: r for r in s1["results"]}
    base_kld = res_map["Q8_Dense_ExpQ5"]["mean_kld"]
    prod_kld = res_map["Prod_Current"]["mean_kld"]
    prod_ms, prod_gib = compute_hw_metrics(res_map["Prod_Current"]["dense"], "gptq_q5g64", "gptq_q5g64", hw)

    exp_delta = {"gptq_q5g64_gptq_q5g64": 0.0}
    for ename, egu, edn in EXP_TIERS[1:]:
        exp_delta[f"{egu}_{edn}"] = res_map[ename]["mean_kld"] - base_kld

    dense_delta = {cls: {"q8g64": 0.0} for cls in DENSE_CLASSES}
    for cls in DENSE_CLASSES:
        for fmt in CALIB_DENSE_FMTS:
            dense_delta[cls][fmt] = res_map[f"Only_{cls}_{fmt}"]["mean_kld"] - base_kld

    all_combos = []
    for ename, egu, edn in EXP_TIERS:
        ed = exp_delta[f"{egu}_{edn}"]
        for tup in itertools.product(ALL_DENSE_FMTS, repeat=len(DENSE_CLASSES)):
            dcfg = dict(zip(DENSE_CLASSES, tup))
            kld_est = base_kld + ed + sum(dense_delta[c][dcfg[c]] for c in DENSE_CLASSES)
            ms, gib = compute_hw_metrics(dcfg, egu, edn, hw)
            all_combos.append({
                "dense": dcfg,
                "exp_gu": egu,
                "exp_down": edn,
                "kld_est": round(kld_est, 6),
                "ms": ms,
                "disk_gib": gib,
            })

    print(f"Enumerated {len(all_combos)} combinations. Prod baseline: KLD={prod_kld:.6f}, M1={prod_ms['1']}ms, M4={prod_ms['4']}ms, M4096={prod_ms['4096']}ms, Disk={prod_gib}GiB")

    # Extract Pareto frontier on (kld_est, ms["1"]) and pick 20 diverse representatives
    selected = []
    seen_keys = set()

    def add_cand(tag, c):
        key = (tuple(c["dense"][c_name] for c_name in DENSE_CLASSES), c["exp_gu"], c["exp_down"])
        if key in seen_keys:
            return False
        seen_keys.add(key)
        c_copy = dict(c)
        c_copy["name"] = tag
        selected.append(c_copy)
        return True

    # 1. Best absolute KLD overall
    best_kld = min(all_combos, key=lambda x: (x["kld_est"], x["ms"]["1"]))
    add_cand("P01_BestKLD", best_kld)

    # 2. Best M=1 speed under tight KLD budgets with Q5 experts
    q5_combos = [c for c in all_combos if c["exp_gu"] == "gptq_q5g64" and c["exp_down"] == "gptq_q5g64"]
    for idx, cap in enumerate((0.028, 0.030, 0.031, 0.0326, 0.034, 0.0355, 0.0371), start=2):
        elig = [c for c in q5_combos if c["kld_est"] <= cap]
        if elig:
            best = min(elig, key=lambda x: (x["ms"]["1"], x["kld_est"]))
            add_cand(f"P{idx:02d}_ExpQ5_KLD{int(cap*10000)}", best)
            # Also add best M=4096 (prefill) at this KLD cap if different
            best_pf = min(elig, key=lambda x: (x["ms"]["4096"], x["kld_est"]))
            add_cand(f"P{idx:02d}p_ExpQ5_Prefill{int(cap*10000)}", best_pf)

    # 3. Fastest Q5-expert dense combo overall
    fastest_q5 = min(q5_combos, key=lambda x: (x["ms"]["1"], x["kld_est"]))
    add_cand("P10_Fastest_ExpQ5", fastest_q5)

    # 4. Best KLD and best speed for each non-Q5 expert tier
    for tidx, (ename, egu, edn) in enumerate(EXP_TIERS[1:], start=11):
        sub = [c for c in all_combos if c["exp_gu"] == egu and c["exp_down"] == edn]
        add_cand(f"P{tidx:02d}a_{ename}_BestKLD", min(sub, key=lambda x: (x["kld_est"], x["ms"]["1"])))
        add_cand(f"P{tidx:02d}b_{ename}_FastM1", min(sub, key=lambda x: (x["ms"]["1"], x["kld_est"])))

    selected = selected[:20]
    out_path = os.path.join(args.pareto_dir, "stage2_pareto_candidates.json")
    with open(out_path, "w") as f:
        json.dump({"prod_ms": prod_ms, "prod_gib": prod_gib, "candidates": selected}, f, indent=2)
    print(f"[STAGE 2 DONE] {len(selected)} Pareto candidates -> {out_path}", flush=True)


def run_stage3(args):
    with open(os.path.join(args.pareto_dir, "hw_latency.json")) as f:
        hw = json.load(f)
    with open(os.path.join(args.pareto_dir, "stage2_pareto_candidates.json")) as f:
        s2 = json.load(f)

    recipes = [
        {"name": "Q8_Dense_ExpQ5", "dense": {c: "q8g64" for c in DENSE_CLASSES}, "exp_gu": "gptq_q5g64", "exp_down": "gptq_q5g64"},
        {"name": "Prod_Current",   "dense": {"gdn_in": "q5g64", "gdn_out": "q6g64", "attn_qkv": "q6g64", "attn_o": "q8g64", "sh_gu": "q8g64", "sh_down": "q8g64"}, "exp_gu": "gptq_q5g64", "exp_down": "gptq_q5g64"},
    ] + s2["candidates"]

    out = run_eval_recipes(recipes, args.src, args.faf, args.ht4_dir, args.pareto_dir, expert_chunk=args.expert_chunk)
    prod_row = next(r for r in out["results"] if r["variant"] == "Prod_Current")
    prod_kld = prod_row["mean_kld"]
    prod_ms, _ = compute_hw_metrics(prod_row["dense"], "gptq_q5g64", "gptq_q5g64", hw)

    for r in out["results"]:
        ms, gib = compute_hw_metrics(r["dense"], r["exp_gu"], r["exp_down"], hw)
        r["ms"] = ms
        r["disk_gib"] = gib
        r["delta_vs_prod"] = round(r["mean_kld"] - prod_kld, 6)
        r["speedup_m1_pct"] = round(100.0 * (prod_ms["1"] / ms["1"] - 1.0), 2)
        r["speedup_m4_pct"] = round(100.0 * (prod_ms["4"] / ms["4"] - 1.0), 2)
        r["speedup_m4096_pct"] = round(100.0 * (prod_ms["4096"] / ms["4096"] - 1.0), 2)

    out_path = os.path.join(args.pareto_dir, "stage3_pareto_verified.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[STAGE 3 DONE] saved -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--src", default="/mnt/nvme2/Qwen4-35B-A3B")
    ap.add_argument("--faf", default="/mnt/nvme2/Qwen4-35B-A3B-faf/weights.faf")
    ap.add_argument("--ht4-dir", default="/mnt/nvme2/tmp-qwen4-35b-ht4-dense-256k")
    ap.add_argument("--pareto-dir", default="/mnt/nvme2/tmp-qwen4-35b-pareto")
    ap.add_argument("--expert-chunk", type=int, default=64)
    args = ap.parse_args()

    if args.stage == 1:
        run_stage1(args)
    elif args.stage == 2:
        run_stage2(args)
    elif args.stage == 3:
        run_stage3(args)


if __name__ == "__main__":
    main()
