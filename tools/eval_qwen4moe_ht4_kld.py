#!/usr/bin/env python3
"""
Modular "constructor" KLD/PPL evaluator for Qwen4-35B-A3B dense HT4 vs Q8/Q6/Q5 mixes.

Evaluates multiple dense-layer combinations simultaneously in a single 40-layer pass on
CALIB_DOC (T_eval = 1,807) against pure BF16 reference logits, using:
  - Exact prod GPTQ Q5_G64 routed experts read directly from weights.faf
  - Per-class HT4 shards (<ht4-dir>/<cls>/layer_NN.safetensors) dequantized via ht4_quant_lib.dequant_ht4
  - BF16 PLE, q8g64 HC mix_down/mix_up and lm_head (matching prod weights.faf)

Usage:
  LD_PRELOAD=/usr/lib/libjemalloc.so ROCP_HSA_INTERCEPT=0 ROCP_TOOLS_LIB="" HSA_TOOLS_LIB="" \
    python3 -u tools/eval_qwen4moe_ht4_kld.py \
      --src /mnt/nvme2/Qwen4-35B-A3B \
      --faf /mnt/nvme2/Qwen4-35B-A3B-faf/weights.faf \
      --ht4-dir /mnt/nvme2/tmp-qwen4-35b-ht4-dense-256k \
      --out-json /mnt/nvme2/tmp-qwen4-35b-ht4-dense-256k/eval_kld_matrix.json
"""
import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import argparse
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
import sim_qwen4moe_gptq as sg
import ht4_quant_lib as hq
import faf_io
from quantize_qwen4moe_gptq import dequant_packed_q5_torch

NUM_LAYERS = 40
D_MODEL = 2048
HC_STREAMS = 4
N4 = HC_STREAMS * D_MODEL
NUM_EXPERTS = 256
TOP_K = 8
MOE_INTER = 512
EOS_ID = 248044

CLASSES = ("gdn_in", "gdn_out", "attn_qkv", "attn_o", "sh_gu", "sh_down")

DEFAULT_RECIPES = [
    ("Q8_Dense_Ref",        {"gdn_in": "q8g64", "gdn_out": "q8g64", "attn_qkv": "q8g64", "attn_o": "q8g64", "sh_gu": "q8g64", "sh_down": "q8g64"}, None),
    ("Prod_Current",        {"gdn_in": "q5g64", "gdn_out": "q6g64", "attn_qkv": "q6g64", "attn_o": "q8g64", "sh_gu": "q8g64", "sh_down": "q8g64"}, None),
    ("Only_gdn_in",         {"gdn_in": "ht4",   "gdn_out": "q8g64", "attn_qkv": "q8g64", "attn_o": "q8g64", "sh_gu": "q8g64", "sh_down": "q8g64"}, None),
    ("Only_gdn_out",        {"gdn_in": "q8g64", "gdn_out": "ht4",   "attn_qkv": "q8g64", "attn_o": "q8g64", "sh_gu": "q8g64", "sh_down": "q8g64"}, None),
    ("Only_attn_qkv",       {"gdn_in": "q8g64", "gdn_out": "q8g64", "attn_qkv": "ht4",   "attn_o": "q8g64", "sh_gu": "q8g64", "sh_down": "q8g64"}, None),
    ("Only_attn_o",         {"gdn_in": "q8g64", "gdn_out": "q8g64", "attn_qkv": "q8g64", "attn_o": "ht4",   "sh_gu": "q8g64", "sh_down": "q8g64"}, None),
    ("Only_sh_gu",          {"gdn_in": "q8g64", "gdn_out": "q8g64", "attn_qkv": "q8g64", "attn_o": "q8g64", "sh_gu": "ht4",   "sh_down": "q8g64"}, None),
    ("Only_sh_down",        {"gdn_in": "q8g64", "gdn_out": "q8g64", "attn_qkv": "q8g64", "attn_o": "q8g64", "sh_gu": "q8g64", "sh_down": "ht4"},   None),
    ("HT4_GdnQkv_Q8_Rest",  {"gdn_in": "ht4",   "gdn_out": "ht4",   "attn_qkv": "ht4",   "attn_o": "q8g64", "sh_gu": "q8g64", "sh_down": "q8g64"}, None),
    ("HT4_All6_NoAttnO",    {"gdn_in": "ht4",   "gdn_out": "ht4",   "attn_qkv": "ht4",   "attn_o": "q8g64", "sh_gu": "ht4",   "sh_down": "ht4"},   None),
    ("HT4_All6_Dense",      {"gdn_in": "ht4",   "gdn_out": "ht4",   "attn_qkv": "ht4",   "attn_o": "ht4",   "sh_gu": "ht4",   "sh_down": "ht4"},   None),
    ("HT4_All6_EdgeQ8",     {"gdn_in": "ht4",   "gdn_out": "ht4",   "attn_qkv": "ht4",   "attn_o": "ht4",   "sh_gu": "ht4",   "sh_down": "ht4"},   {0, 39}),
]


def parse_custom_recipe(spec: str):
    name, kv = spec.split(":", 1)
    cfg = {c: "q8g64" for c in CLASSES}
    for part in kv.split(","):
        k, v = part.strip().split("=", 1)
        assert k in cfg, f"Unknown class '{k}' in custom recipe '{spec}'"
        cfg[k] = v.strip()
    return name, cfg, None


def read_faf_q5_expert_chunk(faf_f, t_info: faf_io.FafTensorInfo, c0: int, cnt: int, rows_per_exp: int, dev: torch.device):
    """Read and dequantize a chunk of [cnt, rows_per_exp, K] GPTQ Q5_G64 experts from weights.faf."""
    _, K = t_info.shape
    G = t_info.group_size
    assert G == 64 and t_info.encoding == faf_io.ENC_Q5_ROW
    r0 = c0 * rows_per_exp
    rn = cnt * rows_per_exp
    q_row_bytes = (K * 5) // 8
    g_per_row = K // G

    q_off, _ = t_info.components[faf_io.ROLE_Q]
    s_off, _ = t_info.components[faf_io.ROLE_SCALE]
    m_off, _ = t_info.components[faf_io.ROLE_MIN]

    faf_f.seek(q_off + r0 * q_row_bytes)
    q_raw = np.frombuffer(faf_f.read(rn * q_row_bytes), dtype=np.uint8).copy()
    faf_f.seek(s_off + r0 * g_per_row * 2)
    s_raw = np.frombuffer(faf_f.read(rn * g_per_row * 2), dtype=np.uint16).copy()
    faf_f.seek(m_off + r0 * g_per_row * 2)
    m_raw = np.frombuffer(faf_f.read(rn * g_per_row * 2), dtype=np.uint16).copy()

    q_u8 = torch.from_numpy(q_raw).view(rn, q_row_bytes).to(dev)
    s_bf16 = torch.from_numpy(s_raw).view(torch.bfloat16).view(rn, g_per_row).to(dev)
    m_bf16 = torch.from_numpy(m_raw).view(torch.bfloat16).view(rn, g_per_row).to(dev)
    deq = dequant_packed_q5_torch(q_u8, s_bf16, m_bf16, G=G).to(torch.bfloat16).reshape(cnt, rows_per_exp, K)
    return deq


def load_ht4_tensor(ht4_readers, cls_name: str, key: str, h128, cb_np, slice_rows: int = None):
    r = ht4_readers[cls_name]
    cpu = torch.device("cpu")
    q = r.read_tensor(key + ".q", cpu, torch.uint8).numpy()
    su = r.read_tensor(key + ".su", cpu, torch.float32).numpy()
    sv = r.read_tensor(key + ".sv", cpu, torch.float32).numpy()
    w = hq.dequant_ht4(q, su, sv, h128, cb_np).to(torch.bfloat16)
    if slice_rows is not None:
        w = w[:slice_rows]
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/nvme2/Qwen4-35B-A3B")
    ap.add_argument("--faf", default="/mnt/nvme2/Qwen4-35B-A3B-faf/weights.faf")
    ap.add_argument("--ht4-dir", default="/mnt/nvme2/tmp-qwen4-35b-ht4-dense-256k")
    ap.add_argument("--layers", type=int, default=0, help="0 = all 40 layers")
    ap.add_argument("--expert-chunk", type=int, default=64)
    ap.add_argument("--custom", action="append", default=[], help="NAME:gdn_in=...,gdn_out=...,attn_qkv=...,attn_o=...,sh_gu=...,sh_down=...")
    ap.add_argument("--no-defaults", action="store_true", help="Keep only Q8_Dense_Ref and Prod_Current baselines plus --custom recipes")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    recipes = list(DEFAULT_RECIPES[:2]) if args.no_defaults else list(DEFAULT_RECIPES)
    for spec in args.custom:
        recipes.append(parse_custom_recipe(spec))

    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.70, dev)
    _ = torch.zeros(1, device=dev)
    torch.cuda.synchronize()
    cpu = torch.device("cpu")

    src = sq.SafetensorsReader(args.src)
    ht4_readers = {c: sq.SafetensorsReader(os.path.join(args.ht4_dir, c)) for c in CLASSES}
    _, faf_tensors = faf_io.parse_faf_index(args.faf)
    faf_f = open(args.faf, "rb")

    h128 = hq.build_hadamard_128(dev)
    cb_np = hq.build_codebook()

    tok_path = os.path.join(args.src, "tokenizer.json")
    if not os.path.exists(tok_path):
        tok_path = os.path.join(os.path.dirname(args.faf), "tokenizer.json")
    tok = sq.QwenTokenizer(tok_path)
    ids = tok.encode(sq.CALIB_DOC)
    T = len(ids)
    print(f"CALIB_DOC T_eval={T} | Recipes: {len(recipes)} (+ BF16 ref)", flush=True)
    ids_t = torch.tensor(ids, device=dev, dtype=torch.long)
    target_eval = ids_t[1:]
    cos_e, sin_e = sq.build_qwen_rope(T, dev, torch.bfloat16)

    lm = "model.language_model."
    with open(os.path.join(args.src, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)
    layer_types = tc.get("layer_types")
    n_layers = tc["num_hidden_layers"] if args.layers == 0 else min(tc["num_hidden_layers"], args.layers)

    t0 = time.time()
    with torch.no_grad():
        emb_e = src.read_tensor(lm + "embed_tokens.weight", dev, torch.bfloat16)[ids_t]
        x0 = emb_e.unsqueeze(1).expand(T, HC_STREAMS, D_MODEL).contiguous()
        del emb_e

        state_names = ["BF16"] + [r[0] for r in recipes]
        states = {name: x0.clone() for name in state_names}
        del x0

        for L in range(n_layers):
            tl = time.time()
            P = f"{lm}layers.{L}."
            is_attn = (layer_types[L] == "full_attention") if layer_types is not None else ((L + 1) % 4 == 0)

            # PLE (BF16, layer 1)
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

            # Attn / GDN Hyper-Connection Mix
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

            def get_fmt(recipe, cls_name):
                _, r_cfg, edge_q8 = recipe
                if edge_q8 is not None and L in edge_q8:
                    return "q8g64"
                return r_cfg[cls_name]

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
                needed_in = {get_fmt(r, "gdn_in") for r in recipes}
                needed_out = {get_fmt(r, "gdn_out") for r in recipes}
                for fmt in needed_in:
                    in_fmts[fmt] = load_ht4_tensor(ht4_readers, "gdn_in", P + "linear_attn.in_proj", h128, cb_np, slice_rows=12352) if fmt == "ht4" else sq.fake_quant(w_in_f, fmt)
                for fmt in needed_out:
                    out_fmts[fmt] = load_ht4_tensor(ht4_readers, "gdn_out", P + "linear_attn.out_proj.weight", h128, cb_np) if fmt == "ht4" else sq.fake_quant(w_out_f, fmt)
                del w_in_f, w_out_f

                u_e, win_e = sq.hc_mix_down_up(states["BF16"], *ahcd_bf16, ahcu_bf16, a_hn, inject=True)
                ym = sq.gdn_forward(u_e, in_fmts["bf16"], out_fmts["bf16"], cw, A_log, dt_bias, gnorm)
                states["BF16"] = (states["BF16"].float() + win_e.unsqueeze(-1) * ym.float().unsqueeze(1)).to(torch.bfloat16)
                del u_e, win_e, ym

                for r in recipes:
                    name = r[0]
                    u_e, win_e = sq.hc_mix_down_up(states[name], *ahcd_q8, ahcu_q8, a_hn, inject=True)
                    ym = sq.gdn_forward(u_e, in_fmts[get_fmt(r, "gdn_in")], out_fmts[get_fmt(r, "gdn_out")], cw, A_log, dt_bias, gnorm)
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
                needed_qkv = {get_fmt(r, "attn_qkv") for r in recipes}
                needed_ao = {get_fmt(r, "attn_o") for r in recipes}
                for fmt in needed_qkv:
                    qkv_fmts[fmt] = load_ht4_tensor(ht4_readers, "attn_qkv", P + "self_attn.qkv", h128, cb_np, slice_rows=9216) if fmt == "ht4" else sq.fake_quant(w_qkv_f, fmt)
                for fmt in needed_ao:
                    ao_fmts[fmt] = load_ht4_tensor(ht4_readers, "attn_o", P + "self_attn.o_proj.weight", h128, cb_np) if fmt == "ht4" else sq.fake_quant(w_ao_f, fmt)
                del w_qkv_f, w_ao_f

                u_e, win_e = sq.hc_mix_down_up(states["BF16"], *ahcd_bf16, ahcu_bf16, a_hn, inject=True)
                ym = sq.full_attn_forward(u_e, qkv_fmts["bf16"], ao_fmts["bf16"], qn, kn, cos_e, sin_e)
                states["BF16"] = (states["BF16"].float() + win_e.unsqueeze(-1) * ym.float().unsqueeze(1)).to(torch.bfloat16)
                del u_e, win_e, ym

                for r in recipes:
                    name = r[0]
                    u_e, win_e = sq.hc_mix_down_up(states[name], *ahcd_q8, ahcu_q8, a_hn, inject=True)
                    ym = sq.full_attn_forward(u_e, qkv_fmts[get_fmt(r, "attn_qkv")], ao_fmts[get_fmt(r, "attn_o")], qn, kn, cos_e, sin_e)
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
            for fmt in {get_fmt(r, "sh_gu") for r in recipes}:
                sh_gu_fmts[fmt] = load_ht4_tensor(ht4_readers, "sh_gu", mp + "shared_expert.gate_up", h128, cb_np) if fmt == "ht4" else sq.fake_quant(w_sh_gu_f, fmt)
            for fmt in {get_fmt(r, "sh_down") for r in recipes}:
                sh_dn_fmts[fmt] = load_ht4_tensor(ht4_readers, "sh_down", mp + "shared_expert.down_proj.weight", h128, cb_np) if fmt == "ht4" else sq.fake_quant(w_sh_d_f, fmt)
            del w_sh_gu_f, w_sh_d_f

            u_mlp, win_mlp, routes, sh_outs = {}, {}, {}, {}
            for name in state_names:
                hd = mhcd_bf16 if name == "BF16" else mhcd_q8
                hu = mhcu_bf16 if name == "BF16" else mhcu_q8
                u_m, wm = sq.hc_mix_down_up(states[name], *hd, hu, m_hn, inject=True)
                u_mlp[name] = u_m
                win_mlp[name] = wm
                routes[name] = sq.moe_route_qwen(u_m, w_router_all)

            u_m = u_mlp["BF16"]
            g_s = F.linear(u_m, sh_gu_fmts["bf16"])
            h_s = F.silu(g_s[:, :MOE_INTER]) * g_s[:, MOE_INTER:]
            sh_outs["BF16"] = F.linear(h_s, sh_dn_fmts["bf16"]).float() * routes["BF16"][2].unsqueeze(-1)
            del g_s, h_s
            for r in recipes:
                name = r[0]
                g_s = F.linear(u_mlp[name], sh_gu_fmts[get_fmt(r, "sh_gu")])
                h_s = F.silu(g_s[:, :MOE_INTER]) * g_s[:, MOE_INTER:]
                sh_outs[name] = F.linear(h_s, sh_dn_fmts[get_fmt(r, "sh_down")]).float() * routes[name][2].unsqueeze(-1)
                del g_s, h_s
            del m_hn, mhcd_bf16, mhcu_bf16, mhcd_q8, mhcu_q8, w_router_all, sh_gu_fmts, sh_dn_fmts

            # Routed experts: BF16 from checkpoint vs exact prod GPTQ Q5_G64 from weights.faf
            routed_acc = {name: torch.zeros((T, D_MODEL), device=dev, dtype=torch.float32) for name in state_names}
            slot_buf = torch.zeros((T, TOP_K, D_MODEL), device=dev, dtype=torch.float32)
            gu_name = mp + "experts.gate_up_proj"
            dn_name = mp + "experts.down_proj"
            faf_gu_info = faf_tensors[mp + "experts_gate_up"]
            faf_dn_info = faf_tensors[mp + "experts_down"]

            for c0 in range(0, NUM_EXPERTS, args.expert_chunk):
                cnt = min(args.expert_chunk, NUM_EXPERTS - c0)
                c1 = c0 + cnt
                gu_bf16 = src.read_slice_dim0(gu_name, c0, cnt, dev, torch.bfloat16)
                dn_bf16 = src.read_slice_dim0(dn_name, c0, cnt, dev, torch.bfloat16)
                gu_q5 = read_faf_q5_expert_chunk(faf_f, faf_gu_info, c0, cnt, 2 * MOE_INTER, dev)
                dn_q5 = read_faf_q5_expert_chunk(faf_f, faf_dn_info, c0, cnt, D_MODEL, dev)

                for name in state_names:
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

                    wgu_c = gu_bf16 if name == "BF16" else gu_q5
                    wdn_c = dn_bf16 if name == "BF16" else dn_q5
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
                del gu_bf16, dn_bf16, gu_q5, dn_q5

            for name in state_names:
                y_moe = (routed_acc[name] + sh_outs[name]).to(torch.bfloat16)
                states[name] = (states[name].float() + win_mlp[name].unsqueeze(-1) * y_moe.float().unsqueeze(1)).to(torch.bfloat16)
            del u_mlp, win_mlp, routes, routed_acc, sh_outs, slot_buf
            torch.cuda.empty_cache()
            print(f"  [Eval Layer {L:2d}/{n_layers-1}] t={time.time()-tl:4.1f}s ({time.time()-t0:5.1f}s)", flush=True)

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

        # Precompute BF16 reference log-probs in chunks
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

        eval_rows = []
        for r in recipes:
            name = r[0]
            u_cand, _ = sq.hc_mix_down_up(states[name], fhcd_q8, dummy_inj, fhcu_q8, f_hn, inject=False)
            kld_parts = []
            nll_sum = 0.0
            t1_hits = 0
            t5_hits = 0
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
            row = {
                "variant": name,
                "layout": r[1],
                "edge_q8_layers": sorted(r[2]) if r[2] else [],
                "mean_kld": round(float(kld_all.mean().item()), 6),
                "median_kld": round(float(kld_all.median().item()), 6),
                "p95_kld": round(float(torch.quantile(kld_all, 0.95).item()), 6),
                "ppl": round(ppl, 4),
                "dppl": round(ppl - bf16_ppl, 4),
                "top1_pct": round(100.0 * t1_hits / float(n_eval), 2),
                "top5_pct": round(100.0 * t5_hits / float(n_eval), 2),
            }
            eval_rows.append(row)
            del u_cand

    faf_f.close()
    src.close()
    for r in ht4_readers.values():
        r.close()

    q8_kld = next(x["mean_kld"] for x in eval_rows if x["variant"] == "Q8_Dense_Ref")
    prod_kld = next(x["mean_kld"] for x in eval_rows if x["variant"] == "Prod_Current")
    for x in eval_rows:
        x["delta_vs_q8"] = round(x["mean_kld"] - q8_kld, 6)
        x["delta_vs_prod"] = round(x["mean_kld"] - prod_kld, 6)

    summary = {
        "t_eval": T,
        "layers_run": n_layers,
        "bf16_ppl": round(bf16_ppl, 4),
        "elapsed_s": round(time.time() - t0, 1),
        "results": eval_rows,
    }
    print("\n" + json.dumps(summary, indent=2), flush=True)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
