#!/usr/bin/env python3
"""
Single-pass 258k FP64 ActOrder GPTQ calibrator for Qwen4-35B-A3B Pareto search.

Calibrates and packs exact .faf bytes (Q4/Q5/Q6) into modular per-format, per-class
safetensors shards under --out:
  Dense formats: gptq_q4g32, gptq_q4g64, gptq_q5g64, gptq_q6g64
    x 6 classes: gdn_in, gdn_out, attn_qkv, attn_o, sh_gu, sh_down
  Expert formats: gptq_q4g32, gptq_q4g64
    x 2 classes: exp_gu, exp_down (with Empirical Bayes shrinkage on exp_down)

Usage:
  LD_PRELOAD=/usr/lib/libjemalloc.so ROCP_HSA_INTERCEPT=0 ROCP_TOOLS_LIB="" HSA_TOOLS_LIB="" \
    python3 -u tools/quantize_qwen4moe_pareto_gptq.py \
      --src /mnt/nvme2/Qwen4-35B-A3B \
      --out /mnt/nvme2/tmp-qwen4-35b-pareto
"""
import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import argparse
import concurrent.futures
import json
import struct
import sys
import time

import torch
import torch.nn.functional as F

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import sim_qwen4moe_quant as sq
import sim_qwen4moe_gptq as sg
import sim_qwen_awq_gptq as sag
from quantize_qwen4moe_gptq import (
    pack_q5_components,
    dequant_packed_q5_torch,
    write_safetensors,
)

CALIB_PT = "/home/cheblan/Desktop/strixite-playground/bf16_eval/calib_256k.pt"

NUM_LAYERS = 40
D_MODEL = 2048
HC_STREAMS = 4
NUM_EXPERTS = 256
TOP_K = 8
MOE_INTER = 512
EOS_ID = 248044

DENSE_FMTS = (
    ("gptq_q4g32", 4, 32),
    ("gptq_q4g64", 4, 64),
    ("gptq_q5g64", 5, 64),
    ("gptq_q6g64", 6, 64),
)
EXP_FMTS = (
    ("gptq_q4g32", 4, 32),
    ("gptq_q4g64", 4, 64),
)
DENSE_CLASSES = ("gdn_in", "gdn_out", "attn_qkv", "attn_o", "sh_gu", "sh_down")
EXP_CLASSES = ("exp_gu", "exp_down")


# ---------------------------------------------------------------------------
# Exact Q4 / Q5 / Q6 Packers & Dequantizers
# ---------------------------------------------------------------------------

def pack_q4_components(codes_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor):
    R, K = codes_u8.shape
    assert K % 64 == 0
    lo = codes_u8.to(torch.uint8) & 0x0F
    q_u8 = (lo[:, 0::2] | (lo[:, 1::2] << 4)).contiguous()
    return q_u8, s_bf16.to(torch.bfloat16).contiguous(), m_bf16.to(torch.bfloat16).contiguous()


def dequant_packed_q4_torch(q_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor, G: int) -> torch.Tensor:
    R, rb = q_u8.shape
    K = rb * 2
    lo_even = q_u8 & 0x0F
    lo_odd = (q_u8 >> 4) & 0x0F
    codes = torch.stack([lo_even, lo_odd], dim=-1).reshape(R, K).to(torch.float32)
    sf = s_bf16.float().repeat_interleave(G, dim=1)
    mf = m_bf16.float().repeat_interleave(G, dim=1)
    return codes * sf + mf


def pack_q6_components(codes_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor):
    R, K = codes_u8.shape
    assert K % 64 == 0
    c = codes_u8.to(torch.uint8)
    lo = c & 0x0F
    low_plane = lo[:, 0::2] | (lo[:, 1::2] << 4)
    hi = (c >> 4) & 0x03
    shifts = torch.tensor([0, 2, 4, 6], device=c.device, dtype=torch.uint8).view(1, 1, 4)
    high_plane = (hi.view(R, K // 4, 4) << shifts).sum(dim=2).to(torch.uint8)
    q_u8 = torch.cat([low_plane, high_plane], dim=1).contiguous()
    return q_u8, s_bf16.to(torch.bfloat16).contiguous(), m_bf16.to(torch.bfloat16).contiguous()


def dequant_packed_q6_torch(q_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor, G: int) -> torch.Tensor:
    R, rb = q_u8.shape
    K = (rb * 4) // 3
    low_plane = q_u8[:, : K // 2]
    high_plane = q_u8[:, K // 2 :]
    lo_even = low_plane & 0x0F
    lo_odd = (low_plane >> 4) & 0x0F
    lo_codes = torch.stack([lo_even, lo_odd], dim=-1).reshape(R, K)
    shifts = torch.tensor([0, 2, 4, 6], device=q_u8.device, dtype=torch.uint8).view(1, 1, 4)
    hi_codes = ((high_plane.unsqueeze(-1) >> shifts) & 0x03).reshape(R, K)
    codes = (lo_codes | (hi_codes << 4)).to(torch.float32)
    sf = s_bf16.float().repeat_interleave(G, dim=1)
    mf = m_bf16.float().repeat_interleave(G, dim=1)
    return codes * sf + mf


def pack_by_bits(codes_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor, bits: int):
    if bits == 4:
        return pack_q4_components(codes_u8, s_bf16, m_bf16)
    if bits == 5:
        return pack_q5_components(codes_u8, s_bf16, m_bf16)
    if bits == 6:
        return pack_q6_components(codes_u8, s_bf16, m_bf16)
    raise ValueError(f"Unsupported bits={bits}")


def dequant_by_bits(q_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor, bits: int, G: int) -> torch.Tensor:
    if bits == 4:
        return dequant_packed_q4_torch(q_u8, s_bf16, m_bf16, G=G)
    if bits == 5:
        return dequant_packed_q5_torch(q_u8, s_bf16, m_bf16, G=G)
    if bits == 6:
        return dequant_packed_q6_torch(q_u8, s_bf16, m_bf16, G=G)
    raise ValueError(f"Unsupported bits={bits}")


def run_packer_selftest(dev: torch.device):
    with torch.no_grad():
        R, K = 64, 512
        for bits, G in ((4, 32), (4, 64), (5, 64), (6, 64)):
            levels = 1 << bits
            codes = torch.randint(0, levels, (R, K), device=dev, dtype=torch.uint8)
            s = (torch.rand(R, K // G, device=dev) * 0.01 + 1e-4).to(torch.bfloat16)
            m = (torch.rand(R, K // G, device=dev) * 0.2 - 0.1).to(torch.bfloat16)
            q_u8, sb, mb = pack_by_bits(codes, s, m, bits)
            ref = codes.float() * s.float().repeat_interleave(G, dim=1) + m.float().repeat_interleave(G, dim=1)
            got = dequant_by_bits(q_u8, sb, mb, bits, G)
            max_err = float((ref - got).abs().max().item())
            assert max_err == 0.0, f"Packer selftest failed for q{bits}g{G}: max_err={max_err}"
    print("[SELFTEST] Q4g32/Q4g64/Q5g64/Q6g64 exact bit-pack roundtrip PASS", flush=True)


# ---------------------------------------------------------------------------
# Generic ActOrder Static-Group GPTQ Packers
# ---------------------------------------------------------------------------

def quant_gptq_dense_pack(w_2d: torch.Tensor, precomp, bits: int, G: int, row_subbatch: int = 4096):
    dev = w_2d.device
    R, K = w_2d.shape
    assert K % G == 0
    levels = float((1 << bits) - 1)
    n_g = K // G

    U_p, perm, invperm = precomp
    U_p = U_p.to(dev)
    perm = perm.to(dev)
    invperm = invperm.to(dev)

    q_parts, s_parts, m_parts = [], [], []
    for r0 in range(0, R, row_subbatch):
        r1 = min(r0 + row_subbatch, R)
        W_sub = w_2d[r0:r1].float()
        s_grp, m_grp, safe_s_grp = sag._rtn_minmax_params(W_sub.view(r1 - r0, n_g, G), levels)
        s_p = s_grp.repeat_interleave(G, dim=1)[:, perm]
        m_p = m_grp.repeat_interleave(G, dim=1)[:, perm]
        safe_sp = safe_s_grp.repeat_interleave(G, dim=1)[:, perm]

        W_p = W_sub[:, perm].clone()
        C_p = torch.empty((r1 - r0, K), device=dev, dtype=torch.uint8)

        for b0 in range(0, K, G):
            b1 = b0 + G
            W_blk = W_p[:, b0:b1].clone()
            s_blk = s_p[:, b0:b1]
            m_blk = m_p[:, b0:b1]
            safe_s_blk = safe_sp[:, b0:b1]
            Err_blk = torch.zeros_like(W_blk)
            U_blk = U_p[b0:b1, b0:b1]

            for j in range(G):
                wj = W_blk[:, j]
                sj = s_blk[:, j]
                mj = m_blk[:, j]
                code = ((wj - mj) / safe_s_blk[:, j]).round().clamp(0.0, levels)
                code = torch.where(sj > 0.0, code, torch.zeros_like(code))
                C_p[:, b0 + j] = code.to(torch.uint8)
                qj = code * sj + mj
                err = (wj - qj) / U_blk[j, j]
                Err_blk[:, j] = err
                if j + 1 < G:
                    W_blk[:, j + 1 :] -= err.unsqueeze(1) * U_blk[j, j + 1 :].unsqueeze(0)

            if b1 < K:
                W_p[:, b1:] -= Err_blk @ U_p[b0:b1, b1:]

        C_orig = C_p[:, invperm]
        q_sub, s_sub, m_sub = pack_by_bits(C_orig, s_grp, m_grp, bits)
        q_parts.append(q_sub.cpu())
        s_parts.append(s_sub.cpu())
        m_parts.append(m_sub.cpu())
        del W_sub, s_grp, m_grp, safe_s_grp, s_p, m_p, safe_sp, W_p, C_p, C_orig, q_sub, s_sub, m_sub

    return torch.cat(q_parts, dim=0), torch.cat(s_parts, dim=0), torch.cat(m_parts, dim=0)


def quant_gptq_exp_gu_pack(W_gu: torch.Tensor, precomp, bits: int, G: int):
    cnt, N, K = W_gu.shape
    q_u8, s_bf16, m_bf16 = quant_gptq_dense_pack(W_gu.reshape(cnt * N, K), precomp, bits=bits, G=G, row_subbatch=16384)
    return q_u8, s_bf16, m_bf16


def quant_gptq_exp_down_pack(W_dn: torch.Tensor, precomp_b, bits: int, G: int):
    cnt, N, K = W_dn.shape
    assert K % G == 0
    levels = float((1 << bits) - 1)
    n_g = K // G

    U_b, perm_raw, invperm_raw = precomp_b
    perm_b = perm_raw.unsqueeze(1).expand(cnt, N, K)
    invperm_b = invperm_raw.unsqueeze(1).expand(cnt, N, K)

    W_orig = W_dn.float()
    s_grp, m_grp, safe_s_grp = sag._rtn_minmax_params(W_orig.view(cnt, N, n_g, G), levels)
    s_p = torch.gather(s_grp.repeat_interleave(G, dim=2), 2, perm_b)
    m_p = torch.gather(m_grp.repeat_interleave(G, dim=2), 2, perm_b)
    safe_sp = torch.gather(safe_s_grp.repeat_interleave(G, dim=2), 2, perm_b)

    W_p = torch.gather(W_orig, 2, perm_b).clone()
    C_p = torch.empty((cnt, N, K), device=W_dn.device, dtype=torch.uint8)

    for b0 in range(0, K, G):
        b1 = b0 + G
        W_blk = W_p[:, :, b0:b1].clone()
        s_blk = s_p[:, :, b0:b1]
        m_blk = m_p[:, :, b0:b1]
        safe_s_blk = safe_sp[:, :, b0:b1]
        Err_blk = torch.zeros_like(W_blk)
        U_blk = U_b[:, b0:b1, b0:b1]

        for j in range(G):
            wj = W_blk[:, :, j]
            sj = s_blk[:, :, j]
            mj = m_blk[:, :, j]
            code = ((wj - mj) / safe_s_blk[:, :, j]).round().clamp(0.0, levels)
            code = torch.where(sj > 0.0, code, torch.zeros_like(code))
            C_p[:, :, b0 + j] = code.to(torch.uint8)
            qj = code * sj + mj
            err = (wj - qj) / U_blk[:, j, j].unsqueeze(1)
            Err_blk[:, :, j] = err
            if j + 1 < G:
                W_blk[:, :, j + 1 :] -= err.unsqueeze(2) * U_blk[:, j, j + 1 :].unsqueeze(1)

        if b1 < K:
            W_p[:, :, b1:] -= torch.bmm(Err_blk, U_b[:, b0:b1, b1:])

    C_orig = torch.gather(C_p, 2, invperm_b).reshape(cnt * N, K)
    s_flat = s_grp.reshape(cnt * N, n_g)
    m_flat = m_grp.reshape(cnt * N, n_g)
    q_u8, s_bf16, m_bf16 = pack_by_bits(C_orig, s_flat, m_flat, bits)
    return q_u8.cpu(), s_bf16.cpu(), m_bf16.cpu()


def build_subdir_index(sub_dir: str):
    wm, total = {}, 0
    for shard in sorted(os.listdir(sub_dir)):
        if not shard.endswith(".safetensors"):
            continue
        with open(os.path.join(sub_dir, shard), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            wm[k] = shard
            total += v["data_offsets"][1] - v["data_offsets"][0]
    with open(os.path.join(sub_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": wm}, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/nvme2/Qwen4-35B-A3B")
    ap.add_argument("--out", default="/mnt/nvme2/tmp-qwen4-35b-pareto")
    ap.add_argument("--n-seqs", type=int, default=168)
    ap.add_argument("--seq-len", type=int, default=1536)
    ap.add_argument("--cal-mb", type=int, default=4)
    ap.add_argument("--expert-chunk", type=int, default=64)
    ap.add_argument("--damp", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=384.0)
    ap.add_argument("--layers", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for fmt_name, _, _ in DENSE_FMTS:
        for cls in DENSE_CLASSES:
            os.makedirs(os.path.join(args.out, fmt_name, cls), exist_ok=True)
    for fmt_name, _, _ in EXP_FMTS:
        for cls in EXP_CLASSES:
            os.makedirs(os.path.join(args.out, fmt_name, cls), exist_ok=True)

    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.70, dev)
    _ = torch.zeros(1, device=dev)
    torch.cuda.synchronize()
    cpu = torch.device("cpu")
    torch.cuda.reset_peak_memory_stats(dev)

    run_packer_selftest(dev)

    data = torch.load(CALIB_PT, map_location="cpu", weights_only=True)
    ids_cal_2d = data["ids"][: args.n_seqs]
    assert ids_cal_2d.shape == (args.n_seqs, args.seq_len)
    T_cal = args.n_seqs * args.seq_len
    cal_sha = data["sha"]
    print(f"Corpus {args.n_seqs}x{args.seq_len}={T_cal} tokens sha={cal_sha}", flush=True)

    reader = sq.SafetensorsReader(args.src)
    lm = "model.language_model."
    with open(os.path.join(args.src, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)
    n_layers = min(tc["num_hidden_layers"], args.layers) if args.layers else tc["num_hidden_layers"]
    layer_types = tc.get("layer_types")
    cos_c, sin_c = sq.build_qwen_rope(args.seq_len, dev, torch.bfloat16)

    t0 = time.time()
    prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    with torch.no_grad():
        emb_cpu = reader.read_tensor(lm + "embed_tokens.weight", cpu, torch.bfloat16)
        cal_states_cpu = F.embedding(ids_cal_2d, emb_cpu).unsqueeze(2).expand(args.n_seqs, args.seq_len, HC_STREAMS, D_MODEL).contiguous()
        del emb_cpu

        for L in range(n_layers):
            tl = time.time()
            P = f"{lm}layers.{L}."
            is_attn = (layer_types[L] == "full_attention") if layer_types is not None else ((L + 1) % 4 == 0)

            # PLE (layer 1)
            if (P + "ple.key_proj.weight") in reader.wm:
                ple_p = P + "ple."
                mult = reader.read_tensor(ple_p + "ple_embedding.layer_multipliers", cpu).tolist()
                vsz = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_vocab_sizes", cpu).tolist()
                offs = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_offsets", cpu).tolist()
                w_ple_bf16 = torch.cat([
                    reader.read_tensor(ple_p + "key_proj.weight", dev, torch.bfloat16),
                    reader.read_tensor(ple_p + "value_proj.weight", dev, torch.bfloat16),
                ], dim=0)
                ple_cw = reader.read_tensor(ple_p + "conv1d.weight", dev, torch.float32)
                ple_nk = reader.read_tensor(ple_p + "norm_key.weight", dev, torch.float32)
                ple_nq = reader.read_tensor(ple_p + "norm_query.weight", dev, torch.float32)
                ple_nc = reader.read_tensor(ple_p + "norm_conv.weight", dev, torch.float32)
                for b_idx in range(args.n_seqs):
                    ur_c, mi_c = sq.ple_ngram_ids_py(mult, vsz, offs, ids_cal_2d[b_idx].tolist(), eos=EOS_ID)
                    ple_c = reader.gather_ple_rows(ple_p, ur_c, dev)[torch.tensor(mi_c, device=dev, dtype=torch.long)].reshape(args.seq_len, D_MODEL)
                    xc_b = cal_states_cpu[b_idx].to(dev)
                    cal_states_cpu[b_idx] = sq.ple_forward(xc_b, ple_c, w_ple_bf16, ple_cw, ple_nk, ple_nq, ple_nc).cpu()
                    del ple_c, xc_b
                del w_ple_bf16, ple_cw, ple_nk, ple_nq, ple_nc

            # Attn / GDN Hyper-Connection Mix
            ahc = P + "attn_hyper_connection."
            a_wd = reader.read_tensor(ahc + "input_mix_weight_down.weight", dev, torch.float32)
            a_wi = reader.read_tensor(ahc + "block_inject_weight.weight", dev, torch.float32)
            a_wu = reader.read_tensor(ahc + "input_mix_weight_up.weight", dev, torch.bfloat16)
            a_hn = reader.read_tensor(ahc + "hc_norm.weight", dev, torch.float32)
            ahcd_bf16 = (
                (a_wd * (1.0 + a_hn.unsqueeze(0))).to(torch.bfloat16),
                (a_wi * (1.0 + a_hn.unsqueeze(0))).to(torch.bfloat16),
            )
            del a_wd, a_wi

            in_cls = "attn_qkv" if is_attn else "gdn_in"
            out_cls = "attn_o" if is_attn else "gdn_out"
            need_in = any(not os.path.exists(os.path.join(args.out, fn, in_cls, f"layer_{L:02d}.safetensors")) for fn, _, _ in DENSE_FMTS)
            need_out = any(not os.path.exists(os.path.join(args.out, fn, out_cls, f"layer_{L:02d}.safetensors")) for fn, _, _ in DENSE_FMTS)

            H_in_cpu = torch.zeros((D_MODEL, D_MODEL), dtype=torch.float64) if need_in else None
            H_out_cpu = torch.zeros((4096, 4096), dtype=torch.float64) if need_out else None

            if not is_attn:
                gp = P + "linear_attn."
                w_gdn_in = torch.cat([
                    reader.read_tensor(gp + "in_proj_qkv.weight", dev, torch.bfloat16),
                    reader.read_tensor(gp + "in_proj_z.weight", dev, torch.bfloat16),
                    reader.read_tensor(gp + "in_proj_b.weight", dev, torch.bfloat16),
                    reader.read_tensor(gp + "in_proj_a.weight", dev, torch.bfloat16),
                ], dim=0)
                gout_bf16 = reader.read_tensor(gp + "out_proj.weight", dev, torch.bfloat16)
                cw = reader.read_tensor(gp + "conv1d.weight", dev, torch.float32)
                A_log = reader.read_tensor(gp + "A_log", dev, torch.float32)
                dt_bias = reader.read_tensor(gp + "dt_bias", dev, torch.float32)
                gnorm = reader.read_tensor(gp + "norm.weight", dev, torch.float32)

                for b0 in range(0, args.n_seqs, args.cal_mb):
                    b1 = min(b0 + args.cal_mb, args.n_seqs)
                    xb = cal_states_cpu[b0:b1].to(dev)
                    ub, win_b = sg.hc_mix_down_up_batched(xb, *ahcd_bf16, a_wu, a_hn, inject=True)
                    if need_in:
                        u_flat = ub.reshape(-1, D_MODEL).double()
                        H_in_cpu.add_((u_flat.T @ u_flat).cpu())
                        del u_flat
                    ym, og = sg.gdn_forward_batched(ub, w_gdn_in, gout_bf16, cw, A_log, dt_bias, gnorm, return_o_gated=True)
                    if need_out:
                        og64 = og.reshape(-1, 4096).double()
                        H_out_cpu.add_((og64.T @ og64).cpu())
                        del og64
                    cal_states_cpu[b0:b1] = (xb.float() + win_b.unsqueeze(-1) * ym.float().unsqueeze(2)).to(torch.bfloat16).cpu()
                    del xb, ub, win_b, ym, og

                if need_in:
                    H_in_cpu.div_(float(T_cal))
                    pre_in = sg.prepare_actorder_chol_cpu(H_in_cpu, damp=args.damp)
                    for fn, bits, G in DENSE_FMTS:
                        sp = os.path.join(args.out, fn, "gdn_in", f"layer_{L:02d}.safetensors")
                        if not os.path.exists(sp):
                            q, s, m = quant_gptq_dense_pack(w_gdn_in, pre_in, bits=bits, G=G)
                            key = P + "linear_attn.in_proj"
                            write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
                    del pre_in
                if need_out:
                    H_out_cpu.div_(float(T_cal))
                    pre_out = sg.prepare_actorder_chol_cpu(H_out_cpu, damp=args.damp)
                    for fn, bits, G in DENSE_FMTS:
                        sp = os.path.join(args.out, fn, "gdn_out", f"layer_{L:02d}.safetensors")
                        if not os.path.exists(sp):
                            q, s, m = quant_gptq_dense_pack(gout_bf16, pre_out, bits=bits, G=G)
                            key = P + "linear_attn.out_proj.weight"
                            write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
                    del pre_out
                del w_gdn_in, gout_bf16, cw, A_log, dt_bias, gnorm
            else:
                ap = P + "self_attn."
                qkv_bf16 = torch.cat([
                    reader.read_tensor(ap + "q_proj.weight", dev, torch.bfloat16),
                    reader.read_tensor(ap + "k_proj.weight", dev, torch.bfloat16),
                    reader.read_tensor(ap + "v_proj.weight", dev, torch.bfloat16),
                ], dim=0)
                widx = reader.read_tensor(ap + "indexer.index_qk_proj.weight", dev, torch.bfloat16)
                ao_bf16 = reader.read_tensor(ap + "o_proj.weight", dev, torch.bfloat16)
                qn = reader.read_tensor(ap + "q_norm.weight", dev, torch.float32)
                kn = reader.read_tensor(ap + "k_norm.weight", dev, torch.float32)

                for b0 in range(0, args.n_seqs, args.cal_mb):
                    b1 = min(b0 + args.cal_mb, args.n_seqs)
                    xb = cal_states_cpu[b0:b1].to(dev)
                    ub, win_b = sg.hc_mix_down_up_batched(xb, *ahcd_bf16, a_wu, a_hn, inject=True)
                    if need_in:
                        u_flat = ub.reshape(-1, D_MODEL).double()
                        H_in_cpu.add_((u_flat.T @ u_flat).cpu())
                        del u_flat
                    ym, of = sg.full_attn_forward_batched(ub, qkv_bf16, ao_bf16, qn, kn, cos_c, sin_c, return_out=True)
                    if need_out:
                        of64 = of.reshape(-1, 4096).double()
                        H_out_cpu.add_((of64.T @ of64).cpu())
                        del of64
                    cal_states_cpu[b0:b1] = (xb.float() + win_b.unsqueeze(-1) * ym.float().unsqueeze(2)).to(torch.bfloat16).cpu()
                    del xb, ub, win_b, ym, of

                if need_in:
                    H_in_cpu.div_(float(T_cal))
                    pre_in = sg.prepare_actorder_chol_cpu(H_in_cpu, damp=args.damp)
                    w_qkv_all = torch.cat([qkv_bf16, widx], dim=0)
                    for fn, bits, G in DENSE_FMTS:
                        sp = os.path.join(args.out, fn, "attn_qkv", f"layer_{L:02d}.safetensors")
                        if not os.path.exists(sp):
                            q, s, m = quant_gptq_dense_pack(w_qkv_all, pre_in, bits=bits, G=G)
                            key = P + "self_attn.qkv"
                            write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
                    del pre_in, w_qkv_all
                if need_out:
                    H_out_cpu.div_(float(T_cal))
                    pre_out = sg.prepare_actorder_chol_cpu(H_out_cpu, damp=args.damp)
                    for fn, bits, G in DENSE_FMTS:
                        sp = os.path.join(args.out, fn, "attn_o", f"layer_{L:02d}.safetensors")
                        if not os.path.exists(sp):
                            q, s, m = quant_gptq_dense_pack(ao_bf16, pre_out, bits=bits, G=G)
                            key = P + "self_attn.o_proj.weight"
                            write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
                    del pre_out
                del qkv_bf16, widx, ao_bf16, qn, kn
            del H_in_cpu, H_out_cpu, ahcd_bf16, a_wu, a_hn

            # MLP Hyper-Connection Mix
            mhc = P + "mlp_hyper_connection."
            m_wd = reader.read_tensor(mhc + "input_mix_weight_down.weight", dev, torch.float32)
            m_wi = reader.read_tensor(mhc + "block_inject_weight.weight", dev, torch.float32)
            m_wu = reader.read_tensor(mhc + "input_mix_weight_up.weight", dev, torch.bfloat16)
            m_hn = reader.read_tensor(mhc + "hc_norm.weight", dev, torch.float32)
            mhcd_bf16 = (
                (m_wd * (1.0 + m_hn.unsqueeze(0))).to(torch.bfloat16),
                (m_wi * (1.0 + m_hn.unsqueeze(0))).to(torch.bfloat16),
            )
            del m_wd, m_wi

            u_mlp_cal = torch.empty((T_cal, D_MODEL), device=dev, dtype=torch.bfloat16)
            win_mlp_cal = torch.empty((T_cal, HC_STREAMS), device=dev, dtype=torch.float32)
            H_mlp_cpu = torch.zeros((D_MODEL, D_MODEL), dtype=torch.float64)
            for b0 in range(0, args.n_seqs, args.cal_mb):
                b1 = min(b0 + args.cal_mb, args.n_seqs)
                xb = cal_states_cpu[b0:b1].to(dev)
                ub, win_b = sg.hc_mix_down_up_batched(xb, *mhcd_bf16, m_wu, m_hn, inject=True)
                u_flat = ub.reshape(-1, D_MODEL)
                s0, s1 = b0 * args.seq_len, b1 * args.seq_len
                u_mlp_cal[s0:s1] = u_flat
                win_mlp_cal[s0:s1] = win_b.reshape(-1, HC_STREAMS)
                uf64 = u_flat.double()
                H_mlp_cpu.add_((uf64.T @ uf64).cpu())
                del xb, ub, win_b, u_flat, uf64
            H_mlp_cpu.div_(float(T_cal))
            act_precomp_mlp = sg.prepare_actorder_chol_cpu(H_mlp_cpu, damp=args.damp)
            del H_mlp_cpu, mhcd_bf16, m_wu, m_hn

            # Router + shared expert
            mp = P + "mlp."
            w_router_all = torch.cat([
                reader.read_tensor(mp + "gate.weight", dev, torch.bfloat16),
                reader.read_tensor(mp + "shared_expert_gate.weight", dev, torch.bfloat16),
            ], dim=0)
            cal_route = sq.moe_route_qwen(u_mlp_cal, w_router_all)
            tidx_flat = cal_route[0].reshape(-1)
            tw_flat = cal_route[1].reshape(-1)
            ord_all = torch.argsort(tidx_flat, stable=True)
            sorted_tok_all = ord_all // TOP_K
            sorted_w_all = tw_flat[ord_all].unsqueeze(-1)
            counts_all = torch.bincount(tidx_flat, minlength=NUM_EXPERTS)
            offsets_all = torch.zeros(NUM_EXPERTS + 1, device=dev, dtype=torch.long)
            torch.cumsum(counts_all, dim=0, out=offsets_all[1:])
            del w_router_all, tidx_flat, tw_flat, ord_all

            w_sh_gu = torch.cat([
                reader.read_tensor(mp + "shared_expert.gate_proj.weight", dev, torch.bfloat16),
                reader.read_tensor(mp + "shared_expert.up_proj.weight", dev, torch.bfloat16),
            ], dim=0)
            w_sh_d = reader.read_tensor(mp + "shared_expert.down_proj.weight", dev, torch.bfloat16)
            sh_gu_c = F.linear(u_mlp_cal, w_sh_gu)
            sh_h_c = F.silu(sh_gu_c[:, :MOE_INTER]) * sh_gu_c[:, MOE_INTER:]
            sh_out_cal = F.linear(sh_h_c, w_sh_d).float() * cal_route[2].unsqueeze(-1)
            del cal_route, sh_gu_c

            if any(not os.path.exists(os.path.join(args.out, fn, "sh_gu", f"layer_{L:02d}.safetensors")) for fn, _, _ in DENSE_FMTS):
                for fn, bits, G in DENSE_FMTS:
                    sp = os.path.join(args.out, fn, "sh_gu", f"layer_{L:02d}.safetensors")
                    if not os.path.exists(sp):
                        q, s, m = quant_gptq_dense_pack(w_sh_gu, act_precomp_mlp, bits=bits, G=G)
                        key = mp + "shared_expert.gate_up"
                        write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
            if any(not os.path.exists(os.path.join(args.out, fn, "sh_down", f"layer_{L:02d}.safetensors")) for fn, _, _ in DENSE_FMTS):
                H_sh_dn_cpu = (sh_h_c.float().T @ sh_h_c.float()).cpu().double() / float(T_cal)
                pre_sh_dn = sg.prepare_actorder_chol_cpu(H_sh_dn_cpu, damp=args.damp)
                for fn, bits, G in DENSE_FMTS:
                    sp = os.path.join(args.out, fn, "sh_down", f"layer_{L:02d}.safetensors")
                    if not os.path.exists(sp):
                        q, s, m = quant_gptq_dense_pack(w_sh_d, pre_sh_dn, bits=bits, G=G)
                        key = mp + "shared_expert.down_proj.weight"
                        write_safetensors(sp, {key + ".q": q, key + ".scale": s, key + ".minv": m})
                del H_sh_dn_cpu, pre_sh_dn
            del w_sh_gu, w_sh_d, sh_h_c

            # Routed experts in chunks: forward BF16 + pack exp_gu & exp_down for q4g32 & q4g64
            need_exp_gu = {fn: not os.path.exists(os.path.join(args.out, fn, "exp_gu", f"layer_{L:02d}.safetensors")) for fn, _, _ in EXP_FMTS}
            need_exp_dn = {fn: not os.path.exists(os.path.join(args.out, fn, "exp_down", f"layer_{L:02d}.safetensors")) for fn, _, _ in EXP_FMTS}
            gu_parts = {fn: ([], [], []) for fn, _, _ in EXP_FMTS}
            dn_parts = {fn: ([], [], []) for fn, _, _ in EXP_FMTS}

            cal_routed = torch.zeros((T_cal, D_MODEL), device=dev, dtype=torch.float32)
            gu_name = mp + "experts.gate_up_proj"
            dn_name = mp + "experts.down_proj"

            def _load_chunk(c_start, c_cnt):
                return (
                    reader.read_slice_dim0(gu_name, c_start, c_cnt, cpu, torch.bfloat16),
                    reader.read_slice_dim0(dn_name, c_start, c_cnt, cpu, torch.bfloat16),
                )

            CHUNK = args.expert_chunk
            next_fut = prefetch_pool.submit(_load_chunk, 0, min(CHUNK, NUM_EXPERTS))
            for c0 in range(0, NUM_EXPERTS, CHUNK):
                cnt = min(CHUNK, NUM_EXPERTS - c0)
                c1 = c0 + cnt
                gu_cpu, dn_cpu = next_fut.result()
                if c1 < NUM_EXPERTS:
                    next_fut = prefetch_pool.submit(_load_chunk, c1, min(CHUNK, NUM_EXPERTS - c1))
                gu_bf16 = gu_cpu.to(dev)
                dn_bf16 = dn_cpu.to(dev)
                del gu_cpu, dn_cpu

                need_any_dn = any(need_exp_dn.values())
                H_sum_chunk = torch.zeros((cnt, MOE_INTER, MOE_INTER), device=dev, dtype=torch.float32) if need_any_dn else None
                H_e_chunk = torch.zeros((cnt, MOE_INTER, MOE_INTER), device=dev, dtype=torch.float32) if need_any_dn else None
                hits_chunk = counts_all[c0:c1]

                for le_i in range(cnt):
                    ge = c0 + le_i
                    p0, p1 = int(offsets_all[ge].item()), int(offsets_all[ge + 1].item())
                    c_n = p1 - p0
                    if c_n <= 0:
                        continue
                    xs = u_mlp_cal[sorted_tok_all[p0:p1]]
                    gue = F.linear(xs, gu_bf16[le_i])
                    hs = F.silu(gue[:, :MOE_INTER]) * gue[:, MOE_INTER:]
                    if need_any_dn:
                        hs_f = hs.float()
                        h_sum = hs_f.T @ hs_f
                        H_sum_chunk[le_i] = h_sum
                        H_e_chunk[le_i] = h_sum / float(c_n)
                        del hs_f, h_sum
                    ye = F.linear(hs, dn_bf16[le_i]).float() * sorted_w_all[p0:p1]
                    cal_routed.index_add_(0, sorted_tok_all[p0:p1], ye)
                    del xs, gue, hs, ye

                if need_any_dn:
                    tot_hits = max(int(hits_chunk.sum().item()), 1)
                    H_mean_chunk = H_sum_chunk.sum(dim=0) / float(tot_hits)
                    del H_sum_chunk
                    dn_precomp_b = sg.prepare_exp_down_actorder_batch(
                        H_e_chunk, hits_chunk, H_mean_chunk, tau=args.tau, base_damp=args.damp, dev=dev
                    )
                    del H_e_chunk, H_mean_chunk
                    for fn, bits, G in EXP_FMTS:
                        if need_exp_dn[fn]:
                            q, s, m = quant_gptq_exp_down_pack(dn_bf16, dn_precomp_b, bits=bits, G=G)
                            dn_parts[fn][0].append(q)
                            dn_parts[fn][1].append(s)
                            dn_parts[fn][2].append(m)
                    del dn_precomp_b

                for fn, bits, G in EXP_FMTS:
                    if need_exp_gu[fn]:
                        q, s, m = quant_gptq_exp_gu_pack(gu_bf16, act_precomp_mlp, bits=bits, G=G)
                        gu_parts[fn][0].append(q)
                        gu_parts[fn][1].append(s)
                        gu_parts[fn][2].append(m)

                del gu_bf16, dn_bf16

            for fn, _, _ in EXP_FMTS:
                if need_exp_gu[fn]:
                    sp = os.path.join(args.out, fn, "exp_gu", f"layer_{L:02d}.safetensors")
                    key = mp + "experts_gate_up"
                    write_safetensors(sp, {
                        key + ".q": torch.cat(gu_parts[fn][0], dim=0),
                        key + ".scale": torch.cat(gu_parts[fn][1], dim=0),
                        key + ".minv": torch.cat(gu_parts[fn][2], dim=0),
                    })
                if need_exp_dn[fn]:
                    sp = os.path.join(args.out, fn, "exp_down", f"layer_{L:02d}.safetensors")
                    key = mp + "experts_down"
                    write_safetensors(sp, {
                        key + ".q": torch.cat(dn_parts[fn][0], dim=0),
                        key + ".scale": torch.cat(dn_parts[fn][1], dim=0),
                        key + ".minv": torch.cat(dn_parts[fn][2], dim=0),
                    })
            del gu_parts, dn_parts

            cal_moe = (cal_routed + sh_out_cal).to(torch.bfloat16)
            for b0 in range(0, args.n_seqs, args.cal_mb):
                b1 = min(b0 + args.cal_mb, args.n_seqs)
                s0, s1 = b0 * args.seq_len, b1 * args.seq_len
                xb = cal_states_cpu[b0:b1].to(dev)
                ym = cal_moe[s0:s1].view(b1 - b0, args.seq_len, 1, D_MODEL).float()
                wb = win_mlp_cal[s0:s1].view(b1 - b0, args.seq_len, HC_STREAMS, 1)
                cal_states_cpu[b0:b1] = (xb.float() + wb * ym).to(torch.bfloat16).cpu()
                del xb, ym, wb

            del u_mlp_cal, win_mlp_cal, act_precomp_mlp, counts_all, sorted_tok_all, sorted_w_all, offsets_all
            del sh_out_cal, cal_routed, cal_moe
            torch.cuda.empty_cache()

            peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
            print(f"  [Layer {L:2d}/{n_layers-1}] {'Attn' if is_attn else 'GDN '} t={time.time()-tl:4.1f}s ({time.time()-t0:6.1f}s) VRAM={peak_gb:.2f}G", flush=True)

    prefetch_pool.shutdown()
    reader.close()

    for fn, _, _ in DENSE_FMTS:
        for cls in DENSE_CLASSES:
            build_subdir_index(os.path.join(args.out, fn, cls))
    for fn, _, _ in EXP_FMTS:
        for cls in EXP_CLASSES:
            build_subdir_index(os.path.join(args.out, fn, cls))

    meta = {
        "model": "Qwen4-35B-A3B",
        "method": "ActOrder Static-Groups FP64 GPTQ + Empirical Bayes shrinkage (exp_down)",
        "t_cal": T_cal,
        "calib_sha256_16": cal_sha,
        "damp": args.damp,
        "tau": args.tau,
        "dense_fmts": [fn for fn, _, _ in DENSE_FMTS],
        "exp_fmts": [fn for fn, _, _ in EXP_FMTS],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "calib_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[DONE] Pareto GPTQ calibration in {meta['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
