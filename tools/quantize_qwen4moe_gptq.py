#!/usr/bin/env python3
"""
Production GPU FP64 ActOrder GPTQ Q5_G64 Quantizer for Qwen/Qwen4-35B-A3B (qwen4moe).

Produces pre-quantized Q5_G64 components (<faf_tensor>.{q, scale, minv}) matching
formats/q5.cpp bit-for-bit, plus calib_meta.json, while simultaneously evaluating
exact held-out KLD (BF16 vs RTN_Q5g64 vs GPTQ_258k_Q5g64) on the 258k 8-domain corpus.

Layout:
  default=q8g64,exp_gu=q5g64,exp_down=q5g64,ple_kv=bf16,sh_gu=bf16,sh_down=bf16,embed=bf16

Usage:
  LD_PRELOAD=/usr/lib/libjemalloc.so ROCP_TOOLS_LIB="" HSA_TOOLS_LIB="" ROCP_HSA_INTERCEPT=0 \
    python3 -u tools/quantize_qwen4moe_gptq.py \
      --src /mnt/nvme2/Qwen4-35B-A3B \
      --out /home/cheblan/models/tmp-qwen4-35b-gptq-q5g64 \
      --calib-pt /home/cheblan/Desktop/strixite-playground/bf16_eval/calib_256k.pt \
      --cal-mb 4 --expert-chunk 64 --tau 384.0 --damp 0.05
"""

import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import argparse
import concurrent.futures
import json
import math
import struct
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_qwen4moe_quant as sq
import sim_qwen4moe_gptq as sg
import sim_qwen_awq_gptq as sag

NUM_LAYERS = 40
D_MODEL = 2048
HC_STREAMS = 4
N4 = HC_STREAMS * D_MODEL  # 8192
NUM_EXPERTS = 256
TOP_K = 8
MOE_INTER = 512
EOS_ID = 248044

LAYOUT_SPEC = "default=q8g64,exp_gu=q5g64,exp_down=q5g64,ple_kv=bf16,sh_gu=bf16,sh_down=bf16,embed=bf16"


# ---------------------------------------------------------------------------
# 1. Exact formats/q5.cpp Bit-Packing & Safetensors Writer
# ---------------------------------------------------------------------------

def pack_q5_components(codes_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor):
    """
    Packs [R, K] uint8 codes (0..31), [R, K/G] bfloat16 scales, [R, K/G] bfloat16 mins
    into exact formats/q5.hpp byte layout:
      low  [K/2]: bits 0..3, two per byte (low nibble = even k)
      high [K/8]: bit 4, eight per byte (code k at bit k % 8 of byte k / 8)
    """
    R, K = codes_u8.shape
    assert K % 128 == 0 and s_bf16.shape == m_bf16.shape and s_bf16.shape[0] == R
    c = codes_u8.to(torch.uint8)
    lo = c & 0x0F
    low_plane = lo[:, 0::2] | (lo[:, 1::2] << 4)
    hi = (c >> 4) & 0x01
    shifts = torch.arange(8, device=c.device, dtype=torch.uint8).view(1, 1, 8)
    high_plane = (hi.view(R, K // 8, 8) << shifts).sum(dim=2).to(torch.uint8)
    q_u8 = torch.cat([low_plane, high_plane], dim=1).contiguous()
    return q_u8, s_bf16.to(torch.bfloat16).contiguous(), m_bf16.to(torch.bfloat16).contiguous()


def dequant_packed_q5_torch(q_u8: torch.Tensor, s_bf16: torch.Tensor, m_bf16: torch.Tensor, G: int = 64) -> torch.Tensor:
    """Exact inverse matching formats/q5.cpp dequantize_q5 (q*s then +m, no FMA)."""
    R, rb = q_u8.shape
    K = (rb * 8) // 5
    low_plane = q_u8[:, : K // 2]
    high_plane = q_u8[:, K // 2 :]
    lo_even = low_plane & 0x0F
    lo_odd = (low_plane >> 4) & 0x0F
    lo_codes = torch.stack([lo_even, lo_odd], dim=-1).reshape(R, K)
    shifts = torch.arange(8, device=q_u8.device, dtype=torch.uint8).view(1, 1, 8)
    hi_codes = ((high_plane.unsqueeze(-1) >> shifts) & 0x01).reshape(R, K)
    codes = (lo_codes | (hi_codes << 4)).to(torch.float32)
    sf = s_bf16.float().repeat_interleave(G, dim=1)
    mf = m_bf16.float().repeat_interleave(G, dim=1)
    return codes * sf + mf


def write_safetensors(path: str, tensors: dict) -> int:
    """Writes a dict of {name: CPU torch.Tensor (U8 or BF16 or F32)} atomically."""
    header = {}
    chunks = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().cpu().contiguous()
        if t.dtype == torch.uint8:
            st_dt = "U8"
            raw = t.numpy().tobytes()
        elif t.dtype == torch.bfloat16:
            st_dt = "BF16"
            raw = t.view(torch.uint16).numpy().tobytes()
        elif t.dtype == torch.float32:
            st_dt = "F32"
            raw = t.numpy().tobytes()
        else:
            raise ValueError(f"Unsupported tensor dtype {t.dtype} for {name}")
        pad = (-offset) & 63
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        header[name] = {
            "dtype": st_dt,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hpad = (-len(hdr_bytes)) & 7
    if hpad:
        hdr_bytes += b" " * hpad

    tmp = path + ".partial"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)
    os.replace(tmp, path)
    return 8 + len(hdr_bytes) + offset


def recipe_footprint_bf16_safe(lay):
    def bpw(fmt):
        if fmt == "bf16":
            return 16.0
        return int(fmt[1]) + 32.0 / int(fmt[3:])
    H = 2048; V = 248320; E = 256; topk = 8; r = 256; n4 = 8192
    n_gdn = 30; n_attn_tr = 10; n_attn_all = 11; n_moe_all = 41
    cls_params = {
        "exp_gu":   (n_moe_all * E * 1024 * H, 40 * topk * 1024 * H),
        "exp_down": (n_moe_all * E * H * 512,  40 * topk * H * 512),
        "sh_gu":    (n_moe_all * 1024 * H,     40 * 1024 * H),
        "sh_down":  (n_moe_all * H * 512,      40 * H * 512),
        "gdn_in":   (n_gdn * 12352 * H,        n_gdn * 12352 * H),
        "gdn_out":  (n_gdn * H * 4096,         n_gdn * H * 4096),
        "attn_qkv": (n_attn_all * 9856 * H,    n_attn_tr * 9856 * H),
        "attn_o":   (n_attn_all * H * 4096,    n_attn_tr * H * 4096),
        "hc_down":  (82 * (260 * n4),          81 * (260 * n4)),
        "hc_up":    (82 * (n4 * r),            81 * (n4 * r)),
        "ple_kv":   (10240 * H,                10240 * H),
        "lm_head":  (V * H,                    V * H),
    }
    fixed_tot = V * H * 2 + n_moe_all * 257 * H * 2 + 1.1 * (1024 ** 2) * 100
    fixed_act = 40 * 257 * H * 2 + 90 * (1024 ** 2)
    fmt_for = lambda c: lay.get(c, lay["hc"]) if c in ("hc_down", "hc_up") else lay[c]
    tot_B = fixed_tot + sum(cls_params[c][0] * bpw(fmt_for(c)) / 8.0 for c in cls_params)
    act_B = fixed_act + sum(cls_params[c][1] * bpw(fmt_for(c)) / 8.0 for c in cls_params)
    act_MB = act_B / (1024 ** 2)
    tps_bare = 194.0 * 1000.0 / act_MB
    return tot_B / (1024 ** 3), act_MB, tps_bare, tps_bare * 1.83


# ---------------------------------------------------------------------------
# 2. ActOrder Static-Groups Q5 GPTQ Returning Both Packed & Dequantized BF16
# ---------------------------------------------------------------------------

def quant_gptq_actorder_static_q5_pack(
    w_2d_or_3d: torch.Tensor,
    precomp,
    G: int = 64,
    bits: int = 5,
    row_subbatch: int = 32768,
):
    """Returns (W_deq_bf16 [orig_shape], q_u8_cpu [R, 5K/8], s_bf16_cpu [R, K/G], m_bf16_cpu [R, K/G])."""
    orig_shape = w_2d_or_3d.shape
    K = orig_shape[-1]
    assert K % G == 0 and K % 128 == 0
    levels = float((1 << bits) - 1)
    dev = w_2d_or_3d.device

    U_p_cpu, perm_cpu, invperm_cpu = precomp
    U_p = U_p_cpu.to(dev)
    perm = perm_cpu.to(dev)
    invperm = invperm_cpu.to(dev)

    W_flat = w_2d_or_3d.reshape(-1, K)
    R = W_flat.shape[0]
    n_g = K // G

    q_cpu = torch.empty((R, (5 * K) // 8), dtype=torch.uint8)
    s_cpu = torch.empty((R, n_g), dtype=torch.bfloat16)
    m_cpu = torch.empty((R, n_g), dtype=torch.bfloat16)
    deq_gpu = torch.empty((R, K), device=dev, dtype=torch.bfloat16)

    for r0 in range(0, R, row_subbatch):
        r1 = min(r0 + row_subbatch, R)
        W_sub = W_flat[r0:r1].float()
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
        q_sub, s_sub, m_sub = pack_q5_components(C_orig, s_grp, m_grp)
        deq_gpu[r0:r1] = dequant_packed_q5_torch(q_sub, s_sub, m_sub, G=G).to(torch.bfloat16)
        q_cpu[r0:r1] = q_sub.cpu()
        s_cpu[r0:r1] = s_sub.cpu()
        m_cpu[r0:r1] = m_sub.cpu()
        del W_sub, s_grp, m_grp, safe_s_grp, s_p, m_p, safe_sp, W_p, C_p, C_orig, q_sub, s_sub, m_sub

    return deq_gpu.reshape(orig_shape), q_cpu, s_cpu, m_cpu


def quant_gptq_exp_down_q5_pack(
    W_dn: torch.Tensor,   # [cnt, 2048, 512]
    precomp_b,
    G: int = 64,
    bits: int = 5,
):
    """Returns (W_deq_bf16 [cnt, 2048, 512], q_u8_cpu [cnt*2048, 320], s_bf16_cpu, m_bf16_cpu)."""
    cnt, N, K = W_dn.shape
    assert K % G == 0 and K % 128 == 0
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
    q_u8, s_bf16, m_bf16 = pack_q5_components(C_orig, s_flat, m_flat)
    deq_bf16 = dequant_packed_q5_torch(q_u8, s_bf16, m_bf16, G=G).to(torch.bfloat16).reshape(cnt, N, K)
    return deq_bf16, q_u8.cpu(), s_bf16.cpu(), m_bf16.cpu()


def run_packer_selftest(dev: torch.device):
    with torch.no_grad():
        R, K, G = 128, 512, 64
        codes = torch.randint(0, 32, (R, K), device=dev, dtype=torch.uint8)
        s = (torch.rand(R, K // G, device=dev) * 0.01 + 1e-4).to(torch.bfloat16)
        m = (torch.randn(R, K // G, device=dev) * 0.05).to(torch.bfloat16)
        q_u8, s_b, m_b = pack_q5_components(codes, s, m)
        assert q_u8.shape == (R, (5 * K) // 8)
        ref = codes.float() * s_b.float().repeat_interleave(G, dim=1) + m_b.float().repeat_interleave(G, dim=1)
        got = dequant_packed_q5_torch(q_u8, s_b, m_b, G=G)
        diff = (ref - got).abs().max().item()
        assert diff == 0.0, f"Q5 pack/dequant mismatch: {diff}"

        # End-to-end GPTQ pack roundtrip
        X = torch.randn(256, K, device=dev, dtype=torch.float32)
        H_cpu = (X.T @ X).double().cpu() / 256.0
        pre = sg.prepare_actorder_chol_cpu(H_cpu, damp=0.05)
        W = torch.randn(R, K, device=dev, dtype=torch.bfloat16) * 0.05
        deq, q_c, s_c, m_c = quant_gptq_actorder_static_q5_pack(W, pre, G=G)
        deq_check = dequant_packed_q5_torch(q_c.to(dev), s_c.to(dev), m_c.to(dev), G=G).to(torch.bfloat16)
        assert (deq - deq_check).abs().max().item() == 0.0, "GPTQ Q5 pack mismatch"
    torch.cuda.empty_cache()
    print("[PASS] Q5_G64 packer self-test: bit-exact diff=0.0e+00", flush=True)


# ---------------------------------------------------------------------------
# 3. Main 258k Quantizer + Live KLD Evaluator
# ---------------------------------------------------------------------------

def build_and_eval(
    src_dir: str,
    out_dir: str,
    calib_pt: str,
    n_seqs: int,
    cal_mb: int,
    expert_chunk: int,
    tau: float,
    damp: float,
    resume: bool,
):
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.83, dev)
    torch.cuda.reset_peak_memory_stats(dev)

    sg.run_startup_selftest(dev)
    run_packer_selftest(dev)

    os.makedirs(out_dir, exist_ok=True)
    lay = sq.parse_layout(LAYOUT_SPEC)

    cal_data = torch.load(calib_pt, map_location="cpu", weights_only=True)
    ids_cal_2d = cal_data["ids"][:n_seqs]
    n_seqs_actual, seq_len = ids_cal_2d.shape
    T_cal = n_seqs_actual * seq_len
    cal_sha = cal_data.get("sha", "unknown")
    dom_summary = cal_data.get("domains", {})
    print(f"Corpus: {n_seqs_actual}x{seq_len}={T_cal} tokens (sha={cal_sha}) | domains={dom_summary}", flush=True)

    tok_path = os.path.join(src_dir, "tokenizer-compat", "tokenizer.json")
    if not os.path.exists(tok_path):
        tok_path = os.path.join(src_dir, "tokenizer.json")
    tok = sq.QwenTokenizer(tok_path)
    eval_ids = tok.encode(sq.CALIB_DOC)
    T_eval = len(eval_ids)
    eval_ids_cpu = torch.tensor(eval_ids, dtype=torch.long)
    target_eval = torch.tensor(eval_ids[1:], device=dev, dtype=torch.long)

    cos_c, sin_c = sq.build_qwen_rope(seq_len, dev, torch.bfloat16)
    cos_e, sin_e = sq.build_qwen_rope(T_eval, dev, torch.bfloat16)

    reader = sq.SafetensorsReader(src_dir)
    lm = "model.language_model."
    with open(os.path.join(src_dir, "config.json")) as f:
        cfg_root = json.load(f)
    tc = cfg_root.get("text_config", cfg_root)
    n_layers = tc["num_hidden_layers"]
    layer_types = tc.get("layer_types")

    state_names = ["BF16", "RTN_Q5g64", "GPTQ_258k_Q5g64"]
    cpu = torch.device("cpu")
    t0 = time.time()
    prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    with torch.no_grad():
        emb_cpu = reader.read_tensor(lm + "embed_tokens.weight", cpu, torch.bfloat16)
        cal_states_cpu = (
            F.embedding(ids_cal_2d, emb_cpu)
            .unsqueeze(2)
            .expand(n_seqs_actual, seq_len, HC_STREAMS, D_MODEL)
            .contiguous()
        )
        x_eval = F.embedding(eval_ids_cpu, emb_cpu).to(dev)
        X_eval0 = x_eval.unsqueeze(1).expand(T_eval, HC_STREAMS, D_MODEL).contiguous()
        del emb_cpu, x_eval
        states = {n: X_eval0.clone() for n in state_names}
        del X_eval0
        torch.cuda.empty_cache()

        for L in range(n_layers):
            tl = time.time()
            P = f"{lm}layers.{L}."
            is_attn = (layer_types[L] == "full_attention") if layer_types is not None else ((L + 1) % 4 == 0)

            # ---- Optional PLE Injection (Layer 1, ple_kv=bf16) ----
            if (P + "ple.key_proj.weight") in reader.wm:
                ple_p = P + "ple."
                mult = reader.read_tensor(ple_p + "ple_embedding.layer_multipliers", cpu).tolist()
                vsz = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_vocab_sizes", cpu).tolist()
                offs = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_offsets", cpu).tolist()

                ur_e, mi_e = sq.ple_ngram_ids_py(mult, vsz, offs, eval_ids, eos=EOS_ID)
                ple_e = reader.gather_ple_rows(ple_p, ur_e, dev)[torch.tensor(mi_e, device=dev, dtype=torch.long)].reshape(T_eval, D_MODEL)

                w_kp = reader.read_tensor(ple_p + "key_proj.weight", dev, torch.float32)
                w_vp = reader.read_tensor(ple_p + "value_proj.weight", dev, torch.float32)
                w_ple_bf16 = torch.cat([w_kp, w_vp], dim=0).to(torch.bfloat16)
                del w_kp, w_vp
                ple_cw = reader.read_tensor(ple_p + "conv1d.weight", dev, torch.float32)
                ple_nk = reader.read_tensor(ple_p + "norm_key.weight", dev, torch.float32)
                ple_nq = reader.read_tensor(ple_p + "norm_query.weight", dev, torch.float32)
                ple_nc = reader.read_tensor(ple_p + "norm_conv.weight", dev, torch.float32)

                for b_idx in range(n_seqs_actual):
                    seq_b = ids_cal_2d[b_idx].tolist()
                    ur_c, mi_c = sq.ple_ngram_ids_py(mult, vsz, offs, seq_b, eos=EOS_ID)
                    ple_c = reader.gather_ple_rows(ple_p, ur_c, dev)[torch.tensor(mi_c, device=dev, dtype=torch.long)].reshape(seq_len, D_MODEL)
                    xc_b = cal_states_cpu[b_idx].to(dev)
                    cal_states_cpu[b_idx] = sq.ple_forward(xc_b, ple_c, w_ple_bf16, ple_cw, ple_nk, ple_nq, ple_nc).cpu()
                    del ple_c, xc_b

                for name in state_names:
                    states[name] = sq.ple_forward(states[name], ple_e, w_ple_bf16, ple_cw, ple_nk, ple_nq, ple_nc)
                del ple_e, w_ple_bf16, ple_cw, ple_nk, ple_nq, ple_nc

            # ---- Attention / GDN Hyper-Connection Mix ----
            ahc = P + "attn_hyper_connection."
            a_wd = reader.read_tensor(ahc + "input_mix_weight_down.weight", dev, torch.float32)
            a_wi = reader.read_tensor(ahc + "block_inject_weight.weight", dev, torch.float32)
            a_wu = reader.read_tensor(ahc + "input_mix_weight_up.weight", dev, torch.float32)
            a_hn = reader.read_tensor(ahc + "hc_norm.weight", dev, torch.float32)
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
                w_qkv = reader.read_tensor(gp + "in_proj_qkv.weight", dev, torch.float32)
                w_z = reader.read_tensor(gp + "in_proj_z.weight", dev, torch.float32)
                w_b = reader.read_tensor(gp + "in_proj_b.weight", dev, torch.float32)
                w_a = reader.read_tensor(gp + "in_proj_a.weight", dev, torch.float32)
                w_gdn_in = torch.cat([w_qkv, w_z, w_b, w_a], dim=0)
                del w_qkv, w_z, w_b, w_a
                w_gdn_out = reader.read_tensor(gp + "out_proj.weight", dev, torch.float32)
                cw = reader.read_tensor(gp + "conv1d.weight", dev, torch.float32)
                A_log = reader.read_tensor(gp + "A_log", dev, torch.float32)
                dt_bias = reader.read_tensor(gp + "dt_bias", dev, torch.float32)
                gnorm = reader.read_tensor(gp + "norm.weight", dev, torch.float32)

                gin_bf16, gout_bf16 = w_gdn_in.to(torch.bfloat16), w_gdn_out.to(torch.bfloat16)
                gin_q8, gout_q8 = sq.fake_quant(w_gdn_in, "q8g64"), sq.fake_quant(w_gdn_out, "q8g64")
                del w_gdn_in, w_gdn_out

                for b0 in range(0, n_seqs_actual, cal_mb):
                    b1 = min(b0 + cal_mb, n_seqs_actual)
                    xb = cal_states_cpu[b0:b1].to(dev)
                    ub, win_b = sg.hc_mix_down_up_batched(xb, *ahcd_bf16, ahcu_bf16, a_hn, inject=True)
                    ym = sg.gdn_forward_batched(ub, gin_bf16, gout_bf16, cw, A_log, dt_bias, gnorm)
                    cal_states_cpu[b0:b1] = (xb.float() + win_b.unsqueeze(-1) * ym.float().unsqueeze(2)).to(torch.bfloat16).cpu()
                    del xb, ub, win_b, ym

                for name in state_names:
                    hd = ahcd_bf16 if name == "BF16" else ahcd_q8
                    hu = ahcu_bf16 if name == "BF16" else ahcu_q8
                    gi = gin_bf16 if name == "BF16" else gin_q8
                    go = gout_bf16 if name == "BF16" else gout_q8
                    u_e, win_e = sq.hc_mix_down_up(states[name], *hd, hu, a_hn, inject=True)
                    ym = sq.gdn_forward(u_e, gi, go, cw, A_log, dt_bias, gnorm)
                    states[name] = (states[name].float() + win_e.unsqueeze(-1) * ym.float().unsqueeze(1)).to(torch.bfloat16)
                    del u_e, win_e, ym
                del gin_bf16, gout_bf16, gin_q8, gout_q8, cw, A_log, dt_bias, gnorm
            else:
                ap = P + "self_attn."
                wq = reader.read_tensor(ap + "q_proj.weight", dev, torch.float32)
                wk = reader.read_tensor(ap + "k_proj.weight", dev, torch.float32)
                wv = reader.read_tensor(ap + "v_proj.weight", dev, torch.float32)
                w_qkv = torch.cat([wq, wk, wv], dim=0)
                del wq, wk, wv
                w_ao = reader.read_tensor(ap + "o_proj.weight", dev, torch.float32)
                qn = reader.read_tensor(ap + "q_norm.weight", dev, torch.float32)
                kn = reader.read_tensor(ap + "k_norm.weight", dev, torch.float32)

                qkv_bf16, ao_bf16 = w_qkv.to(torch.bfloat16), w_ao.to(torch.bfloat16)
                qkv_q8, ao_q8 = sq.fake_quant(w_qkv, "q8g64"), sq.fake_quant(w_ao, "q8g64")
                del w_qkv, w_ao

                for b0 in range(0, n_seqs_actual, cal_mb):
                    b1 = min(b0 + cal_mb, n_seqs_actual)
                    xb = cal_states_cpu[b0:b1].to(dev)
                    ub, win_b = sg.hc_mix_down_up_batched(xb, *ahcd_bf16, ahcu_bf16, a_hn, inject=True)
                    ym = sg.full_attn_forward_batched(ub, qkv_bf16, ao_bf16, qn, kn, cos_c, sin_c)
                    cal_states_cpu[b0:b1] = (xb.float() + win_b.unsqueeze(-1) * ym.float().unsqueeze(2)).to(torch.bfloat16).cpu()
                    del xb, ub, win_b, ym

                for name in state_names:
                    hd = ahcd_bf16 if name == "BF16" else ahcd_q8
                    hu = ahcu_bf16 if name == "BF16" else ahcu_q8
                    fq = qkv_bf16 if name == "BF16" else qkv_q8
                    fo = ao_bf16 if name == "BF16" else ao_q8
                    u_e, win_e = sq.hc_mix_down_up(states[name], *hd, hu, a_hn, inject=True)
                    ym = sq.full_attn_forward(u_e, fq, fo, qn, kn, cos_e, sin_e)
                    states[name] = (states[name].float() + win_e.unsqueeze(-1) * ym.float().unsqueeze(1)).to(torch.bfloat16)
                    del u_e, win_e, ym
                del qkv_bf16, ao_bf16, qkv_q8, ao_q8, qn, kn

            del a_hn, ahcd_bf16, ahcu_bf16, ahcd_q8, ahcu_q8

            # ---- MLP Hyper-Connection Mix ----
            mhc = P + "mlp_hyper_connection."
            m_wd = reader.read_tensor(mhc + "input_mix_weight_down.weight", dev, torch.float32)
            m_wi = reader.read_tensor(mhc + "block_inject_weight.weight", dev, torch.float32)
            m_wu = reader.read_tensor(mhc + "input_mix_weight_up.weight", dev, torch.float32)
            m_hn = reader.read_tensor(mhc + "hc_norm.weight", dev, torch.float32)
            m_wdf = m_wd * (1.0 + m_hn.unsqueeze(0))
            m_wif = m_wi * (1.0 + m_hn.unsqueeze(0))
            del m_wd, m_wi

            mhcd_bf16 = (m_wdf.to(torch.bfloat16), m_wif.to(torch.bfloat16))
            mhcu_bf16 = m_wu.to(torch.bfloat16)
            mhcd_q8 = (sq.fake_quant(m_wdf, "q8g64"), sq.fake_quant(m_wif, "q8g64"))
            mhcu_q8 = sq.fake_quant(m_wu, "q8g64")
            del m_wdf, m_wif, m_wu

            u_mlp_cal = torch.empty((T_cal, D_MODEL), device=dev, dtype=torch.bfloat16)
            win_mlp_cal = torch.empty((T_cal, HC_STREAMS), device=dev, dtype=torch.float32)
            H_mlp_cpu = torch.zeros((D_MODEL, D_MODEL), dtype=torch.float64)
            for b0 in range(0, n_seqs_actual, cal_mb):
                b1 = min(b0 + cal_mb, n_seqs_actual)
                xb = cal_states_cpu[b0:b1].to(dev)
                ub, win_b = sg.hc_mix_down_up_batched(xb, *mhcd_bf16, mhcu_bf16, m_hn, inject=True)
                u_flat = ub.reshape(-1, D_MODEL)
                s0, s1 = b0 * seq_len, b1 * seq_len
                u_mlp_cal[s0:s1] = u_flat
                win_mlp_cal[s0:s1] = win_b.reshape(-1, HC_STREAMS)
                uf64 = u_flat.double()
                H_mlp_cpu.add_((uf64.T @ uf64).cpu())
                del xb, ub, win_b, u_flat, uf64

            H_mlp_cpu.div_(float(T_cal))
            act_precomp_mlp = sg.prepare_actorder_chol_cpu(H_mlp_cpu, damp=damp)
            del H_mlp_cpu

            # ---- MoE Router + Shared Expert (sh_gu=bf16, sh_down=bf16) ----
            mp = P + "mlp."
            wg_r = reader.read_tensor(mp + "gate.weight", dev, torch.float32)
            wsg_r = reader.read_tensor(mp + "shared_expert_gate.weight", dev, torch.float32)
            w_router_all = torch.cat([wg_r, wsg_r], dim=0).to(torch.bfloat16)
            del wg_r, wsg_r

            cal_route = sq.moe_route_qwen(u_mlp_cal, w_router_all)
            tidx_flat = cal_route[0].reshape(-1)
            tw_flat = cal_route[1].reshape(-1)
            ord_all = torch.argsort(tidx_flat, stable=True)
            sorted_tok_all = ord_all // TOP_K
            sorted_w_all = tw_flat[ord_all].unsqueeze(-1)
            counts_all = torch.bincount(tidx_flat, minlength=NUM_EXPERTS)
            offsets_all = torch.zeros(NUM_EXPERTS + 1, device=dev, dtype=torch.long)
            torch.cumsum(counts_all, dim=0, out=offsets_all[1:])
            del tidx_flat, tw_flat, ord_all

            w_sh_g = reader.read_tensor(mp + "shared_expert.gate_proj.weight", dev, torch.float32)
            w_sh_u = reader.read_tensor(mp + "shared_expert.up_proj.weight", dev, torch.float32)
            w_sh_gu = torch.cat([w_sh_g, w_sh_u], dim=0).to(torch.bfloat16)
            del w_sh_g, w_sh_u
            w_sh_d = reader.read_tensor(mp + "shared_expert.down_proj.weight", dev, torch.bfloat16)

            sh_gu_c = F.linear(u_mlp_cal, w_sh_gu)
            sh_h_c = F.silu(sh_gu_c[:, :MOE_INTER]) * sh_gu_c[:, MOE_INTER:]
            sh_out_cal = F.linear(sh_h_c, w_sh_d).float() * cal_route[2].unsqueeze(-1)
            del sh_gu_c, sh_h_c

            u_mlp, win_mlp, routes, sh_outs = {}, {}, {}, {}
            for name in state_names:
                hd = mhcd_bf16 if name == "BF16" else mhcd_q8
                hu = mhcu_bf16 if name == "BF16" else mhcu_q8
                u_m, wm = sq.hc_mix_down_up(states[name], *hd, hu, m_hn, inject=True)
                u_mlp[name] = u_m
                win_mlp[name] = wm
                routes[name] = sq.moe_route_qwen(u_m, w_router_all)
                g_s = F.linear(u_m, w_sh_gu)
                h_s = F.silu(g_s[:, :MOE_INTER]) * g_s[:, MOE_INTER:]
                sh_outs[name] = F.linear(h_s, w_sh_d).float() * routes[name][2].unsqueeze(-1)
                del g_s, h_s

            del m_hn, mhcd_bf16, mhcu_bf16, mhcd_q8, mhcu_q8, w_router_all, w_sh_gu, w_sh_d

            # ---- Stream Routed Experts in 64-Expert Chunks & Pack Q5_G64 ----
            gu_name = mp + "experts.gate_up_proj"
            dn_name = mp + "experts.down_proj"
            reader.info(gu_name)
            reader.info(dn_name)

            cal_routed = torch.zeros((T_cal, D_MODEL), device=dev, dtype=torch.float32)
            routed_acc = {name: torch.zeros((T_eval, D_MODEL), device=dev, dtype=torch.float32) for name in state_names}
            slot_buf = torch.zeros((T_eval, TOP_K, D_MODEL), device=dev, dtype=torch.float32)

            shard_path = os.path.join(out_dir, f"layer_{L:02d}.safetensors")
            need_pack = not (resume and os.path.exists(shard_path))
            gu_q_parts, gu_s_parts, gu_m_parts = [], [], []
            dn_q_parts, dn_s_parts, dn_m_parts = [], [], []

            def _load_chunk_cpu(c_start, c_cnt):
                return (
                    reader.read_slice_dim0(gu_name, c_start, c_cnt, cpu, torch.bfloat16),
                    reader.read_slice_dim0(dn_name, c_start, c_cnt, cpu, torch.bfloat16),
                )

            CHUNK = expert_chunk
            next_fut = prefetch_pool.submit(_load_chunk_cpu, 0, min(CHUNK, NUM_EXPERTS))

            for c0 in range(0, NUM_EXPERTS, CHUNK):
                cnt = min(CHUNK, NUM_EXPERTS - c0)
                c1 = c0 + cnt
                gu_cpu, dn_cpu = next_fut.result()
                if c1 < NUM_EXPERTS:
                    next_fut = prefetch_pool.submit(_load_chunk_cpu, c1, min(CHUNK, NUM_EXPERTS - c1))

                gu_bf16 = gu_cpu.to(dev)
                dn_bf16 = dn_cpu.to(dev)
                del gu_cpu, dn_cpu

                H_sum_chunk = torch.zeros((cnt, MOE_INTER, MOE_INTER), device=dev, dtype=torch.float32)
                H_e_chunk = torch.zeros((cnt, MOE_INTER, MOE_INTER), device=dev, dtype=torch.float32)
                hits_chunk = counts_all[c0:c1]

                for le_i in range(cnt):
                    ge = c0 + le_i
                    p0 = int(offsets_all[ge].item())
                    p1 = int(offsets_all[ge + 1].item())
                    c_n = p1 - p0
                    if c_n <= 0:
                        continue
                    xs = u_mlp_cal[sorted_tok_all[p0:p1]]
                    gue = F.linear(xs, gu_bf16[le_i])
                    hs = F.silu(gue[:, :MOE_INTER]) * gue[:, MOE_INTER:]
                    hs_f = hs.float()
                    h_sum = hs_f.T @ hs_f
                    H_sum_chunk[le_i] = h_sum
                    H_e_chunk[le_i] = h_sum / float(c_n)

                    ye = F.linear(hs, dn_bf16[le_i]).float() * sorted_w_all[p0:p1]
                    cal_routed.index_add_(0, sorted_tok_all[p0:p1], ye)
                    del xs, gue, hs, hs_f, h_sum, ye

                tot_hits_chunk = max(int(hits_chunk.sum().item()), 1)
                H_mean_chunk = H_sum_chunk.sum(dim=0) / float(tot_hits_chunk)
                del H_sum_chunk

                dn_precomp_b = sg.prepare_exp_down_actorder_batch(
                    H_e_chunk, hits_chunk, H_mean_chunk, tau=tau, base_damp=damp, dev=dev
                )
                del H_e_chunk, H_mean_chunk

                dn_gptq, dn_q, dn_s, dn_m = quant_gptq_exp_down_q5_pack(dn_bf16, dn_precomp_b, G=64, bits=5)
                del dn_precomp_b
                if need_pack:
                    dn_q_parts.append(dn_q)
                    dn_s_parts.append(dn_s)
                    dn_m_parts.append(dn_m)
                del dn_q, dn_s, dn_m

                gu_gptq, gu_q, gu_s, gu_m = quant_gptq_actorder_static_q5_pack(gu_bf16, act_precomp_mlp, G=64, bits=5)
                if need_pack:
                    gu_q_parts.append(gu_q)
                    gu_s_parts.append(gu_s)
                    gu_m_parts.append(gu_m)
                del gu_q, gu_s, gu_m

                q_gu = {
                    "BF16": gu_bf16,
                    "RTN_Q5g64": sq.fake_quant(gu_bf16, "q5g64"),
                    "GPTQ_258k_Q5g64": gu_gptq,
                }
                q_dn = {
                    "BF16": dn_bf16,
                    "RTN_Q5g64": sq.fake_quant(dn_bf16, "q5g64"),
                    "GPTQ_258k_Q5g64": dn_gptq,
                }
                del gu_bf16, dn_bf16, gu_gptq, dn_gptq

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

                    wgu_c = q_gu[name]
                    wdn_c = q_dn[name]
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

                del q_gu, q_dn

            del slot_buf, sorted_tok_all, sorted_w_all, offsets_all

            if need_pack:
                gu_base = f"{lm}layers.{L}.mlp.experts_gate_up"
                dn_base = f"{lm}layers.{L}.mlp.experts_down"
                shard_tensors = {
                    f"{gu_base}.q": torch.cat(gu_q_parts, dim=0),
                    f"{gu_base}.scale": torch.cat(gu_s_parts, dim=0),
                    f"{gu_base}.minv": torch.cat(gu_m_parts, dim=0),
                    f"{dn_base}.q": torch.cat(dn_q_parts, dim=0),
                    f"{dn_base}.scale": torch.cat(dn_s_parts, dim=0),
                    f"{dn_base}.minv": torch.cat(dn_m_parts, dim=0),
                }
                written_b = write_safetensors(shard_path, shard_tensors)
                del shard_tensors
            else:
                written_b = os.path.getsize(shard_path)
            del gu_q_parts, gu_s_parts, gu_m_parts, dn_q_parts, dn_s_parts, dn_m_parts

            # Advance calibration states
            cal_moe = (cal_routed + sh_out_cal).to(torch.bfloat16)
            for b0 in range(0, n_seqs_actual, cal_mb):
                b1 = min(b0 + cal_mb, n_seqs_actual)
                s0, s1 = b0 * seq_len, b1 * seq_len
                xb = cal_states_cpu[b0:b1].to(dev)
                ym = cal_moe[s0:s1].view(b1 - b0, seq_len, 1, D_MODEL).float()
                wb = win_mlp_cal[s0:s1].view(b1 - b0, seq_len, HC_STREAMS, 1)
                cal_states_cpu[b0:b1] = (xb.float() + wb * ym).to(torch.bfloat16).cpu()
                del xb, ym, wb

            for name in state_names:
                y_moe = (routed_acc[name] + sh_outs[name]).to(torch.bfloat16)
                states[name] = (states[name].float() + win_mlp[name].unsqueeze(-1) * y_moe.float().unsqueeze(1)).to(torch.bfloat16)

            hits_sorted = sorted(counts_all.tolist())
            del u_mlp_cal, win_mlp_cal, cal_route, counts_all, sh_out_cal, cal_routed, cal_moe, act_precomp_mlp
            del u_mlp, win_mlp, routes, routed_acc, sh_outs

            peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
            print(
                f"  [Layer {L:2d}/{n_layers-1}] {'Attn' if is_attn else 'GDN '} t={time.time()-tl:4.1f}s ({time.time()-t0:6.1f}s) | "
                f"hits[{hits_sorted[0]}/{hits_sorted[NUM_EXPERTS//2]}/{hits_sorted[-1]}] -> {written_b/(1024**2):.1f}MiB VRAM={peak_gb:.2f}G",
                flush=True,
            )

        # ---- Final Hyper-Connection Mixer + Chunked LM Head Evaluation ----
        del cal_states_cpu
        fhc = lm + "hyper_connection_mixer."
        f_wd = reader.read_tensor(fhc + "input_mix_weight_down.weight", dev, torch.float32)
        f_wu = reader.read_tensor(fhc + "input_mix_weight_up.weight", dev, torch.float32)
        f_hn = reader.read_tensor(fhc + "hc_norm.weight", dev, torch.float32)
        f_wdf = f_wd * (1.0 + f_hn.unsqueeze(0))
        del f_wd
        dummy_inj = torch.zeros((HC_STREAMS, N4), device=dev, dtype=torch.float32)

        lm_w = reader.read_tensor("lm_head.weight", dev, torch.bfloat16)
        f_bf16_u, _ = sq.hc_mix_down_up(states["BF16"], f_wdf.to(torch.bfloat16), dummy_inj, f_wu.to(torch.bfloat16), f_hn, inject=False)

        n_eval = T_eval - 1
        TOK_CHUNK = 256
        bf16_nll_sum = 0.0
        for s0 in range(0, n_eval, TOK_CHUNK):
            s1 = min(s0 + TOK_CHUNK, n_eval)
            lgt = F.linear(f_bf16_u[s0:s1], lm_w).float()
            bf16_nll_sum += F.nll_loss(F.log_softmax(lgt, dim=-1), target_eval[s0:s1], reduction="sum").item()
            del lgt
        bf16_ppl = math.exp(bf16_nll_sum / float(n_eval))

        qlm_q8 = sq.fake_quant_rows(lm_w, "q8g64")
        fhcd_q8 = sq.fake_quant(f_wdf, "q8g64")
        fhcu_q8 = sq.fake_quant(f_wu, "q8g64")

        def eval_u(u_cand):
            kld_parts = []
            nll_sum = 0.0
            t1_hits = 0
            t5_hits = 0
            for s0 in range(0, n_eval, TOK_CHUNK):
                s1 = min(s0 + TOK_CHUNK, n_eval)
                ref_lgt = F.linear(f_bf16_u[s0:s1], lm_w).float()
                ref_lp = F.log_softmax(ref_lgt, dim=-1)
                ref_p = ref_lp.exp()
                q_lgt = F.linear(u_cand[s0:s1], qlm_q8).float()
                q_lp = F.log_softmax(q_lgt, dim=-1)
                kld_parts.append((ref_p * (ref_lp - q_lp)).sum(dim=-1))
                nll_sum += F.nll_loss(q_lp, target_eval[s0:s1], reduction="sum").item()
                ref_t1 = ref_lgt.argmax(dim=-1)
                t1_hits += (q_lgt.argmax(dim=-1) == ref_t1).sum().item()
                t5_hits += (q_lgt.topk(5, dim=-1).indices == ref_t1.unsqueeze(-1)).any(dim=-1).sum().item()
                del ref_lgt, ref_lp, ref_p, q_lgt, q_lp
            kld_v = torch.cat(kld_parts, dim=0)
            return (
                kld_v.mean().item(),
                torch.quantile(kld_v, 0.95).item(),
                math.exp(nll_sum / float(n_eval)),
                100.0 * t1_hits / float(n_eval),
                100.0 * t5_hits / float(n_eval),
            )

        disk_gib, act_mb, bare_tps, mtp_tps = recipe_footprint_bf16_safe(lay)
        print(f"\n=== QWEN4-35B-A3B 258K GPTQ Q5_G64 FINAL KLD (T_eval={T_eval}, T_cal={T_cal}, tau={tau}, BF16 PPL={bf16_ppl:.3f}) ===")
        print(f"Layout: {LAYOUT_SPEC}")
        print(f"{'Variant':20s} | {'DiskGiB':7s} | {'ActMB':6s} | {'MeanKLD':9s} | {'p95KLD':9s} | {'PPL':7s} | {'dPPL':7s} | {'Top1%':6s} | {'Top5%':6s}")
        print("-" * 100)
        print(f"{'BF16 Baseline':20s} | {'65.50':7s} | {'---':6s} | {'0.000000':9s} | {'0.000000':9s} | {bf16_ppl:7.3f} | {'+0.000':7s} | {'100.0%':6s} | {'100.0%':6s}")

        eval_rows = []
        for name in state_names[1:]:
            u_fin, _ = sq.hc_mix_down_up(states[name], fhcd_q8, dummy_inj, fhcu_q8, f_hn, inject=False)
            mk, p95k, ppl, t1, t5 = eval_u(u_fin)
            del u_fin
            dp = ppl - bf16_ppl
            print(f"{name:20s} | {disk_gib:7.2f} | {act_mb:6.0f} | {mk:9.6f} | {p95k:9.6f} | {ppl:7.3f} | {dp:+7.3f} | {t1:5.1f}% | {t5:5.1f}%", flush=True)
            eval_rows.append({
                "variant": name,
                "disk_gib": round(disk_gib, 3),
                "act_mb": round(act_mb, 1),
                "bare_tps_est": round(bare_tps, 1),
                "mtp_tps_est": round(mtp_tps, 1),
                "mean_kld": mk,
                "p95_kld": p95k,
                "ppl": ppl,
                "dppl": dp,
                "top1_pct": t1,
                "top5_pct": t5,
            })

        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        elapsed = time.time() - t0
        print(f"\nElapsed: {elapsed:.1f}s | Peak VRAM: {peak_gb:.2f} GiB", flush=True)

    prefetch_pool.shutdown()
    reader.close()

    calib_meta = {
        "method": "ActOrder Static-Groups FP64 GPTQ (q5g64 experts) + Empirical Bayes shrinkage (exp_down)",
        "model": src_dir,
        "layout": LAYOUT_SPEC,
        "calib_pt": calib_pt,
        "n_seqs": n_seqs_actual,
        "seq_len": seq_len,
        "t_cal": T_cal,
        "calib_sha256_16": cal_sha,
        "domains": dom_summary,
        "tau": tau,
        "damp": damp,
        "t_eval": T_eval,
        "bf16_ppl": bf16_ppl,
        "eval_results": eval_rows,
        "peak_vram_gib": peak_gb,
        "elapsed_s": elapsed,
    }
    meta_path = os.path.join(out_dir, "calib_meta.json")
    with open(meta_path, "w") as f:
        json.dump(calib_meta, f, indent=2)
    print(f"Wrote {meta_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/nvme2/Qwen4-35B-A3B")
    ap.add_argument("--out", default="/home/cheblan/models/tmp-qwen4-35b-gptq-q5g64")
    ap.add_argument("--calib-pt", default="/home/cheblan/Desktop/strixite-playground/bf16_eval/calib_256k.pt")
    ap.add_argument("--n-seqs", type=int, default=168)
    ap.add_argument("--cal-mb", type=int, default=4)
    ap.add_argument("--expert-chunk", type=int, default=64)
    ap.add_argument("--tau", type=float, default=384.0)
    ap.add_argument("--damp", type=float, default=0.05)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    build_and_eval(
        src_dir=args.src,
        out_dir=args.out,
        calib_pt=args.calib_pt,
        n_seqs=args.n_seqs,
        cal_mb=args.cal_mb,
        expert_chunk=args.expert_chunk,
        tau=args.tau,
        damp=args.damp,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
