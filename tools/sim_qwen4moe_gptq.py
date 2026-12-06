#!/usr/bin/env python3
"""
Multi-Recipe FP64 ActOrder GPTQ Simulator for Qwen/Qwen4-35B-A3B (qwen4moe)
on AMD gfx1100 (RX 7900 XTX, 24 GB VRAM) using the 258k 8-domain calibration corpus.

Evaluates 12 recipes + BF16 baseline in a SINGLE 40-layer forward pass by reusing
the per-layer FP64 Hessians (H_mlp, H_exp_down with Empirical Bayes shrinkage)
and precomputed ActOrder Cholesky factors across all 6 expert formats:
  q4g128, q4g64, q4g32, q5g128, q5g64, q5g32.

All GPTQ variants use descending diag(H) ActOrder with static_groups=True
(zero g_idx, 100% compatible with formats/q4.hpp & formats/q5.hpp).

Usage:
  LD_PRELOAD=/usr/lib/libjemalloc.so ROCP_TOOLS_LIB="" HSA_TOOLS_LIB="" ROCP_HSA_INTERCEPT=0 \
    python3 -u tools/sim_qwen4moe_gptq.py \
      --model /mnt/nvme2/Qwen4-35B-A3B \
      --calib-pt /home/cheblan/Desktop/strixite-playground/bf16_eval/calib_256k.pt \
      --cal-mb 4 --expert-chunk 64 --tau 384.0 --damp 0.05 \
      --save-json /tmp/qwen4_35b_gptq_sweep.json
"""

import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import argparse
import concurrent.futures
import json
import math
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_qwen4moe_quant as sq
import sim_qwen_calib as sc
import sim_qwen_awq_gptq as sag

NUM_LAYERS = 40
D_MODEL = 2048
HC_STREAMS = 4
N4 = HC_STREAMS * D_MODEL  # 8192
NUM_EXPERTS = 256
TOP_K = 8
MOE_INTER = 512
PLE_LAYER = 1
EOS_ID = 248044

EXPERT_FMTS = ("q4g128", "q4g64", "q4g32", "q5g128", "q5g64", "q5g32")

# (name, mode_tag, layout_spec)
# mode_tag: "bf16" | "rtn" | "gptq"
GPTQ_RECIPES = [
    ("0_RTN_Q5g64_Q8den",      "rtn",  "default=q8g64,exp_gu=q5g64,exp_down=q5g64,embed=bf16"),
    ("1_GPTQ_Q4g128_Q6den",    "gptq", "default=q6g64,exp_gu=q4g128,exp_down=q4g128,hc=q8g64,ple_kv=q8g64,lm_head=q8g64,embed=bf16"),
    ("2_GPTQ_Q4g128_Q8den",    "gptq", "default=q8g64,exp_gu=q4g128,exp_down=q4g128,embed=bf16"),
    ("3_GPTQ_Q4g64_Q8den",     "gptq", "default=q8g64,exp_gu=q4g64,exp_down=q4g64,embed=bf16"),
    ("4_GPTQ_Q4g32_Q8den",     "gptq", "default=q8g64,exp_gu=q4g32,exp_down=q4g32,embed=bf16"),
    ("5_GPTQ_Mix45g128_Q8den", "gptq", "default=q8g64,exp_gu=q4g128,exp_down=q5g128,embed=bf16"),
    ("6_GPTQ_Mix45g64_Q8den",  "gptq", "default=q8g64,exp_gu=q4g64,exp_down=q5g64,embed=bf16"),
    ("7_GPTQ_Q5g128_Q6den",    "gptq", "default=q6g64,exp_gu=q5g128,exp_down=q5g128,sh_gu=q8g64,sh_down=q8g64,attn_o=q8g64,ple_kv=q8g64,hc=q8g64,lm_head=q8g64,embed=bf16"),
    ("8_GPTQ_Q5g128_Q8den",    "gptq", "default=q8g64,exp_gu=q5g128,exp_down=q5g128,embed=bf16"),
    ("9_GPTQ_Q5g64_Q6den",     "gptq", "default=q6g64,exp_gu=q5g64,exp_down=q5g64,sh_gu=q8g64,sh_down=q8g64,attn_o=q8g64,ple_kv=q8g64,hc=q8g64,lm_head=q8g64,embed=bf16"),
    ("10_GPTQ_Q5g64_Q8den",    "gptq", "default=q8g64,exp_gu=q5g64,exp_down=q5g64,embed=bf16"),
    ("11_GPTQ_Q5g32_Q8den",    "gptq", "default=q8g64,exp_gu=q5g32,exp_down=q5g32,embed=bf16"),
]


# ---------------------------------------------------------------------------
# 1. Batched Qwen4-35B-A3B Forward Helpers (for calibration pass)
# ---------------------------------------------------------------------------

def hc_mix_down_up_batched(X, w_down_f, w_inj_f, w_up, hc_norm, inject=True, eps=1e-6):
    """Exact batched HC mix on X [B, T, 4, 2048]."""
    B, T, H, d = X.shape
    u_flat, w_in_flat = sq.hc_mix_down_up(
        X.reshape(B * T, H, d), w_down_f, w_inj_f, w_up, hc_norm, inject=inject, eps=eps
    )
    u = u_flat.view(B, T, d)
    w_in = w_in_flat.view(B, T, H) if w_in_flat is not None else None
    return u, w_in


def gdn_forward_batched(x_u, w_in, w_out, conv_w, A_log, dt_bias, gdn_norm, return_o_gated=False):
    """Exact batched GDN mixer on x_u [B, T, 2048] for Qwen4-35B-A3B."""
    B, T, _ = x_u.shape
    proj = F.linear(x_u, w_in)  # [B, T, 12352]
    raw_qkv = proj[:, :, :8192]
    z = proj[:, :, 8192:12288].view(B, T, 32, 128)
    b = proj[:, :, 12288:12320].float()
    a = proj[:, :, 12320:12352].float()

    # Causal depthwise conv1d(K=4) + silu
    zt = raw_qkv.transpose(1, 2).float()  # [B, 8192, T]
    cv = F.conv1d(F.pad(zt, (3, 0)), conv_w.squeeze(1).unsqueeze(1).float(), groups=8192)
    qkv = F.silu(cv.transpose(1, 2))  # [B, T, 8192]

    q = qkv[:, :, :2048].view(B, T, 16, 128).float()
    k = qkv[:, :, 2048:4096].view(B, T, 16, 128).float()
    v = qkv[:, :, 4096:8192].view(B, T, 32, 128).float()

    q = F.normalize(q, p=2, dim=-1, eps=1e-6) * (128.0 ** -0.5)
    k = F.normalize(k, p=2, dim=-1, eps=1e-6)
    q = q.repeat_interleave(2, dim=2)
    k = k.repeat_interleave(2, dim=2)

    beta = torch.sigmoid(b)
    g = -torch.exp(A_log.float()) * F.softplus(a + dt_bias.float())

    o_list = [sq.chunked_delta_rule_gdn(q[bi], k[bi], v[bi], beta[bi], g[bi], chunk_size=64) for bi in range(B)]
    o = torch.stack(o_list, dim=0)  # [B, T, 32, 128]
    o_norm = sq.rmsnorm_raw(o.to(x_u.dtype), gdn_norm, 1e-6)
    o_gated = (o_norm.float() * torch.sigmoid(z.float())).to(x_u.dtype).reshape(B, T, 4096)
    y = F.linear(o_gated, w_out)
    return (y, o_gated) if return_o_gated else y


def full_attn_forward_batched(x_u, w_qkv, w_o, q_norm, k_norm, cos, sin, return_out=False):
    """Exact batched GQA full attention on x_u [B, T, 2048] for Qwen4-35B-A3B."""
    B, T, _ = x_u.shape
    qkv = F.linear(x_u, w_qkv)  # [B, T, 9216]
    q_gate = qkv[:, :, :8192].view(B, T, 16, 512)
    q, gate = q_gate[:, :, :, :256], q_gate[:, :, :, 256:]
    k = qkv[:, :, 8192:8704].view(B, T, 2, 256)
    v = qkv[:, :, 8704:9216].view(B, T, 2, 256)

    q = sq.rmsnorm_zc(q, q_norm, 1e-6).transpose(1, 2)  # [B, 16, T, 256]
    k = sq.rmsnorm_zc(k, k_norm, 1e-6).transpose(1, 2)  # [B, 2, T, 256]
    v = v.transpose(1, 2)                              # [B, 2, T, 256]

    q = sq.rope_rotate_half(q, cos, sin)
    k = sq.rope_rotate_half(k, cos, sin)
    k = k.repeat_interleave(8, dim=1)
    v = v.repeat_interleave(8, dim=1)

    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=256.0 ** -0.5)
    attn = attn.transpose(1, 2)  # [B, T, 16, 256]
    out = (attn.float() * torch.sigmoid(gate.float())).to(x_u.dtype).reshape(B, T, 4096)
    y = F.linear(out, w_o)
    return (y, out) if return_out else y


# ---------------------------------------------------------------------------
# 2. Reusable Precomputed ActOrder Static-Group GPTQ (Q4 & Q5)
# ---------------------------------------------------------------------------

def prepare_actorder_chol_cpu(H_cpu_f64: torch.Tensor, damp: float = 0.05):
    """Computes descending diagonal permutation + permuted Cholesky inverse U_p."""
    perm = torch.argsort(torch.diag(H_cpu_f64), descending=True)
    invperm = torch.argsort(perm)
    H_p = H_cpu_f64.index_select(0, perm).index_select(1, perm)
    U_p = sc.compute_hinv_chol_cpu(H_p, damp=damp)
    return U_p, perm, invperm


def quant_gptq_actorder_static(
    w_2d_or_3d: torch.Tensor,
    precomp,
    fmt: str,
    row_subbatch: int = 32768,
) -> torch.Tensor:
    """
    GPTQ with descending Hessian diagonal column ordering (ActOrder) and strictly
    static_groups=True (zero g_idx, 100% compatible with formats/q4.hpp & q5.hpp).
    """
    orig_shape = w_2d_or_3d.shape
    K = orig_shape[-1]
    bits = int(fmt[1])
    G = int(fmt[3:])
    if K % G != 0:
        G = math.gcd(K, G)
    levels = float((1 << bits) - 1)
    dev = w_2d_or_3d.device

    U_p_cpu, perm_cpu, invperm_cpu = precomp
    U_p = U_p_cpu.to(dev)
    perm = perm_cpu.to(dev)
    invperm = invperm_cpu.to(dev)

    W_flat = w_2d_or_3d.reshape(-1, K)
    R = W_flat.shape[0]
    Q_out = torch.empty((R, K), device=dev, dtype=torch.bfloat16)
    n_g = K // G

    for r0 in range(0, R, row_subbatch):
        r1 = min(r0 + row_subbatch, R)
        W_sub = W_flat[r0:r1].float()
        s_grp, m_grp, safe_s_grp = sag._rtn_minmax_params(W_sub.view(r1 - r0, n_g, G), levels)
        s_p = s_grp.repeat_interleave(G, dim=1)[:, perm]
        m_p = m_grp.repeat_interleave(G, dim=1)[:, perm]
        safe_sp = safe_s_grp.repeat_interleave(G, dim=1)[:, perm]

        W_p = W_sub[:, perm].clone()
        Q_p = torch.empty_like(W_p)

        for b0 in range(0, K, G):
            b1 = b0 + G
            W_blk = W_p[:, b0:b1].clone()
            s_blk = s_p[:, b0:b1]
            m_blk = m_p[:, b0:b1]
            safe_s_blk = safe_sp[:, b0:b1]
            Err_blk = torch.zeros_like(W_blk)
            Q_blk = torch.empty_like(W_blk)
            U_blk = U_p[b0:b1, b0:b1]

            for j in range(G):
                wj = W_blk[:, j]
                sj = s_blk[:, j]
                mj = m_blk[:, j]
                code = ((wj - mj) / safe_s_blk[:, j]).round().clamp(0.0, levels)
                code = torch.where(sj > 0.0, code, torch.zeros_like(code))
                qj = code * sj + mj
                Q_blk[:, j] = qj
                err = (wj - qj) / U_blk[j, j]
                Err_blk[:, j] = err
                if j + 1 < G:
                    W_blk[:, j + 1 :] -= err.unsqueeze(1) * U_blk[j, j + 1 :].unsqueeze(0)

            Q_p[:, b0:b1] = Q_blk
            if b1 < K:
                W_p[:, b1:] -= Err_blk @ U_p[b0:b1, b1:]

        Q_out[r0:r1] = Q_p[:, invperm].to(torch.bfloat16)
        del W_sub, s_grp, m_grp, safe_s_grp, s_p, m_p, safe_sp, W_p, Q_p

    return Q_out.reshape(orig_shape)


def prepare_exp_down_actorder_batch(
    H_e_chunk: torch.Tensor,    # [cnt, 512, 512]
    hits_chunk: torch.Tensor,   # [cnt]
    H_mean: torch.Tensor,       # [512, 512]
    tau: float = 384.0,
    base_damp: float = 0.05,
    dev: torch.device = torch.device("cuda:0"),
):
    """Computes Empirical Bayes shrinkage H_reg and ActOrder Cholesky ONCE per chunk."""
    H_e_cpu = H_e_chunk.double().cpu()
    H_m_cpu = H_mean.double().cpu()
    hits_list = hits_chunk.tolist()

    U_list, perm_list, invperm_list = [], [], []
    for k_i, h_cnt in enumerate(hits_list):
        h_f = float(h_cnt)
        if h_f > 0.0:
            H_reg = (h_f * H_e_cpu[k_i] + tau * H_m_cpu) / (h_f + tau)
        else:
            H_reg = H_m_cpu.clone()
        U_p, perm_k, invperm_k = prepare_actorder_chol_cpu(H_reg, damp=base_damp)
        U_list.append(U_p)
        perm_list.append(perm_k)
        invperm_list.append(invperm_k)

    U_b = torch.stack(U_list, dim=0).to(dev)         # [cnt, 512, 512]
    perm_b = torch.stack(perm_list, dim=0).to(dev)   # [cnt, 512]
    invperm_b = torch.stack(invperm_list, dim=0).to(dev)
    return U_b, perm_b, invperm_b


def quant_gptq_exp_down_from_precomp(
    W_dn: torch.Tensor,        # [cnt, 2048, 512]
    precomp_b,
    fmt: str,
) -> torch.Tensor:
    """Runs batched ActOrder static-groups GPTQ on exp_down using precomputed Cholesky."""
    cnt, N, K = W_dn.shape
    bits = int(fmt[1])
    G = int(fmt[3:])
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
    Q_p = torch.empty_like(W_p)

    for b0 in range(0, K, G):
        b1 = b0 + G
        W_blk = W_p[:, :, b0:b1].clone()
        s_blk = s_p[:, :, b0:b1]
        m_blk = m_p[:, :, b0:b1]
        safe_s_blk = safe_sp[:, :, b0:b1]
        Err_blk = torch.zeros_like(W_blk)
        Q_blk = torch.empty_like(W_blk)
        U_blk = U_b[:, b0:b1, b0:b1]

        for j in range(G):
            wj = W_blk[:, :, j]
            sj = s_blk[:, :, j]
            mj = m_blk[:, :, j]
            code = ((wj - mj) / safe_s_blk[:, :, j]).round().clamp(0.0, levels)
            code = torch.where(sj > 0.0, code, torch.zeros_like(code))
            qj = code * sj + mj
            Q_blk[:, :, j] = qj
            err = (wj - qj) / U_blk[:, j, j].unsqueeze(1)
            Err_blk[:, :, j] = err
            if j + 1 < G:
                W_blk[:, :, j + 1 :] -= err.unsqueeze(2) * U_blk[:, j, j + 1 :].unsqueeze(1)

        Q_p[:, :, b0:b1] = Q_blk
        if b1 < K:
            W_p[:, :, b1:] -= torch.bmm(Err_blk, U_b[:, b0:b1, b1:])

    return torch.gather(Q_p, 2, invperm_b).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# 3. Startup Self-Test (Batched Forward + ActOrder Q4/Q5 Static-Group Check)
# ---------------------------------------------------------------------------

def run_startup_selftest(dev: torch.device):
    with torch.no_grad():
        B, T = 2, 128
        # HC mix test
        X = torch.randn(B, T, 4, D_MODEL, device=dev, dtype=torch.bfloat16) * 0.2
        wd = torch.randn(4, N4, device=dev, dtype=torch.float32) * 0.02
        wi = torch.randn(4, N4, device=dev, dtype=torch.float32) * 0.02
        wu = torch.randn(256, N4, device=dev, dtype=torch.float32) * 0.02
        hn = torch.randn(N4, device=dev, dtype=torch.float32) * 0.05
        # Use [256, N4] matching config? Actually hc_down is [256, N4], hc_inj is [4, N4], hc_up is [N4, 256]?
        # Wait: in config, wd is [256, 8192], wi is [4, 8192], wu is [8192, 256]
        wd = torch.randn(256, N4, device=dev, dtype=torch.float32) * 0.02
        wu = torch.randn(N4, 256, device=dev, dtype=torch.float32) * 0.02
        ub, wb = hc_mix_down_up_batched(X, wd, wi, wu, hn, inject=True)
        u0, w0 = sq.hc_mix_down_up(X[0], wd, wi, wu, hn, inject=True)
        assert (ub[0] - u0).abs().max().item() < 1e-2, f"hc_mix_down_up_batched mismatch: {(ub[0]-u0).abs().max().item()}"
        assert (wb[0] - w0).abs().max().item() < 1e-4, "hc_mix_down_up_batched win mismatch"

        # GDN test
        xu = torch.randn(B, T, D_MODEL, device=dev, dtype=torch.bfloat16) * 0.2
        win = torch.randn(12352, D_MODEL, device=dev, dtype=torch.bfloat16) * 0.02
        wout = torch.randn(D_MODEL, 4096, device=dev, dtype=torch.bfloat16) * 0.02
        cw = torch.randn(8192, 1, 4, device=dev, dtype=torch.float32) * 0.05
        A_log = torch.randn(32, device=dev, dtype=torch.float32) * 0.1
        dt_bias = torch.randn(32, device=dev, dtype=torch.float32) * 0.1
        gnorm = torch.ones(128, device=dev, dtype=torch.float32)
        yb = gdn_forward_batched(xu, win, wout, cw, A_log, dt_bias, gnorm)
        y0 = sq.gdn_forward(xu[0], win, wout, cw, A_log, dt_bias, gnorm)
        assert (yb[0] - y0).abs().max().item() < 2e-2, f"gdn_forward_batched mismatch: {(yb[0]-y0).abs().max().item()}"

        # Full attn test
        wqkv = torch.randn(9216, D_MODEL, device=dev, dtype=torch.bfloat16) * 0.02
        wao = torch.randn(D_MODEL, 4096, device=dev, dtype=torch.bfloat16) * 0.02
        qn = torch.zeros(256, device=dev, dtype=torch.float32)
        kn = torch.zeros(256, device=dev, dtype=torch.float32)
        cos, sin = sq.build_qwen_rope(T, dev, torch.bfloat16)
        ab = full_attn_forward_batched(xu, wqkv, wao, qn, kn, cos, sin)
        a0 = sq.full_attn_forward(xu[0], wqkv, wao, qn, kn, cos, sin)
        assert (ab[0] - a0).abs().max().item() < 2e-2, f"full_attn_forward_batched mismatch: {(ab[0]-a0).abs().max().item()}"

        # GPTQ Q4/Q5 static_groups sanity
        X_cal = torch.randn(512, 512, device=dev, dtype=torch.float32)
        H_cpu = (X_cal.T @ X_cal).double().cpu() / 512.0
        pre = prepare_actorder_chol_cpu(H_cpu, damp=0.05)
        W_t = torch.randn(64, 512, device=dev, dtype=torch.bfloat16) * 0.05
        for fmt in ("q4g128", "q5g64"):
            Q_t = quant_gptq_actorder_static(W_t, pre, fmt=fmt)
            assert torch.isfinite(Q_t).all(), f"Non-finite output in {fmt}"

    torch.cuda.empty_cache()
    print("[PASS] Startup self-test: batched HC/GDN/Attn + ActOrder Q4/Q5 GPTQ OK", flush=True)


# ---------------------------------------------------------------------------
# 4. Main Single-Pass 12-Recipe GPTQ Sweep
# ---------------------------------------------------------------------------

def run_sweep(
    model_dir: str,
    calib_pt: str,
    n_seqs: int,
    cal_mb: int,
    expert_chunk: int,
    tau: float,
    damp: float,
    save_json: str,
):
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.83, dev)
    torch.cuda.reset_peak_memory_stats(dev)

    run_startup_selftest(dev)

    # Load calibration corpus (evenly stratified across full 258k if n_seqs < full_n)
    cal_data = torch.load(calib_pt, map_location="cpu", weights_only=True)
    full_ids = cal_data["ids"]
    full_n = full_ids.shape[0]
    if n_seqs < full_n:
        idx = torch.linspace(0, full_n - 1, n_seqs).round().long()
        ids_cal_2d = full_ids[idx]
    else:
        ids_cal_2d = full_ids[:n_seqs]
    n_seqs_actual, seq_len = ids_cal_2d.shape
    T_cal = n_seqs_actual * seq_len
    cal_sha = cal_data.get("sha", "unknown")
    dom_summary = cal_data.get("domains", {})
    print(f"Loaded corpus {calib_pt}: {n_seqs_actual}x{seq_len}={T_cal} tokens (sha={cal_sha})", flush=True)

    # Tokenize held-out CALIB_DOC
    tok_path = os.path.join(model_dir, "tokenizer-compat", "tokenizer.json")
    if not os.path.exists(tok_path):
        tok_path = os.path.join(model_dir, "tokenizer.json")
    tok = sq.QwenTokenizer(tok_path)
    eval_ids = tok.encode(sq.CALIB_DOC)
    T_eval = len(eval_ids)
    eval_ids_cpu = torch.tensor(eval_ids, dtype=torch.long)
    target_eval = torch.tensor(eval_ids[1:], device=dev, dtype=torch.long)

    cos_c, sin_c = sq.build_qwen_rope(seq_len, dev, torch.bfloat16)
    cos_e, sin_e = sq.build_qwen_rope(T_eval, dev, torch.bfloat16)

    reader = sq.SafetensorsReader(model_dir)
    lm = "model.language_model."
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg_root = json.load(f)
    tc = cfg_root.get("text_config", cfg_root)
    n_layers = tc["num_hidden_layers"]
    layer_types = tc.get("layer_types")

    active_specs = [("BF16", None, "bf16")] + [
        (name, sq.parse_layout(spec), mode_tag) for name, mode_tag, spec in GPTQ_RECIPES
    ]
    state_names = [n for n, _, _ in active_specs]

    cpu = torch.device("cpu")
    t0 = time.time()
    prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    print(f"\n==========================================================================================")
    print(f"Qwen4-35B-A3B GPTQ Sweep | layers={n_layers} | T_cal={T_cal} | T_eval={T_eval} | recipes={len(GPTQ_RECIPES)}")
    print(f"==========================================================================================", flush=True)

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

            # ---- Optional PLE Injection (Layer 1) ----
            if (P + "ple.key_proj.weight") in reader.wm:
                ple_p = P + "ple."
                mult = reader.read_tensor(ple_p + "ple_embedding.layer_multipliers", cpu).tolist()
                vsz = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_vocab_sizes", cpu).tolist()
                offs = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_offsets", cpu).tolist()

                ur_e, mi_e = sq.ple_ngram_ids_py(mult, vsz, offs, eval_ids, eos=EOS_ID)
                ple_e = reader.gather_ple_rows(ple_p, ur_e, dev)[torch.tensor(mi_e, device=dev, dtype=torch.long)].reshape(T_eval, D_MODEL)

                w_kp = reader.read_tensor(ple_p + "key_proj.weight", dev, torch.float32)
                w_vp = reader.read_tensor(ple_p + "value_proj.weight", dev, torch.float32)
                w_ple = torch.cat([w_kp, w_vp], dim=0)
                del w_kp, w_vp
                ple_cw = reader.read_tensor(ple_p + "conv1d.weight", dev, torch.float32)
                ple_nk = reader.read_tensor(ple_p + "norm_key.weight", dev, torch.float32)
                ple_nq = reader.read_tensor(ple_p + "norm_query.weight", dev, torch.float32)
                ple_nc = reader.read_tensor(ple_p + "norm_conv.weight", dev, torch.float32)

                fmts_ple = set((lay["ple_kv"] if lay else "bf16") for _, lay, _ in active_specs)
                b_ple = {f: sq.fake_quant(w_ple, f) for f in fmts_ple}
                del w_ple

                for b_idx in range(n_seqs_actual):
                    seq_b = ids_cal_2d[b_idx].tolist()
                    ur_c, mi_c = sq.ple_ngram_ids_py(mult, vsz, offs, seq_b, eos=EOS_ID)
                    ple_c = reader.gather_ple_rows(ple_p, ur_c, dev)[torch.tensor(mi_c, device=dev, dtype=torch.long)].reshape(seq_len, D_MODEL)
                    xc_b = cal_states_cpu[b_idx].to(dev)
                    cal_states_cpu[b_idx] = sq.ple_forward(xc_b, ple_c, b_ple["bf16"], ple_cw, ple_nk, ple_nq, ple_nc).cpu()
                    del ple_c, xc_b

                for name, lay, _ in active_specs:
                    f = lay["ple_kv"] if lay else "bf16"
                    states[name] = sq.ple_forward(states[name], ple_e, b_ple[f], ple_cw, ple_nk, ple_nq, ple_nc)
                del ple_e, b_ple, ple_cw, ple_nk, ple_nq, ple_nc

            # ---- Attention / GDN Hyper-Connection Mix ----
            ahc = P + "attn_hyper_connection."
            a_wd = reader.read_tensor(ahc + "input_mix_weight_down.weight", dev, torch.float32)
            a_wi = reader.read_tensor(ahc + "block_inject_weight.weight", dev, torch.float32)
            a_wu = reader.read_tensor(ahc + "input_mix_weight_up.weight", dev, torch.float32)
            a_hn = reader.read_tensor(ahc + "hc_norm.weight", dev, torch.float32)
            a_wdf = a_wd * (1.0 + a_hn.unsqueeze(0))
            a_wif = a_wi * (1.0 + a_hn.unsqueeze(0))
            del a_wd, a_wi

            fmts_hc = set((lay["hc"] if lay else "bf16") for _, lay, _ in active_specs)
            b_ahcd = {f: (sq.fake_quant(a_wdf, f), sq.fake_quant(a_wif, f)) for f in fmts_hc}
            b_ahcu = {f: sq.fake_quant(a_wu, f) for f in fmts_hc}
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

                fg_in = set((lay["gdn_in"] if lay else "bf16") for _, lay, _ in active_specs)
                fg_out = set((lay["gdn_out"] if lay else "bf16") for _, lay, _ in active_specs)
                b_gin = {f: sq.fake_quant(w_gdn_in, f) for f in fg_in}
                b_gout = {f: sq.fake_quant(w_gdn_out, f) for f in fg_out}
                del w_gdn_in, w_gdn_out

                for b0 in range(0, n_seqs_actual, cal_mb):
                    b1 = min(b0 + cal_mb, n_seqs_actual)
                    xb = cal_states_cpu[b0:b1].to(dev)
                    ub, win_b = hc_mix_down_up_batched(xb, *b_ahcd["bf16"], b_ahcu["bf16"], a_hn, inject=True)
                    ym = gdn_forward_batched(ub, b_gin["bf16"], b_gout["bf16"], cw, A_log, dt_bias, gnorm)
                    cal_states_cpu[b0:b1] = (xb.float() + win_b.unsqueeze(-1) * ym.float().unsqueeze(2)).to(torch.bfloat16).cpu()
                    del xb, ub, win_b, ym

                for name, lay, _ in active_specs:
                    fh = lay["hc"] if lay else "bf16"
                    fi = lay["gdn_in"] if lay else "bf16"
                    fo = lay["gdn_out"] if lay else "bf16"
                    u_e, win_e = sq.hc_mix_down_up(states[name], *b_ahcd[fh], b_ahcu[fh], a_hn, inject=True)
                    ym = sq.gdn_forward(u_e, b_gin[fi], b_gout[fo], cw, A_log, dt_bias, gnorm)
                    states[name] = (states[name].float() + win_e.unsqueeze(-1) * ym.float().unsqueeze(1)).to(torch.bfloat16)
                    del u_e, win_e, ym
                del b_gin, b_gout, cw, A_log, dt_bias, gnorm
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

                fqkv = set((lay["attn_qkv"] if lay else "bf16") for _, lay, _ in active_specs)
                fao = set((lay["attn_o"] if lay else "bf16") for _, lay, _ in active_specs)
                b_qkv = {f: sq.fake_quant(w_qkv, f) for f in fqkv}
                b_ao = {f: sq.fake_quant(w_ao, f) for f in fao}
                del w_qkv, w_ao

                for b0 in range(0, n_seqs_actual, cal_mb):
                    b1 = min(b0 + cal_mb, n_seqs_actual)
                    xb = cal_states_cpu[b0:b1].to(dev)
                    ub, win_b = hc_mix_down_up_batched(xb, *b_ahcd["bf16"], b_ahcu["bf16"], a_hn, inject=True)
                    ym = full_attn_forward_batched(ub, b_qkv["bf16"], b_ao["bf16"], qn, kn, cos_c, sin_c)
                    cal_states_cpu[b0:b1] = (xb.float() + win_b.unsqueeze(-1) * ym.float().unsqueeze(2)).to(torch.bfloat16).cpu()
                    del xb, ub, win_b, ym

                for name, lay, _ in active_specs:
                    fh = lay["hc"] if lay else "bf16"
                    fq = lay["attn_qkv"] if lay else "bf16"
                    fo = lay["attn_o"] if lay else "bf16"
                    u_e, win_e = sq.hc_mix_down_up(states[name], *b_ahcd[fh], b_ahcu[fh], a_hn, inject=True)
                    ym = sq.full_attn_forward(u_e, b_qkv[fq], b_ao[fo], qn, kn, cos_e, sin_e)
                    states[name] = (states[name].float() + win_e.unsqueeze(-1) * ym.float().unsqueeze(1)).to(torch.bfloat16)
                    del u_e, win_e, ym
                del b_qkv, b_ao, qn, kn

            del a_hn, b_ahcd, b_ahcu

            # ---- MLP Hyper-Connection Mix ----
            mhc = P + "mlp_hyper_connection."
            m_wd = reader.read_tensor(mhc + "input_mix_weight_down.weight", dev, torch.float32)
            m_wi = reader.read_tensor(mhc + "block_inject_weight.weight", dev, torch.float32)
            m_wu = reader.read_tensor(mhc + "input_mix_weight_up.weight", dev, torch.float32)
            m_hn = reader.read_tensor(mhc + "hc_norm.weight", dev, torch.float32)
            m_wdf = m_wd * (1.0 + m_hn.unsqueeze(0))
            m_wif = m_wi * (1.0 + m_hn.unsqueeze(0))
            del m_wd, m_wi

            fmts_mhc = set((lay["hc"] if lay else "bf16") for _, lay, _ in active_specs)
            b_mhcd = {f: (sq.fake_quant(m_wdf, f), sq.fake_quant(m_wif, f)) for f in fmts_mhc}
            b_mhcu = {f: sq.fake_quant(m_wu, f) for f in fmts_mhc}
            del m_wdf, m_wif, m_wu

            u_mlp_cal = torch.empty((T_cal, D_MODEL), device=dev, dtype=torch.bfloat16)
            win_mlp_cal = torch.empty((T_cal, HC_STREAMS), device=dev, dtype=torch.float32)
            H_mlp_cpu = torch.zeros((D_MODEL, D_MODEL), dtype=torch.float64)
            for b0 in range(0, n_seqs_actual, cal_mb):
                b1 = min(b0 + cal_mb, n_seqs_actual)
                xb = cal_states_cpu[b0:b1].to(dev)
                ub, win_b = hc_mix_down_up_batched(xb, *b_mhcd["bf16"], b_mhcu["bf16"], m_hn, inject=True)
                u_flat = ub.reshape(-1, D_MODEL)
                s0, s1 = b0 * seq_len, b1 * seq_len
                u_mlp_cal[s0:s1] = u_flat
                win_mlp_cal[s0:s1] = win_b.reshape(-1, HC_STREAMS)
                uf64 = u_flat.double()
                H_mlp_cpu.add_((uf64.T @ uf64).cpu())
                del xb, ub, win_b, u_flat, uf64

            H_mlp_cpu.div_(float(T_cal))
            act_precomp_mlp = prepare_actorder_chol_cpu(H_mlp_cpu, damp=damp)
            del H_mlp_cpu

            # ---- MoE Router + Shared Expert ----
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
            w_sh_gu = torch.cat([w_sh_g, w_sh_u], dim=0)
            del w_sh_g, w_sh_u
            w_sh_d = reader.read_tensor(mp + "shared_expert.down_proj.weight", dev, torch.float32)

            f_shgu = set((lay["sh_gu"] if lay else "bf16") for _, lay, _ in active_specs)
            f_shdn = set((lay["sh_down"] if lay else "bf16") for _, lay, _ in active_specs)
            b_shgu = {f: sq.fake_quant(w_sh_gu, f) for f in f_shgu}
            b_shdn = {f: sq.fake_quant(w_sh_d, f) for f in f_shdn}
            del w_sh_gu, w_sh_d

            sh_gu_c = F.linear(u_mlp_cal, b_shgu["bf16"])
            sh_h_c = F.silu(sh_gu_c[:, :MOE_INTER]) * sh_gu_c[:, MOE_INTER:]
            sh_out_cal = F.linear(sh_h_c, b_shdn["bf16"]).float() * cal_route[2].unsqueeze(-1)
            del sh_gu_c, sh_h_c

            u_mlp, win_mlp, routes, sh_outs = {}, {}, {}, {}
            for name, lay, _ in active_specs:
                fh = lay["hc"] if lay else "bf16"
                u_m, wm = sq.hc_mix_down_up(states[name], *b_mhcd[fh], b_mhcu[fh], m_hn, inject=True)
                u_mlp[name] = u_m
                win_mlp[name] = wm
                routes[name] = sq.moe_route_qwen(u_m, w_router_all)
                fg = lay["sh_gu"] if lay else "bf16"
                fd = lay["sh_down"] if lay else "bf16"
                g_s = F.linear(u_m, b_shgu[fg])
                h_s = F.silu(g_s[:, :MOE_INTER]) * g_s[:, MOE_INTER:]
                sh_outs[name] = F.linear(h_s, b_shdn[fd]).float() * routes[name][2].unsqueeze(-1)
                del g_s, h_s

            del m_hn, b_mhcd, b_mhcu, w_router_all, b_shgu, b_shdn

            # ---- Stream Routed Experts in 64-Expert Chunks ----
            gu_name = mp + "experts.gate_up_proj"
            dn_name = mp + "experts.down_proj"
            reader.info(gu_name)
            reader.info(dn_name)

            cal_routed = torch.zeros((T_cal, D_MODEL), device=dev, dtype=torch.float32)
            routed_acc = {name: torch.zeros((T_eval, D_MODEL), device=dev, dtype=torch.float32) for name in state_names}
            slot_buf = torch.zeros((T_eval, TOP_K, D_MODEL), device=dev, dtype=torch.float32)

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

                dn_precomp_b = prepare_exp_down_actorder_batch(
                    H_e_chunk, hits_chunk, H_mean_chunk, tau=tau, base_damp=damp, dev=dev
                )
                del H_e_chunk, H_mean_chunk

                q_dn = {
                    ("bf16", "bf16"): dn_bf16,
                    ("rtn", "q5g64"): sq.fake_quant(dn_bf16, "q5g64"),
                }
                for fmt in EXPERT_FMTS:
                    q_dn[("gptq", fmt)] = quant_gptq_exp_down_from_precomp(dn_bf16, dn_precomp_b, fmt=fmt)
                del dn_bf16, dn_precomp_b

                q_gu = {
                    ("bf16", "bf16"): gu_bf16,
                    ("rtn", "q5g64"): sq.fake_quant(gu_bf16, "q5g64"),
                }
                for fmt in EXPERT_FMTS:
                    q_gu[("gptq", fmt)] = quant_gptq_actorder_static(gu_bf16, precomp=act_precomp_mlp, fmt=fmt)
                del gu_bf16

                for name, lay, mtag in active_specs:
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

                    fgu = lay["exp_gu"] if lay else "bf16"
                    fdn = lay["exp_down"] if lay else "bf16"
                    wgu_c = q_gu[(mtag, fgu)]
                    wdn_c = q_dn[(mtag, fdn)]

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

            if L in (0, 1, 3, 10, 20, 30, 39):
                peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
                print(
                    f"  [Layer {L:2d}/{n_layers-1}] {'Attn' if is_attn else 'GDN '} t={time.time()-tl:4.1f}s ({time.time()-t0:6.1f}s) | "
                    f"hits[{hits_sorted[0]}/{hits_sorted[NUM_EXPERTS//2]}/{hits_sorted[-1]}] VRAM={peak_gb:.2f}G",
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

        qlm_cache = {f: sq.fake_quant_rows(lm_w, f) for f in set(lay["lm_head"] for _, lay, _ in active_specs[1:])}
        fhcd_cache = {f: sq.fake_quant(f_wdf, f) for f in set(lay["hc"] for _, lay, _ in active_specs[1:])}
        fhcu_cache = {f: sq.fake_quant(f_wu, f) for f in set(lay["hc"] for _, lay, _ in active_specs[1:])}

        def eval_u(u_cand, qlm_w):
            kld_parts = []
            nll_sum = 0.0
            t1_hits = 0
            t5_hits = 0
            for s0 in range(0, n_eval, TOK_CHUNK):
                s1 = min(s0 + TOK_CHUNK, n_eval)
                ref_lgt = F.linear(f_bf16_u[s0:s1], lm_w).float()
                ref_lp = F.log_softmax(ref_lgt, dim=-1)
                ref_p = ref_lp.exp()
                q_lgt = F.linear(u_cand[s0:s1], qlm_w).float()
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

        print(f"\n=== QWEN4-35B-A3B 258K GPTQ PARETO (T_eval={T_eval}, T_cal={T_cal}, tau={tau}, BF16 PPL={bf16_ppl:.3f}) ===")
        print(f"{'Recipe':25s} | {'DiskGiB':7s} | {'ActMB':6s} | {'MeanKLD':9s} | {'p95KLD':9s} | {'PPL':7s} | {'dPPL':7s} | {'Top1%':6s} | {'Top5%':6s}")
        print("-" * 105)
        print(f"{'BF16 Baseline':25s} | {'65.50':7s} | {'---':6s} | {'0.000000':9s} | {'0.000000':9s} | {bf16_ppl:7.3f} | {'+0.000':7s} | {'100.0%':6s} | {'100.0%':6s}")

        out_rows = []
        for name, lay, mtag in active_specs[1:]:
            disk_gib, act_mb, _, _ = sq.qwen_recipe_footprint(lay)
            u_fin, _ = sq.hc_mix_down_up(
                states[name], fhcd_cache[lay["hc"]], dummy_inj, fhcu_cache[lay["hc"]], f_hn, inject=False
            )
            mk, p95k, ppl, t1, t5 = eval_u(u_fin, qlm_cache[lay["lm_head"]])
            del u_fin
            dp = ppl - bf16_ppl
            print(
                f"{name:25s} | {disk_gib:7.2f} | {act_mb:6.0f} | {mk:9.6f} | {p95k:9.6f} | {ppl:7.3f} | {dp:+7.3f} | {t1:5.1f}% | {t5:5.1f}%",
                flush=True,
            )
            out_rows.append({
                "recipe": name,
                "mode": mtag,
                "layout": lay,
                "disk_gib": round(disk_gib, 3),
                "act_mb": round(act_mb, 1),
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

    res = {
        "model": model_dir,
        "n_seqs": n_seqs_actual,
        "seq_len": seq_len,
        "t_cal": T_cal,
        "calib_sha256_16": cal_sha,
        "domains": dom_summary,
        "t_eval": T_eval,
        "tau": tau,
        "damp": damp,
        "bf16_ppl": bf16_ppl,
        "peak_vram_gib": peak_gb,
        "elapsed_s": elapsed,
        "results": out_rows,
    }
    if save_json:
        os.makedirs(os.path.dirname(os.path.abspath(save_json)), exist_ok=True)
        with open(save_json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved JSON results to {save_json}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/nvme2/Qwen4-35B-A3B")
    ap.add_argument("--calib-pt", default="/home/cheblan/Desktop/strixite-playground/bf16_eval/calib_256k.pt")
    ap.add_argument("--n-seqs", type=int, default=168)
    ap.add_argument("--cal-mb", type=int, default=4)
    ap.add_argument("--expert-chunk", type=int, default=64)
    ap.add_argument("--tau", type=float, default=384.0)
    ap.add_argument("--damp", type=float, default=0.05)
    ap.add_argument("--save-json", default="/tmp/qwen4_35b_gptq_sweep.json")
    args = ap.parse_args()

    run_sweep(
        model_dir=args.model,
        calib_pt=args.calib_pt,
        n_seqs=args.n_seqs,
        cal_mb=args.cal_mb,
        expert_chunk=args.expert_chunk,
        tau=args.tau,
        damp=args.damp,
        save_json=args.save_json,
    )


if __name__ == "__main__":
    main()
