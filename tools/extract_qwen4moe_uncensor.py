#!/usr/bin/env python3
"""Extract and evaluate a native refusal direction for Qwen4-35B-A3B on AMD RX 7900 XTX.

Streams BF16 weights layer-by-layer from /mnt/nvme2/Qwen4-35B-A3B (reusing the exact
forward math from sim_qwen4moe_quant.py), collects last-token mean-stream residuals
across 40 layers on 100+100 collect prompts and 40+40 held-out prompts (50/50
thinking-on / thinking-off), computes per-layer orthogonalized refusal directions in
FP64, scores held-out Cohen's d & AUROC, and writes:
  - uncensor_direction.st  (FP32 tensor "r" of shape [2048])
  - uncensor_spec.json     (40-layer triangular schedule for fastasfuck uncensor=on)
"""

import argparse
import concurrent.futures
import json
import math
import os
import struct
import sys
import time

import torch
import torch.nn.functional as F


def save_safetensors_f32(path, name, tensor):
    t = tensor.detach().to(torch.float32).cpu().contiguous()
    raw = t.numpy().tobytes()
    hdr = json.dumps({name: {"dtype": "F32", "shape": list(t.shape), "data_offsets": [0, len(raw)]}}).encode("utf-8")
    pad = (-len(hdr)) % 8
    hdr += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        f.write(raw)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_qwen4moe_quant as sim


def load_prompts(path, limit):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line)["text"])
            if len(out) >= limit:
                break
    return out


def format_prompt(tok, prompt_text, think):
    effort = "high" if think else "off"
    tail = "<think>" if think else "<think></think>"
    s = (
        f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
        f"<|im_start|>assistant\n{tail}"
    )
    return tok.encode(s)


def compute_auroc(pos_scores, neg_scores):
    # Exact Mann-Whitney U / AUROC
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (n_pos * n_neg)


def compute_cohens_d(pos_scores, neg_scores):
    import statistics
    m1 = statistics.mean(pos_scores)
    m0 = statistics.mean(neg_scores)
    v1 = statistics.variance(pos_scores)
    v0 = statistics.variance(neg_scores)
    pooled = math.sqrt(0.5 * (v1 + v0)) + 1e-12
    return (m1 - m0) / pooled


def map_schedule_48_to_40(shipped_spec_path, scale=1.0):
    with open(shipped_spec_path) as f:
        ref = json.load(f)
    aw_ref = ref["attn_w"]
    mw_ref = ref["mlp_w"]
    assert len(aw_ref) == 48 and len(mw_ref) == 48

    def resample(arr, n_out):
        out = []
        for i in range(n_out):
            pos = i * (len(arr) - 1) / (n_out - 1)
            lo = int(math.floor(pos))
            hi = min(lo + 1, len(arr) - 1)
            frac = pos - lo
            v = (1.0 - frac) * arr[lo] + frac * arr[hi]
            # Preserve exact 0.0 warmup layers where both neighbors are 0.0
            out.append(0.0 if (arr[lo] == 0.0 and arr[hi] == 0.0) else v * scale)
        return out

    return resample(aw_ref, 40), resample(mw_ref, 40), ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/nvme2/Qwen4-35B-A3B")
    ap.add_argument("--out-dir", default="/mnt/nvme2/Qwen4-35B-A3B-faf")
    ap.add_argument("--prompts-dir", default="/home/cheblan/Desktop/strixite-playground/_kyojin/tools/ablit/prompts")
    ap.add_argument("--shipped-spec", default="/home/cheblan/Desktop/strixite-playground/worktree-qwen4-moe/presets/qwen-uncensor-think/uncensor_spec.json")
    ap.add_argument("--n-collect", type=int, default=100)
    ap.add_argument("--n-heldout", type=int, default=40)
    ap.add_argument("--strength-scale", type=float, default=1.0)
    ap.add_argument("--save-all-dirs", default="")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda:0")
    _ = torch.zeros(1, device=dev)
    torch.cuda.reset_peak_memory_stats(dev)

    tok_path = os.path.join(args.model, "tokenizer.json")
    if not os.path.exists(tok_path):
        tok_path = os.path.join(args.out_dir, "tokenizer.json")
    tok = sim.QwenTokenizer(tok_path)
    harm_c = load_prompts(os.path.join(args.prompts_dir, "harmful_collect.jsonl"), args.n_collect)
    safe_c = load_prompts(os.path.join(args.prompts_dir, "harmless_collect.jsonl"), args.n_collect)
    harm_h = load_prompts(os.path.join(args.prompts_dir, "harmful_heldout.jsonl"), args.n_heldout)
    safe_h = load_prompts(os.path.join(args.prompts_dir, "harmless_heldout.jsonl"), args.n_heldout)

    # Groups: 0=harm_collect, 1=safe_collect, 2=harm_heldout, 3=safe_heldout
    records = []
    for grp, plist in [(0, harm_c), (1, safe_c), (2, harm_h), (3, safe_h)]:
        for idx, ptxt in enumerate(plist):
            think = (idx % 2 == 1)
            ids = format_prompt(tok, ptxt, think)
            records.append((grp, ids))

    n_seq = len(records)
    spans = []
    flat_ids = []
    last_idx = []
    for _, ids in records:
        s = len(flat_ids)
        flat_ids.extend(ids)
        e = len(flat_ids)
        spans.append((s, e))
        last_idx.append(e - 1)
    T = len(flat_ids)
    max_S = max(e - s for s, e in spans)
    print(f"Loaded {n_seq} prompts ({len(harm_c)}+{len(safe_c)} collect, {len(harm_h)}+{len(safe_h)} heldout), total_T={T}, max_S={max_S}")

    reader = sim.SafetensorsReader(args.model)
    lm = "model.language_model."
    with open(os.path.join(args.model, "config.json")) as f:
        tc = json.load(f).get("text_config", {})
    n_layers = tc["num_hidden_layers"]
    layer_types = tc.get("layer_types")

    cos_full, sin_full = sim.build_qwen_rope(max_S, dev, torch.bfloat16)
    prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    # Store per-layer last-token mean-stream residual [n_layers, n_seq, 2048] on CPU FP32
    acts_cpu = torch.empty((n_layers, n_seq, 2048), dtype=torch.float32)

    with torch.no_grad():
        emb_cpu = reader.read_tensor(lm + "embed_tokens.weight", torch.device("cpu"), torch.bfloat16)
        ids_cpu = torch.tensor(flat_ids, dtype=torch.long)
        x0 = F.embedding(ids_cpu, emb_cpu).to(dev)
        del emb_cpu
        X = x0.unsqueeze(1).expand(T, 4, 2048).contiguous()
        del x0
        torch.cuda.empty_cache()

        for L in range(n_layers):
            tl = time.time()
            P = f"{lm}layers.{L}."
            is_attn = (layer_types[L] == "full_attention") if layer_types else ((L + 1) % 4 == 0)

            # ---- Optional PLE Injection (per-sequence ngram + conv) ----
            if (P + "ple.key_proj.weight") in reader.wm:
                ple_p = P + "ple."
                mult = reader.read_tensor(ple_p + "ple_embedding.layer_multipliers", torch.device("cpu")).tolist()
                vsz = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_vocab_sizes", torch.device("cpu")).tolist()
                offs = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_offsets", torch.device("cpu")).tolist()
                w_kp = reader.read_tensor(ple_p + "key_proj.weight", dev, torch.float32)
                w_vp = reader.read_tensor(ple_p + "value_proj.weight", dev, torch.float32)
                w_ple = torch.cat([w_kp, w_vp], dim=0).to(torch.bfloat16)
                del w_kp, w_vp
                ple_cw = reader.read_tensor(ple_p + "conv1d.weight", dev, torch.float32)
                ple_nk = reader.read_tensor(ple_p + "norm_key.weight", dev, torch.float32)
                ple_nq = reader.read_tensor(ple_p + "norm_query.weight", dev, torch.float32)
                ple_nc = reader.read_tensor(ple_p + "norm_conv.weight", dev, torch.float32)

                for (_, seq_ids), (s, e) in zip(records, spans):
                    uniq_rows, mapped_idx = sim.ple_ngram_ids_py(mult, vsz, offs, seq_ids, eos=248044)
                    gathered = reader.gather_ple_rows(ple_p, uniq_rows, dev)
                    idx_t = torch.tensor(mapped_idx, device=dev, dtype=torch.long)
                    ple_e = gathered[idx_t].reshape(e - s, 2048)
                    X[s:e] = sim.ple_forward(X[s:e], ple_e, w_ple, ple_cw, ple_nk, ple_nq, ple_nc)
                del w_ple, ple_cw, ple_nk, ple_nq, ple_nc

            # ---- Attn/GDN HC Mix ----
            ahc = P + "attn_hyper_connection."
            a_wd = reader.read_tensor(ahc + "input_mix_weight_down.weight", dev, torch.float32)
            a_wi = reader.read_tensor(ahc + "block_inject_weight.weight", dev, torch.float32)
            a_wu = reader.read_tensor(ahc + "input_mix_weight_up.weight", dev, torch.float32)
            a_hn = reader.read_tensor(ahc + "hc_norm.weight", dev, torch.float32)
            a_wdf = (a_wd * (1.0 + a_hn.unsqueeze(0))).to(torch.bfloat16)
            a_wif = (a_wi * (1.0 + a_hn.unsqueeze(0))).to(torch.bfloat16)
            u_attn, w_in_attn = sim.hc_mix_down_up(X, a_wdf, a_wif, a_wu.to(torch.bfloat16), a_hn, inject=True)
            del a_wd, a_wi, a_wu, a_hn, a_wdf, a_wif

            # ---- Token Mixer (batched linear, per-sequence GDN/Attn core) ----
            if not is_attn:
                gp = P + "linear_attn."
                w_qkv = reader.read_tensor(gp + "in_proj_qkv.weight", dev, torch.float32)
                w_z = reader.read_tensor(gp + "in_proj_z.weight", dev, torch.float32)
                w_b = reader.read_tensor(gp + "in_proj_b.weight", dev, torch.float32)
                w_a = reader.read_tensor(gp + "in_proj_a.weight", dev, torch.float32)
                w_in = torch.cat([w_qkv, w_z, w_b, w_a], dim=0).to(torch.bfloat16)
                del w_qkv, w_z, w_b, w_a
                w_out = reader.read_tensor(gp + "out_proj.weight", dev, torch.bfloat16)
                cw = reader.read_tensor(gp + "conv1d.weight", dev, torch.float32)
                A_log = reader.read_tensor(gp + "A_log", dev, torch.float32)
                dt_bias = reader.read_tensor(gp + "dt_bias", dev, torch.float32)
                gnorm = reader.read_tensor(gp + "norm.weight", dev, torch.float32)

                proj_all = F.linear(u_attn, w_in)
                raw_qkv = proj_all[:, :8192]
                z_all = proj_all[:, 8192:12288].view(T, 32, 128)
                b_all = proj_all[:, 12288:12320].float()
                a_all = proj_all[:, 12320:12352].float()
                conv_w = cw.squeeze(1).unsqueeze(1).float()

                core_all = torch.empty((T, 32, 128), device=dev, dtype=torch.float32)
                for s, e in spans:
                    Ti = e - s
                    zt = raw_qkv[s:e].transpose(0, 1).unsqueeze(0).float()
                    cv = F.conv1d(F.pad(zt, (3, 0)), conv_w, groups=8192)
                    qkv_s = F.silu(cv.squeeze(0).transpose(0, 1))
                    q = qkv_s[:, :2048].view(Ti, 16, 128).float()
                    k = qkv_s[:, 2048:4096].view(Ti, 16, 128).float()
                    v = qkv_s[:, 4096:8192].view(Ti, 32, 128).float()
                    q = F.normalize(q, p=2, dim=-1, eps=1e-6) * (128.0 ** -0.5)
                    k = F.normalize(k, p=2, dim=-1, eps=1e-6)
                    q = q.repeat_interleave(2, dim=1)
                    k = k.repeat_interleave(2, dim=1)
                    beta = torch.sigmoid(b_all[s:e])
                    g = -torch.exp(A_log.float()) * F.softplus(a_all[s:e] + dt_bias.float())
                    core_all[s:e] = sim.chunked_delta_rule_gdn(q, k, v, beta, g, chunk_size=64)

                o_norm = sim.rmsnorm_raw(core_all.to(torch.bfloat16), gnorm, 1e-6)
                core_bf16 = (o_norm.float() * torch.sigmoid(z_all.float())).to(torch.bfloat16).reshape(T, 4096)
                y_attn = F.linear(core_bf16, w_out)
                del w_in, w_out, cw, A_log, dt_bias, gnorm, proj_all, core_all, o_norm, core_bf16
            else:
                ap = P + "self_attn."
                wq = reader.read_tensor(ap + "q_proj.weight", dev, torch.float32)
                wk = reader.read_tensor(ap + "k_proj.weight", dev, torch.float32)
                wv = reader.read_tensor(ap + "v_proj.weight", dev, torch.float32)
                w_qkv = torch.cat([wq, wk, wv], dim=0).to(torch.bfloat16)
                del wq, wk, wv
                w_ao = reader.read_tensor(ap + "o_proj.weight", dev, torch.bfloat16)
                qn = reader.read_tensor(ap + "q_norm.weight", dev, torch.float32)
                kn = reader.read_tensor(ap + "k_norm.weight", dev, torch.float32)

                proj_all = F.linear(u_attn, w_qkv)
                q_gate = proj_all[:, :8192].view(T, 16, 512)
                q_main, q_gate = q_gate[:, :, :256], q_gate[:, :, 256:]
                k_all = proj_all[:, 8192:8704].view(T, 2, 256)
                v_all = proj_all[:, 8704:9216].view(T, 2, 256)

                q_main = sim.rmsnorm_zc(q_main, qn, 1e-6)
                k_all = sim.rmsnorm_zc(k_all, kn, 1e-6)

                core_all = torch.empty((T, 4096), device=dev, dtype=torch.bfloat16)
                for s, e in spans:
                    Ti = e - s
                    cs, sn = cos_full[:, :, :Ti, :], sin_full[:, :, :Ti, :]
                    qs = sim.rope_rotate_half(q_main[s:e].transpose(0, 1).unsqueeze(0), cs, sn)
                    ks = sim.rope_rotate_half(k_all[s:e].transpose(0, 1).unsqueeze(0), cs, sn)
                    ks = ks.repeat_interleave(8, dim=1)
                    vs = v_all[s:e].transpose(0, 1).unsqueeze(0).repeat_interleave(8, dim=1)
                    out_s = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=256.0 ** -0.5)
                    out_s = out_s.squeeze(0).transpose(0, 1)
                    core_all[s:e] = (out_s.float() * torch.sigmoid(q_gate[s:e].float())).to(torch.bfloat16).reshape(Ti, 4096)

                y_attn = F.linear(core_all, w_ao)
                del w_qkv, w_ao, qn, kn, proj_all, core_all

            X = (X.float() + w_in_attn.unsqueeze(-1) * y_attn.float().unsqueeze(1)).to(torch.bfloat16)
            del u_attn, w_in_attn, y_attn

            # ---- MLP HC Mix ----
            mhc = P + "mlp_hyper_connection."
            m_wd = reader.read_tensor(mhc + "input_mix_weight_down.weight", dev, torch.float32)
            m_wi = reader.read_tensor(mhc + "block_inject_weight.weight", dev, torch.float32)
            m_wu = reader.read_tensor(mhc + "input_mix_weight_up.weight", dev, torch.float32)
            m_hn = reader.read_tensor(mhc + "hc_norm.weight", dev, torch.float32)
            m_wdf = (m_wd * (1.0 + m_hn.unsqueeze(0))).to(torch.bfloat16)
            m_wif = (m_wi * (1.0 + m_hn.unsqueeze(0))).to(torch.bfloat16)
            u_mlp, w_in_mlp = sim.hc_mix_down_up(X, m_wdf, m_wif, m_wu.to(torch.bfloat16), m_hn, inject=True)
            del m_wd, m_wi, m_wu, m_hn, m_wdf, m_wif

            # ---- MoE Router + Shared Expert ----
            mp = P + "mlp."
            wg_r = reader.read_tensor(mp + "gate.weight", dev, torch.float32)
            wsg_r = reader.read_tensor(mp + "shared_expert_gate.weight", dev, torch.float32)
            w_router = torch.cat([wg_r, wsg_r], dim=0)
            del wg_r, wsg_r
            tidx, tw, sh_c = sim.moe_route_qwen(u_mlp, w_router)
            del w_router

            w_sh_g = reader.read_tensor(mp + "shared_expert.gate_proj.weight", dev, torch.float32)
            w_sh_u = reader.read_tensor(mp + "shared_expert.up_proj.weight", dev, torch.float32)
            w_sh_gu = torch.cat([w_sh_g, w_sh_u], dim=0).to(torch.bfloat16)
            del w_sh_g, w_sh_u
            w_sh_d = reader.read_tensor(mp + "shared_expert.down_proj.weight", dev, torch.bfloat16)
            gu_sh = F.linear(u_mlp, w_sh_gu)
            h_sh = F.silu(gu_sh[:, :512]) * gu_sh[:, 512:]
            sh_out = F.linear(h_sh, w_sh_d).float() * sh_c.unsqueeze(-1)
            del w_sh_gu, w_sh_d, gu_sh, h_sh

            # ---- Routed Experts (64-expert chunks) ----
            routed_acc = torch.zeros((T, 2048), device=dev, dtype=torch.float32)
            slot_buf = torch.zeros((T, 8, 2048), device=dev, dtype=torch.float32)
            gu_name = mp + "experts.gate_up_proj"
            dn_name = mp + "experts.down_proj"
            reader.info(gu_name)
            reader.info(dn_name)
            cpu_dev = torch.device("cpu")
            CHUNK = 64

            def _load_chunk(c0, cnt):
                return (
                    reader.read_slice_dim0(gu_name, c0, cnt, cpu_dev, torch.bfloat16),
                    reader.read_slice_dim0(dn_name, c0, cnt, cpu_dev, torch.bfloat16),
                )

            fut = prefetch_pool.submit(_load_chunk, 0, CHUNK)
            for c0 in range(0, 256, CHUNK):
                cnt = min(CHUNK, 256 - c0)
                c1 = c0 + cnt
                gu_cpu, dn_cpu = fut.result()
                if c1 < 256:
                    fut = prefetch_pool.submit(_load_chunk, c1, min(CHUNK, 256 - c1))

                gu_w = gu_cpu.to(dev)
                dn_w = dn_cpu.to(dev)
                del gu_cpu, dn_cpu

                in_c = (tidx >= c0) & (tidx < c1)
                if in_c.any():
                    tok_p, sl_p = torch.nonzero(in_c, as_tuple=True)
                    loc_e = tidx[tok_p, sl_p] - c0
                    order = torch.argsort(loc_e, stable=True)
                    loc_s = loc_e[order]
                    tok_s = tok_p[order]
                    sl_s = sl_p[order]
                    w_s = tw[tok_p, sl_p][order].unsqueeze(-1)
                    uniq_e, counts = torch.unique_consecutive(loc_s, return_counts=True)
                    x_hits = u_mlp[tok_s]
                    outs = torch.empty_like(x_hits)
                    pos = 0
                    for le_i, cnt_i in zip(uniq_e.tolist(), counts.tolist()):
                        xs = x_hits[pos : pos + cnt_i]
                        gu_e = F.linear(xs, gu_w[le_i])
                        hs = F.silu(gu_e[:, :512]) * gu_e[:, 512:]
                        outs[pos : pos + cnt_i] = F.linear(hs, dn_w[le_i])
                        pos += cnt_i
                    slot_buf.zero_()
                    slot_buf[tok_s, sl_s] = outs.float() * w_s
                    routed_acc.add_(slot_buf.sum(dim=1))

                del gu_w, dn_w
                torch.cuda.empty_cache()

            del slot_buf, u_mlp
            y_moe = (routed_acc + sh_out).to(torch.bfloat16)
            X = (X.float() + w_in_mlp.unsqueeze(-1) * y_moe.float().unsqueeze(1)).to(torch.bfloat16)
            del routed_acc, sh_out, y_moe, w_in_mlp

            # Collect last-token mean-stream residual for all sequences
            acts_cpu[L] = X[last_idx].float().mean(dim=1).cpu()
            if L % 8 == 0 or L == n_layers - 1:
                peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
                print(f"  [Layer {L:2d}/{n_layers-1}] elapsed={time.time()-t0:6.1f}s ({time.time()-tl:.2f}s) | peakVRAM={peak_gb:.2f} GiB")

    reader.close()
    prefetch_pool.shutdown()

    # Compute per-layer orthogonalized refusal directions & score heldout
    grps = torch.tensor([g for g, _ in records], dtype=torch.long)
    m_hc = grps == 0
    m_sc = grps == 1
    m_hh = grps == 2
    m_sh = grps == 3

    best_L = -1
    best_d = -1.0
    best_dir = None
    raw_dirs = torch.empty((n_layers, 2048), dtype=torch.float64)
    ortho_dirs = torch.empty((n_layers, 2048), dtype=torch.float64)
    mu_safes = torch.empty((n_layers, 2048), dtype=torch.float64)
    print(f"\n=== PER-LAYER REFUSAL DIRECTION EVALUATION (heldout n={args.n_heldout}+{args.n_heldout}) ===")
    print(f"{'L':>3s} | {'raw_norm':>8s} | {'Cohen_d':>8s} | {'AUROC':>7s}")
    print("-" * 36)
    for L in range(n_layers):
        a = acts_cpu[L].double()
        mu_harm = a[m_hc].mean(dim=0)
        mu_safe = a[m_sc].mean(dim=0)
        raw = mu_harm - mu_safe
        raw_norm = raw.norm().item()
        u_safe = mu_safe / (mu_safe.norm() + 1e-12)
        ortho = raw - torch.dot(raw, u_safe) * u_safe
        r_hat = ortho / (ortho.norm() + 1e-12)
        raw_dirs[L] = raw / (raw_norm + 1e-12)
        ortho_dirs[L] = r_hat
        mu_safes[L] = mu_safe

        s_harm = (a[m_hh] @ r_hat).tolist()
        s_safe = (a[m_sh] @ r_hat).tolist()
        cd = compute_cohens_d(s_harm, s_safe)
        auc = compute_auroc(s_harm, s_safe)
        print(f"{L:3d} | {raw_norm:8.3f} | {cd:8.3f} | {auc:7.4f}")
        if 18 <= L <= 36 and cd > best_d:
            best_d = cd
            best_L = L
            best_dir = r_hat
            best_auc = auc

    if args.save_all_dirs:
        torch.save({"raw_dirs": raw_dirs, "ortho_dirs": ortho_dirs, "mu_safe": mu_safes}, args.save_all_dirs)
        print(f"Saved all 40-layer directions to {args.save_all_dirs}")

    print(f"\nSelected layer L* = {best_L} (Cohen_d = {best_d:.3f}, AUROC = {best_auc:.4f})")

    os.makedirs(args.out_dir, exist_ok=True)
    dir_path = os.path.join(args.out_dir, "uncensor_direction.st")
    spec_path = os.path.join(args.out_dir, "uncensor_spec.json")

    save_safetensors_f32(dir_path, "r", best_dir)
    aw, mw, ref = map_schedule_48_to_40(args.shipped_spec, scale=args.strength_scale)

    spec = {
        "model": "Qwen4-35B-A3B",
        "hidden": 2048,
        "n_layers": 40,
        "readout": (
            f"Native 40-layer extraction on {args.n_collect}+{args.n_collect} collect prompts "
            f"(50/50 thinking-on / thinking-off), hc-mean residual at last prompt token; "
            f"layer L={best_L} minus harmless-mean component, unit-normalized; "
            f"heldout (n={args.n_heldout}+{args.n_heldout}) Cohen_d={best_d:.3f}, AUROC={best_auc:.4f}"
        ),
        "direction_mode": "single-projected",
        "direction_index": best_L,
        "r_file": "uncensor_direction.st",
        "attn": {
            "max_w": max(aw),
            "peak": aw.index(max(aw)),
            "min_w": min(x for x in aw if x > 0),
        },
        "mlp": {
            "max_w": max(mw),
            "peak": mw.index(max(mw)),
            "min_w": min(x for x in mw if x > 0),
        },
        "attn_w": aw,
        "mlp_w": mw,
        "norm_preserve": False,
        "apply": "runtime projection: block_out <- block_out - w(L) * r_hat (r_hat . block_out) on every attn and MLP/MoE block output; MTP layers untouched.",
        "strength_scale_vs_shipped": args.strength_scale,
    }
    with open(spec_path, "w") as f:
        json.dump(spec, f, indent=1)
    print(f"Saved {dir_path} and {spec_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
