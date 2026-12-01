#!/usr/bin/env python3
"""
Layer-streaming pure BF16 HREF v2 reference dumper for Qwen3.8-Flash-Next (qwen4exp)
on AMD Radeon RX 7900 XTX (capped at 20 GB VRAM, >= 4 GB reserved for desktop).
"""
import argparse
import concurrent.futures
import json
import math
import os
import struct
import sys
import time

os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import torch
import torch.nn.functional as F

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import sim_qwen_quant as sq


def hc_mix_down_up_batched(X_b, w_down_f, w_inj_f, w_up, hc_norm, inject=True):
    B, L, H, d = X_b.shape
    u, win = sq.hc_mix_down_up(X_b.reshape(B * L, H, d), w_down_f, w_inj_f, w_up, hc_norm, inject=inject)
    return u.view(B, L, d), (win.view(B, L, H) if win is not None else None)


def gdn_forward_batched(u_b, w_in, w_out, conv_w, A_log, dt_bias, gdn_norm):
    B, L, _ = u_b.shape
    proj = F.linear(u_b, w_in)
    raw_qkv = proj[..., :10240]
    z = proj[..., 10240:16384].view(B, L, 48, 128)
    b = proj[..., 16384:16432].float()
    a = proj[..., 16432:16480].float()

    zt = raw_qkv.transpose(1, 2).float()
    cv = F.conv1d(F.pad(zt, (3, 0)), conv_w.squeeze(1).unsqueeze(1).float(), groups=10240)
    qkv = F.silu(cv.transpose(1, 2))

    q = F.normalize(qkv[..., :2048].view(B, L, 16, 128).float(), p=2, dim=-1, eps=1e-6) * (128.0 ** -0.5)
    k = F.normalize(qkv[..., 2048:4096].view(B, L, 16, 128).float(), p=2, dim=-1, eps=1e-6)
    v = qkv[..., 4096:10240].view(B, L, 48, 128).float()

    q = q.repeat_interleave(3, dim=2)
    k = k.repeat_interleave(3, dim=2)

    beta = torch.sigmoid(b)
    g = -torch.exp(A_log.float()).view(1, 1, 48) * F.softplus(a + dt_bias.float().view(1, 1, 48))

    q_h = q.transpose(0, 1).reshape(L, B * 48, 128)
    k_h = k.transpose(0, 1).reshape(L, B * 48, 128)
    v_h = v.transpose(0, 1).reshape(L, B * 48, 128)
    b_h = beta.transpose(0, 1).reshape(L, B * 48)
    g_h = g.transpose(0, 1).reshape(L, B * 48)

    o_h = sq.chunked_delta_rule_gdn(q_h, k_h, v_h, b_h, g_h, chunk_size=64)
    o = o_h.view(L, B, 48, 128).transpose(0, 1)

    o_norm = sq.rmsnorm_raw(o.to(u_b.dtype), gdn_norm, 1e-6)
    o_gated = (o_norm.float() * torch.sigmoid(z.float())).to(u_b.dtype).reshape(B, L, 6144)
    return F.linear(o_gated, w_out)


def full_attn_forward_batched(u_b, w_qkv, w_o, q_norm, k_norm, cos, sin):
    B, L, _ = u_b.shape
    qkv = F.linear(u_b, w_qkv)
    qg = qkv[..., :12288].view(B, L, 24, 512)
    q, gate = qg[..., :256], qg[..., 256:]
    k = qkv[..., 12288:12800].view(B, L, 2, 256)
    v = qkv[..., 12800:13312].view(B, L, 2, 256)

    q = sq.rope_rotate_half(sq.rmsnorm_zc(q, q_norm, 1e-6).transpose(1, 2), cos, sin)
    k = sq.rope_rotate_half(sq.rmsnorm_zc(k, k_norm, 1e-6).transpose(1, 2), cos, sin).repeat_interleave(12, dim=1)
    v = v.transpose(1, 2).repeat_interleave(12, dim=1)

    attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=256.0 ** -0.5).transpose(1, 2)
    out = (attn.float() * torch.sigmoid(gate.float())).to(u_b.dtype).reshape(B, L, 6144)
    return F.linear(out, w_o)


def compare_href(bf16_path: str, ref_path: str, max_pos: int):
    with open(bf16_path, "rb") as fb, open(ref_path, "rb") as fr:
        bh = struct.unpack("<4sIIIQQ", fb.read(32))
        rh = struct.unpack("<4sIIIQQ", fr.read(32))
        assert bh[0] == b"HREF" and rh[0] == b"HREF"
        K = bh[2]
        n = min(bh[4], rh[4], max_pos)
        rec_sz = 16 + 4 * K + 8 * K
        kls = []
        agree = 0
        nll_b_sum = 0.0
        nll_r_sum = 0.0
        for _ in range(n):
            b_buf = fb.read(rec_sz)
            r_buf = fr.read(rec_sz)
            bnll, barg, btail = struct.unpack_from("<fid", b_buf, 0)
            rnll, rarg, rtail = struct.unpack_from("<fid", r_buf, 0)
            nll_b_sum += bnll
            nll_r_sum += rnll
            if barg == rarg:
                agree += 1
            bids = struct.unpack_from(f"<{K}i", b_buf, 16)
            blp = struct.unpack_from(f"<{K}d", b_buf, 16 + 4 * K)
            rids = struct.unpack_from(f"<{K}i", r_buf, 16)
            rlp = struct.unpack_from(f"<{K}d", r_buf, 16 + 4 * K)
            rmap = dict(zip(rids, rlp))
            # KL(BF16 || ref) lower bound using BF16 top-K + tail
            kl = 0.0
            p_top = 0.0
            for tid, lp_b in zip(bids, blp):
                pb = math.exp(lp_b)
                p_top += pb
                lp_r = rmap.get(tid, rtail)
                kl += pb * (lp_b - lp_r)
            ptail = max(0.0, 1.0 - p_top)
            if ptail > 0.0:
                kl += ptail * (btail - rtail)
            kls.append(max(0.0, kl))
    kls.sort()
    mean_kl = sum(kls) / len(kls)
    med_kl = kls[len(kls) // 2]
    p95_kl = kls[int(0.95 * (len(kls) - 1))]
    print(f"\n=== BF16 vs {os.path.basename(ref_path)} (first {n} positions) ===")
    print(f"  BF16 NLL={nll_b_sum/n:.6f} PPL={math.exp(nll_b_sum/n):.6f}")
    print(f"  REF  NLL={nll_r_sum/n:.6f} PPL={math.exp(nll_r_sum/n):.6f}")
    print(f"  KL(BF16 || REF): mean={mean_kl:.6f} med={med_kl:.6f} p95={p95_kl:.6f} max={kls[-1]:.4f}")
    print(f"  Top-1 agreement: {agree}/{n} ({100.0*agree/n:.2f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/mnt/nvme2/Qwen-3.8-FN")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--tokens", type=int, default=32768, help="Number of tokens (multiple of --seq)")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare-ref", default="")
    ap.add_argument("--vram-frac", type=float, default=0.83, help="0.83 ~= 20 GB of 24 GB, leaving >= 4 GB for desktop")
    ap.add_argument("--expert-chunk", type=int, default=64)
    ap.add_argument("--ngram-table", default="", help="Optional Q8Row ngram.table path to test isolated PLE quant impact")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "ROCm/CUDA GPU not available"
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(args.vram_frac, dev)
    free_gb, tot_gb = [x / (1024 ** 3) for x in torch.cuda.mem_get_info(dev)]
    print(f"GPU: {torch.cuda.get_device_name(0)} | free={free_gb:.2f}/{tot_gb:.2f} GB | vram_frac={args.vram_frac}")

    with open(args.ids, "rb") as f:
        raw_ids = f.read()
    total_avail = len(raw_ids) // 4
    n_tok = min(args.tokens, total_avail)
    L = args.seq
    assert n_tok % L == 0, f"tokens ({n_tok}) must be a multiple of seq ({L})"
    B = n_tok // L
    ids_list = list(struct.unpack_from(f"<{n_tok}i", raw_ids, 0))
    print(f"Loaded {n_tok} tokens -> B={B} windows of seq={L}")

    reader = sq.SafetensorsReader(args.model_dir)
    with open(os.path.join(args.model_dir, "config.json")) as f:
        tc = json.load(f).get("text_config", {})
    n_layers = tc["num_hidden_layers"]
    layer_types = tc.get("layer_types")
    vocab = tc.get("vocab_size", 248320)
    lm = "model.language_model."

    t0 = time.time()
    cos, sin = sq.build_qwen_rope(L, dev, torch.bfloat16)
    prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    with torch.no_grad():
        emb_cpu = reader.read_tensor(lm + "embed_tokens.weight", torch.device("cpu"), torch.bfloat16)
        ids_2d = torch.tensor(ids_list, dtype=torch.long).view(B, L)
        X = F.embedding(ids_2d, emb_cpu).to(dev)  # [B, L, 2560]
        del emb_cpu
        X = X.unsqueeze(2).expand(B, L, 4, 2560).contiguous()  # [B, L, 4, 2560]
        torch.cuda.empty_cache()

        for layer_idx in range(n_layers):
            tl = time.time()
            P = f"{lm}layers.{layer_idx}."
            is_attn = (layer_types[layer_idx] == "full_attention") if layer_types else ((layer_idx + 1) % 4 == 0)

            # 1. Optional PLE Injection (per window so conv1d state resets at each seq boundary)
            if (P + "ple.key_proj.weight") in reader.wm:
                ple_p = P + "ple."
                mult = reader.read_tensor(ple_p + "ple_embedding.layer_multipliers", torch.device("cpu")).tolist()
                vsz = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_vocab_sizes", torch.device("cpu")).tolist()
                offs = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_offsets", torch.device("cpu")).tolist()

                w_kp = reader.read_tensor(ple_p + "key_proj.weight", dev, torch.bfloat16)
                w_vp = reader.read_tensor(ple_p + "value_proj.weight", dev, torch.bfloat16)
                w_ple = torch.cat([w_kp, w_vp], dim=0)
                del w_kp, w_vp
                ple_cw = reader.read_tensor(ple_p + "conv1d.weight", dev, torch.float32)
                ple_nk = reader.read_tensor(ple_p + "norm_key.weight", dev, torch.float32)
                ple_nq = reader.read_tensor(ple_p + "norm_query.weight", dev, torch.float32)
                ple_nc = reader.read_tensor(ple_p + "norm_conv.weight", dev, torch.float32)

                f_ng = open(args.ngram_table, "rb") if args.ngram_table else None
                for b_i in range(B):
                    win_ids = ids_list[b_i * L : (b_i + 1) * L]
                    uniq_rows, mapped_idx = sq.ple_ngram_ids_py(mult, vsz, offs, win_ids, eos=248044)
                    if f_ng is not None:
                        import numpy as np
                        buf = bytearray(len(uniq_rows) * 162)
                        mv = memoryview(buf)
                        for ri, row_id in enumerate(uniq_rows):
                            f_ng.seek(4096 + int(row_id) * 162)
                            f_ng.readinto(mv[ri * 162 : (ri + 1) * 162])
                        arr = np.frombuffer(buf, dtype=np.uint8).reshape(len(uniq_rows), 162)
                        scales = torch.from_numpy(arr[:, :2].copy()).view(torch.bfloat16).to(dev).float()  # [U, 1]
                        codes = torch.from_numpy(arr[:, 2:].view(np.int8).copy()).to(dev).float()        # [U, 160]
                        gathered = (codes * scales).to(torch.bfloat16)
                        del arr, scales, codes
                    else:
                        gathered = reader.gather_ple_rows(ple_p, uniq_rows, dev)
                    idx_t = torch.tensor(mapped_idx, device=dev, dtype=torch.long)
                    ple_e = gathered[idx_t].reshape(L, 2560)
                    del gathered, idx_t
                    X[b_i] = sq.ple_forward(X[b_i], ple_e, w_ple, ple_cw, ple_nk, ple_nq, ple_nc)
                    del ple_e
                if f_ng is not None:
                    f_ng.close()
                del w_ple, ple_cw, ple_nk, ple_nq, ple_nc

            # 2. Attn / GDN Hyper-Connection Mix
            ahc = P + "attn_hyper_connection."
            a_wd = reader.read_tensor(ahc + "input_mix_weight_down.weight", dev, torch.float32)
            a_wi = reader.read_tensor(ahc + "block_inject_weight.weight", dev, torch.float32)
            a_wu = reader.read_tensor(ahc + "input_mix_weight_up.weight", dev, torch.bfloat16)
            a_hn = reader.read_tensor(ahc + "hc_norm.weight", dev, torch.float32)
            a_wdf = (a_wd * (1.0 + a_hn.unsqueeze(0))).to(torch.bfloat16)
            a_wif = (a_wi * (1.0 + a_hn.unsqueeze(0))).to(torch.bfloat16)
            del a_wd, a_wi

            u_attn, w_in_attn = hc_mix_down_up_batched(X, a_wdf, a_wif, a_wu, a_hn, inject=True)
            del a_wdf, a_wif, a_wu, a_hn

            # 3. Token Mixer
            if not is_attn:
                gp = P + "linear_attn."
                w_qkv = reader.read_tensor(gp + "in_proj_qkv.weight", dev, torch.bfloat16)
                w_z = reader.read_tensor(gp + "in_proj_z.weight", dev, torch.bfloat16)
                w_b = reader.read_tensor(gp + "in_proj_b.weight", dev, torch.bfloat16)
                w_a = reader.read_tensor(gp + "in_proj_a.weight", dev, torch.bfloat16)
                w_in = torch.cat([w_qkv, w_z, w_b, w_a], dim=0)
                del w_qkv, w_z, w_b, w_a
                w_out = reader.read_tensor(gp + "out_proj.weight", dev, torch.bfloat16)
                cw = reader.read_tensor(gp + "conv1d.weight", dev, torch.float32)
                A_log = reader.read_tensor(gp + "A_log", dev, torch.float32)
                dt_bias = reader.read_tensor(gp + "dt_bias", dev, torch.float32)
                gnorm = reader.read_tensor(gp + "norm.weight", dev, torch.float32)
                y = gdn_forward_batched(u_attn, w_in, w_out, cw, A_log, dt_bias, gnorm)
                del w_in, w_out, cw, A_log, dt_bias, gnorm
            else:
                ap = P + "self_attn."
                wq = reader.read_tensor(ap + "q_proj.weight", dev, torch.bfloat16)
                wk = reader.read_tensor(ap + "k_proj.weight", dev, torch.bfloat16)
                wv = reader.read_tensor(ap + "v_proj.weight", dev, torch.bfloat16)
                w_qkv = torch.cat([wq, wk, wv], dim=0)
                del wq, wk, wv
                w_ao = reader.read_tensor(ap + "o_proj.weight", dev, torch.bfloat16)
                qn = reader.read_tensor(ap + "q_norm.weight", dev, torch.float32)
                kn = reader.read_tensor(ap + "k_norm.weight", dev, torch.float32)
                y = full_attn_forward_batched(u_attn, w_qkv, w_ao, qn, kn, cos, sin)
                del w_qkv, w_ao, qn, kn

            X = (X.float() + w_in_attn.unsqueeze(-1) * y.float().unsqueeze(2)).to(torch.bfloat16)
            del u_attn, w_in_attn, y

            # 4. MLP Hyper-Connection Mix
            mhc = P + "mlp_hyper_connection."
            m_wd = reader.read_tensor(mhc + "input_mix_weight_down.weight", dev, torch.float32)
            m_wi = reader.read_tensor(mhc + "block_inject_weight.weight", dev, torch.float32)
            m_wu = reader.read_tensor(mhc + "input_mix_weight_up.weight", dev, torch.bfloat16)
            m_hn = reader.read_tensor(mhc + "hc_norm.weight", dev, torch.float32)
            m_wdf = (m_wd * (1.0 + m_hn.unsqueeze(0))).to(torch.bfloat16)
            m_wif = (m_wi * (1.0 + m_hn.unsqueeze(0))).to(torch.bfloat16)
            del m_wd, m_wi

            u_mlp, w_in_mlp = hc_mix_down_up_batched(X, m_wdf, m_wif, m_wu, m_hn, inject=True)
            del m_wdf, m_wif, m_wu, m_hn

            u_flat = u_mlp.reshape(n_tok, 2560)
            del u_mlp

            # 5. MoE Router + Shared Expert
            mp = P + "mlp."
            wg_r = reader.read_tensor(mp + "gate.weight", dev, torch.bfloat16)
            wsg_r = reader.read_tensor(mp + "shared_expert_gate.weight", dev, torch.bfloat16)
            w_router = torch.cat([wg_r, wsg_r], dim=0)
            del wg_r, wsg_r
            top_ids, top_w, sh_coef = sq.moe_route_qwen(u_flat, w_router)
            del w_router

            w_sh_g = reader.read_tensor(mp + "shared_expert.gate_proj.weight", dev, torch.bfloat16)
            w_sh_u = reader.read_tensor(mp + "shared_expert.up_proj.weight", dev, torch.bfloat16)
            w_sh_gu = torch.cat([w_sh_g, w_sh_u], dim=0)
            del w_sh_g, w_sh_u
            w_sh_d = reader.read_tensor(mp + "shared_expert.down_proj.weight", dev, torch.bfloat16)
            gu = F.linear(u_flat, w_sh_gu)
            h_sh = F.silu(gu[:, :640]) * gu[:, 640:]
            sh_out = F.linear(h_sh, w_sh_d).float() * sh_coef.unsqueeze(-1)
            del w_sh_gu, w_sh_d, gu, h_sh, sh_coef

            # 6. Routed Experts streamed in chunks
            routed_acc = torch.zeros((n_tok, 2560), device=dev, dtype=torch.float32)
            gu_name = mp + "experts.gate_up_proj"
            dn_name = mp + "experts.down_proj"
            reader.info(gu_name)
            reader.info(dn_name)
            cpu_dev = torch.device("cpu")
            CHUNK = args.expert_chunk

            def _load_chunk(c_start, c_cnt):
                return (
                    reader.read_slice_dim0(gu_name, c_start, c_cnt, cpu_dev, torch.bfloat16),
                    reader.read_slice_dim0(dn_name, c_start, c_cnt, cpu_dev, torch.bfloat16),
                )

            next_fut = prefetch_pool.submit(_load_chunk, 0, min(CHUNK, 512))
            for c0 in range(0, 512, CHUNK):
                cnt = min(CHUNK, 512 - c0)
                c1 = c0 + cnt
                gu_cpu, dn_cpu = next_fut.result()
                if c1 < 512:
                    next_fut = prefetch_pool.submit(_load_chunk, c1, min(CHUNK, 512 - c1))
                gu_dev = gu_cpu.to(dev)
                dn_dev = dn_cpu.to(dev)
                del gu_cpu, dn_cpu

                mask = (top_ids >= c0) & (top_ids < c1)
                if mask.any():
                    tok_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
                    loc_e = top_ids[tok_idx, slot_idx] - c0
                    w_sel = top_w[tok_idx, slot_idx]
                    order = torch.argsort(loc_e, stable=True)
                    tok_s = tok_idx[order]
                    loc_s = loc_e[order]
                    w_s = w_sel[order]
                    counts = torch.bincount(loc_s, minlength=cnt).tolist()
                    pos = 0
                    for e_loc, c_e in enumerate(counts):
                        if c_e == 0:
                            continue
                        t_e = tok_s[pos : pos + c_e]
                        we = w_s[pos : pos + c_e]
                        pos += c_e
                        xe = u_flat[t_e]
                        g_u = F.linear(xe, gu_dev[e_loc])
                        hh = F.silu(g_u[:, :640]) * g_u[:, 640:]
                        yo = F.linear(hh, dn_dev[e_loc]).float()
                        routed_acc.index_add_(0, t_e, yo * we.unsqueeze(-1))
                del gu_dev, dn_dev

            y_mlp = (routed_acc + sh_out).view(B, L, 2560)
            X = (X.float() + w_in_mlp.unsqueeze(-1) * y_mlp.unsqueeze(2)).to(torch.bfloat16)
            del u_flat, top_ids, top_w, sh_out, routed_acc, y_mlp, w_in_mlp

            if (layer_idx + 1) % 8 == 0 or layer_idx == 0:
                peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
                print(f"  Layer {layer_idx+1:2d}/{n_layers} ({'ATTN' if is_attn else 'GDN '}) done in {time.time()-tl:.2f}s | peak VRAM {peak_gb:.2f} GB | elapsed {time.time()-t0:.1f}s", flush=True)

        # 7. Final Hyper-Connection Mixer + LM Head -> HREF v2
        fhc = lm + "hyper_connection_mixer."
        f_wd = reader.read_tensor(fhc + "input_mix_weight_down.weight", dev, torch.float32)
        f_wu = reader.read_tensor(fhc + "input_mix_weight_up.weight", dev, torch.bfloat16)
        f_hn = reader.read_tensor(fhc + "hc_norm.weight", dev, torch.float32)
        f_wdf = (f_wd * (1.0 + f_hn.unsqueeze(0))).to(torch.bfloat16)
        del f_wd
        u_final, _ = hc_mix_down_up_batched(X, f_wdf, None, f_wu, f_hn, inject=False)
        del X, f_wdf, f_wu, f_hn
        u_final = u_final.reshape(n_tok, 2560)

        w_lm = reader.read_tensor("lm_head.weight", dev, torch.bfloat16)
        K_TOP = 128
        positions = n_tok - 1
        nll_sum = 0.0

        print(f"Computing exact float64 log_softmax & writing {args.out} ({positions} positions)...", flush=True)
        with open(args.out, "wb") as fout:
            fout.write(struct.pack("<4sIIIQQ", b"HREF", 2, K_TOP, vocab, positions, L))
            step = 128
            for p0 in range(0, positions, step):
                p1 = min(positions, p0 + step)
                logits = F.linear(u_final[p0:p1], w_lm).to(torch.float64)  # [m, 248320]
                log_probs = F.log_softmax(logits, dim=-1)
                del logits
                topv, topi = torch.topk(log_probs, K_TOP, dim=-1)
                # Exact tail_logp = log(1 - sum(exp(topv))) via logsumexp over non-topK
                # Mask topK out with -inf and logsumexp:
                masked = log_probs.clone()
                masked.scatter_(1, topi, float("-inf"))
                tail_lp = torch.logsumexp(masked, dim=-1)
                del masked

                targets = torch.tensor(ids_list[p0 + 1 : p1 + 1], device=dev, dtype=torch.long)
                nll_row = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
                nll_sum += float(nll_row.sum().item())

                nll_cpu = nll_row.float().cpu().tolist()
                arg_cpu = topi[:, 0].int().cpu().tolist()
                tail_cpu = tail_lp.cpu().tolist()
                topi_cpu = topi.int().cpu().tolist()
                topv_cpu = topv.cpu().tolist()
                for j in range(p1 - p0):
                    fout.write(struct.pack("<fid", nll_cpu[j], arg_cpu[j], tail_cpu[j]))
                    fout.write(struct.pack(f"<{K_TOP}i", *topi_cpu[j]))
                    fout.write(struct.pack(f"<{K_TOP}d", *topv_cpu[j]))
                del log_probs, topv, topi, tail_lp, nll_row

        mean_nll = nll_sum / positions
        ppl = math.exp(mean_nll)
        print(f"\nDONE in {time.time()-t0:.1f}s | positions={positions} | BF16 NLL={mean_nll:.6f} | BF16 PPL={ppl:.6f}", flush=True)

    if args.compare_ref:
        if positions > 2047:
            compare_href(args.compare_ref, args.out, 2047)
        compare_href(args.compare_ref, args.out, positions)


if __name__ == "__main__":
    main()
