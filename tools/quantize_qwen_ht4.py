#!/usr/bin/env python3
"""
Production GPU HT4 quantizer for the six dense Qwen 3.8 Flash Next weight classes.

Single BF16-trunk Hessian pass over the 256k-token corpus (calib_256k.pt, sha c1ac09333b37d3b5), then
Block-16 LDLQ + QTIP HT4 trellis (beam=128, GPU Viterbi via libht_trellis_hip) per tensor, packing the
exact q/su/sv the HT4 kernels read. Routed experts are only forwarded (their q4g128 comes from
/mnt/nvme2/tmp-gptq-q4-256k unchanged); hc/ple/lm_head/mtp_fc stay on the converter's inline path.

Per-layer safetensors shards (layer_NN.safetensors, mtp.safetensors) with resume: a shard that exists
skips quantize+save but still runs the forward (cal_states must advance).

Output tensor names match convert_qwen4exp's HT4Import lookup:
  <P>linear_attn.in_proj[.q/.su/.sv]           gdn_in   [16512, 2560] (16480 padded with 32 zero rows)
  <P>linear_attn.out_proj.weight.*             gdn_out  [2560, 6144]
  <P>self_attn.qkv.*                           attn_qkv [13952, 2560] (q|k|v|indexer)
  <P>self_attn.o_proj.weight.*                 attn_o   [2560, 6144]
  <P>mlp.shared_expert.gate_up.*               sh_gu    [1280, 2560]
  <P>mlp.shared_expert.down_proj.weight.*      sh_down  [2560, 640]

VRAM: PyTorch capped at 0.65 (15.6 GiB) + the encoder's 128 MiB workspace stays <= 18 GiB total.

Usage:
  LD_PRELOAD=/usr/lib/libjemalloc.so python3 -u tools/quantize_qwen_ht4.py \
      --src /mnt/nvme2/Thinking-Cap-Qwen-3.8-FN --out /mnt/nvme2/tmp-ht4-dense-256k
"""
import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_qwen_quant as sq
import sim_qwen_awq_gptq as sag
import ht4_quant_lib as hq
from quantize_qwen_gptq import write_safetensors

CALIB_PT = "/home/cheblan/Desktop/strixite-playground/bf16_eval/calib_256k.pt"


def mtp_input_streams(emb_rows, prev_streams, w_norm_emb, w_norm_hid, w_fc_emb, w_fc_hid, eps=1e-6):
    """x_s = fc_embedding(rmsnorm_zc(emb)) + fc_hidden(group_rmsnorm_zc(prev)) - matches runtime/qwen4exp.cpp."""
    D = emb_rows.shape[-1]
    norm_emb = sq.rmsnorm_zc(emb_rows, w_norm_emb, eps=eps)
    norm_hid = sq.rmsnorm_zc(prev_streams, w_norm_hid.view(4, D), eps=eps)
    proj_emb = F.linear(norm_emb, w_fc_emb)
    proj_hid = F.linear(norm_hid, w_fc_hid)
    return (proj_hid.float() + proj_emb.float().unsqueeze(-2)).to(torch.bfloat16)


def build_ht4_dense(
    src_dir: str,
    out_dir: str,
    so_path: str,
    n_seqs: int = 168,
    seq_len: int = 1536,
    cal_mb: int = 4,
    expert_chunk: int = 64,
    max_layers: int = None,
    beam: int = 128,
    mtp: bool = True,
):
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.65, dev)  # 15.6 GiB PyTorch; encoder workspace +128 MiB
    _ = torch.zeros(1, device=dev)
    torch.cuda.synchronize()
    cpu = torch.device("cpu")
    torch.cuda.reset_peak_memory_stats(dev)

    data = torch.load(CALIB_PT, map_location="cpu", weights_only=True)
    ids_cal_2d = data["ids"]
    assert ids_cal_2d.shape[0] >= n_seqs and ids_cal_2d.shape[1] == seq_len, f"corpus {tuple(ids_cal_2d.shape)}"
    ids_cal_2d = ids_cal_2d[:n_seqs]
    cal_sha = data["sha"]
    T_cal = n_seqs * seq_len
    print(f"Corpus {n_seqs}x{seq_len}={T_cal} tokens sha={cal_sha} domains={data['domains']}", flush=True)

    lib, cb_np, cb_dev = hq.load_ht4_hip(dev, so_path)
    h128 = hq.build_hadamard_128(dev)

    reader = sq.SafetensorsReader(src_dir)
    lm = "model.language_model."
    with open(os.path.join(src_dir, "config.json")) as f:
        cfg_root = json.load(f)
    tc = cfg_root.get("text_config", cfg_root)
    n_layers = min(tc["num_hidden_layers"], max_layers) if max_layers is not None else tc["num_hidden_layers"]
    layer_types = tc.get("layer_types")
    cos_c, sin_c = sq.build_qwen_rope(seq_len, dev, torch.bfloat16)

    t0 = time.time()
    layer_stats = []
    enc_tiles_total = 0

    def quant_save(w, H_cpu, key, out, st, tag):
        nonlocal enc_tiles_total
        n, k = w.shape
        tt = time.time()
        q, su, sv = hq.quant_ht4(w, H_cpu, key, h128, lib, cb_np, cb_dev, beam=beam)
        out[key + ".q"] = torch.from_numpy(q)
        out[key + ".su"] = torch.from_numpy(su)
        out[key + ".sv"] = torch.from_numpy(sv)
        enc_tiles_total += (n // 16) * (k // 16)
        st[f"{tag}_enc_s"] = round(time.time() - tt, 1)

    with torch.no_grad():
        emb_cpu = reader.read_tensor(lm + "embed_tokens.weight", cpu, torch.bfloat16)
        cal_states_cpu = F.embedding(ids_cal_2d, emb_cpu).unsqueeze(2).expand(n_seqs, seq_len, 4, 2560).contiguous()

        for L in range(n_layers):
            tl = time.time()
            P = f"{lm}layers.{L}."
            is_attn = (layer_types[L] == "full_attention") if layer_types is not None else ((L + 1) % 4 == 0)
            shard_path = os.path.join(out_dir, f"layer_{L:02d}.safetensors")
            done = os.path.exists(shard_path)
            out_tensors = {}
            st = {"layer": L, "type": "attn" if is_attn else "gdn", "resumed": done}

            # PLE injection (layer 1) - advances cal_states before the attn HC mix.
            if (P + "ple.key_proj.weight") in reader.wm:
                ple_p = P + "ple."
                mult = reader.read_tensor(ple_p + "ple_embedding.layer_multipliers", cpu).tolist()
                vsz = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_vocab_sizes", cpu).tolist()
                offs = reader.read_tensor(ple_p + "ple_embedding.ngram_heads_offsets", cpu).tolist()
                w_kp = reader.read_tensor(ple_p + "key_proj.weight", dev, torch.bfloat16)
                w_vp = reader.read_tensor(ple_p + "value_proj.weight", dev, torch.bfloat16)
                w_ple_bf16 = torch.cat([w_kp, w_vp], dim=0)
                del w_kp, w_vp
                ple_cw = reader.read_tensor(ple_p + "conv1d.weight", dev, torch.float32)
                ple_nk = reader.read_tensor(ple_p + "norm_key.weight", dev, torch.float32)
                ple_nq = reader.read_tensor(ple_p + "norm_query.weight", dev, torch.float32)
                ple_nc = reader.read_tensor(ple_p + "norm_conv.weight", dev, torch.float32)
                for b_idx in range(n_seqs):
                    seq_b = ids_cal_2d[b_idx].tolist()
                    ur_c, mi_c = sq.ple_ngram_ids_py(mult, vsz, offs, seq_b, eos=248044)
                    ple_c = reader.gather_ple_rows(ple_p, ur_c, dev)[torch.tensor(mi_c, device=dev, dtype=torch.long)].reshape(seq_len, 2560)
                    xc_b = cal_states_cpu[b_idx].to(dev)
                    cal_states_cpu[b_idx] = sq.ple_forward(xc_b, ple_c, w_ple_bf16, ple_cw, ple_nk, ple_nq, ple_nc).cpu()
                    del ple_c, xc_b
                del w_ple_bf16, ple_cw, ple_nk, ple_nq, ple_nc

            # Attn / GDN Hyper-Connection Mix (BF16 reference path)
            ahc = P + "attn_hyper_connection."
            a_wd = reader.read_tensor(ahc + "input_mix_weight_down.weight", dev, torch.float32)
            a_wi = reader.read_tensor(ahc + "block_inject_weight.weight", dev, torch.float32)
            a_wu = reader.read_tensor(ahc + "input_mix_weight_up.weight", dev, torch.bfloat16)
            a_hn = reader.read_tensor(ahc + "hc_norm.weight", dev, torch.float32)
            ahcd_bf16 = ((a_wd * (1.0 + a_hn.unsqueeze(0))).to(torch.bfloat16), (a_wi * (1.0 + a_hn.unsqueeze(0))).to(torch.bfloat16))
            del a_wd, a_wi

            H_in_cpu = torch.zeros((2560, 2560), dtype=torch.float64)   # gdn_in / attn_qkv input Hessian
            H_out_cpu = torch.zeros((6144, 6144), dtype=torch.float64)  # gdn_out / attn_o input Hessian

            if not is_attn:
                gp = P + "linear_attn."
                w_qkv = reader.read_tensor(gp + "in_proj_qkv.weight", dev, torch.float32)
                w_z = reader.read_tensor(gp + "in_proj_z.weight", dev, torch.float32)
                w_b = reader.read_tensor(gp + "in_proj_b.weight", dev, torch.float32)
                w_a = reader.read_tensor(gp + "in_proj_a.weight", dev, torch.float32)
                w_gdn_in = torch.cat([w_qkv, w_z, w_b, w_a], dim=0)
                del w_qkv, w_z, w_b, w_a
                gin_bf16 = w_gdn_in.to(torch.bfloat16)
                gout_bf16 = reader.read_tensor(gp + "out_proj.weight", dev, torch.bfloat16)
                cw = reader.read_tensor(gp + "conv1d.weight", dev, torch.float32)
                A_log = reader.read_tensor(gp + "A_log", dev, torch.float32)
                dt_bias = reader.read_tensor(gp + "dt_bias", dev, torch.float32)
                gnorm = reader.read_tensor(gp + "norm.weight", dev, torch.float32)

                for b0 in range(0, n_seqs, cal_mb):
                    b1 = min(b0 + cal_mb, n_seqs)
                    xb = cal_states_cpu[b0:b1].to(dev)
                    ub, win_b = sag.hc_mix_down_up_batched(xb, *ahcd_bf16, a_wu, a_hn, inject=True)
                    u_flat = ub.reshape(-1, 2560).double()
                    H_in_cpu.add_((u_flat.T @ u_flat).cpu())
                    del u_flat
                    ym, og = sag.gdn_forward_batched(ub, gin_bf16, gout_bf16, cw, A_log, dt_bias, gnorm, return_o_gated=True)
                    og64 = og.reshape(-1, 6144).double()
                    H_out_cpu.add_((og64.T @ og64).cpu())
                    del og64
                    cal_states_cpu[b0:b1] = (xb.float() + win_b.unsqueeze(-1) * ym.float().unsqueeze(2)).to(torch.bfloat16).cpu()
                    del xb, ub, win_b, ym, og
                H_in_cpu.div_(float(T_cal))
                H_out_cpu.div_(float(T_cal))

                if not done:
                    # 16480 -> 16512: 32 zero rows so N % 128 == 0; the GDN mixer never reads them.
                    w_pad = F.pad(w_gdn_in, (0, 0, 0, 16512 - 16480))
                    quant_save(w_pad, H_in_cpu, P + "linear_attn.in_proj", out_tensors, st, "gdn_in")
                    quant_save(gout_bf16.float(), H_out_cpu, P + "linear_attn.out_proj.weight", out_tensors, st, "gdn_out")
                del w_gdn_in, gin_bf16, gout_bf16, cw, A_log, dt_bias, gnorm
            else:
                ap = P + "self_attn."
                wq = reader.read_tensor(ap + "q_proj.weight", dev, torch.bfloat16)
                wk = reader.read_tensor(ap + "k_proj.weight", dev, torch.bfloat16)
                wv = reader.read_tensor(ap + "v_proj.weight", dev, torch.bfloat16)
                widx = reader.read_tensor(ap + "indexer.index_qk_proj.weight", dev, torch.bfloat16)
                qkv_bf16 = torch.cat([wq, wk, wv], dim=0)
                del wq, wk, wv
                ao_bf16 = reader.read_tensor(ap + "o_proj.weight", dev, torch.bfloat16)
                qn = reader.read_tensor(ap + "q_norm.weight", dev, torch.float32)
                kn = reader.read_tensor(ap + "k_norm.weight", dev, torch.float32)

                for b0 in range(0, n_seqs, cal_mb):
                    b1 = min(b0 + cal_mb, n_seqs)
                    xb = cal_states_cpu[b0:b1].to(dev)
                    ub, win_b = sag.hc_mix_down_up_batched(xb, *ahcd_bf16, a_wu, a_hn, inject=True)
                    u_flat = ub.reshape(-1, 2560).double()
                    H_in_cpu.add_((u_flat.T @ u_flat).cpu())
                    del u_flat
                    ym, of = sag.full_attn_forward_batched(ub, qkv_bf16, ao_bf16, qn, kn, cos_c, sin_c, return_out=True)
                    of64 = of.reshape(-1, 6144).double()
                    H_out_cpu.add_((of64.T @ of64).cpu())
                    del of64
                    cal_states_cpu[b0:b1] = (xb.float() + win_b.unsqueeze(-1) * ym.float().unsqueeze(2)).to(torch.bfloat16).cpu()
                    del xb, ub, win_b, ym, of
                H_in_cpu.div_(float(T_cal))
                H_out_cpu.div_(float(T_cal))

                if not done:
                    quant_save(torch.cat([qkv_bf16, widx], dim=0), H_in_cpu, P + "self_attn.qkv", out_tensors, st, "attn_qkv")
                    quant_save(ao_bf16.float(), H_out_cpu, P + "self_attn.o_proj.weight", out_tensors, st, "attn_o")
                del qkv_bf16, widx, ao_bf16, qn, kn
            del H_in_cpu, H_out_cpu, ahcd_bf16, a_wu, a_hn

            # MLP Hyper-Connection Mix
            mhc = P + "mlp_hyper_connection."
            m_wd = reader.read_tensor(mhc + "input_mix_weight_down.weight", dev, torch.float32)
            m_wi = reader.read_tensor(mhc + "block_inject_weight.weight", dev, torch.float32)
            m_wu = reader.read_tensor(mhc + "input_mix_weight_up.weight", dev, torch.bfloat16)
            m_hn = reader.read_tensor(mhc + "hc_norm.weight", dev, torch.float32)
            mhcd_bf16 = ((m_wd * (1.0 + m_hn.unsqueeze(0))).to(torch.bfloat16), (m_wi * (1.0 + m_hn.unsqueeze(0))).to(torch.bfloat16))
            del m_wd, m_wi

            u_mlp_cal = torch.empty((T_cal, 2560), device=dev, dtype=torch.bfloat16)
            win_mlp_cal = torch.empty((T_cal, 4), device=dev, dtype=torch.float32)
            H_mlp_cpu = torch.zeros((2560, 2560), dtype=torch.float64)
            for b0 in range(0, n_seqs, cal_mb):
                b1 = min(b0 + cal_mb, n_seqs)
                xb = cal_states_cpu[b0:b1].to(dev)
                ub, win_b = sag.hc_mix_down_up_batched(xb, *mhcd_bf16, m_wu, m_hn, inject=True)
                u_flat = ub.reshape(-1, 2560)
                s0, s1 = b0 * seq_len, b1 * seq_len
                u_mlp_cal[s0:s1] = u_flat
                win_mlp_cal[s0:s1] = win_b.reshape(-1, 4)
                uf64 = u_flat.double()
                H_mlp_cpu.add_((uf64.T @ uf64).cpu())
                del xb, ub, win_b, u_flat, uf64
            H_mlp_cpu.div_(float(T_cal))
            del mhcd_bf16, m_wu, m_hn

            # Router + shared expert (shared expert hidden feeds H_sh_down).
            mp = P + "mlp."
            wg_r = reader.read_tensor(mp + "gate.weight", dev, torch.bfloat16)
            wsg_r = reader.read_tensor(mp + "shared_expert_gate.weight", dev, torch.bfloat16)
            w_router_all = torch.cat([wg_r, wsg_r], dim=0)
            del wg_r, wsg_r
            cal_route = sq.moe_route_qwen(u_mlp_cal, w_router_all)
            tidx_flat = cal_route[0].reshape(-1)
            tw_flat = cal_route[1].reshape(-1)
            ord_all = torch.argsort(tidx_flat, stable=True)
            sorted_tok_all = ord_all // 10
            sorted_w_all = tw_flat[ord_all].unsqueeze(-1)
            counts_all = torch.bincount(tidx_flat, minlength=512)
            offsets_all = torch.zeros(513, device=dev, dtype=torch.long)
            torch.cumsum(counts_all, dim=0, out=offsets_all[1:])
            del w_router_all, tidx_flat, tw_flat, ord_all

            w_sh_g = reader.read_tensor(mp + "shared_expert.gate_proj.weight", dev, torch.bfloat16)
            w_sh_u = reader.read_tensor(mp + "shared_expert.up_proj.weight", dev, torch.bfloat16)
            w_sh_gu = torch.cat([w_sh_g, w_sh_u], dim=0)
            del w_sh_g, w_sh_u
            w_sh_d = reader.read_tensor(mp + "shared_expert.down_proj.weight", dev, torch.bfloat16)
            sh_gu_c = F.linear(u_mlp_cal, w_sh_gu)
            sh_h_c = F.silu(sh_gu_c[:, :640]) * sh_gu_c[:, 640:]
            sh_out_cal = F.linear(sh_h_c, w_sh_d).float() * cal_route[2].unsqueeze(-1)
            del cal_route

            if not done:
                H_sh_dn_cpu = (sh_h_c.float().T @ sh_h_c.float()).cpu().double() / float(T_cal)
                quant_save(w_sh_gu.float(), H_mlp_cpu, mp + "shared_expert.gate_up", out_tensors, st, "sh_gu")
                quant_save(w_sh_d.float(), H_sh_dn_cpu, mp + "shared_expert.down_proj.weight", out_tensors, st, "sh_down")
                del H_sh_dn_cpu
            del w_sh_gu, w_sh_d, sh_gu_c, sh_h_c
            del H_mlp_cpu

            # Routed experts: forward only (their q4g128 comes from tmp-gptq-q4-256k unchanged).
            cal_routed = torch.zeros((T_cal, 2560), device=dev, dtype=torch.float32)
            gu_name = mp + "experts.gate_up_proj"
            dn_name = mp + "experts.down_proj"
            for c0 in range(0, 512, expert_chunk):
                cnt = min(expert_chunk, 512 - c0)
                c1 = c0 + cnt
                gu_bf16 = reader.read_slice_dim0(gu_name, c0, cnt, dev, torch.bfloat16)
                dn_bf16 = reader.read_slice_dim0(dn_name, c0, cnt, dev, torch.bfloat16)
                for le_i in range(cnt):
                    ge = c0 + le_i
                    p0, p1 = int(offsets_all[ge].item()), int(offsets_all[ge + 1].item())
                    if p1 <= p0:
                        continue
                    xs = u_mlp_cal[sorted_tok_all[p0:p1]]
                    gue = F.linear(xs, gu_bf16[le_i])
                    hs = F.silu(gue[:, :640]) * gue[:, 640:]
                    ye = F.linear(hs, dn_bf16[le_i]).float() * sorted_w_all[p0:p1]
                    cal_routed.index_add_(0, sorted_tok_all[p0:p1], ye)
                    del xs, gue, hs, ye
                del gu_bf16, dn_bf16

            cal_moe = (cal_routed + sh_out_cal).to(torch.bfloat16)
            for b0 in range(0, n_seqs, cal_mb):
                b1 = min(b0 + cal_mb, n_seqs)
                s0, s1 = b0 * seq_len, b1 * seq_len
                xb = cal_states_cpu[b0:b1].to(dev)
                ym = cal_moe[s0:s1].view(b1 - b0, seq_len, 1, 2560).float()
                wb = win_mlp_cal[s0:s1].view(b1 - b0, seq_len, 4, 1)
                cal_states_cpu[b0:b1] = (xb.float() + wb * ym).to(torch.bfloat16).cpu()
                del xb, ym, wb

            if not done:
                shard_bytes = write_safetensors(shard_path, out_tensors)
                st["shard_mib"] = round(shard_bytes / (1024.0 ** 2), 1)
            else:
                st["shard_mib"] = round(os.path.getsize(shard_path) / (1024.0 ** 2), 1)

            layer_stats.append(st)
            del u_mlp_cal, win_mlp_cal, counts_all, sorted_tok_all, sorted_w_all, offsets_all
            del sh_out_cal, cal_routed, cal_moe, out_tensors
            torch.cuda.empty_cache()

            peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
            print(f"  [Layer {L:2d}/{n_layers-1}] {'Attn' if is_attn else 'GDN '} t={time.time()-tl:4.1f}s "
                  f"({time.time()-t0:6.1f}s) {'RESUME ' if done else ''}VRAM={peak_gb:.2f}G", flush=True)

        # ---- MTP layer 0 (full attention): HT4 attn_qkv/attn_o/sh_gu/sh_down ----
        if mtp:
            tm = time.time()
            MP = "mtp.layers.0."
            mshard = os.path.join(out_dir, "mtp.safetensors")
            mdone = os.path.exists(mshard)
            mst = {"layer": "mtp0", "type": "attn", "resumed": mdone}
            mout = {}

            wn_emb = reader.read_tensor("mtp.pre_fc_norm_embedding.weight", dev, torch.float32)
            wn_hid = reader.read_tensor("mtp.pre_fc_norm_hidden.weight", dev, torch.float32)
            w_fce = reader.read_tensor("mtp.fc_embedding.weight", dev, torch.float32).to(torch.bfloat16)
            w_fch = reader.read_tensor("mtp.fc_hidden.weight", dev, torch.float32).to(torch.bfloat16)

            mtp_cal_x_cpu = torch.empty((n_seqs, seq_len, 4, 2560), dtype=torch.bfloat16)
            for b0 in range(0, n_seqs, cal_mb):
                b1 = min(b0 + cal_mb, n_seqs)
                emb_b = F.embedding(ids_cal_2d[b0:b1], emb_cpu).to(dev)
                prev_b = torch.zeros((b1 - b0, seq_len, 4, 2560), device=dev, dtype=torch.bfloat16)
                prev_b[:, 1:] = cal_states_cpu[b0:b1, :-1].to(dev)
                mtp_cal_x_cpu[b0:b1] = mtp_input_streams(emb_b, prev_b, wn_emb, wn_hid, w_fce, w_fch).cpu()
                del emb_b, prev_b
            del wn_emb, wn_hid, w_fce, w_fch, emb_cpu

            mahc = MP + "attn_hyper_connection."
            ma_wd = reader.read_tensor(mahc + "input_mix_weight_down.weight", dev, torch.float32)
            ma_wi = reader.read_tensor(mahc + "block_inject_weight.weight", dev, torch.float32)
            ma_wu = reader.read_tensor(mahc + "input_mix_weight_up.weight", dev, torch.bfloat16)
            ma_hn = reader.read_tensor(mahc + "hc_norm.weight", dev, torch.float32)
            mahcd_bf16 = ((ma_wd * (1.0 + ma_hn.unsqueeze(0))).to(torch.bfloat16), (ma_wi * (1.0 + ma_hn.unsqueeze(0))).to(torch.bfloat16))
            del ma_wd, ma_wi

            map_p = MP + "self_attn."
            mwq = reader.read_tensor(map_p + "q_proj.weight", dev, torch.bfloat16)
            mwk = reader.read_tensor(map_p + "k_proj.weight", dev, torch.bfloat16)
            mwv = reader.read_tensor(map_p + "v_proj.weight", dev, torch.bfloat16)
            mwidx = reader.read_tensor(map_p + "indexer.index_qk_proj.weight", dev, torch.bfloat16)
            mqkv_bf16 = torch.cat([mwq, mwk, mwv], dim=0)
            del mwq, mwk, mwv
            mao_bf16 = reader.read_tensor(map_p + "o_proj.weight", dev, torch.bfloat16)
            mqn = reader.read_tensor(map_p + "q_norm.weight", dev, torch.float32)
            mkn = reader.read_tensor(map_p + "k_norm.weight", dev, torch.float32)

            H_in_cpu = torch.zeros((2560, 2560), dtype=torch.float64)
            H_out_cpu = torch.zeros((6144, 6144), dtype=torch.float64)
            for b0 in range(0, n_seqs, cal_mb):
                b1 = min(b0 + cal_mb, n_seqs)
                xb = mtp_cal_x_cpu[b0:b1].to(dev)
                ub, win_b = sag.hc_mix_down_up_batched(xb, *mahcd_bf16, ma_wu, ma_hn, inject=True)
                u_flat = ub.reshape(-1, 2560).double()
                H_in_cpu.add_((u_flat.T @ u_flat).cpu())
                del u_flat
                ym, of = sag.full_attn_forward_batched(ub, mqkv_bf16, mao_bf16, mqn, mkn, cos_c, sin_c, return_out=True)
                of64 = of.reshape(-1, 6144).double()
                H_out_cpu.add_((of64.T @ of64).cpu())
                del of64
                mtp_cal_x_cpu[b0:b1] = (xb.float() + win_b.unsqueeze(-1) * ym.float().unsqueeze(2)).to(torch.bfloat16).cpu()
                del xb, ub, win_b, ym, of
            H_in_cpu.div_(float(T_cal))
            H_out_cpu.div_(float(T_cal))
            del mahcd_bf16, ma_wu, ma_hn, mqn, mkn

            mmhc = MP + "mlp_hyper_connection."
            mm_wd = reader.read_tensor(mmhc + "input_mix_weight_down.weight", dev, torch.float32)
            mm_wi = reader.read_tensor(mmhc + "block_inject_weight.weight", dev, torch.float32)
            mm_wu = reader.read_tensor(mmhc + "input_mix_weight_up.weight", dev, torch.bfloat16)
            mm_hn = reader.read_tensor(mmhc + "hc_norm.weight", dev, torch.float32)
            mmhcd_bf16 = ((mm_wd * (1.0 + mm_hn.unsqueeze(0))).to(torch.bfloat16), (mm_wi * (1.0 + mm_hn.unsqueeze(0))).to(torch.bfloat16))
            del mm_wd, mm_wi
            u_mtp_cal = torch.empty((T_cal, 2560), device=dev, dtype=torch.bfloat16)
            H_mlp_cpu = torch.zeros((2560, 2560), dtype=torch.float64)
            for b0 in range(0, n_seqs, cal_mb):
                b1 = min(b0 + cal_mb, n_seqs)
                xb = mtp_cal_x_cpu[b0:b1].to(dev)
                ub, _ = sag.hc_mix_down_up_batched(xb, *mmhcd_bf16, mm_wu, mm_hn, inject=True)
                uf = ub.reshape(-1, 2560)
                u_mtp_cal[b0 * seq_len: b1 * seq_len] = uf
                uf64 = uf.double()
                H_mlp_cpu.add_((uf64.T @ uf64).cpu())
                del xb, ub, uf, uf64
            H_mlp_cpu.div_(float(T_cal))
            del mtp_cal_x_cpu, mmhcd_bf16, mm_wu, mm_hn

            if not mdone:
                quant_save(torch.cat([mqkv_bf16, mwidx], dim=0), H_in_cpu, MP + "self_attn.qkv", mout, mst, "attn_qkv")
                quant_save(mao_bf16.float(), H_out_cpu, MP + "self_attn.o_proj.weight", mout, mst, "attn_o")
                mmp = MP + "mlp."
                msg = reader.read_tensor(mmp + "shared_expert.gate_proj.weight", dev, torch.bfloat16)
                msu = reader.read_tensor(mmp + "shared_expert.up_proj.weight", dev, torch.bfloat16)
                mgu = torch.cat([msg, msu], dim=0)
                del msg, msu
                msd = reader.read_tensor(mmp + "shared_expert.down_proj.weight", dev, torch.bfloat16)
                mgc = F.linear(u_mtp_cal, mgu)
                mh_c = F.silu(mgc[:, :640]) * mgc[:, 640:]
                H_sh_dn_cpu = (mh_c.float().T @ mh_c.float()).cpu().double() / float(T_cal)
                del mgc, mh_c
                quant_save(mgu.float(), H_mlp_cpu, mmp + "shared_expert.gate_up", mout, mst, "sh_gu")
                quant_save(msd.float(), H_sh_dn_cpu, mmp + "shared_expert.down_proj.weight", mout, mst, "sh_down")
                del H_sh_dn_cpu, mgu, msd
            del mwidx, mqkv_bf16, mao_bf16, H_in_cpu, H_out_cpu, H_mlp_cpu, u_mtp_cal
            if not mdone:
                mst["shard_mib"] = round(write_safetensors(mshard, mout) / (1024.0 ** 2), 1)
            layer_stats.append(mst)
            print(f"  [MTP layer 0] t={time.time()-tm:4.1f}s ({time.time()-t0:6.1f}s) {'RESUME ' if mdone else ''}", flush=True)

    reader.close()
    peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    elapsed = time.time() - t0
    meta = {
        "method": "ht4_blockldlq",
        "targets": ["gdn_in:ht4", "gdn_out:ht4", "attn_qkv:ht4", "attn_o:ht4", "sh_gu:ht4", "sh_down:ht4"],
        "beam": beam, "damp": 0.01, "block": 16,
        "t_cal": T_cal, "calib_sha256_16": cal_sha,
        "gdn_in_padded_rows": 16512,
        "encoder": os.path.abspath(so_path),
        "tiles_total": enc_tiles_total,
    }
    with open(os.path.join(out_dir, "calib_meta.json"), "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    with open(os.path.join(out_dir, "layer_stats.json"), "w") as f:
        json.dump({"calib_meta": meta, "elapsed_s": round(elapsed, 1), "peak_vram_gib": round(peak_gb, 2),
                   "layers": layer_stats}, f, indent=2)
    # HF-style shard index so SafetensorsReader (eval_ht4_kld) can open the directory.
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
    print(f"[DONE] {len(layer_stats)} shards in {elapsed:.1f}s | {enc_tiles_total/1e6:.2f}M tiles | "
          f"Peak VRAM {peak_gb:.2f} GiB -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/nvme2/Thinking-Cap-Qwen-3.8-FN")
    ap.add_argument("--out", default="/mnt/nvme2/tmp-ht4-dense-256k")
    ap.add_argument("--so", default=None, help="libht_trellis_hip.so (default: repo build dir, then scratch)")
    ap.add_argument("--n-seqs", type=int, default=168)
    ap.add_argument("--seq-len", type=int, default=1536)
    ap.add_argument("--cal-mb", type=int, default=4)
    ap.add_argument("--expert-chunk", type=int, default=64)
    ap.add_argument("--layers", type=int, default=None, help="Limit layers (smoke tests)")
    ap.add_argument("--beam", type=int, default=128)
    ap.add_argument("--no-mtp", action="store_true")
    args = ap.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    so = args.so
    if so is None:
        for cand in (os.path.join(repo, "build", "strix", "libht_trellis_hip.so"),
                     os.path.join(repo, "build", "libht_trellis_hip.so")):
            if os.path.exists(cand):
                so = cand
                break
    assert so and os.path.exists(so), f"libht_trellis_hip.so not found (tried build dirs; pass --so)"
    build_ht4_dense(args.src, args.out, so, n_seqs=args.n_seqs, seq_len=args.seq_len, cal_mb=args.cal_mb,
                    expert_chunk=args.expert_chunk, max_layers=args.layers, beam=args.beam, mtp=not args.no_mtp)


if __name__ == "__main__":
    main()
