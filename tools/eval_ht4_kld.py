#!/usr/bin/env python3
"""Held-out KLD/PPL for the HT4 dense layout: dequantize the real packed q/su/sv (ht4_quant_lib.dequant_ht4,
the exact kernel math) + GPTQ q4g128 experts + q8g64 hc/lm + q6g64 ple, run the BF16 trunk on CALIB_DOC
(T_eval=1807) and compare per-token logit distributions against the pure-BF16 trunk.

This predicts weights-ht4.faf's held-out KLD before the converter/aislop step. Baseline (prod RTN layout,
screen 0_Prod_RTN): mean KLD 0.02396."""
import os
os.environ.setdefault("ROCP_HSA_INTERCEPT", "0")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("ROCP_TOOLS_LIB", "")
os.environ.setdefault("HSA_TOOLS_LIB", "")

import argparse
import json
import sys

import torch
import torch.nn.functional as F

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import sim_qwen_quant as sq
import sim_qwen_awq_gptq as sag
import ht4_quant_lib as hq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/nvme2/Thinking-Cap-Qwen-3.8-FN")
    ap.add_argument("--ht4-dir", default="/mnt/nvme2/tmp-ht4-dense-256k")
    ap.add_argument("--layers", type=int, default=0, help="smoke: run only the first N trunk layers (partial KLD, "
                        "not a final number); 0 = all")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.65, dev)
    cpu = torch.device("cpu")
    src = sq.SafetensorsReader(args.src)
    ht4 = sq.SafetensorsReader(args.ht4_dir)
    h128 = hq.build_hadamard_128(dev)
    cb_np = hq.build_codebook()

    tok = sq.QwenTokenizer(os.path.join(args.src, "tokenizer.json"))
    ids = tok.encode(sq.CALIB_DOC)
    T = len(ids)
    print(f"CALIB_DOC T_eval={T}", flush=True)
    ids_t = torch.tensor(ids, device=dev, dtype=torch.long)
    cos_e, sin_e = sq.build_qwen_rope(T, dev, torch.bfloat16)
    lm = "model.language_model."
    with open(os.path.join(args.src, "config.json")) as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)
    layer_types = tc.get("layer_types")
    n_layers = tc["num_hidden_layers"]

    def deq_ht4(key):
        q = ht4.read_tensor(key + ".q", cpu, torch.uint8).numpy()
        su = ht4.read_tensor(key + ".su", cpu, torch.float32).numpy()
        sv = ht4.read_tensor(key + ".sv", cpu, torch.float32).numpy()
        return hq.dequant_ht4(q, su, sv, h128, cb_np).to(torch.bfloat16)

    def dense_w(P, kind):
        """HT4-dequantized dense weight for this layer, BF16."""
        if kind == "gdn_in":
            return deq_ht4(P + "linear_attn.in_proj")[:16480]
        if kind == "gdn_out":
            return deq_ht4(P + "linear_attn.out_proj.weight")
        if kind == "attn_qkv":
            return deq_ht4(P + "self_attn.qkv")
        return deq_ht4(P + "self_attn.o_proj.weight")

    def sh_w(P, gu):
        return deq_ht4(P + "mlp.shared_expert.gate_up" if gu else P + "mlp.shared_expert.down_proj.weight")

    def hc_q8(p, inject):
        wd = src.read_tensor(p + "input_mix_weight_down.weight", dev, torch.float32)
        wu = src.read_tensor(p + "input_mix_weight_up.weight", dev, torch.float32)
        hn = src.read_tensor(p + "hc_norm.weight", dev, torch.float32)
        wdf = sq.fake_quant(wd * (1.0 + hn.unsqueeze(0)), "q8g64")
        wuf = sq.fake_quant(wu, "q8g64")
        wi = None
        if inject:
            wi = sq.fake_quant(src.read_tensor(p + "block_inject_weight.weight", dev, torch.float32) * (1.0 + hn.unsqueeze(0)), "q8g64")
        return wdf.to(torch.bfloat16), wi.to(torch.bfloat16) if inject else None, wuf.to(torch.bfloat16), hn

    x0 = src.read_tensor(lm + "embed_tokens.weight", dev, torch.bfloat16)[ids_t]
    lm_w = src.read_tensor("lm_head.weight", dev, torch.bfloat16)
    lm_w_q8 = sq.fake_quant_rows(lm_w, "q8g64")

    results = {}
    # "rtn" = the prod recipe (gdn_in q4g128, other dense q6g64) fake-quantized in this exact harness, so
    # its KLD is directly comparable to ht4 (same bf16 reference, same prompts, same scorer).
    for mode in ("bf16", "rtn", "ht4"):
        torch.manual_seed(0)
        X = x0.unsqueeze(1).expand(T, 4, 2560).contiguous().clone()
        n_run = n_layers if args.layers == 0 else min(n_layers, args.layers)
        for L in range(n_run):
            P = f"{lm}layers.{L}."
            is_attn = layer_types[L] == "full_attention"
            ap_ = P + ("self_attn." if is_attn else "linear_attn.")
            wd, wi, wu, hn = hc_q8(P + "attn_hyper_connection.", True)
            if mode == "bf16":
                wd = (src.read_tensor(P + "attn_hyper_connection.input_mix_weight_down.weight", dev, torch.float32) * (1 + hn.unsqueeze(0))).to(torch.bfloat16)
                wi = (src.read_tensor(P + "attn_hyper_connection.block_inject_weight.weight", dev, torch.float32) * (1 + hn.unsqueeze(0))).to(torch.bfloat16)
                wu = src.read_tensor(P + "attn_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)

            if (P + "ple.key_proj.weight") in src.wm:
                ple_p = P + "ple."
                mult = src.read_tensor(ple_p + "ple_embedding.layer_multipliers", cpu).tolist()
                vsz = src.read_tensor(ple_p + "ple_embedding.ngram_heads_vocab_sizes", cpu).tolist()
                offs = src.read_tensor(ple_p + "ple_embedding.ngram_heads_offsets", cpu).tolist()
                w_kp = src.read_tensor(ple_p + "key_proj.weight", dev, torch.bfloat16)
                w_vp = src.read_tensor(ple_p + "value_proj.weight", dev, torch.bfloat16)
                if mode != "bf16":
                    w_kp = sq.fake_quant(w_kp.float(), "q6g64").to(torch.bfloat16)
                    w_vp = sq.fake_quant(w_vp.float(), "q6g64").to(torch.bfloat16)
                w_ple = torch.cat([w_kp, w_vp], dim=0)
                ur, mi = sq.ple_ngram_ids_py(mult, vsz, offs, ids, eos=248044)
                ple_c = src.gather_ple_rows(ple_p, ur, dev)[torch.tensor(mi, device=dev, dtype=torch.long)].reshape(T, 2560)
                X = sq.ple_forward(X, ple_c, w_ple, src.read_tensor(ple_p + "conv1d.weight", dev, torch.float32),
                                   src.read_tensor(ple_p + "norm_key.weight", dev, torch.float32),
                                   src.read_tensor(ple_p + "norm_query.weight", dev, torch.float32),
                                   src.read_tensor(ple_p + "norm_conv.weight", dev, torch.float32))
                del ple_c, w_ple

            u, win = sq.hc_mix_down_up(X, wd, wi, wu, hn, inject=True)
            if is_attn:
                qn = src.read_tensor(ap_ + "q_norm.weight", dev, torch.float32)
                kn = src.read_tensor(ap_ + "k_norm.weight", dev, torch.float32)
                if mode == "ht4":
                    qkv = dense_w(P, "attn_qkv")[:13312]
                    ao = dense_w(P, "attn_o")
                else:
                    qkv = torch.cat([src.read_tensor(ap_ + "q_proj.weight", dev, torch.bfloat16),
                                     src.read_tensor(ap_ + "k_proj.weight", dev, torch.bfloat16),
                                     src.read_tensor(ap_ + "v_proj.weight", dev, torch.bfloat16)], dim=0)
                    ao = src.read_tensor(ap_ + "o_proj.weight", dev, torch.bfloat16)
                    if mode == "rtn":
                        qkv = sq.fake_quant(qkv.float(), "q6g64").to(torch.bfloat16)
                        ao = sq.fake_quant(ao.float(), "q6g64").to(torch.bfloat16)
                y = sag.full_attn_forward_batched(u.unsqueeze(0), qkv, ao, qn, kn, cos_e, sin_e)[0]
            else:
                if mode == "ht4":
                    gin = dense_w(P, "gdn_in")
                    gout = dense_w(P, "gdn_out")
                else:
                    gin = torch.cat([src.read_tensor(ap_ + "in_proj_qkv.weight", dev, torch.bfloat16),
                                     src.read_tensor(ap_ + "in_proj_z.weight", dev, torch.bfloat16),
                                     src.read_tensor(ap_ + "in_proj_b.weight", dev, torch.bfloat16),
                                     src.read_tensor(ap_ + "in_proj_a.weight", dev, torch.bfloat16)], dim=0)
                    gout = src.read_tensor(ap_ + "out_proj.weight", dev, torch.bfloat16)
                    if mode == "rtn":
                        gin = sq.fake_quant(gin.float(), "q4g128").to(torch.bfloat16)
                        gout = sq.fake_quant(gout.float(), "q6g64").to(torch.bfloat16)
                y = sag.gdn_forward_batched(u.unsqueeze(0), gin, gout,
                                            src.read_tensor(ap_ + "conv1d.weight", dev, torch.float32),
                                            src.read_tensor(ap_ + "A_log", dev, torch.float32),
                                            src.read_tensor(ap_ + "dt_bias", dev, torch.float32),
                                            src.read_tensor(ap_ + "norm.weight", dev, torch.float32))[0]
            X = (X.float() + win.unsqueeze(-1) * y.float().unsqueeze(1)).to(torch.bfloat16)

            mwd, mwi, mwu, mhn = hc_q8(P + "mlp_hyper_connection.", True)
            if mode == "bf16":
                mwd = (src.read_tensor(P + "mlp_hyper_connection.input_mix_weight_down.weight", dev, torch.float32) * (1 + mhn.unsqueeze(0))).to(torch.bfloat16)
                mwi = (src.read_tensor(P + "mlp_hyper_connection.block_inject_weight.weight", dev, torch.float32) * (1 + mhn.unsqueeze(0))).to(torch.bfloat16)
                mwu = src.read_tensor(P + "mlp_hyper_connection.input_mix_weight_up.weight", dev, torch.bfloat16)
            u, win = sq.hc_mix_down_up(X, mwd, mwi, mwu, mhn, inject=True)
            mp = P + "mlp."
            router = torch.cat([src.read_tensor(mp + "gate.weight", dev, torch.bfloat16),
                                src.read_tensor(mp + "shared_expert_gate.weight", dev, torch.bfloat16)], dim=0)
            route = sq.moe_route_qwen(u, router)
            tidx, tw, shw = route[0].reshape(-1), route[1].reshape(-1), route[2]
            acc = torch.zeros((T, 2560), device=dev, dtype=torch.float32)
            for e in range(512):
                sel = (tidx == e).nonzero(as_tuple=True)[0]
                if sel.numel() == 0:
                    continue
                tok_i = sel // 10
                gu = src.read_slice_dim0(mp + "experts.gate_up_proj", e, 1, dev, torch.bfloat16)[0]
                dn = src.read_slice_dim0(mp + "experts.down_proj", e, 1, dev, torch.bfloat16)[0]
                if mode != "bf16":
                    # Same as the screen's baseline recipe: RTN q4g128 experts (the GPTQ prebuilt dir covers
                    # 4 layers only; the 0.02396 baseline used RTN too, so the comparison stays apples-to-apples).
                    gu = sq.fake_quant(gu.float(), "q4g128").to(torch.bfloat16)
                    dn = sq.fake_quant(dn.float(), "q4g128").to(torch.bfloat16)
                gue = F.linear(u[tok_i], gu)
                hs = F.silu(gue[:, :640]) * gue[:, 640:]
                acc.index_add_(0, tok_i, F.linear(hs, dn).float() * tw[sel].unsqueeze(-1))
            if mode == "ht4":
                sgu, sd = sh_w(P, True), sh_w(P, False)
            else:
                sgu = torch.cat([src.read_tensor(mp + "shared_expert.gate_proj.weight", dev, torch.bfloat16),
                                 src.read_tensor(mp + "shared_expert.up_proj.weight", dev, torch.bfloat16)], dim=0)
                sd = src.read_tensor(mp + "shared_expert.down_proj.weight", dev, torch.bfloat16)
                if mode == "rtn":
                    sgu = sq.fake_quant(sgu.float(), "q6g64").to(torch.bfloat16)
                    sd = sq.fake_quant(sd.float(), "q6g64").to(torch.bfloat16)
            sg = F.linear(u, sgu)
            sh = F.linear(F.silu(sg[:, :640]) * sg[:, 640:], sd).float() * shw.unsqueeze(-1)
            X = (X.float() + win.unsqueeze(-1) * (acc + sh).unsqueeze(1)).to(torch.bfloat16)
            del u, win, acc, sh
            print(f"  [{mode}] layer {L:2d} done", flush=True)

        # Final HC mixer (no inject) -> lm_head, exactly like the fp64 sim.
        fhc = lm + "hyper_connection_mixer."
        f_hn = src.read_tensor(fhc + "hc_norm.weight", dev, torch.float32)
        f_wdf = src.read_tensor(fhc + "input_mix_weight_down.weight", dev, torch.float32) * (1.0 + f_hn.unsqueeze(0))
        f_wu = src.read_tensor(fhc + "input_mix_weight_up.weight", dev, torch.float32)
        if mode != "bf16":
            f_wdf, f_wu = sq.fake_quant(f_wdf, "q8g64"), sq.fake_quant(f_wu, "q8g64")
        dummy_inj = torch.zeros((4, 10240), device=dev, dtype=torch.float32)
        u = sq.hc_mix_down_up(X, f_wdf.to(torch.bfloat16), dummy_inj, f_wu.to(torch.bfloat16), f_hn, inject=False)[0]
        del X, f_wdf, f_wu, f_hn

        klds, nll = [], []
        tgt = ids_t[1:]
        for s0 in range(0, T - 1, 256):
            s1 = min(s0 + 256, T - 1)
            lgt = F.linear(u[s0:s1], lm_w_q8 if mode == "ht4" else lm_w).float()
            lp = F.log_softmax(lgt, dim=-1)
            klds.append(lp)
            nll.append(-lp.gather(1, tgt[s0:s1, None]).squeeze(1))
            del lgt
        logp = torch.cat(klds)
        results[mode] = (logp, torch.cat(nll))
        del u

    ref_lp, _ = results["bf16"]
    p = ref_lp.exp()
    out = {
        "t_eval": T,
        "layers_run": n_run,
        "bf16_ppl": round(float(torch.exp(results["bf16"][1].mean()).item()), 4),
        "baseline_prod_rtn_kld": 0.02396,
    }
    for m in ("rtn", "ht4"):
        lp, nll = results[m]
        kld = (p * (ref_lp - lp)).sum(-1)
        out[f"{m}_ppl"] = round(float(torch.exp(nll.mean()).item()), 4)
        out[f"{m}_kld_mean"] = round(float(kld.mean()), 6)
        out[f"{m}_kld_median"] = round(float(kld.median()), 6)
        out[f"{m}_kld_p95"] = round(float(torch.quantile(kld, 0.95)), 6)
        out[f"{m}_vs_baseline_pct"] = round(100.0 * (out[f"{m}_kld_mean"] / out["baseline_prod_rtn_kld"] - 1.0), 2)
    out["rtn_vs_ht4_pct"] = round(100.0 * (out["rtn_kld_mean"] / out["ht4_kld_mean"] - 1.0), 2)
    print(json.dumps(out, indent=2), flush=True)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
