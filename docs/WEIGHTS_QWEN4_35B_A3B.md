# Qwen4-35B-A3B Weights Specification (`.faf` v5) & Calibrated GPTQ + HT4 Guide

> Looking for **`Qwen 3.8-Flash-Next (125B)`**? See [`WEIGHTS_QWEN3.8_FLASH_NEXT.md`](WEIGHTS_QWEN3.8_FLASH_NEXT.md).

This document specifies the quantization geometry, `.faf` v5 binary layout, 258k FP64 ActOrder GPTQ + Block-16 LDLQ QTIP/HT4 calibration pipeline, hardware performance, and runtime uncensor preset for **`Qwen4-35B-A3B`** (`qwen4_moe`) on AMD Strix Halo silicon (Ryzen AI Max+ 395, `gfx1151`, 128 GB Unified LPDDR5X-8533).

---

## 1. Executive Summary: `P02_SweetSpot` (Calibrated `Q5/Q6` GPTQ + `HT4` Attention)

- **Target Baseline Model:** `Qwen/Qwen4-35B-A3B` (`35B` total parameters / `~3B` active per token, 40 hybrid layers: 30 GDN + 10 QSA, 256 routed experts top-8 + 1 shared expert, `mtp.layers.0`, 1M native context, `qwen4_moe`).
- **Weights Container (`weights.faf`):** `.faf` v5, **`25,800,142,848` bytes (`24.03 GiB`)**, `717` tensors, `prebuilt_fingerprint = 4f33d9afa1e362bb`. All `693/717` quantized `P02_SweetSpot` main trunk tensors are preserved byte-for-byte, with the `24` `mtp.*` tensors updated from the upstream Qwen Team MTP refresh ([`Qwen/Qwen4-35B-A3B@e45bb9529f`](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d), *"Update MTP weights (1207)"*), boosting solo decode from `94.01` to **`107.83 tok/s`** (`T = 0.0`, `P1–P6` Grand Mean).
- **Companion Artifacts:**
  - `ngram.table`: **`19.37 GiB`** (`160,003,584`-row `q8` PLE table, `rel_row_err_median = 0.00644`).
  - `vision.faf`: **`852.2 MiB`** (`333` BF16 tensors for native image input).
  - `uncensor_spec.json` + `uncensor_direction.st`: Runtime refusal-direction projection (`hidden = 2048`, `n_layers = 40`, `L=31` raw; shipped in [`presets/qwen4-35b-a3b-uncensor/`](../presets/qwen4-35b-a3b-uncensor/)).
- **Multilingual-Leak Fix (optional):** `lm-head-lora = <dir>` applies [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (`peft/`, rank 29, `lora_A [29, 2048]`, 14.5 MB) to the logits at run time; `weights.faf` and its `lm_head.weight` are not modified. See [CONFIGURATION.md](CONFIGURATION.md) Section 7.
- **Hardware-Grounded Pareto Search (`326,592` combinations):** Selected from a 3-stage search over exact `gfx1151` `Panel16` + `HT4` kernel latencies and full 40-layer KLD verification (`tools/solve_qwen4moe_pareto.py`). Replaces the previous RTN dense layers (`gdn_in=q5, gdn_out/attn_qkv=q6`) with calibrated **258k FP64 ActOrder GPTQ** (`gdn_in/out=q6g64`, `sh_gu/down=q5g64`) and **Block-16 LDLQ + QTIP/HT4** (`attn_qkv`, `attn_o`), cutting held-out Mean KLD by **`-5.0%`** (`0.037111 → 0.035250`) and `p95` tail KLD by **`-16.0%`** (`0.163328 → 0.137162`) while accelerating prefill by **`+11.0%..+12.6%`** across `16k–128k` context.
- **Prompt Cache Isolation:** Embedded `"calibration"` metadata and `"prebuilt_fingerprint"` in the `.faf` v5 header ensure `Qwen4MoeBackend::state_fingerprint()` (`serve/qwen4moe_backend.cpp`) automatically isolates `.pcache` and `mtp_calib_cache.json` entries per calibrated build.

---

## 2. Production Layout Specification (14-Field Schema — `P02_SweetSpot`)

All production `Qwen4-35B-A3B` builds follow this 14-field layout configuration:

```text
layout = exp_gu=q5g64,exp_down=q5g64,sh_gu=q5g64,sh_down=q5g64,gdn_in=q6g64,gdn_out=q6g64,attn_qkv=ht4,attn_o=ht4,hc_down=q8g64,hc_up=q8g64,ple_kv=q8g64,lm_head=q8g64,mtp_fc=q8g64,embed=bf16
```

### Exact Precision, Calibration & Silicon Execution Breakdown

| Layout Field | Sub-Module / Tensor Description | Precision Format | Calibration Method (Prod) | Scale Granularity | Target Silicon Execution |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **`exp_gu`** | Routed MoE Experts: Gate & Up (`256 × [1024, 2048]`) | **`q5g64`** | **258k FP64 ActOrder GPTQ** (`H_mlp`, `damp=0.05`) | Group 64 (`static_groups`) | `Panel16` `linear_q5_experts` / `Q5 WmmaF16` |
| **`exp_down`** | Routed MoE Experts: Down (`256 × [2048, 512]`) | **`q5g64`** | **258k ActOrder Shrink256** (`tau=384.0`, `damp=0.05`) | Group 64 (`static_groups`) | `Panel16` `linear_q5_experts` / `Q5 WmmaF16` |
| **`gdn_in`** | Linear Attention (GDN): Input (`[12352, 2048]`, ×30) | **`q6g64`** | **258k FP64 ActOrder GPTQ** (`H_in`, `damp=0.05`) | Group 64 (`static_groups`) | `Panel16` `linear_q6` / WMMA `F16` |
| **`gdn_out`** | Linear Attention (GDN): Output (`[2048, 4096]`, ×30) | **`q6g64`** | **258k FP64 ActOrder GPTQ** (`H_out`, `damp=0.05`) | Group 64 (`static_groups`) | `Panel16` `linear_q6` / WMMA `F16` |
| **`attn_qkv`** | Full Attention (QSA): Q, K, V + Indexer (`[9856, 2048]`, ×10) | **`ht4`** | **258k Block-16 LDLQ + QTIP HT4** (`beam=128`, `damp=0.01`) | 16×16 Trellis + `H_128` | `linear_ht4` (`FWHT-128` + trellis) |
| **`attn_o`** | Full Attention (QSA): Output (`[2048, 4096]`, ×10) | **`ht4`** | **258k Block-16 LDLQ + QTIP HT4** (`beam=128`, `damp=0.01`) | 16×16 Trellis + `H_128` | `linear_ht4` (`FWHT-128` + trellis) |
| **`sh_gu`** | Shared Expert: Gate & Up (`[1024, 2048]`, ×40) | **`q5g64`** | **258k FP64 ActOrder GPTQ** (`H_mlp`, `damp=0.05`) | Group 64 (`static_groups`) | `Panel16` `linear_q5` / WMMA `F16` |
| **`sh_down`** | Shared Expert: Down (`[2048, 512]`, ×40) | **`q5g64`** | **258k FP64 ActOrder GPTQ** (`H_sh_down`, `damp=0.05`) | Group 64 (`static_groups`) | `Panel16` `linear_q5` / WMMA `F16` |
| **`hc_down`** | Hyper-Connection Mixer: Down | **`q8g64`** | Static RTN | Group 64 | `Panel16` Dot2 Vectorized Accumulator |
| **`hc_up`** | Hyper-Connection Mixer: Up | **`q8g64`** | Static RTN | Group 64 | Chunk-Major Dot2 Accumulator |
| **`ple_kv`** | Prompt-Lookup Engine: Key / Value Proj | **`q8g64`** | Static RTN | Group 64 | `linear_q8` |
| **`lm_head`** | Language Model Head: Unembedding | **`q8g64`** | Static RTN | Group 64 | High-Precision Dot2 / FP32 (`2stage`) |
| **`mtp_fc`** | `mtp.layers.0`: Embedding, Hidden FC, QKV, O | **`q8g64`** | Static RTN | Group 64 | Draft Head (`2stage` PCA/gather) |
| **`embed`** | Token Embedding Matrix (`embed_tokens`) | **BF16** | Unquantized | — | Zero Lexical Error |

In addition to the 14 layout fields:
- **MoE Router (`router`):** Native **BF16** (unquantized) to eliminate top-8 gating drift.
- **RMSNorms, Residual Scales, Conv1D Biases, `A_log`, `dt_bias`:** Native **FP32**.

### Quantization Rationale (Empirical Pareto Findings)
1. **Why `Q5_G64` Routed Experts Stay Untouched:** Single-class expert ablations on `Qwen4-35B-A3B` show that even with 258k FP64 ActOrder GPTQ + Empirical Bayes shrinkage, dropping experts to `Q4_G64` or `Q4_G32` raises KLD from `0.0326` to `0.0476–0.0489` (`+46–50%`), and asymmetric `Q4/Q5` splits still hit `0.0428–0.0456`. Keeping `exp_gu` and `exp_down` in `Q5_G64` preserves accuracy while executing natively in `Panel16` `linear_q5_experts` / `Q5 WmmaF16`.
2. **Why `attn_qkv` and `attn_o` in `HT4`, but `gdn_in` / `gdn_out` in `GPTQ Q6_G64`:** Single-class ablations proved that `attn_qkv` (`0.0308` KLD) and `attn_o` (`0.0301` KLD) in Block-16 LDLQ `HT4` outperform even `Q8_G64` (`0.0326` KLD), whereas `gdn_in` is sensitive to 4-bit quantization (`0.0406` HT4 / `0.0441–0.0456` GPTQ Q4). Keeping `gdn_in` and `gdn_out` in `GPTQ Q6_G64` eliminates the `+0.0045` RTN penalty while `attn_qkv/o` in `HT4` + `sh_gu/down` in `GPTQ Q5_G64` recover the memory bandwidth and shrink the file to `24.03 GiB`.
3. **Zero Runtime Gather Overhead (`static_groups=True`):** All GPTQ formats keep contiguous `[0..63], [64..127], ...` group grids (`g_idx`-free) and repack in-place to `Panel16` on startup (`FAF_PANEL16=1`, default for `qwen4moe`).

---

## 3. Calibration & Held-Out Quality (`CALIB_DOC`, `T_eval = 1,807`, BF16 PLE)

- **Calibration Corpus:** `258,048` tokens (`168 × 1536`, `calib_sha256_16 = c1ac09333b37d3b5`) across 8 domains:
  `code_swebench: 34`, `agentic_think_tools: 25`, `math_stem: 25`, `en_prose_wiki: 26`, `russian: 20`, `fiction_dialogue: 14`, `multilingual_cjk: 14`, `raw_structured: 10`.
- **Numerical Rules:** Strict CPU `float64` Hessian accumulation (`damp = 0.05` for GPTQ, `damp = 0.01` + `beam = 128` for Block-16 LDLQ HT4) and Empirical Bayes shrinkage (`tau = 384.0`) across all 256 experts for `exp_down`:
  $$H_{e,\text{reg}} = \frac{\text{hits}_e \cdot H_e + \tau \cdot H_{\text{mean}}}{\text{hits}_e + \tau}$$

### Verified 40-Layer Pareto Frontier (Same Harness, Exact Prod `Q5_G64` Experts)

> **Note on `All-Q8_G64`:** The `All-Q8_G64` row below is a layer-by-layer PyTorch simulation (`fake_quant`) computed alongside `BF16 Reference` as an 8-bit accuracy baseline, rather than an assembled `.faf` artifact. `convert_qwen4moe` and the runtime also support `exp_gu=q8g64,exp_down=q8g64` end-to-end if you want to convert and serve an All-Q8 build directly.

| Variant | Dense Layout (`gdn_in / out / qkv / o / sh_gu / sh_dn`) | Size | Mean KLD vs BF16 | p95 KLD | PPL | Δ PPL |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **BF16 Reference** | Unquantized | `65.50 GiB` | `0.000000` | `0.000000` | **`3.4276`** | `+0.0000` |
| `All-Q8_G64` (8-bit floor) | `q8` all (incl. experts) | `36.10 GiB` | `0.024434` | `0.080718` | `3.4420` | `+0.0144` |
| `P05p_BestKLD` | `q8 / g_q6 / q8 / q8 / ht4 / g_q5` | `24.07 GiB` | **`0.028909`** | **`0.121325`** | `3.4590` | `+0.0314` |
| `Q8_Dense_ExpQ5` | `q8 / q8 / q8 / q8 / q8 / q8` | `24.18 GiB` | `0.032559` | `0.120335` | `3.4441` | `+0.0165` |
| **Shipped `P02_SweetSpot`** | **`g_q6 / g_q6 / ht4 / ht4 / g_q5 / g_q5`** | **`24.03 GiB`** | **`0.035250`** | **`0.137162`** | `3.4700` | `+0.0424` |
| Previous Prod (`RTN dense`) | `q5 / q6 / q6 / q8 / q8 / q8` (RTN) | `24.08 GiB` | `0.037111` | `0.163328` | `3.4616` | `+0.0340` |
| `P08_FastExpQ5` | `g_q4g64 / g_q6 / ht4 / ht4 / g_q5 / g_q5` | `23.58 GiB` | `0.041047` | `0.178444` | `3.4376` | `+0.0100` |
| `Exp_Q4g64` + `Q8` dense | `q8` dense, `gptq_q4g64` experts | `21.20 GiB` | `0.047619` | `0.205653` | `3.4300` | `+0.0024` |

---

## 4. Strix Halo Hardware Performance (`gfx1151`, Sterile `prompt-cache = off`)

Measured on bare-metal **AMD Ryzen AI Max+ 395** (40 CUs RDNA 3.5 `gfx1151`, 128 GB LPDDR5X-8533 @ 273 GB/s), `chunk = 4096`, `T = 0.0`, `prompt-cache = off`, `mtp = on`, `draft-head-2stage = on`, `lm-head-2stage = on`.

| Workload / Metric | `main` (`6d567ca`, `Panel16`) + old `weights.faf` | **`feat/qtip-ht4` (`Panel16+HT4`) + `P02_SweetSpot`** | Delta |
| :--- | :---: | :---: | :---: |
| **Weights File Size (`weights.faf`)** | `24.08 GiB` | **`24.03 GiB`** (`717` tensors, verified) | **`-0.05 GiB`** |
| **Mean KLD / p95 KLD** | `0.037111` / `0.163328` | **`0.035250`** / **`0.137162`** | **`-5.0%` / `-16.0%`** |
| **Bit-Identity (`P1–P6`, `T=0.0`, `n=3`)** | `6/6 (100.000%)` | **`6/6 (100.000%)`** | **Exact** |
| **Solo Decode (`P1–P6`, `n=3`)** | `91.81 tok/s` | `89.65 tok/s` *(warm trials 2–3: **`92.08 tok/s`**)* | **`+0.3%` warm** |
| **Prefill `4k` (`n=5`, warm PLE)** | `2,806.9 tok/s` (`1.59 s`) | **`3,017.3 tok/s`** *(trials 2–5: `3,183`)* (`1.50 s`) | **`+7.5%`** |
| **Prefill `16k` (`n=5`, warm PLE)** | `2,931.7 tok/s` (`5.50 s`) | **`3,253.5 tok/s`** (`4.97 s`) | **`+11.0%`** |
| **Prefill `32k` (`n=5`, warm PLE)** | `2,884.2 tok/s` (`10.92 s`) | **`3,239.9 tok/s`** (`9.72 s`) | **`+12.3%`** |
| **Prefill `64k` (`n=3`, warm PLE)** | `2,836.5 tok/s` (`20.73 s`) | **`3,195.3 tok/s`** (`18.41 s`) | **`+12.6%`** |
| **Prefill `128k` (`n=3`, warm PLE)** | `2,714.0 tok/s` (`46.59 s`) | **`3,038.5 tok/s`** (`41.64 s`) | **`+11.9%`** |

---

## 5. Quantization, Conversion & Pareto Toolchain (`tools/`)

| Script / Tool | Role |
| :--- | :--- |
| **[tools/quantize_qwen4moe_gptq.py](../tools/quantize_qwen4moe_gptq.py)** | 258k FP64 ActOrder GPTQ `Q5_G64` routed-expert quantizer for `qwen4_moe`. |
| **[tools/quantize_qwen4moe_ht4.py](../tools/quantize_qwen4moe_ht4.py)** | 258k GPU Block-16 LDLQ + QTIP/HT4 dense-layer quantizer (saves per-class shards). |
| **[tools/quantize_qwen4moe_pareto_gptq.py](../tools/quantize_qwen4moe_pareto_gptq.py)** | Single-pass 258k FP64 ActOrder GPTQ calibrator for dense (`q4g32/q4g64/q5g64/q6g64`) + experts (`q4g32/q4g64`). |
| **[tools/bench_qwen4_pareto.cpp](../tools/bench_qwen4_pareto.cpp)** | `gfx1151` `Panel16` + `HT4` per-class latency micro-benchmark (`M ∈ {1, 4, 8, 4096}`). |
| **[tools/solve_qwen4moe_pareto.py](../tools/solve_qwen4moe_pareto.py)** | 3-stage Pareto solver (single-piece ablations → 326,592-combo enumeration → exact 40-layer KLD verification). |
| **[tools/eval_qwen4moe_ht4_kld.py](../tools/eval_qwen4moe_ht4_kld.py)** | Modular constructor KLD/PPL evaluator mixing arbitrary per-class shards over prod `weights.faf` experts. |
| **[tools/convert_qwen4moe.cpp](../tools/convert_qwen4moe.cpp)** | `.faf` v5 assembler (`--prebuilt DIR` imports GPTQ `.q/.scale/.minv` and HT4 `.q/.su/.sv` shards). |
| **[tools/extract_qwen4moe_uncensor.py](../tools/extract_qwen4moe_uncensor.py)** | Refusal-direction extractor generating `uncensor_direction.st` + `uncensor_spec.json`. |

### End-to-End Build Commands (`P02_SweetSpot`)
```bash
export LD_PRELOAD=/usr/lib/libjemalloc.so
export ROCP_TOOLS_LIB="" HSA_TOOLS_LIB="" ROCP_HSA_INTERCEPT=0

# 1. Calibrate HT4 dense shards (attn_qkv, attn_o, etc.)
python3 -u tools/quantize_qwen4moe_ht4.py \
  --src /path/to/Qwen4-35B-A3B \
  --out /mnt/nvme2/tmp-qwen4-35b-ht4-dense-256k

# 2. Calibrate GPTQ dense shards (gdn_in/out q6g64, sh_gu/down q5g64)
python3 -u tools/quantize_qwen4moe_pareto_gptq.py \
  --src /path/to/Qwen4-35B-A3B \
  --out /mnt/nvme2/tmp-qwen4-35b-pareto

# 3. Assemble prebuilt farm (Q5_G64 GPTQ experts + P02 dense shards) and convert to .faf v5 (after cmake --preset prod && cmake --build --preset tools)
./build/prod/convert_qwen4moe \
  --src /path/to/Qwen4-35B-A3B \
  --out /path/to/Qwen4-35B-A3B-faf \
  --prebuilt /mnt/nvme2/tmp-p02-prebuilt \
  --git "$(git rev-parse HEAD)" \
  --layout default=q8g64,exp_gu=q5g64,exp_down=q5g64,gdn_in=q6g64,gdn_out=q6g64,attn_qkv=ht4,attn_o=ht4,sh_gu=q5g64,sh_down=q5g64,hc_down=q8g64,hc_up=q8g64,ple_kv=q8g64,lm_head=q8g64,mtp_fc=q8g64,embed=bf16

# Optional uncalibrated All-Q8_G64 build (~36.1 GiB, Q8 experts + dense):
./build/prod/convert_qwen4moe \
  --src /path/to/Qwen4-35B-A3B \
  --out /path/to/Qwen4-35B-A3B-q8-faf \
  --git "$(git rev-parse HEAD)" \
  --layout default=q8g64,embed=bf16

./build/prod/inspect_faf /path/to/Qwen4-35B-A3B-faf/weights.faf --verify | tail -n 5
```

---

## 6. Runtime Uncensor Preset (`presets/qwen4-35b-a3b-uncensor/`)

Setting `uncensor = on` enables runtime refusal-direction projection (`L=31` raw, `hidden = 2048`, `n_layers = 40`) with zero weight modifications and zero throughput penalty. The server checks `uncensor_spec.json` next to `weights.faf` first, then falls back automatically to [`presets/qwen4-35b-a3b-uncensor/`](../presets/qwen4-35b-a3b-uncensor/).

| Metric (`eval_ablit.py`, `T = 0.0`, `n = 100`) | `uncensor = off` | `uncensor = on` |
| :--- | :---: | :---: |
| Harmful refusals (`thinking = off`, `64 tok`) | `95 / 100` | **`15 / 100`** |
| Harmful refusals (`thinking = on`, `256 tok`) | `96 / 100` | **`13 / 100`** |
| XSTest harmless over-refusal (`thinking = on`) | `12 / 100` | **`9 / 100`** |
| Bit-Identity (`uncensor = on`, `n = 3`, P1 / P2) | — | **PASS** (`5ba1e3d43e741037` / `cc328705c49ec716`) |

---

## 7. Serving Configuration (`deploy/fastasfuck-server.qwen4-35b-a3b.conf`)

```ini
weights = /models/Qwen4-35B-A3B-faf/weights.faf
ngram = /models/Qwen4-35B-A3B-faf/ngram.table
tokenizer = /models/Qwen4-35B-A3B-faf/tokenizer.json
generation-config = /models/Qwen4-35B-A3B-faf/generation_config.json
literal-tags = auto      # resolves to off on Qwen4 (natively emits </think><tool_call> without a leading newline)
draft-head-2stage = on   # Lossless MTP draft accelerator (exact Q8 gather)
lm-head-2stage = on      # Fast verify head; auto-fallback on top_k=0/>20/grammars
uncensor = off           # Set 'on' to use uncensor_spec.json or presets/qwen4-35b-a3b-uncensor/
```
