# Qwen4-35B-A3B Weights Specification (`.faf`) & Calibrated Q5/Q6/Q8 GPTQ Guide

> Looking for **`Qwen 3.8-Flash-Next (125B)`**? See [`WEIGHTS_QWEN3.8_FLASH_NEXT.md`](WEIGHTS_QWEN3.8_FLASH_NEXT.md).

This document specifies the quantization geometry, `.faf` binary layout, 258k FP64 ActOrder GPTQ calibration pipeline, hardware performance, and runtime uncensor preset for **`Qwen4-35B-A3B`** (`qwen4_moe`) on AMD Strix Halo silicon (Ryzen AI Max+ 395, `gfx1151`, 128 GB Unified LPDDR5X-8533).

---

## 1. Executive Summary: Calibrated `Q5_G64` Experts + `Q5/Q6/Q8` Dense Layout

- **Target Baseline Model:** `Qwen/Qwen4-35B-A3B` (`35B` total parameters / `~3B` active per token, 40 hybrid layers: 30 GDN + 10 QSA, 256 routed experts top-8 + 1 shared expert, `mtp.layers.0`, 1M native context, `qwen4_moe`).
- **Weights Container (`weights.faf`):** `.faf` v4, **`25,858,129,920` bytes (`24.08 GiB`)**, `prebuilt_fingerprint = 7529be19e585e81b`.
- **Companion Artifacts:**
  - `ngram.table`: **`19.37 GiB`** (`160,003,584`-row `q8` PLE table, `rel_row_err_median = 0.00644`).
  - `vision.faf`: **`852.2 MiB`** (`333` BF16 tensors for native image input).
  - `uncensor_spec.json` + `uncensor_direction.st`: Runtime refusal-direction projection (`hidden = 2048`, `n_layers = 40`, `L=31` raw; shipped in [`presets/qwen4-35b-a3b-uncensor/`](../presets/qwen4-35b-a3b-uncensor/)).
- **258k FP64 ActOrder GPTQ (`static_groups=True`):** Calibrating all 256 routed experts (`exp_gu`, `exp_down` in `q5g64`) over `258,048` 8-domain tokens with CPU FP64 Hessians and Empirical Bayes shrinkage (`tau = 384.0`) cuts held-out KLD vs. RTN by **`-12.0%`** (`0.040585 → 0.035700`) with **zero `g_idx` gather overhead**.
- **Prompt Cache Isolation:** Embedded `"calibration"` metadata and `"prebuilt_fingerprint"` in the `.faf` v4 header ensure `Qwen4MoeBackend::state_fingerprint()` (`serve/qwen4moe_backend.cpp`) automatically isolates `.pcache` and `mtp_calib_cache.json` entries per calibrated build.

---

## 2. Production Layout Specification (14-Field Schema)

All production `Qwen4-35B-A3B` builds follow this 14-field layout configuration:

```text
layout = exp_gu=q5g64,exp_down=q5g64,sh_gu=q8g64,sh_down=q8g64,gdn_in=q5g64,gdn_out=q6g64,attn_qkv=q6g64,attn_o=q8g64,hc_down=q8g64,hc_up=q8g64,ple_kv=q8g64,lm_head=q8g64,mtp_fc=q8g64,embed=bf16
```

### Exact Precision, Calibration & Silicon Execution Breakdown

| Layout Field | Sub-Module / Tensor Description | Precision Format | Calibration Method (Prod) | Scale Granularity | Target Silicon Execution |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **`exp_gu`** | Routed MoE Experts: Gate & Up (`256 × [1024, 2048]`) | **`q5g64`** | **258k FP64 ActOrder GPTQ** (`H_mlp`, `damp=0.05`) | Group 64 (`static_groups`) | `linear_q5_experts` (`192.2 GB/s`) / `Q5 WmmaF16` |
| **`exp_down`** | Routed MoE Experts: Down (`256 × [2048, 512]`) | **`q5g64`** | **258k ActOrder Shrink256** (`tau=384.0`, `damp=0.05`) | Group 64 (`static_groups`) | `linear_q5_experts` (`192.2 GB/s`) / `Q5 WmmaF16` |
| **`gdn_in`** | Linear Attention (GDN): Input | **`q5g64`** | Static RTN | Group 64 | `linear_q5` / `Q5 WmmaF16` |
| **`gdn_out`** | Linear Attention (GDN): Output | **`q6g64`** | Static RTN | Group 64 | `linear_q6` / WMMA `F16` |
| **`attn_qkv`** | Full Window Attention: Q, K, V | **`q6g64`** | Static RTN | Group 64 | `linear_q6` / WMMA `F16` |
| **`attn_o`** | Full Window Attention: Output | **`q8g64`** | Static RTN | Group 64 | `linear_q8` / Dot2 |
| **`sh_gu`** | Shared Expert: Gate & Up | **`q8g64`** | Static RTN | Group 64 | `linear_q8` / Dot2 |
| **`sh_down`** | Shared Expert: Down | **`q8g64`** | Static RTN | Group 64 | `linear_q8` / Dot2 |
| **`hc_down`** | Hyper-Connection Mixer: Down | **`q8g64`** | Static RTN | Group 64 | Dot2 Vectorized Accumulator |
| **`hc_up`** | Hyper-Connection Mixer: Up | **`q8g64`** | Static RTN | Group 64 | Dot2 Vectorized Accumulator |
| **`ple_kv`** | Prompt-Lookup Engine: Key / Value Proj | **`q8g64`** | Static RTN | Group 64 | `linear_q8` |
| **`lm_head`** | Language Model Head: Unembedding | **`q8g64`** | Static RTN | Group 64 | High-Precision Dot2 / FP32 |
| **`mtp_fc`** | `mtp.layers.0`: Embedding & Hidden FC | **`q8g64`** | Static RTN | Group 64 | Draft Head (`2stage` PCA/gather) |
| **`embed`** | Token Embedding Matrix (`embed_tokens`) | **BF16** | Unquantized | — | Zero Lexical Error |

In addition to the 14 layout fields:
- **MoE Router (`router`):** Native **BF16** (unquantized) to eliminate top-8 gating drift.
- **RMSNorms, Residual Scales, Conv1D Biases, `A_log`, `dt_bias`:** Native **FP32**.

### Quantization Rationale: Why `Q5_G64` + `q5g64 gdn_in / q6g64 gdn_out+attn_qkv`?
1. **`Q4_G128` Experts Degrade 35B (`0.061–0.080` KLD):** On `Qwen4-35B-A3B` (256 smaller experts), `Q4_G128` experts jump to `0.0802` Mean KLD in RTN (`0.0614` even with GPTQ, `92.5–93.2%` Top-1). Moving routed experts to **`Q5_G64`** cuts KLD in half (`0.0357` GPTQ, `95.3%` Top-1, `99.7%` Top-5) while running at **`192.2 GB/s`** in `linear_q5_experts` and executing native `Q5 WmmaF16` prefill (`2,967 tok/s` @ 4k, `3,097 tok/s` @ 16k).
2. **`q5g64 gdn_in` + `q6g64 gdn_out, attn_qkv`:** `hipEventRecord` profiling showed `gdn_in + gdn_out + attn_qkv` in `q8g64` consumed `6.93 ms` (`38.0%` of the decode step, `1,229 MB/token`). Compressing them saves **`380 MB/token`** (`-2.33 ms` bare verify step: `17.27 ms → 14.94 ms`, **`+15.6%`** bare speed = `66.9 tok/s` bare) for only `+0.00086` RTN KLD delta (`PPL` improves `3.473 → 3.446`).
3. **Zero Speed Overhead (`static_groups=True`):** Column error compensation uses activation importance ordering (`ActOrder`) while keeping static contiguous `[0..63], [64..127], ...` group grids (`g_idx`-free).

---

## 3. Calibration & Held-Out Quality (`CALIB_DOC`, `T_eval = 1,807`, BF16 PLE)

- **Calibration Corpus:** `258,048` tokens (`168 × 1536`, `calib_sha256_16 = c1ac09333b37d3b5`) across 8 domains:
  `code_swebench: 34`, `agentic_think_tools: 25`, `math_stem: 25`, `en_prose_wiki: 26`, `russian: 20`, `fiction_dialogue: 14`, `multilingual_cjk: 14`, `raw_structured: 10`.
- **Numerical Rules:** Strict CPU `float64` Hessian accumulation (`H_mlp` `2048 × 2048`, `damp = 0.05`) for `exp_gu`, and Empirical Bayes shrinkage (`tau = 384.0`, `damp = 0.05`) across all 256 experts for `exp_down`:
  $$H_{e,\text{reg}} = \frac{\text{hits}_e \cdot H_e + \tau \cdot H_{\text{mean}}}{\text{hits}_e + \tau}$$

| Model / Variant | Weights Size | Mean KLD vs BF16 | p95 KLD | PPL | Δ PPL vs BF16 | Top-1 vs BF16 | Top-5 vs BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BF16 Reference (Unquantized)** | `65.50 GiB` | `0.000000` | `0.000000` | **`3.428`** | `+0.000` | **`100.0%`** | **`100.0%`** |
| `All-Q8_G64` (8-bit floor reference) | `36.10 GiB` | `0.024434` | `0.080718` | `3.442` | `+0.015` | `95.6%` | `99.9%` |
| Unsloth `UD-Q5_K_XL` (41× `Q6_K` down + `Q5_K`/`Q6_K` gu) | `25.80 GiB` | `0.026005` | `0.092131` | `3.411` | `-0.017` | `95.8%` | `99.9%` |
| `RTN Q4_G128` + `Q8_G64` dense | `19.74 GiB` | `0.080227` | `0.305137` | `3.475` | `+0.048` | `92.5%` | `99.4%` |
| `GPTQ Q4_G128` + `Q8_G64` dense | `19.74 GiB` | `0.061362` | `0.247198` | `3.433` | `+0.005` | `93.2%` | — |
| `RTN Q5_G64` + `Q8_G64` dense | `24.54 GiB` | `0.038791` | `0.127919` | `3.473` | `+0.046` | `94.9%` | `99.7%` |
| `RTN Q5_G64` + `Q5g64 gdn_in` + `Q6` dense | `24.16 GiB` | `0.039653` | `0.151834` | `3.446` | `+0.018` | `94.1%` | `99.8%` |
| **258k `FP64 ActOrder GPTQ Q5_G64` (`Q8_G64` dense)** | `24.67 GiB` | **`0.035700`** | **`0.116573`** | **`3.439`** | **`+0.012`** | **`95.3%`** | **`99.7%`** |

*(Shipped `weights.faf` is **`24.08 GiB`** (`25,858,129,920 B`), combining the exact 258k `FP64 ActOrder GPTQ Q5_G64` experts with `gdn_in=q5g64, gdn_out=q6g64, attn_qkv=q6g64`.)*

---

## 4. Strix Halo Hardware Performance (`gfx1151`, Sterile `prompt-cache = off`)

| Workload / Metric | `Base_Q8den` (`24.46 GiB`) | **Shipped `Q5g64_gdnin+Q6` (`24.08 GiB`)** | Delta |
| :--- | :---: | :---: | :--- |
| `solo_v[1]` (bare 1-token forward, `mtp_calib`) | `17.27 ms` (`57.9 tok/s`) | **`14.94 ms`** (**`66.9 tok/s`** bare) | **`-2.33 ms` (`+15.6%`)** |
| **Solo MTP P1** (`512 tok`, `T=0.0`, `n=3`) | `90.18 tok/s` | **`97.20 ± 0.82 tok/s`** (warm **`97.71 tok/s`**) | **`+7.6%`** |
| **Solo MTP P2** (`512 tok`, `T=0.0`, `n=3`) | `91.54 tok/s` | **`95.71 ± 2.17 tok/s`** (warm **`96.98 tok/s`**) | **`+5.2%`** |
| **4-Slot Concurrent MTP** (`P1–P4 × 512`, `n=3`) | `147.84 ± 2.52 tok/s` | **`150.89 ± 5.54 tok/s`** (warm **`153.62 ± 3.88`**, peak **`157.93 tok/s`**) | **`40–44 tok/s` per slot** |
| **Cold Prefill (`Q5 WmmaF16`, 4k / 16k, `n=3`)** | `~2,175–2,250 tok/s` | **`2,967 ± 8 tok/s`** (`4k`) / **`3,097 ± 21 tok/s`** (`16k`) | **`+40%` prefill** |
| **Bit-Identity (`T=0.0`, `3/3` SHA-256)** | `100.000% PASS` | **`100.000% PASS`** (`a8325d44734df79a` / `39d9bb4315a872f7`) | Exact |

---

## 5. Quantization, Conversion & Uncensor Toolchain (`tools/`)

| Script / Tool | Role |
| :--- | :--- |
| **[tools/quantize_qwen4moe_gptq.py](../tools/quantize_qwen4moe_gptq.py)** | GPU/CPU-FP64 ActOrder GPTQ quantizer & bit-exact `Q5_G64` / `Q4_G128` shard builder for `qwen4_moe`. |
| **[tools/convert_qwen4moe.cpp](../tools/convert_qwen4moe.cpp)** | `.faf` v4 assembler (`--prebuilt DIR` merges GPTQ shards with RTN layers into `weights.faf`). |
| **[tools/sim_qwen4moe_quant.py](../tools/sim_qwen4moe_quant.py)** | Exact `Qwen4Moe` BF16/fake-quant forward engine and held-out `CALIB_DOC` evaluator. |
| **[tools/sim_qwen4moe_gptq.py](../tools/sim_qwen4moe_gptq.py)** | `Qwen4Moe` GPTQ / Empirical Bayes shrinkage ablation simulator. |
| **[tools/solve_qwen4moe_quant.py](../tools/solve_qwen4moe_quant.py)** | Multi-objective Pareto solver over `qwen4_moe` bit-width recipes and DRAM footprints. |
| **[tools/extract_qwen4moe_uncensor.py](../tools/extract_qwen4moe_uncensor.py)** | Refusal-direction extractor generating `uncensor_direction.st` + `uncensor_spec.json`. |

### End-to-End Build Commands
```bash
export LD_PRELOAD=/usr/lib/libjemalloc.so
export ROCP_TOOLS_LIB="" HSA_TOOLS_LIB="" ROCP_HSA_INTERCEPT=0

python3 -u tools/quantize_qwen4moe_gptq.py \
  --src /path/to/Qwen4-35B-A3B-BF16 \
  --out /mnt/nvme2/tmp-qwen4moe-gptq-q5

./build/strix/convert_qwen4moe \
  --src /path/to/Qwen4-35B-A3B-BF16 \
  --out /path/to/Qwen4-35B-A3B-faf \
  --prebuilt /mnt/nvme2/tmp-qwen4moe-gptq-q5 \
  --git "$(git rev-parse --short HEAD)" \
  --layout exp_gu=q5g64,exp_down=q5g64,sh_gu=q8g64,sh_down=q8g64,gdn_in=q5g64,gdn_out=q6g64,attn_qkv=q6g64,attn_o=q8g64,hc_down=q8g64,hc_up=q8g64,ple_kv=q8g64,lm_head=q8g64,mtp_fc=q8g64,embed=bf16

./build/strix/inspect_faf /path/to/Qwen4-35B-A3B-faf/weights.faf | head -n 20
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
literal-tags = off       # Qwen4 natively emits </think><tool_call> without a leading newline
draft-head-2stage = on   # Lossless MTP draft accelerator (exact Q8 gather)
lm-head-2stage = on      # Fast verify head; auto-fallback on top_k=0/>20/grammars
uncensor = off           # Set 'on' to use uncensor_spec.json or presets/qwen4-35b-a3b-uncensor/
```
