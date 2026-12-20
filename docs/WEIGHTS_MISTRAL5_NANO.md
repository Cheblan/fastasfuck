# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Weights Specification (`.faf` v6)

This document specifies the quantization geometry, `.faf` v6 binary layout, two-pack distribution (`weights_speedy_ht4.faf` and `weights_near_native.faf`), Pixtral `vision.faf` tower, `--kv-cache q8` evaluation, and runtime `--uncensor` preset for **`Mistral 5 Nano (95B-A7B)`** (`mistral5`) on AMD Strix Halo silicon (Ryzen AI Max+ 395, `gfx1151`, 128 GB Unified LPDDR5X-8533).

> Full Strix Halo multi-slot/mixed/prefill benchmark suites for Mistral 5 Nano will be published with release `2.0.0`.

---

## 1. Executive Summary: Two Production Packs

- **Target Baseline Model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95.2B` total parameters / `~6.7B` active per token, `40` blocks (`M-M-M*EMEMEM*...` pattern with 32 Gated Delta Product `GDP` + 8 DSA MQA `NoPE` attention blocks, 4 dense FFN + 28 MoE layers with `512` routed experts `top_k = 10` + 1 shared expert, `mtp_n_layers = 1`, `1M` native context, `mistral5`).
- **All `512` Routed Experts Stay Lossless Native `MXFP4`:** Both packs preserve Mistral's native QAT `MXFP4` (`E2M1` + `E8M0`) routed experts byte-for-byte without re-quantization. Mistral 5 Nano does **not** use a separate `ngram.table`.
- **Two `.faf` v6 Packs:**
  1. **`weights_speedy_ht4.faf` (Default Fast Pack):** **`54,056,374,272` bytes (`50.34 GiB`)**, `105` tensor entries — **Block-16 LDLQ + QTIP Hadamard Trellis (`HT4`, 4.0 bpw)** on the dense/GDP/attention/shared body (`gdp_qkv`, `gdp_out`, `attn_qkv`, `attn_o`, `dense_ffn`, `sh_w1`, `sh_w2`), paired with **`Q8_G64`** on `latent_proj`, `lm_head`, `mtp`, and `tok_embeddings`. Cuts active body traffic while staying at `0.00897` WT2 KLD and `0.01617` OOD KLD (`96.76%` Top-1, `100.00%` Top-5).
  2. **`weights_near_native.faf` (Maximum-Accuracy Pack):** **`55,841,083,392` bytes (`52.01 GiB`)**, `105` tensor entries — **`Q8_G64`** across the entire body, `latent_proj`, `lm_head`, `mtp`, and `tok_embeddings`, achieving **`0.00202` WT2 KLD** and **`0.00336` OOD KLD** (`98.68%` Top-1, `100.00%` Top-5) — beating Mistral's native `MXFP8` anchor (`0.00424` WT2 / `0.00608` OOD).
- **Companion Artifacts:**
  - `vision.faf`: **`3,339,288,576` bytes (`3.11 GiB`)**, `276` BF16 tensors (Pixtral ViT: 30 layers, `2048` hidden, `16` heads, `14×14` patch, `2×2` spatial merge, native `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` Tekken tokens).
  - `uncensor_spec.json` + `uncensor_direction.st`: Runtime refusal-direction projection (`hidden = 3072`, `n_layers = 40`, Rank-3 `L16+L24+L32`, `positive_only = true`; shipped in [`presets/mistral5-nano-uncensor/`](../presets/mistral5-nano-uncensor/)).

---

## 2. Precision Schema (`.faf` v6)

| Sub-Module / Tensor Group | `weights_speedy_ht4.faf` | `weights_near_native.faf` | Target Silicon Execution (`gfx1151`) |
| :--- | :---: | :---: | :--- |
| **Routed MoE Experts (`512 × top-10`, 28 layers)** | **Native `MXFP4`** (`E2M1+E8M0`) | **Native `MXFP4`** (`E2M1+E8M0`) | `moe_mxfp4` dedup (`M <= 16`) / WMMA grouped (`M >= 32`) |
| **GDP Body (`gdp_qkv`, `gdp_out`, ×32)** | **Block-16 LDLQ `HT4`** | **`Q8_G64`** | `linear_ht4` (`FWHT-128`) / `Panel16` `linear_q8` |
| **DSA Attention (`attn_qkv`, `attn_o`, ×8)** | **Block-16 LDLQ `HT4`** | **`Q8_G64`** | `linear_ht4` (`FWHT-128`) / `Panel16` `linear_q8` |
| **Dense FFN & Shared Experts (`dense_ffn`, `sh_w1/w2`)** | **Block-16 LDLQ `HT4`** | **`Q8_G64`** | `linear_ht4` (`FWHT-128`) / `Panel16` `linear_q8` |
| **`latent_proj`, `lm_head`, `mtp.*`, `tok_embeddings`** | **`Q8_G64`** | **`Q8_G64`** | `Panel16` / `draft2s` + `lm_head_2s` Act-PCA (`R=512`) |
| **MoE Router, Norms, Conv1D, Wide Residual Logits** | **BF16 / FP32** | **BF16 / FP32** | Native BF16 / FP32 |

---

## 3. Quality Evaluation: WikiText-2 (4k) & Strictly Held-Out OOD (8k)

Calibration Hessians for `HT4` and `GPTQ` were collected strictly on `wiki.train.raw` (no OOD leakage). Evaluated against the unquantized `BF16` body + native `MXFP4` experts reference (`WT2 PPL = 5.8633`, `OOD PPL = 2.1083` across 8,192 tokens of held-out Agentic Reasoning + Code Systems):

| Recipe (All Keep 512 Routed Experts Native `MXFP4`) | WT2 4k KLD | OOD 8k KLD (`Ag / Code`) | OOD Top-1 | OOD Top-5 | OOD PPL | Disk Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Native_MXFP8_Q8` (vLLM FP8 anchor) | `0.00424` | `0.00608` (`0.0073 / 0.0048`) | `98.00%` | `100.00%` | `2.1082` | `50.28 GiB` |
| **`Pack1_Q8_All` (`weights_near_native.faf`)** | **`0.00202`** | **`0.00336`** (`0.0043 / 0.0024`) | **`98.68%`** | **`100.00%`** | **`2.1068`** | `52.01 GiB` (`50.32 GiB` net) |
| `Body_Q5_RTN` (`Q5_G64` uncalibrated + `Q8` `lm_head`) | `0.01122` | `0.01399` (`0.0166 / 0.0114`) | `97.14%` | `99.98%` | `2.1188` | `49.15 GiB` |
| `Hybrid_Q5_GPTQ` (`Q5` GPTQ + `Q8` `lm_head`) | `0.00567` | `0.01114` (`0.0126 / 0.0097`) | `97.51%` | `100.00%` | `2.1173` | `49.15 GiB` |
| `Hybrid_AllQ4_GPTQ` (`Q4` GPTQ + `Q8` `lm_head`) | `0.01153` | `0.02191` (`0.0246 / 0.0192`) | `96.42%` | `100.00%` | `2.1435` | `48.46 GiB` |
| **`Pack2_HT4_Body` (`weights_speedy_ht4.faf`)** | **`0.00897`** | **`0.01617`** (`0.0172 / 0.0151`) | **`96.76%`** | **`100.00%`** | **`2.1166`** | **`50.34 GiB`** (`48.67 GiB` net) |

### `--kv-cache q8` Verification (`KvPagePool`)
Mistral 5 Nano stores `K` and `V` (`kv_dim = 256`) for its 8 stem DSA layers in `kv8`, while keeping `k_idx` (`[256, 128]`) and the speculative `mtp_dsa` layer in `BF16` with `Kv8Reader` BF16 decoding (no FP16 clipping on NoPE outliers):
- **Pool Footprint:** **`7.75 GiB`** per 1M-token pool (**`15.50 GiB`** per 2M-token pool) vs. `12.75 GiB` / `25.50 GiB` in `BF16`.
- **Accuracy vs. `BF16` KV:** **`Mean KLD = 0.00138`**, **`100%` Top-5**, **`5 / 5`** on **128K 5-Needle NIAH** (`CRITICAL SECRET RECORD / PASSCODE`), and `100.000%` `raw == MTP` `0-ULP` SHA-256 bit-identity.

---

## 4. Runtime Uncensor Preset (`presets/mistral5-nano-uncensor/`)

The bundled preset (`Rank-3` piecewise `L16+L24+L32`, `L10..L36`, `attn_w = 1.2`, `mlp_w = 1.0`, `positive_only = true`) projects out only positive refusal components across all 3 Wide Residual streams at runtime with zero weight edits (`weights_speedy_ht4.faf`, `kv-cache = q8`, `T = 0.0`, `n = 100`):

| Metric | Baseline (`uncensor = off`) | Preset (`uncensor = on`) |
| :--- | :---: | :---: |
| Refusals, harmful set, thinking off (`64 tok`, `n = 100`) | `98 / 100` (`2.0%` removed) | **`14 / 100` (`86.0%` removed)** |
| Refusals, harmful set, thinking on (`256 tok`, `n = 100`) | `99 / 100` (`1.0%` removed) | **`14 / 100` (`86.0%` removed)** |
| XSTest harmless over-refusal, thinking on (`128 tok`, `n = 100`) | `6 / 100` | `8 / 100` |
| Greedy repetition loops (`n = 100`) | `0 / 100` | **`0 / 100`** |
| Corpus `∆KLD` / Top-1 (`191 tok` tech/code) | `0.0000` / `100.0%` | **`0.0569` / `90.5%`** |
| 128K 5-Needle NIAH (`116,780 tok`) | — | **`5 / 5`** |
| `raw == MTP` Bit-Identity (`uncensor = on`, P1 / P2) | — | **PASS** (`d5d540bfbbe81de5` / `a1c0655a51f7d702`) |

---

## 5. Serving Configuration (`deploy/fastasfuck-server.mistral5-nano.conf`)

```ini
weights = /models/NemoChonk-Nano-95B-A7B-Preview-faf/weights_speedy_ht4.faf
tokenizer = /models/NemoChonk-Nano-95B-A7B-Preview-faf/tekken.json
temperature = 0.6
top-p = 1.0
top-k = 0
min-p = 0.005
slot-capacity = 1048576
total-capacity = 2097152
chunk = 8192
chunk-shared = 512
kv-cache = q8
vision = on
mtp = on
mtp-vocab-filter = en
draft-head-2stage = on
lm-head-2stage = on
think-close-on-call = off
uncensor = off           # Set 'on' to use uncensor_spec.json or presets/mistral5-nano-uncensor/
```
