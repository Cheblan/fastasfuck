# fastasfuck

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-6f42c1"></a>
  <img alt="Platform: Arch Linux, AMD Strix Halo (gfx1151)" src="https://img.shields.io/badge/platform-Arch%20Linux%20%C2%B7%20Strix%20Halo%20gfx1151-1abc9c">
  <a href="https://huggingface.co/collections/Cheblan/fastasfuck-quantizations"><img alt="Hugging Face Collection" src="https://img.shields.io/badge/weights-Hugging%20Face%20Collection-ffcc4d"></a>
  <a href="https://github.com/Cheblan/fastasfuck"><img alt="Repository" src="https://img.shields.io/badge/github-fastasfuck-blue"></a>
</p>

<h2 align="center">High-Throughput Multi-Agent LLM Engine for AMD Strix Halo.<br>Unified Memory · Up to 1M Context · Native Responses API</h2>

<p align="center">
Engineered specifically for the AMD Strix Halo unified memory architecture.<br>
Designed for heavy concurrent coding workloads (OpenCode 2, Codex CLI, Cursor) without multi-second decode stalls.
</p>

| Metric | Qwen4-35B-A3B (`P02_SweetSpot` HT4+Q5/Q6 + `1207` MTP, `2s-pca`, `suffix`) | Qwen 3.8 Flash Next 125B (`Hybrid Q6`, `2s-pca`, `suffix`) |
|---|---|---|
| **Multi-Agent Decode (4 slots)** | **155.9 tok/s** aggregate mean (**44.7/slot**) | **115.7 tok/s** aggregate mean (**33.7/slot**) |
| **Solo Decode (T = 0.0)** | **126.8 tok/s** (P2) · **118.6 tok/s** (P3) · **107.83 tok/s** Mean | **97.8 tok/s** (P2) · **92.0 tok/s** (P1) · **78.27 tok/s** Mean |
| **Agentic Tool-Call (`E1–E11`, suffix on)** | **167.2 tok/s** Mean (**+8.1%** vs suffix off; up to **221.2 tok/s** on E5) | **123.1 tok/s** Mean (up to **183.5 tok/s** on E4, **+25.1%** on E5) |
| **Prefill Bandwidth (16k / 128k)** | **3,246.8 tok/s** (16k) · **3,049.3 tok/s** (128k) | **1,805.3 tok/s** (16k) · **1,723.4 tok/s** (128k) |
| **Mixed Concurrency (3D + 1P)** | **14.2 tok/s** decode/slot · **2,248.0 tok/s** prefill (p95 **413 ms**) | **9.8 tok/s** decode/slot · **1,253.3 tok/s** prefill (p95 **753 ms**) |
| **Context Window** | **1M tokens native** (`1,048,576`, Q8 chunked KV cache) | **262,144 native** · **512k with YaRN** (`rope-yarn-factor = 2`, Q8 chunked KV cache) |
| **Bit-Identity Law** | **100.000% exact SHA-256 determinism** (`prompt-cache = off`) | **100.000% exact SHA-256 determinism** (`prompt-cache = off`) |
| **Agent Protocol** | **OpenAI Responses API (`/v1/responses`)** over HTTP & WebSocket | **OpenAI Responses API (`/v1/responses`)** over HTTP & WebSocket |

---

## Supported Models

fastasfuck natively supports two production hybrid GDN/QSA MoE models on AMD Strix Halo:

| Model | Backend | Geometry | Weights (`weights.faf` + `ngram.table`) | Default Config | Key Notes |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4moe` | 35B total / 3B active · 40 layers · 256 experts (top-8) | **24.0 GiB** (`P02_SweetSpot`: `exp/sh=Q5g64`, `gdn=Q6g64`, `attn=HT4`, `1207` MTP) + **19.4 GiB** | [`deploy/fastasfuck-server.qwen4-35b-a3b.conf`](deploy/fastasfuck-server.qwen4-35b-a3b.conf) | Fastest prefill (~3,247 tok/s) & agentic suffix drafting (~167.2 tok/s E1–E11); `literal-tags = off`; optional runtime `uncensor = on` |
| **Qwen 3.8 Flash Next** | `qwen4exp` | 125B total / 6B active · 48 layers · 512 experts (top-10) | **65.5 GiB** (Hybrid Q6) + **48.3 GiB** | [`deploy/fastasfuck-server.qwen3.8-flash-next.conf`](deploy/fastasfuck-server.qwen3.8-flash-next.conf) | Multi-step chained MTP (~3.9–4.2 tok/verify on code/math); `literal-tags = on` |

---

## Production Verification & Performance (1.7.1)

All 1.7.1 benchmarks were executed on bare metal running Arch Linux (Kernel 7.3-zen) on AMD Strix Halo (`gfx1151`, 128 GB LPDDR5X-8533) with `ttm.pages_limit=31457280 amdgpu.gttsize=122880 amd_iommu=off transparent_hugepage=madvise`, `--prompt-cache off`, `--prefill-yield 2`, `--draft-head-2stage on`, `--lm-head-2stage on`, and `--suffix-draft on` (`Qwen4-35B-A3B` on `P02_SweetSpot` HT4 v5 + `1207` MTP weights with `--uncensor on`).

Raw 1.7.1 JSON artifacts:
- **Qwen4-35B-A3B:** [`docs/benchmarks/1.7.1/qwen4-35b-a3b/`](docs/benchmarks/1.7.1/qwen4-35b-a3b/)
- **Qwen 3.8 Flash Next (125B):** [`docs/benchmarks/1.7.1/qwen3.8-flash-next/`](docs/benchmarks/1.7.1/qwen3.8-flash-next/)
- Methodology & reproducibility scripts: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (legacy baselines in [`docs/benchmarks/1.7.0/`](docs/benchmarks/1.7.0/), [`docs/benchmarks/1.5.0/`](docs/benchmarks/1.5.0/), and [`docs/benchmarks/1.0.0/`](docs/benchmarks/1.0.0/)).

### 1. Single-Stream (Solo) Performance & Determinism
*1 Active Slot, Greedy Decoding (T = 0.0), n = 5 consecutive sterile trials with `prompt-cache = off` (+ 1 untimed warmup).*

| Task | Domain / Subject | Qwen4-35B-A3B (`tok/s`, TTFT, SHA-256) | Qwen 3.8 Flash Next (`tok/s`, TTFT, SHA-256) |
|---|---|---|---|
| **P1** | Systems & Concurrency (Python 3.12 DAG) | **104.82 ± 0.02 tok/s** · 59.7 ms · `eb4991...` (100%) | **91.99 ± 0.02 tok/s** · 87.3 ms · `2bdbe9...` (100%) |
| **P2** | Formal Mathematics (Riemann-Lebesgue) | **126.76 ± 0.09 tok/s** · 54.0 ms · `cdc8bf...` (100%) | **97.76 ± 0.01 tok/s** · 82.7 ms · `335c76...` (100%) |
| **P3** | Linux Kernel Internals (4-Level Page Walk) | **118.62 ± 0.08 tok/s** · 60.2 ms · `ae5ba0...` (100%) | **71.35 ± 0.02 tok/s** · 91.5 ms · `bce4a9...` (100%) |
| **P4** | Russian Technical Translation & Stylistics | **101.35 ± 0.02 tok/s** · 58.4 ms · `71a586...` (100%) | **72.12 ± 0.01 tok/s** · 93.4 ms · `6648c4...` (100%) |
| **P5** | Adversarial Abstention & Tool Dispatch | **102.08 ± 0.02 tok/s** · 59.1 ms · `556a59...` (100%) | **68.47 ± 0.01 tok/s** · 96.2 ms · `59a66b...` (100%) |
| **P6** | Agentic Engine Architecture & DRR Arbiter | **93.37 ± 0.02 tok/s** · 62.1 ms · `0ddc86...` (100%) | **67.91 ± 0.01 tok/s** · 96.0 ms · `df573a...` (100%) |
| **MEAN** | **Grand Mean Across All Prompts** | **107.83 tok/s** · **58.9 ms** · **100.000% MATCH** | **78.27 tok/s** · **91.2 ms** · **100.000% MATCH** |

*Note on Qwen4-35B-A3B `1207` MTP Update:* Updating the 24 `mtp.*` tensors from the upstream Qwen Team `1207` release (`Qwen/Qwen4-35B-A3B@e45bb9529f`) raised solo decode Grand Mean by **+14.7%** (`94.01 → 107.83 tok/s`), led by **P2 (+29.7%, 126.76 tok/s)** and **P3 (+20.4%, 118.62 tok/s)**.

### 2. Agentic Tool-Call Suite (`E1–E11`, `suffix-draft = off` vs `on`)
*1 Active Slot, T = 0.0, n = 5 trials per case (`prompt-cache = off`, `suffix-draft-max = 10`, `suffix-min-match = 4`). All 11 cases are 100.000% deterministic in both modes.*

| Case | Workflow | Qwen4-35B-A3B (`off` → `on`, Δ) | Qwen 3.8 Flash Next (`off` → `on`, Δ) |
|---|---|---|---|
| **E1** | `edit` (`kernels/hc.hip` check + comment) | 143.54 → **185.13 tok/s** (**+29.0%**) | 91.57 → 88.70 tok/s (-3.1%) |
| **E2** | `edit` (multi-file `SuffixIndex` + config) | 186.56 → 179.83 tok/s (-3.6%) | 125.88 → 123.80 tok/s (-1.7%) |
| **E3** | `edit` (clang `-Wshorten-64-to-32` fix) | 138.11 → **143.44 tok/s** (+3.9%) | 132.22 → 128.21 tok/s (-3.0%) |
| **E4** | `edit` (add 2 unit tests in `main()`) | 130.99 → 129.15 tok/s (-1.4%) | 176.73 → **183.52 tok/s** (+3.8%) |
| **E5** | Full-file refactor (`suffix_draft.hpp`, no tools) | 165.63 → **221.19 tok/s** (**+33.5%**) | 110.24 → **137.88 tok/s** (**+25.1%**) |
| **E6** | `edit_batch` (3 batched replacements) | 177.50 → **178.80 tok/s** (+0.7%) | 116.80 → **122.01 tok/s** (+4.5%) |
| **E7** | `apply_patch` (unified diff on `server_config.cpp`) | 140.15 → **171.47 tok/s** (**+22.4%**) | 131.51 → 131.46 tok/s (-0.0%) |
| **E8** | Parallel exploration (`grep_search` + `read_file` + `bash`) | 149.77 → **150.26 tok/s** (+0.3%) | 126.30 → 126.20 tok/s (-0.1%) |
| **E9** | Compound `bash` (build + test + `git diff`) | 184.25 → **191.38 tok/s** (+3.9%) | 134.01 → 119.58 tok/s (-10.8%) |
| **E10** | `edit` (`CMakePresets.json` `strix-asan`) | 174.08 → **177.56 tok/s** (+2.0%) | 121.05 → **122.19 tok/s** (+0.9%) |
| **E11** | Tool abstention (direct prose answer) | 110.61 → **111.04 tok/s** (+0.4%) | 70.32 → 70.31 tok/s (-0.0%) |
| **MEAN** | **Grand Mean (Geomean Speedup)** | 154.65 → **167.20 tok/s** (**+8.12%**, `1.076×`) | 121.51 → **123.08 tok/s** (**+1.29%**, `1.011×`) |

### 3. Prefill Context Scaling
*1 Active Slot, T = 0.0, chunk = 4096: Real-world non-repeating C++ source repository files (`prompt-cache = off`).*

| Context Window | Evaluated Tokens | Qwen4-35B-A3B (Cold NVMe / Warm RAM / TTFT) | Qwen 3.8 Flash Next (Cold NVMe / Warm RAM / TTFT) |
|---|---|---|---|
| **4k Context** | 4,146 tokens | 2,141.0 / **3,034.0 ± 319.0 tok/s** (1.47 s, n=5) | 1,285.3 / **1,655.0 ± 191.3 tok/s** (2.69 s, n=5) |
| **16k Context** | 15,704 / 15,703 tok | 2,993.3 / **3,246.8 ± 1.2 tok/s** (4.99 s, n=5) | 1,648.0 / **1,805.3 ± 0.1 tok/s** (8.94 s, n=5) |
| **32k Context** | 30,339 / 30,338 tok | 3,244.5 / **3,243.9 ± 1.3 tok/s** (9.51 s, n=5) | 1,792.4 / **1,794.1 ± 0.6 tok/s** (17.11 s, n=5) |
| **64k Context** | 60,429 tokens | 3,199.0 / **3,202.3 ± 0.2 tok/s** (18.69 s, n=3) | 1,780.9 / **1,780.3 ± 0.7 tok/s** (33.58 s, n=3) |
| **128k Context** | ~123,678 tokens | 3,048.5 / **3,049.3 ± 0.8 tok/s** (40.92 s, n=3) | 1,723.1 / **1,723.4 ± 0.2 tok/s** (72.30 s, n=3) |

### 4. Multi-Slot Concurrency Scaling
*Parallel concurrent multi-agent load (T = 0.6, n = 3 measurement trials after warmup).*

| Active Slots | Qwen4-35B-A3B (Agg / Per-Slot / ITL p50 / p95) | Qwen 3.8 Flash Next (Agg / Per-Slot / ITL p50 / p95) |
|---|---|---|
| **1 Slot** | **118.53 ± 2.85 tok/s** (124.44/slot · 0.0 / 30.8 ms) | **85.56 ± 9.66 tok/s** (90.33/slot · 0.0 / 52.3 ms) |
| **2 Slots** | **133.16 ± 16.82 tok/s** (75.32/slot · 0.1 / 52.5 ms) | **98.75 ± 10.97 tok/s** (53.36/slot · 0.0 / 79.1 ms) |
| **4 Slots** | **155.90 ± 6.14 tok/s** (**44.67/slot** · 0.2 / 67.3 ms) | **115.70 ± 15.49 tok/s** (**33.67/slot** · 0.1 / 107.4 ms) |

### 5. Mixed Concurrency Isolation (3D + 1P / 2D + 2P / 1D + 3P)
*Mutual overlap contention window, continuous looped decoders, n = 3 trials (`chunk = 4096, chunk-shared = 1024, prefill-yield = 2`).*

| Profile | Qwen4-35B-A3B (Dec/Slot · Prefill Agg · Step p50/p95 · Max) | Qwen 3.8 Flash Next (Dec/Slot · Prefill Agg · Step p50/p95 · Max) |
|---|---|---|
| **3D + 1P** | **14.19 ± 1.04** · **2,248.0 ± 46.5** · 155.3 / 412.9 ms · **778.9 ms** | **9.76 ± 0.11** · **1,253.3 ± 8.1** · 262.8 / 753.2 ms · **818.3 ms** |
| **2D + 2P** | **16.32 ± 2.15** · **2,292.6 ± 26.7** · 53.1 / 406.1 ms · **444.6 ms** | **9.10 ± 0.55** · **1,298.9 ± 9.8** · 79.7 / 730.4 ms · **786.0 ms** |
| **1D + 3P** | **17.97 ± 3.06** · **2,411.8 ± 36.8** · 31.7 / 387.9 ms · **416.2 ms** | **13.93 ± 1.11** · **1,357.9 ± 35.0** · 52.7 / 699.8 ms · **732.6 ms** |

*Note on Mixed Latency & Arbiter Physics:* With `chunk-shared = 1024` and `prefill-yield = 2`, the DRR GpuArbiter yields for 2 decode verify batches between exclusive 1024-token prefill quanta, boosting 3D+1P prefill throughput by **+19.4% on 35B** (`1,882 → 2,248 tok/s`) and **+25.0% on 125B** (`1,002 → 1,253 tok/s`) while bounding decode step p95 at **412.9 ms** (35B) and **753.2 ms** (125B).

---

## Unified Memory Architecture (128 GB DRAM Allocation)

On AMD Strix Halo, the Zen 5 CPU and RDNA 3.5 GPU share physical LPDDR5X-8533 unified memory (~273 GB/s peak). Memory allocations are statically planned and verified at engine startup:

| Memory Component | Qwen4-35B-A3B (`35B`) | Qwen 3.8 Flash Next (`125B`) | Engineering Function |
|---|---|---|---|
| **Model Weights (`weights.faf` + `vision.faf`)** | **~24.9 GiB** (19.5%) | **~66.3 GiB** (51.8%) | Resident in GPU-accessible DRAM ([35B](docs/WEIGHTS_QWEN4_35B_A3B.md) / [125B](docs/WEIGHTS_QWEN3.8_FLASH_NEXT.md)) |
| **KV Cache (4 slots × 262,144 tokens)** | ~13.7 GiB (10.7%) | ~20.4 GiB (15.9%) | Chunked Q8 PagedAttention KV buffers (1.05M total context) |
| **Prompt Cache RAM Tier (Hot Snapshots)** | **~69.0 GiB** (53.9%) | **~21.2 GiB** (16.6%) | In-memory KV snapshot tier for instant multi-turn agent switching (`low-memory = adapt`) |
| **Turn Resume Points & Delta History** | ~2.2 GiB (1.7%) | ~2.2 GiB (1.7%) | 32 in-RAM turn checkpoints + deltas for agent backtrack/edits |
| **PLE NVMe Streamer Row Cache** | 1.5 GiB (1.2%) | 1.5 GiB (1.2%) | 8,388,608 dynamic n-gram hot rows cached in RAM |
| **Working Scratch & Activation Buffers** | 0.4 GiB (0.3%) | 0.4 GiB (0.3%) | HIP streams, GEMM workspaces, and WMMA accumulators |
| **Kernel Headroom & Linux OS Safety Margin** | 16.0 GiB (12.5%) | 16.0 GiB (12.5%) | Protected headroom for Linux kernel slabs, TCP sockets, and direct reclaim safety |
| **Total Physical DRAM** | **128.0 GiB** | **128.0 GiB** | **Guaranteed zero direct memory reclaim storms** |

---

## Features

- **OpenAI Chat, Completions & Responses API (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`)** — HTTP (JSON/SSE) and WebSocket routes with stateful sessions (`previous_response_id`), `logprobs` / `top_logprobs`, `min_p`, presence/frequency/repetition penalties, `tool_choice: "required"`, `parallel_tool_calls`, batch / `n` / `best_of` / FIM (`suffix`, `echo`), plus `/tokenize` and `/detokenize`.
- **Vision Input** — `image_url` content parts (base64 `data:` URLs) through the in-engine Qwen vision tower, on by default (`vision = on`).
- **Drop-in `.strixw` Compatibility** — natively loads legacy `.strixw` weight packages and tables out of the box with zero reconversion needed.
- **Deficit Round Robin (DRR) GpuArbiter** — quantum prefill slicing (`chunk-shared = 1024`, `prefill-yield = 2`) guarantees non-blocking decode streaming during heavy repository prefill.
- **Multi-Token Prediction (MTP), Two-Stage Act-PCA & Suffix Drafting** — native decoupled draft heads with escalating margin gates, n-gram table assist, default-enabled two-stage Act-PCA vocabulary heads (`--draft-head-2stage`, `--lm-head-2stage`), and lossless model-free **Suffix Drafting** (`--suffix-draft`, including line-number-stripping `lookup_view`) for +27–104% speedup on code/tool-call turns.
- **Compact Structured Logging (`--log-level`, `--log-format`)** — single-line `text` or `json` logs with `req=<id> slot=<n>` on every line, concurrent peer overlap (`with=`/`peers`), `shared_chunks`, and [`tools/reqlog.sh`](tools/reqlog.sh) isolation.
- **Long Context (1M Native / 512k YaRN)** — **1M (`1,048,576`) native** on `Qwen4-35B-A3B`, **262,144 native** (**512k** with `rope-yarn-factor = 2`) on `Qwen 3.8 Flash Next`; chunked Q8 KV cache keeps memory flat and attention fast at depth.

| Option | Default | Description |
| :--- | :---: | :--- |
| `--suffix-draft` | `on` | Lossless model-free suffix drafting (`suffix-draft-max = 10`, `suffix-min-match = 4`): reuses longest matching continuation from context when it agrees with MTP step 0. |
| `--draft-head-2stage` | `on` | Two-Stage Act-PCA draft head (`R=512, M=512`, exact Q8 gather). **100% lossless** (`KLD = 0.0000`) — verified by the exact main head. Cuts draft step time ~30–44% and saves ~126 MB VRAM vs legacy Q4 draft (`en+ru`). |
| `--lm-head-2stage` | `on` | Two-Stage Act-PCA verify LM head (`R=512, M=1536`, exact Q8 gather over the full 248k vocab). Saves 2.2–2.7 ms per verify round (+6–12% end-to-end tok/s). Auto-falls back to full Q8 for `top_k=0`, `top_k > 20`, grammars/structured output, `logit_bias`, and FP32. |
| `--lm-head-lora` | `off` | **Currently accepts `lm_head`-only PEFT adapters (`target_modules = ["lm_head"]`)** — shipped as a fast targeted fix for the multilingual-leak issue (full multi-layer LoRA support is planned; attention/MLP/MoE adapters are rejected). Delta applies at runtime over the untouched quantized head and `--lm-head-2stage`; `--lm-head-lora-scale` (default `1`) sets strength. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) Section 7. |

### Two-Stage Act-PCA Vocabulary Heads (`--draft-head-2stage`, `--lm-head-2stage`)

On Strix Halo (32 MiB MALL, 273 GB/s LPDDR5X), dense 248k-vocab projections (`676 MB` in Q8) thrash cache on every decode/verify step. Both heads are enabled by default and run a 3-stage GPU pipeline: project hidden states to a 512-dim Activation-PCA subspace, shortlist top candidates in Q4 (`35.3 MB` draft for `en+ru` / `74.1 MB` LM head — less memory combined than the legacy 1.2.2 Q4 draft head alone), then compute **exact Q8 dot products** on the shortlisted rows.

* **First startup:** runs a one-time ~5 s calibration and caches the orthonormal basis in `draft2s_pca_r512.bin` (~2.6 MB) next to `weights.faf` (the weights directory should be writable on first launch; otherwise the basis recomputes cleanly at startup). Subsequent starts reload from cache in ~0.2 s, and `mtp_calib_cache.json` profiles isolate automatically (`+2s_r512_m512`, `+lm2s_m1536`).
* **Accuracy & safety:**
  * `--draft-head-2stage` is **mathematically lossless** (`KLD = 0.0000`; the verifier rejects and resamples any draft miss cleanly) and raises draft Top-1 agreement vs. Q8 from 96.5% to 100%.
  * `--lm-head-2stage` is **bit-identical at `T = 0.0`** (6/6 SHA-256 parity vs. full Q8) and virtually exact on live decode (`0/936` misses at `T = 0.6`, `KLD ~ 3e-13`; `0/128` on `<think>` at `T = 1.0`, `KLD ~ 1.4e-13`).
  * **Why `KLD ~ 3e-13` is physical zero (not a math/WMMA error):** Stage 3 computes the exact same asymmetric Q8 `dot2` arithmetic against `lm_head.weight` as full Q8 — **not** WMMA (which would cause `~1e-3` TVD / `~1e-6` KLD). Because FP32 FMA reduction order differs slightly between the gather kernel and full-matrix kernel, logits shift by at most ~1 ULP in FP32 (`~1.19e-7`, giving `TVD ~ 1e-7`), and quadratic KL expansion near `q = p` yields `KLD ~ (1e-7)^2 ~ 1e-14..3e-13` (scaling by `(1/T)^2` between `T = 1.0` and `T = 0.6`).
  * **Automatic fallback:** any request using `top_k = 0`, `top_k > 20`, JSON schema/grammar masks, `logit_bias`, or FP32 automatically bypasses `lm_head_2s` and runs the full Q8 `lm_head`.

**When to turn them off:**
* **`--lm-head-2stage off`**: disable if you run high-temperature (`T >= 1.0`) creative writing in CJK or rare scripts with `top_k <= 20` and want zero tail pruning, if you run strict reference perplexity/KLD evals against full Q8, or if all your traffic hits the auto-fallback path (`top_k = 0` / grammars) and you want to reclaim 74 MB of VRAM.
* **`--draft-head-2stage off`**: rarely needed — keep it on unless you are A/B-benchmarking against the legacy Q4 draft head.

For full details, see Section 5 of [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

---

## Vision Input

fastasfuck serves multimodal input on `/v1/chat/completions` and `/v1/responses`: a message can mix text with OpenAI-shaped `image_url` parts, and the image goes through the Qwen vision tower inside the engine — no external encoder server:

```sh
curl -s localhost:5300/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<...>"}},
    {"type": "text", "text": "What is in this image?"}]}]}'
```

- **On by default** — `vision = on`; the tower (`vision.faf`, 857 MB) loads from the weights directory and ships in the Hugging Face quantization repos. Without the file (or with `vision = off`), image parts return HTTP 400.
- **`data:` URLs only** — the server decodes base64 payloads inline and never fetches remote URLs; `file` / `file_id` parts return HTTP 400.
- **Responses API** — `input_image` parts work in user messages and in `function_call_output` output (a screenshot tool's result). A continuation through `previous_response_id` keeps the session's images: even after the slot is evicted, a cold prefill forwards real pixels over the stored image rows, and a repeat of the same image skips the decode (grid memo).
- **Bounded RAM** — `vision-preprocess-limit` (default 2, max 16) caps concurrent image preprocessing (decode, resize, patch packing) across request threads; requests over the limit get a retryable HTTP 503.
- **Telemetry** — `strix_agg_vision_images_total` / `strix_agg_vision_seconds_total` on `/metrics`, plus `vision=` in each request's debug `request` log line.

---

## OpenAI Responses API (HTTP & WebSocket)

fastasfuck natively supports the OpenAI Responses API (`/v1/responses`) over both HTTP (JSON/SSE) and WebSocket for low-latency coding agents like **Codex CLI** and **OpenCode 2**:

- **Incremental state with `previous_response_id`**: upload history only once. Subsequent turns send only new deltas (~10–30 tokens), reusing 100% of the live session KV cache on the GPU without redundant tokenization or prefill:
  - **Cold Turn (Turn 1):** Ingests 15,000 tokens of file contents (~9.6s prefill).
  - **Subsequent Turns (Turns 2..N):** Server matches live GPU session and prefills **only the 20–50 token delta in < 25 ms** (TTFT reduced by 99.8%).
- **WebSocket Route (`ws://localhost:5300/v1/responses`)**: maintains an active multi-turn connection, streaming granular token events (`response.output_text.delta`, `response.reasoning_text.delta`, `response.function_call_arguments.delta`) and handling non-blocking cancellation (`response.cancel`).
- **Reasoning Control**: control think blocks dynamically with `reasoning: {"effort": "none" | "low" | "medium" | "high"}`.
- **Flat & Nested Tool Calls**: natively handles flat and nested tool schemas with seamless `function_call_output` chaining.

---

## Quick Start

You need an AMD Strix Halo machine with 128 GB of memory running Arch Linux (or compatible Linux distribution), and a fast NVMe drive (~45 GB free for `Qwen4-35B-A3B` or ~120 GB free for `Qwen 3.8 Flash Next`).

### 1. Kernel Command Line Configuration
To prevent ROCm page-fault stalls and ensure safe allocation headroom, add the following parameters to your bootloader (e.g. in `/etc/default/grub` or systemd-boot loader entry) and reboot:

```bash
ttm.pages_limit=31457280 amdgpu.gttsize=122880 amd_iommu=off transparent_hugepage=madvise
```

### 2. Install Native Arch ROCm Packages & Build
fastasfuck builds natively on Arch Linux using official ROCm packages for `gfx1151` (tested with ROCm 10.1 / HIP 7.16):

> [!IMPORTANT]
> **Do not build from `main` for production use — always check out the latest release tag** (e.g. `1.7.1`).
> `main` is our rolling integration branch where new features land and subtle regressions can still surface before a release is cut. Release tags are fully verified production snapshots with no expected surprises — and if you ever hit a bug on a release tag, please open a GitHub Issue so we can fix it right away.

```sh
# Install native Arch ROCm packages
sudo pacman -S rocm-hip-sdk hip-runtime-amd rocm-llvm cmake ninja

git clone https://github.com/Cheblan/fastasfuck && cd fastasfuck
git checkout "$(git describe --tags --abbrev=0)"
cmake --preset prod && cmake --build --preset prod
```

Available CMake presets:
- `prod`: Release build of `fastasfuck_server` only (`build/prod/fastasfuck_server`).
- `test`: RelWithDebInfo build of `fastasfuck_server` and the `tests` suite (`build/test/`).
- `tools`: Release build of `.faf` / n-gram conversion and inspection utilities (`build/prod/`).
- `quant`: Offline HT4 trellis encoder libraries (`ht_trellis_hip`, `ht_trellis_cpu`; requires GCC 16 / `libstdc++ 16`).
- `profile`: Release build of `fastasfuck_server` with ROCTX ranges enabled (`build/profile/`).

### 3. Download Quantized Model Weights
Download pre-quantized weights, n-gram table, and tokenizer from the [Hugging Face Collection](https://huggingface.co/collections/Cheblan/fastasfuck-quantizations):

```sh
# Option A: Qwen4-35B-A3B (~44 GiB total; fastest prefill & multi-slot)
hf download Cheblan/Qwen4-35B-A3B-faf --local-dir /models/Qwen4-35B-A3B-faf --max-workers 16

# Option B: ThinkingCap Qwen 3.8 Flash Next 125B (~115 GiB total)
hf download Cheblan/ThinkingCap-Qwen3.8-Flash-Next-faf --local-dir /models/Thinking-Cap-Qwen-3.8-FN-faf --max-workers 16
```

### 4. Run the Server
Serve an OpenAI-compatible API on port 5300 using the matching model config:

```sh
# Qwen4-35B-A3B:
build/prod/fastasfuck_server --config deploy/fastasfuck-server.qwen4-35b-a3b.conf

# Qwen 3.8 Flash Next (125B):
build/prod/fastasfuck_server --config deploy/fastasfuck-server.qwen3.8-flash-next.conf
```

You can layer a personal override file on top of either default config so `git pull` stays conflict-free:

```sh
build/prod/fastasfuck_server --config deploy/fastasfuck-server.qwen4-35b-a3b.conf --config deploy/my.conf
```

#### Container (Podman / Docker)
The default `prompt-cache = on` writes snapshots to `/models/prompt-cache` using `O_DIRECT`. Mount `/models` read-write, or mount `/models` read-only with a separate writable NVMe cache directory:

```sh
# Pull the latest image first (`podman`/`docker run` defaults to `--pull=missing` and reuses cached `:latest`)
podman pull ghcr.io/cheblan/fastasfuck:latest  # or: docker pull ghcr.io/cheblan/fastasfuck:latest

# Option A: writable /models (simplest)
podman run -d --name fastasfuck \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  -p 5300:5300 \
  -v /path/to/models:/models:rw \
  ghcr.io/cheblan/fastasfuck:latest

# Option B: read-only /models + dedicated writable prompt-cache volume
podman run -d --name fastasfuck \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  -p 5300:5300 \
  -v /path/to/models:/models:ro \
  -v /path/to/prompt-cache:/cache:rw \
  ghcr.io/cheblan/fastasfuck:latest \
  --config /opt/fastasfuck/fastasfuck-server.conf --prompt-cache-dir /cache

# Option C: custom config overlay (mount host config into container and pass the container path)
podman run -d --name fastasfuck \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  -p 5300:5300 \
  -v /path/to/models:/models:ro \
  -v /path/to/prompt-cache:/cache:rw \
  -v /path/to/my.conf:/etc/faf.conf:ro \
  ghcr.io/cheblan/fastasfuck:latest \
  --config /opt/fastasfuck/fastasfuck-server.conf --config /etc/faf.conf --prompt-cache-dir /cache
```

> **Note:** On SELinux systems (Fedora/RHEL), add `,Z` to the volume flags (e.g. `/path/to/prompt-cache:/cache:rw,Z`). Arguments like `--config` refer to paths **inside** the container, not host paths. To auto-update `:latest` on start, pass `--pull=newer` (Podman) or `--pull=always` (Docker). If you intentionally want zero disk writes, pass `--prompt-cache ram` (or `off`); otherwise a read-only `prompt-cache-dir` will fail fast at startup.

For a comprehensive guide to every configuration parameter, memory sizing, and production recommendations, see [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

### 5. Verify & Query
```sh
curl -s localhost:5300/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

Point any OpenAI-compatible client (Codex CLI, OpenCode 2, Cursor) at `http://<your-machine>:5300/v1`, using the model ID returned by `/v1/models`.

---

## Quantized Weights & Custom Calibration (FP64 ActOrder GPTQ)

Production `.faf` packages pair **FP64 ActOrder GPTQ (`static_groups=True` + Empirical Bayes Shrink512)** with hardware-matched mixed-precision layouts:

- **`Qwen4-35B-A3B` (`qwen4moe`, `P02_SweetSpot`):** `Q5_G64` (`exp_gu`, `exp_down`, `sh_gu`, `sh_down`) + `Q6_G64` (`gdn_in`, `gdn_out`) + Block-16 LDLQ `HT4` (`attn_qkv`, `attn_o`) + `Q8_G64` (`hc`, `ple_kv`, `lm_head`, `mtp_fc`), `24.03 GiB` (`25,800,142,848 B`, `.faf` v5), built via `convert_qwen4moe --prebuilt` ([docs/WEIGHTS_QWEN4_35B_A3B.md](docs/WEIGHTS_QWEN4_35B_A3B.md)).
- **`Qwen 3.8 Flash Next` (`qwen4exp`):** Hybrid `Q4_G128` (`exp_gu`, `exp_down`, `gdn_in`) + `Q6_G64` (`attn`, `gdn_out`, `shared`) + `Q8_G64` (`hc`, `lm_head`), `65.51 GiB` (`70,337,409,024 B`), built via `convert_qwen4exp --prebuilt` (`-30.7%` lower held-out KLD vs. RTN: `0.031249 → 0.021643`, Top-1 vs. BF16 `94.80% → 95.85%`, [docs/WEIGHTS_QWEN3.8_FLASH_NEXT.md](docs/WEIGHTS_QWEN3.8_FLASH_NEXT.md)).
- **Quantize custom checkpoints or evaluate GPTQ vs. GPTAQ:** Run [`tools/quantize_qwen4moe_gptq.py`](tools/quantize_qwen4moe_gptq.py) (`Qwen4-35B-A3B`) or [`tools/quantize_qwen_gptq.py`](tools/quantize_qwen_gptq.py) (`Qwen 3.8 Flash Next`). See the model-specific weight guides above for the complete `.faf` precision schemas, ablation findings, and ROCm/Strix Halo quantization best practices.

---

## License

[AGPL-3.0](LICENSE). The engine server is licensed under AGPL-3.0. Licenses for served model weights are separate and governed by their respective authors.
