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
| **Multi-Agent Decode (4 slots)** | **167.6 tok/s** aggregate mean (**46.8/slot**) | **121.7 tok/s** aggregate mean (**37.3/slot**) |
| **AR Multi-Slot (4 slots, `--mtp off`)** | **138.9 tok/s** aggregate mean (**+108.6%** vs 1.7.1) | **87.3 tok/s** aggregate mean (**+102.0%** vs 1.7.1) |
| **Solo Decode (T = 0.0, EN Mean)** | **133.6 tok/s** (P2) · **111.9 tok/s** (P5) · **113.05 tok/s** EN Mean | **105.7 tok/s** (P2) · **98.6 tok/s** (P1) · **85.01 tok/s** EN Mean |
| **Agentic Tool-Call (`E1–E11`, suffix on)** | **182.8 tok/s** Mean (**+7.1%** vs suffix off; up to **237.6 tok/s** on E5) | **133.9 tok/s** Mean (up to **188.7 tok/s** on E4, **+21.4%** on E5) |
| **Prefill Bandwidth (16k / 128k)** | **3,279.6 tok/s** (16k) · **3,089.5 tok/s** (128k) | **1,791.1 tok/s** (16k) · **1,716.9 tok/s** (128k) |
| **Mixed Concurrency (3D + 1P)** | **15.5 tok/s** decode/slot · **2,243.7 tok/s** prefill (p95 **403 ms**) | **10.4 tok/s** decode/slot · **1,257.4 tok/s** prefill (p95 **748 ms**) |
| **Context Window** | **1M tokens native** (`1,048,576`, Q8 chunked KV cache) | **262,144 native** · **512k with YaRN** (`rope-yarn-factor = 2`, Q8 chunked KV cache) |
| **Bit-Identity Law & AR Parity** | **100.000% SHA-256 determinism** · **`AR == MTP4` 8/8** | **100.000% SHA-256 determinism** · **`AR == MTP4` 8/8** |
| **Agent Protocol** | **OpenAI Responses API (`/v1/responses`)** over HTTP & WebSocket · **Anthropic Messages API (`/v1/messages`)** | **OpenAI Responses API (`/v1/responses`)** over HTTP & WebSocket · **Anthropic Messages API (`/v1/messages`)** |

---

## Supported Models

fastasfuck natively supports two production hybrid GDN/QSA MoE models on AMD Strix Halo:

| Model | Backend | Geometry | Weights (`weights.faf` + `ngram.table`) | Default Config | Key Notes |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4moe` | 35B total / 3B active · 40 layers · 256 experts (top-8) | **24.0 GiB** (`P02_SweetSpot`: `exp/sh=Q5g64`, `gdn=Q6g64`, `attn=HT4`, `1207` MTP) + **19.4 GiB** | [`deploy/fastasfuck-server.qwen4-35b-a3b.conf`](deploy/fastasfuck-server.qwen4-35b-a3b.conf) | Fastest prefill (~3,280 tok/s) & agentic suffix drafting (~182.8 tok/s E1–E11); `literal-tags = auto` (off here); optional runtime `uncensor = on` |
| **Qwen 3.8 Flash Next** | `qwen4exp` | 125B total / 6B active · 48 layers · 512 experts (top-10) | **65.5 GiB** (Hybrid Q6) + **48.3 GiB** | [`deploy/fastasfuck-server.qwen3.8-flash-next.conf`](deploy/fastasfuck-server.qwen3.8-flash-next.conf) | Multi-step chained MTP (~3.9–4.2 tok/verify on code/math); `literal-tags = auto` (on here) |

---

## Production Verification & Performance (1.8.0)

All 1.8.0 benchmarks were executed on bare metal running Arch Linux (Kernel 7.3-zen) on AMD Strix Halo (`gfx1151`, 128 GB LPDDR5X-8533) with `ttm.pages_limit=31457280 amdgpu.gttsize=122880 amd_iommu=off transparent_hugepage=madvise`, `--prompt-cache off`, `--prefill-yield 2`, `--draft-head-2stage on`, `--lm-head-2stage on`, `--mtp-vocab-filter en` (the new `1.8.0` default across `deploy/*.conf`), and `--suffix-draft on` (`Qwen4-35B-A3B` on `P02_SweetSpot` HT4 v5 + `1207` MTP weights).

Raw 1.8.0 JSON artifacts:
- **Qwen4-35B-A3B:** [`docs/benchmarks/1.8.0/qwen4-35b-a3b/`](docs/benchmarks/1.8.0/qwen4-35b-a3b/)
- **Qwen 3.8 Flash Next (125B):** [`docs/benchmarks/1.8.0/qwen3.8-flash-next/`](docs/benchmarks/1.8.0/qwen3.8-flash-next/)
- Methodology & reproducibility scripts: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (legacy baselines in [`docs/benchmarks/1.7.1/`](docs/benchmarks/1.7.1/), [`docs/benchmarks/1.7.0/`](docs/benchmarks/1.7.0/), [`docs/benchmarks/1.5.0/`](docs/benchmarks/1.5.0/), and [`docs/benchmarks/1.0.0/`](docs/benchmarks/1.0.0/)).

### 1. Single-Stream (Solo) Performance & Determinism
*1 Active Slot, Greedy Decoding (T = 0.0), n = 5 consecutive sterile trials with `prompt-cache = off` (+ 1 untimed warmup) under default `mtp-vocab-filter = en`.*

| Task | Domain / Subject | Qwen4-35B-A3B (`tok/s`, TTFT, SHA-256) | Qwen 3.8 Flash Next (`tok/s`, TTFT, SHA-256) |
|---|---|---|---|
| **P1** | Systems & Concurrency (Python 3.12 DAG) | **108.70 ± 0.06 tok/s** · 55.9 ms · `f03c69...` (100%) | **98.60 ± 0.11 tok/s** · 83.4 ms · `d4e53a...` (100%) |
| **P2** | Formal Mathematics (Riemann-Lebesgue) | **133.61 ± 0.11 tok/s** · 50.4 ms · `66350c...` (100%) | **105.67 ± 0.08 tok/s** · 77.7 ms · `9f51ac...` (100%) |
| **P3** | Linux Kernel Internals (4-Level Page Walk) | **106.22 ± 0.09 tok/s** · 56.6 ms · `f283ce...` (100%) | **76.93 ± 0.12 tok/s** · 87.0 ms · `3edcbd...` (100%) |
| **P4** | Russian Technical Translation & Stylistics *(out-of-filter)* | **64.15 ± 0.02 tok/s** · 54.3 ms · `9ea9b8...` (100%) | **45.70 ± 0.02 tok/s** · 88.4 ms · `ce0bd7...` (100%) |
| **P5** | Adversarial Abstention & Tool Dispatch | **111.91 ± 0.02 tok/s** · 55.1 ms · `3acc7e...` (100%) | **71.45 ± 0.01 tok/s** · 91.4 ms · `59a66b...` (100%) |
| **P6** | Agentic Engine Architecture & DRR Arbiter | **104.79 ± 0.03 tok/s** · 58.8 ms · `f3a11c...` (100%) | **72.41 ± 0.01 tok/s** · 91.4 ms · `acc93d...` (100%) |
| **MEAN** | **Grand Mean (EN: P1–P3, P5–P6; excl. P4)** | **113.05 tok/s** · **55.3 ms** · **100.000% MATCH** | **85.01 tok/s** · **86.2 ms** · **100.000% MATCH** |

*Note on `mtp-vocab-filter = en` & P4 (Russian):* Starting in `1.8.0`, all configs and benchmarks default to `mtp-vocab-filter = en` (~93k English/code draft rows), so the **Grand Mean** above is computed over the EN prompts (`P1–P3, P5–P6`, excluding `P4`). `P4` drops vs `1.7.1` (`all` filter) purely because Cyrillic tokens fall outside the `en` draft shortlist while the full 248k verifier remains 100% lossless (`100.000%` SHA-256 determinism). For Russian workloads, set `mtp-vocab-filter = en+ru` in your config.

### 2. Agentic Tool-Call Suite (`E1–E11`, `suffix-draft = off` vs `on`)
*1 Active Slot, T = 0.0, n = 5 trials per case (`prompt-cache = off`, `suffix-draft-max = 10`, `suffix-min-match = 4`). All 11 cases are 100.000% deterministic in both modes.*

| Case | Workflow | Qwen4-35B-A3B (`off` → `on`, Δ) | Qwen 3.8 Flash Next (`off` → `on`, Δ) |
|---|---|---|---|
| **E1** | `edit` (`kernels/hc.hip` check + comment) | 136.83 → **150.45 tok/s** (**+9.95%**) | 125.01 → 124.80 tok/s (-0.16%) |
| **E2** | `edit` (multi-file `SuffixIndex` + config) | 209.64 → 189.85 tok/s (-9.44%) | 124.36 → **141.22 tok/s** (**+13.56%**) |
| **E3** | `edit` (clang `-Wshorten-64-to-32` fix) | 143.38 → **169.37 tok/s** (**+18.12%**) | 137.01 → 127.02 tok/s (-7.29%) |
| **E4** | `edit` (add 2 unit tests in `main()`) | 157.80 → 153.78 tok/s (-2.55%) | 147.31 → **188.68 tok/s** (**+28.08%**) |
| **E5** | Full-file refactor (`suffix_draft.hpp`, no tools) | 185.45 → **237.60 tok/s** (**+28.12%**) | 121.57 → **147.56 tok/s** (**+21.38%**) |
| **E6** | `edit_batch` (3 batched replacements) | 185.57 → **199.61 tok/s** (+7.57%) | 126.45 → **129.50 tok/s** (+2.41%) |
| **E7** | `apply_patch` (unified diff on `server_config.cpp`) | 178.74 → **184.02 tok/s** (+2.95%) | 152.41 → 122.96 tok/s (-19.32%) |
| **E8** | Parallel exploration (`grep_search` + `read_file` + `bash`) | 190.70 → **190.87 tok/s** (+0.09%) | 140.91 → 140.68 tok/s (-0.17%) |
| **E9** | Compound `bash` (build + test + `git diff`) | 182.18 → **225.98 tok/s** (**+24.04%**) | 139.75 → **146.09 tok/s** (+4.53%) |
| **E10** | `edit` (`CMakePresets.json` `strix-asan`) | 194.74 → **196.95 tok/s** (+1.14%) | 133.25 → **134.19 tok/s** (+0.70%) |
| **E11** | Tool abstention (direct prose answer) | 112.25 → 112.21 tok/s (-0.04%) | 70.29 → 70.26 tok/s (-0.04%) |
| **MEAN** | **Grand Mean (Geomean Speedup)** | 170.66 → **182.79 tok/s** (**+7.11%**, `1.067×`) | 128.94 → **133.90 tok/s** (**+3.85%**, `1.032×`) |

### 3. Prefill Context Scaling
*1 Active Slot, T = 0.0, chunk = 4096: Real-world non-repeating C++ source repository files (`prompt-cache = off`).*

| Context Window | Evaluated Tokens | Qwen4-35B-A3B (Cold NVMe / Warm RAM / TTFT) | Qwen 3.8 Flash Next (Cold NVMe / Warm RAM / TTFT) |
|---|---|---|---|
| **4k Context** | 4,147 / 4,146 tok | 2,317.8 / **3,038.4 ± 352.8 tok/s** (1.47 s, n=5) | 1,425.9 / **1,664.1 ± 116.0 tok/s** (2.65 s, n=5) |
| **16k Context** | 15,684 / 15,682 tok | 3,004.8 / **3,279.6 ± 2.8 tok/s** (4.95 s, n=5) | 1,685.4 / **1,791.1 ± 0.4 tok/s** (9.01 s, n=5) |
| **32k Context** | 30,324 / 30,326 tok | 3,277.6 / **3,278.0 ± 1.1 tok/s** (9.41 s, n=5) | 1,778.4 / **1,778.6 ± 0.4 tok/s** (17.28 s, n=5) |
| **64k Context** | 60,399 tokens | 3,233.0 / **3,234.7 ± 1.1 tok/s** (18.57 s, n=3) | 1,766.1 / **1,764.8 ± 0.6 tok/s** (34.01 s, n=3) |
| **128k Context** | 124,853 / 124,857 tok | 3,090.8 / **3,089.5 ± 0.7 tok/s** (40.81 s, n=3) | 1,716.5 / **1,716.9 ± 0.1 tok/s** (73.36 s, n=3) |

### 4. Multi-Slot Concurrency Scaling
*Parallel concurrent multi-agent load on the EN prompt pool (`P1–P3, P5–P6`, excl. `P4` under default `mtp-vocab-filter = en`, T = 0.6, n = 3 measurement trials after warmup).*

| Active Slots | Qwen4-35B-A3B (Agg / Per-Slot / ITL p50 / p95) | Qwen 3.8 Flash Next (Agg / Per-Slot / ITL p50 / p95) |
|---|---|---|
| **1 Slot** | **113.74 ± 13.16 tok/s** (119.46/slot · 0.1 / 29.1 ms) | **82.84 ± 6.65 tok/s** (87.23/slot · 0.1 / 41.7 ms) |
| **2 Slots** | **148.69 ± 15.30 tok/s** (85.23/slot · 0.1 / 44.4 ms) | **101.84 ± 17.45 tok/s** (57.30/slot · 0.1 / 72.5 ms) |
| **4 Slots** | **167.58 ± 6.87 tok/s** (**46.81/slot** · 0.2 / 66.9 ms) | **121.66 ± 14.86 tok/s** (**37.27/slot** · 0.2 / 103.0 ms) |

### 5. Mixed Concurrency Isolation (3D + 1P / 2D + 2P / 1D + 3P)
*Mutual overlap contention window, continuous looped decoders, n = 3 trials (`chunk = 4096, chunk-shared = 1024, prefill-yield = 2`).*

| Profile | Qwen4-35B-A3B (Dec/Slot · Prefill Agg · Step p50/p95 · Max) | Qwen 3.8 Flash Next (Dec/Slot · Prefill Agg · Step p50/p95 · Max) |
|---|---|---|
| **3D + 1P** | **15.47 ± 1.60** · **2,243.7 ± 57.7** · 66.6 / 402.9 ms · **470.8 ms** | **10.42 ± 0.96** · **1,257.4 ± 15.2** · 256.3 / 747.8 ms · **808.0 ms** |
| **2D + 2P** | **16.91 ± 0.64** · **2,326.5 ± 18.5** · 47.4 / 399.2 ms · **421.3 ms** | **9.66 ± 0.36** · **1,309.8 ± 3.7** · 76.2 / 732.8 ms · **767.1 ms** |
| **1D + 3P** | **20.89 ± 1.31** · **2,429.7 ± 21.1** · 31.0 / 384.6 ms · **400.9 ms** | **13.70 ± 1.05** · **1,362.3 ± 5.5** · 48.8 / 704.3 ms · **2,151.4 ms** |

*Note on Mixed Latency & Arbiter Physics:* With `chunk-shared = 1024` and `prefill-yield = 2`, the DRR GpuArbiter yields for 2 decode verify batches between exclusive 1024-token prefill quanta, while batched AR/staggered-verify coalescing improves 3D+1P decode/slot by **+9.0% on 35B** (`14.19 → 15.47 tok/s`, p50 `155.3 → 66.6 ms`) and **+6.8% on 125B** (`9.76 → 10.42 tok/s`).

### 6. AR Multi-Slot Scaling (`--mtp off`) & `AR == MTP4` Parity (`1.7.1 → 1.8.0`)
*True batched autoregressive decoding across concurrent slots (`--mtp off`, `T = 0.0`, `n = 3`) and lossless greedy parity check (`AR` vs `MTP4` across `P1–P6`, `4K Code`, and `32K Prose`).*

| Metric | Qwen4-35B-A3B (`1.7.1 → 1.8.0`) | Qwen 3.8 Flash Next (`1.7.1 → 1.8.0`) |
|---|---|---|
| **AR 1 Slot (`C1`)** | `66.21 → 68.35 tok/s` (`+3.2%`) | `42.98 → 44.23 tok/s` (`+2.9%`) |
| **AR 2 Slots (`C2`)** | `66.71 →` **`102.56 tok/s`** (**`+53.7%`**) | `43.28 →` **`65.64 tok/s`** (**`+51.7%`**) |
| **AR 4 Slots (`C4`)** | `66.59 →` **`138.88 tok/s`** (**`+108.6%`**) | `43.20 →` **`87.26 tok/s`** (**`+102.0%`**) |
| **`AR == MTP4` Greedy Parity** | `1/8 →` **`8/8 (100%)`** | `4/8 →` **`8/8 (100%)`** |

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
- **Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`)** — JSON and SSE for **Claude Code** and **opencode**: thinking blocks, tool use, base64 images, `stop_sequences`, `tool_choice`, `output_config` effort and JSON schema format, prompt-cache hits reported as `cache_read_input_tokens`. See [Anthropic Messages API](#anthropic-messages-api-claude-code-opencode).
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

## Anthropic Messages API (Claude Code, opencode)

fastasfuck serves the Anthropic Messages API — `POST /v1/messages` (JSON or SSE) and `POST /v1/messages/count_tokens` — so **Claude Code** and **opencode** can use it as their backend. A request is translated to a chat completions request and takes the `/v1/chat/completions` path (same template, prompt cache, tool-call parser and vision); the engine's output comes back as Anthropic content blocks and events.

- **Supported**: text, `thinking` (`enabled` with `budget_tokens`; `adaptive` turns thinking on), `tool_use` / `tool_result` with custom tools, base64 `image` blocks, `document` blocks with a text source, `stop_sequences`, `tool_choice` (`auto` / `any` / `tool` / `none`, `disable_parallel_tool_use`), `output_config.effort` and `output_config.format` (JSON schema), `temperature` / `top_p` / `top_k`.
- **Refused with HTTP 400**: Anthropic-defined tools (`bash_*`, `text_editor_*`, `web_search_*` and other typed or server tools), image and document `url` / `file` sources, PDF documents, and a final assistant turn (prefill).
- **Client tools**: the clients' own tools — Claude Code's `Bash`, `Read`, `Edit`; opencode's `shell`, `read`, `edit` — are custom tools and are served like any other.
- **Streaming**: headers and `message_start` go out at once, a `ping` on every keep-alive tick, and the stream always ends with `message_delta` + `message_stop` (or an `error` event). Tool-call arguments stream a whole parameter at a time, so a cut-off call never carries a truncated value.
- **Usage**: `input_tokens` excludes prompt-cache hits, which are reported as `cache_read_input_tokens` (`cache_creation_input_tokens` is always 0). A prompt past the context is refused with `prompt is too long: N tokens > M maximum`, which both clients take as the cue to compact.
- **Thinking signatures**: thinking blocks carry a placeholder signature; the server ignores it when the block comes back in the history.
- **Auth**: with `api-key` set, the key is accepted as `x-api-key` or `Authorization: Bearer`.

**Claude Code** — point it at the server and map every model tier to the served model id:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:5300
export ANTHROPIC_AUTH_TOKEN=local                  # the server's api-key, anything when api-key = off
export ANTHROPIC_MODEL=qwen3.8-flash-next
export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen3.8-flash-next
export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen3.8-flash-next
export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3.8-flash-next
export CLAUDE_CODE_SUBAGENT_MODEL=qwen3.8-flash-next
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144       # the server's context
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=32768
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
claude
```

The model id must not start with `claude-`, or `CLAUDE_CODE_MAX_CONTEXT_TOKENS` is not applied. `CLAUDE_CODE_ATTRIBUTION_HEADER=0` keeps the first system block the same on every turn, so the prompt cache hits.

**opencode** — an `@ai-sdk/anthropic` provider in `opencode.json`:

```json
{
  "provider": {
    "faf": {
      "npm": "@ai-sdk/anthropic",
      "options": { "baseURL": "http://127.0.0.1:5300/v1", "apiKey": "local" },
      "models": {
        "qwen3.8-flash-next": {
          "tool_call": true, "reasoning": true, "temperature": true, "attachment": true,
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 131072, "output": 32768 }
        }
      }
    }
  },
  "model": "faf/qwen3.8-flash-next"
}
```

The provider id must not be `anthropic`, and the model id must not contain `claude`.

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
> **Do not build from `main` for production use — always check out the latest release tag** (e.g. `1.8.0`).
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
