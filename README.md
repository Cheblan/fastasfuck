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

| Metric | Qwen4-35B-A3B (`P02_SweetSpot` HT4+Q5/Q6, `2s-pca`, `suffix`) | Qwen 3.8 Flash Next 125B (`Hybrid Q6`, `2s-pca`, `suffix`) |
|---|---|---|
| **Multi-Agent Decode (4 slots)** | **142.0 tok/s** aggregate mean (**38.5/slot**) | **113.0 tok/s** aggregate mean (**32.6/slot**) |
| **Solo Decode (T = 0.0)** | **99.5 tok/s** (P5) · **98.6 tok/s** (P3) · **94.01 tok/s** Mean | **97.8 tok/s** (P2) · **94.0 tok/s** (P1) · **80.30 tok/s** Mean |
| **Agentic Tool-Call (`E1–E11`, suffix on)** | **143.0 tok/s** Mean (**+27.3%** vs suffix off; up to **221.1 tok/s** on E5) | **125.7 tok/s** Mean (up to **141.6 tok/s**, **+25.4%** on E5) |
| **Prefill Bandwidth (16k / 128k)** | **3,215.4 tok/s** (16k) · **3,019.2 tok/s** (128k) | **1,789.0 tok/s** (16k) · **1,707.6 tok/s** (128k) |
| **Mixed Concurrency (3D + 1P)** | **17.8 tok/s** decode/slot · **1,882.2 tok/s** prefill (p95 **400 ms**) | **15.6 tok/s** decode/slot · **1,002.4 tok/s** prefill (p95 **747 ms**) |
| **Context Window** | **1M tokens native** (`1,048,576`, Q8 chunked KV cache) | **262,144 native** · **512k with YaRN** (`rope-yarn-factor = 2`, Q8 chunked KV cache) |
| **Bit-Identity Law** | **100.000% exact SHA-256 determinism** (`prompt-cache = off`) | **100.000% exact SHA-256 determinism** (`prompt-cache = off`) |
| **Agent Protocol** | **OpenAI Responses API (`/v1/responses`)** over HTTP & WebSocket | **OpenAI Responses API (`/v1/responses`)** over HTTP & WebSocket |

---

## Supported Models

fastasfuck natively supports two production hybrid GDN/QSA MoE models on AMD Strix Halo:

| Model | Backend | Geometry | Weights (`weights.faf` + `ngram.table`) | Default Config | Key Notes |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4moe` | 35B total / 3B active · 40 layers · 256 experts (top-8) | **24.0 GiB** (`P02_SweetSpot`: `exp/sh=Q5g64`, `gdn=Q6g64`, `attn=HT4`) + **19.4 GiB** | [`deploy/fastasfuck-server.qwen4-35b-a3b.conf`](deploy/fastasfuck-server.qwen4-35b-a3b.conf) | Fastest prefill (~3,215 tok/s) & agentic suffix drafting (~143.0 tok/s E1–E11); `literal-tags = off`; optional runtime `uncensor = on` |
| **Qwen 3.8 Flash Next** | `qwen4exp` | 125B total / 6B active · 48 layers · 512 experts (top-10) | **65.5 GiB** (Hybrid Q6) + **48.3 GiB** | [`deploy/fastasfuck-server.qwen3.8-flash-next.conf`](deploy/fastasfuck-server.qwen3.8-flash-next.conf) | Multi-step chained MTP (~3.9–4.2 tok/verify on code/math); `literal-tags = on` |

---

## Production Verification & Performance (v1.7.0)

All v1.7.0 benchmarks were executed on bare metal running Arch Linux (Kernel 7.3-zen) on AMD Strix Halo (`gfx1151`, 128 GB LPDDR5X-8533) with `ttm.pages_limit=31457280 amdgpu.gttsize=122880 amd_iommu=off transparent_hugepage=madvise`, `--prompt-cache off`, `--draft-head-2stage on`, `--lm-head-2stage on`, and `--suffix-draft on` (`Qwen4-35B-A3B` on `P02_SweetSpot` HT4 v5 weights with `--uncensor on`).

Raw v1.7.0 JSON artifacts:
- **Qwen4-35B-A3B:** [`docs/benchmarks/1.7.0/qwen4-35b-a3b/`](docs/benchmarks/1.7.0/qwen4-35b-a3b/)
- **Qwen 3.8 Flash Next (125B):** [`docs/benchmarks/1.7.0/qwen3.8-flash-next/`](docs/benchmarks/1.7.0/qwen3.8-flash-next/)
- Methodology & reproducibility scripts: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (legacy baselines in [`docs/benchmarks/1.5.0/`](docs/benchmarks/1.5.0/) and [`docs/benchmarks/1.0.0/`](docs/benchmarks/1.0.0/)).

### 1. Single-Stream (Solo) Performance & Determinism
*1 Active Slot, Greedy Decoding (T = 0.0), n = 5 consecutive sterile trials with `prompt-cache = off` (+ 1 untimed warmup).*

| Task | Domain / Subject | Qwen4-35B-A3B (`tok/s`, TTFT, SHA-256) | Qwen 3.8 Flash Next (`tok/s`, TTFT, SHA-256) |
|---|---|---|---|
| **P1** | Systems & Concurrency (Python 3.12 DAG) | **94.45 ± 0.03 tok/s** · 58.6 ms · `d4f61c...` (100%) | **93.98 ± 0.03 tok/s** · 86.9 ms · `2bdbe9...` (100%) |
| **P2** | Formal Mathematics (Riemann-Lebesgue) | **97.70 ± 0.07 tok/s** · 53.9 ms · `8d7739...` (100%) | **97.82 ± 0.02 tok/s** · 82.2 ms · `9f51ac...` (100%) |
| **P3** | Linux Kernel Internals (4-Level Page Walk) | **98.55 ± 0.06 tok/s** · 60.6 ms · `29d530...` (100%) | **75.36 ± 0.01 tok/s** · 91.1 ms · `bd2379...` (100%) |
| **P4** | Russian Technical Translation & Stylistics | **86.59 ± 0.04 tok/s** · 58.5 ms · `f8fdc3...` (100%) | **79.57 ± 0.10 tok/s** · 93.0 ms · `3754e4...` (100%) |
| **P5** | Adversarial Abstention & Tool Dispatch | **99.49 ± 0.01 tok/s** · 59.5 ms · `5efe0f...` (100%) | **69.70 ± 0.05 tok/s** · 95.9 ms · `59a66b...` (100%) |
| **P6** | Agentic Engine Architecture & DRR Arbiter | **87.31 ± 0.02 tok/s** · 62.6 ms · `4a47e4...` (100%) | **65.37 ± 0.01 tok/s** · 95.6 ms · `7ec7c5...` (100%) |
| **MEAN** | **Grand Mean Across All Prompts** | **94.01 tok/s** · **58.9 ms** · **100.000% MATCH** | **80.30 tok/s** · **90.8 ms** · **100.000% MATCH** |

*Note on P1/P2 vs. P3–P6 MTP Behavior:* On highly structured code/LaTeX (P1/P2), the `Qwen4-35B-A3B` checkpoint's built-in 1-layer MTP head hits ~90–92% acceptance at step 0 but saturates around ~2.07–2.36 tok/verify when chained, whereas `Qwen 3.8 Flash Next` chains multi-step drafts up to ~3.91–4.20 tok/verify, keeping P1/P2 solo speeds close despite the 1.7× step-time gap.

### 2. Agentic Tool-Call Suite (`E1–E11`, `suffix-draft = off` vs `on`)
*1 Active Slot, T = 0.0, n = 5 trials per case (`prompt-cache = off`, `suffix-draft-max = 10`, `suffix-min-match = 4`). All 11 cases are 100.000% deterministic in both modes.*

| Case | Workflow | Qwen4-35B-A3B (`off` → `on`, Δ) | Qwen 3.8 Flash Next (`off` → `on`, Δ) |
|---|---|---|---|
| **E1** | `edit` (`kernels/hc.hip` check + comment) | 98.63 → **172.70 tok/s** (**+75.1%**) | 93.35 → 89.65 tok/s (-4.0%) |
| **E2** | `edit` (multi-file `SuffixIndex` + config) | 110.73 → **137.20 tok/s** (**+23.9%**) | 126.68 → **129.21 tok/s** (+2.0%) |
| **E3** | `edit` (clang `-Wshorten-64-to-32` fix) | 102.18 → **207.31 tok/s** (**+102.9%**) | 135.16 → 131.16 tok/s (-3.0%) |
| **E4** | `edit` (add 2 unit tests in `main()`) | 102.35 → **113.01 tok/s** (**+10.4%**) | 180.96 → **188.56 tok/s** (+4.2%) |
| **E5** | Full-file refactor (`suffix_draft.hpp`, no tools) | 108.13 → **221.10 tok/s** (**+104.5%**) | 112.87 → **141.56 tok/s** (**+25.4%**) |
| **E6** | `edit_batch` (3 batched replacements) | 111.29 → **117.68 tok/s** (+5.7%) | 119.48 → 117.64 tok/s (-1.5%) |
| **E7** | `apply_patch` (unified diff on `server_config.cpp`) | 112.99 → **141.38 tok/s** (**+25.1%**) | 142.49 → 136.97 tok/s (-3.9%) |
| **E8** | Parallel exploration (`grep_search` + `read_file` + `bash`) | 107.82 → **107.86 tok/s** (+0.0%) | 129.23 → 129.12 tok/s (-0.1%) |
| **E9** | Compound `bash` (build + test + `git diff`) | 124.10 → 122.77 tok/s (-1.1%) | 137.10 → 121.75 tok/s (-11.2%) |
| **E10** | `edit` (`CMakePresets.json` `strix-asan`) | 168.55 → 143.00 tok/s (-15.2%) | 123.88 → **125.06 tok/s** (+1.0%) |
| **E11** | Tool abstention (direct prose answer) | 88.61 → **89.06 tok/s** (+0.5%) | 71.46 → **71.53 tok/s** (+0.1%) |
| **MEAN** | **Grand Mean (Geomean Speedup)** | 112.31 → **143.01 tok/s** (**+27.34%**, `1.245×`) | 124.79 → **125.66 tok/s** (**+0.70%**, `1.005×`) |

### 3. Prefill Context Scaling
*1 Active Slot, T = 0.0, chunk = 4096: Real-world non-repeating C++ source repository files (`prompt-cache = off`).*

| Context Window | Evaluated Tokens | Qwen4-35B-A3B (Cold NVMe / Warm RAM / TTFT) | Qwen 3.8 Flash Next (Cold NVMe / Warm RAM / TTFT) |
|---|---|---|---|
| **4k Context** | 4,146 tokens | 3,167.9 / **3,124.6 ± 39.4 tok/s** (1.43 s, n=5) | 1,279.1 / **1,641.0 ± 182.2 tok/s** (2.71 s, n=5) |
| **16k Context** | 15,696 tokens | 3,189.1 / **3,215.4 ± 2.3 tok/s** (5.04 s, n=5) | 1,666.7 / **1,789.0 ± 0.7 tok/s** (9.02 s, n=5) |
| **32k Context** | 30,339 tokens | 3,216.3 / **3,212.6 ± 0.5 tok/s** (9.57 s, n=5) | 1,776.4 / **1,776.7 ± 0.2 tok/s** (17.27 s, n=5) |
| **64k Context** | 60,340 tokens | 3,171.1 / **3,173.5 ± 1.5 tok/s** (18.84 s, n=3) | 1,765.3 / **1,763.8 ± 0.2 tok/s** (33.84 s, n=3) |
| **128k Context** | ~123,701 tokens | 3,020.7 / **3,019.2 ± 0.6 tok/s** (41.33 s, n=3) | 1,707.4 / **1,707.6 ± 0.2 tok/s** (73.00 s, n=3) |

### 4. Multi-Slot Concurrency Scaling
*Parallel concurrent multi-agent load (T = 0.6, n = 3 measurement trials after warmup).*

| Active Slots | Qwen4-35B-A3B (Agg / Per-Slot / ITL p50 / p95) | Qwen 3.8 Flash Next (Agg / Per-Slot / ITL p50 / p95) |
|---|---|---|
| **1 Slot** | **95.45 ± 1.06 tok/s** (99.24/slot · 12.8 / 24.4 ms) | **83.44 ± 11.04 tok/s** (87.84/slot · 0.0 / 51.5 ms) |
| **2 Slots** | **125.57 ± 6.87 tok/s** (67.25/slot · 26.1 / 29.3 ms) | **95.13 ± 8.98 tok/s** (51.31/slot · 0.1 / 82.4 ms) |
| **4 Slots** | **142.03 ± 3.67 tok/s** (**38.45/slot** · 38.8 / 55.3 ms) | **113.01 ± 11.94 tok/s** (**32.64/slot** · 0.1 / 111.5 ms) |

### 5. Mixed Concurrency Isolation (3D + 1P / 2D + 2P / 1D + 3P)
*Mutual overlap contention window, continuous looped decoders, n = 3 trials (`chunk = 4096, chunk-shared = 1024`).*

| Profile | Qwen4-35B-A3B (Dec/Slot · Prefill Agg · Step p50/p95 · Max) | Qwen 3.8 Flash Next (Dec/Slot · Prefill Agg · Step p50/p95 · Max) |
|---|---|---|
| **3D + 1P** | **17.79 ± 0.40** · **1,882.2 ± 30.9** · 45.4 / 399.7 ms · **454.1 ms** | **15.59 ± 0.57** · **1,002.4 ± 4.0** · 96.5 / 747.3 ms · **834.6 ms** |
| **2D + 2P** | **19.56 ± 0.72** · **2,036.6 ± 27.8** · 27.7 / 388.6 ms · **419.1 ms** | **15.89 ± 0.11** · **1,100.3 ± 2.1** · 68.2 / 732.0 ms · **821.0 ms** |
| **1D + 3P** | **26.37 ± 5.54** · **2,120.0 ± 171.5** · 22.5 / 379.4 ms · **593.9 ms** | **20.69 ± 2.92** · **1,277.0 ± 66.4** · 49.9 / 700.5 ms · **2,278.2 ms** |

*Note on Mixed Latency & Arbiter Physics:* In 3D+1P and 2D+2P, the DRR GpuArbiter yields after every single 1024-token prefill quantum, bounding decode step p95 below **399.7 ms** on `Qwen4-35B-A3B` (**747.3 ms** on 125B). `chunk-shared = 1024` preserves high MoE grouped GEMM efficiency while preventing multi-second decode stalls.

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
- **Deficit Round Robin (DRR) GpuArbiter** — quantum prefill slicing (`chunk-shared`) guarantees non-blocking decode streaming during heavy repository prefill.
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
> **Do not build from `main` for production use — always check out the latest release tag** (e.g. `1.7.0`).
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
```

> **Note:** On SELinux systems (Fedora/RHEL), add `,Z` to the volume flags (e.g. `/path/to/prompt-cache:/cache:rw,Z`). If you intentionally want zero disk writes, pass `--prompt-cache ram` (or `off`); otherwise a read-only `prompt-cache-dir` will fail fast at startup.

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
