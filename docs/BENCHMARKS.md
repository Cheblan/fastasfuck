# Comprehensive Production Benchmarks & Verification Suite (`v1.7.1`)

## 1. System Ground Truth & Hardware Baseline

All benchmark results documented herein were gathered on bare-metal hardware under production operating system conditions:

| Parameter | Hardware Specification |
|---|---|
| **Processor** | AMD Ryzen AI Max+ 395 (Strix Halo) |
| **GPU Architecture** | AMD RDNA 3.5 (`gfx1151`), 40 Compute Units (20 Dual CUs / WGPs), Wave32 |
| **Unified DRAM** | 128 GB Unified LPDDR5X-8533 on a 256-bit memory bus (~273.0 GB/s theoretical peak) |
| **Operating System** | Arch Linux (Linux Kernel 7.3-zen, x86_64) |
| **Kernel Command Line** | `ttm.pages_limit=31457280 amdgpu.gttsize=122880 amd_iommu=off transparent_hugepage=madvise` |
| **Models Benchmarked** | **Qwen4-35B-A3B** (`qwen4moe`, `P02_SweetSpot` HT4+Q5/Q6 + `1207` MTP `.faf` v5, `24.03 GiB`) & **Qwen 3.8 Flash Next** (`qwen4exp`, ThinkingCap Hybrid Q6 `.faf` v4, `65.51 GiB`) |
| **KV Cache Precision** | 8-bit Quantized (`kv-cache = q8`) |
| **Speculative Decoding** | Multi-Token Prediction (`mtp-draft = 7`), Two-Stage Act-PCA (`draft-head-2stage = on`, `lm-head-2stage = on`), Lossless **Suffix Drafting** (`suffix-draft = on`, `suffix-draft-max = 10`, `suffix-min-match = 4`) |
| **Serving Configuration** | `chunk = 4096`, `chunk-shared = 1024`, `prefill-yield = 2` (DRR GpuArbiter production default), `prompt-cache = off` for sterile runs |

Raw JSON artifacts:
- **v1.7.1 (Current):** [`docs/benchmarks/1.7.1/qwen4-35b-a3b/`](benchmarks/1.7.1/qwen4-35b-a3b/) · [`docs/benchmarks/1.7.1/qwen3.8-flash-next/`](benchmarks/1.7.1/qwen3.8-flash-next/)
- **Historical baselines:** [`docs/benchmarks/1.7.0/`](benchmarks/1.7.0/) · [`docs/benchmarks/1.5.0/`](benchmarks/1.5.0/) · [`docs/benchmarks/1.0.0/`](benchmarks/1.0.0/)

---

## 2. Single-Stream (Solo) Performance & Determinism (`v1.7.1`)

- **Execution Profile:** 1 Active Slot, Greedy Decoding (`T = 0.0`, `top_p = 1.0`, `top_k = 1`, `seed = 2281488`).
- **Sterile Condition:** Prompt-cache snapshot substitution disabled (`prompt-cache = off`). Clean cold prefill on every run.
- **Protocol:** `n = 5` consecutive measurement trials per prompt (+ 1 untimed hardware warmup ping).
- **Determinism Standard:** Dynamic SHA-256 hash match across all 5 trials (no hardcoded hashes).

| Task | Domain / Subject | Qwen4-35B-A3B (`tok/s`, TTFT, SHA-256) | Qwen 3.8 Flash Next (`tok/s`, TTFT, SHA-256) |
|---|---|---|---|
| **P1** | Systems & Concurrency (Python 3.12 DAG) | **104.82 ± 0.02** · 59.7 ms · `eb4991...` (100%) | **91.99 ± 0.02** · 87.3 ms · `2bdbe9...` (100%) |
| **P2** | Formal Mathematics (Riemann-Lebesgue Lemma) | **126.76 ± 0.09** · 54.0 ms · `cdc8bf...` (100%) | **97.76 ± 0.01** · 82.7 ms · `335c76...` (100%) |
| **P3** | Linux Kernel Internals (4-Level Page Walk) | **118.62 ± 0.08** · 60.2 ms · `ae5ba0...` (100%) | **71.35 ± 0.02** · 91.5 ms · `bce4a9...` (100%) |
| **P4** | Russian Technical Translation & Stylistics | **101.35 ± 0.02** · 58.4 ms · `71a586...` (100%) | **72.12 ± 0.01** · 93.4 ms · `6648c4...` (100%) |
| **P5** | Adversarial Abstention & Tool Dispatch | **102.08 ± 0.02** · 59.1 ms · `556a59...` (100%) | **68.47 ± 0.01** · 96.2 ms · `59a66b...` (100%) |
| **P6** | Agentic Engine Architecture & DRR Arbiter | **93.37 ± 0.02** · 62.1 ms · `0ddc86...` (100%) | **67.91 ± 0.01** · 96.0 ms · `df573a...` (100%) |
| **GRAND MEAN** | **All 6 Diverse Standardized Prompts** | **107.83 tok/s** · **58.9 ms** · **100.000% MATCH** | **78.27 tok/s** · **91.2 ms** · **100.000% MATCH** |

### 2.1 MTP Vocabulary Filter: Universal `all` vs Localized `en+ru` (Historical v1.0.0 Ablation on 125B)

The engine provides `--mtp-vocab-filter` to control the vocabulary coverage of the MTP draft head without affecting the full base model vocabulary (`--lm-head-2stage` / full Q8 verifier always evaluates the full 248,320-token vocabulary, preserving 100.000% Bit-Identity `H_all == H_en_ru`). On `v1.0.0` (legacy Q4 draft head on 125B), pruning from `all` (248,320 rows, 357.6 MB) to `en+ru` (160,904 rows, 231.7 MB) cut draft latency from 2.11 ms to 1.57 ms (**+4.4% to +4.6%** decode throughput). With `--draft-head-2stage on` (default since `v1.5.0`), the candidate shortlist already cuts draft latency further, while `en+ru` remains recommended for English/Russian production deployments.

---

## 3. Agentic Tool-Call Suite (`E1–E11`, `suffix-draft = off` vs `on`, `v1.7.1`)

- **Execution Profile:** 1 Active Slot, `T = 0.0`, `n = 5` trials per case (`prompt-cache = off`, `suffix-draft-max = 10`, `suffix-min-match = 4`).
- **Script:** [`tools/bench_agentic_tools.py`](../tools/bench_agentic_tools.py) (`--suite B --trials 5`), covering `edit`, `edit_batch`, `apply_patch`, parallel `grep_search`/`read_file`/`bash`, full-file refactor (`E5`), and tool abstention (`E11`).
- **Determinism:** All 11 cases are **100.000% deterministic** across all 5 trials in both `suffix-draft = off` and `suffix-draft = on`.

| Case | Workflow | Qwen4-35B-A3B (`off` → `on`, Δ) | Qwen 3.8 Flash Next (`off` → `on`, Δ) |
|---|---|---|---|
| **E1** | `edit` (`kernels/hc.hip` check + comment) | 143.54 ± 0.10 → **185.13 ± 0.04** (**+28.97%**) | 91.57 ± 0.01 → 88.70 ± 0.02 (-3.13%) |
| **E2** | `edit` (multi-file `SuffixIndex` + config) | 186.56 ± 0.18 → 179.83 ± 0.25 (-3.61%) | 125.88 ± 0.19 → 123.80 ± 0.04 (-1.65%) |
| **E3** | `edit` (clang `-Wshorten-64-to-32` fix) | 138.11 ± 0.08 → **143.44 ± 0.72** (+3.86%) | 132.22 ± 0.16 → 128.21 ± 0.04 (-3.04%) |
| **E4** | `edit` (add 2 unit tests in `main()`) | 130.99 ± 0.07 → 129.15 ± 0.28 (-1.40%) | 176.73 ± 0.42 → **183.52 ± 0.12** (+3.84%) |
| **E5** | Full-file refactor (`suffix_draft.hpp`, no tools) | 165.63 ± 0.03 → **221.19 ± 0.04** (**+33.54%**) | 110.24 ± 0.08 → **137.88 ± 0.02** (**+25.07%**) |
| **E6** | `edit_batch` (3 batched replacements) | 177.50 ± 0.17 → **178.80 ± 0.25** (+0.73%) | 116.80 ± 0.02 → **122.01 ± 0.03** (+4.46%) |
| **E7** | `apply_patch` (unified diff on `server_config.cpp`) | 140.15 ± 0.16 → **171.47 ± 0.09** (**+22.35%**) | 131.51 ± 0.10 → 131.46 ± 0.21 (-0.04%) |
| **E8** | Parallel exploration (`grep_search` + `read_file` + `bash`) | 149.77 ± 0.10 → **150.26 ± 0.28** (+0.33%) | 126.30 ± 0.06 → 126.20 ± 0.03 (-0.08%) |
| **E9** | Compound `bash` (build + test + `git diff`) | 184.25 ± 0.17 → **191.38 ± 0.95** (+3.87%) | 134.01 ± 0.17 → 119.58 ± 0.06 (-10.77%) |
| **E10** | `edit` (`CMakePresets.json` `strix-asan`) | 174.08 ± 0.03 → **177.56 ± 0.14** (+2.00%) | 121.05 ± 0.04 → **122.19 ± 0.05** (+0.94%) |
| **E11** | Tool abstention (direct prose answer) | 110.61 ± 0.00 → **111.04 ± 0.05** (+0.38%) | 70.32 ± 0.02 → 70.31 ± 0.02 (-0.02%) |
| **GRAND MEAN** | **Mean (Geomean Ratio)** | **154.65 → 167.20 tok/s (+8.12%, `1.0759×`)** | **121.51 → 123.08 tok/s (+1.29%, `1.0109×`)** |

---

## 4. Prefill Context Scaling (`v1.7.1`, 1 Slot)

Evaluated on non-repeating C++ source repository files (`serve/*.cpp`, `serve/*.hpp`) at `T = 0.0` (`chunk = 4096`, `prompt-cache = off`), comparing cold NVMe lookahead reads with warm RAM/PLE cache (`n = 5` for 4k–32k, `n = 3` for 64k–128k):

| Context Target | Evaluated Tokens | Qwen4-35B-A3B (Cold NVMe / Warm RAM / TTFT) | Qwen 3.8 Flash Next (Cold NVMe / Warm RAM / TTFT) |
|---|---|---|---|
| **4k Context** | 4,146 tokens | 2,141.0 / **3,034.0 ± 319.0 tok/s** (1.47 s, n = 5) | 1,285.3 / **1,655.0 ± 191.3 tok/s** (2.69 s, n = 5) |
| **16k Context** | 15,704 / 15,703 tok | 2,993.3 / **3,246.8 ± 1.2 tok/s** (4.99 s, n = 5) | 1,648.0 / **1,805.3 ± 0.1 tok/s** (8.94 s, n = 5) |
| **32k Context** | 30,339 / 30,338 tok | 3,244.5 / **3,243.9 ± 1.3 tok/s** (9.51 s, n = 5) | 1,792.4 / **1,794.1 ± 0.6 tok/s** (17.11 s, n = 5) |
| **64k Context** | 60,429 tokens | 3,199.0 / **3,202.3 ± 0.2 tok/s** (18.69 s, n = 3) | 1,780.9 / **1,780.3 ± 0.7 tok/s** (33.58 s, n = 3) |
| **128k Context** | ~123,678 tokens | 3,048.5 / **3,049.3 ± 0.8 tok/s** (40.92 s, n = 3) | 1,723.1 / **1,723.4 ± 0.2 tok/s** (72.30 s, n = 3) |

*Note on I/O Lookahead:* On prompts ≥ 16k, Cold NVMe and Warm RAM prefill throughput are virtually identical (< 1% delta) because the engine's `set_lookahead` thread asynchronously reads chunk `k+1` from NVMe into pinned host memory while chunk `k` executes on the GPU compute units.

---

## 5. Multi-Slot Concurrency Scaling (`v1.7.1`, 1, 2, 4 Slots)

- **Execution Profile:** Concurrent multi-agent execution across slots (`T = 0.6`, `n = 3` full measurement trials after untimed warmup).
- **Prompts:** Parallel dispatch of diverse standardized tasks (`P1–P6`).

| Active Slots | Qwen4-35B-A3B (Agg / Per-Slot / ITL p50 / p95) | Qwen 3.8 Flash Next (Agg / Per-Slot / ITL p50 / p95) |
|---|---|---|
| **1 Slot** | **118.53 ± 2.85 tok/s** (124.44/slot · 0.0 / 30.8 ms) | **85.56 ± 9.66 tok/s** (90.33/slot · 0.0 / 52.3 ms) |
| **2 Slots** | **133.16 ± 16.82 tok/s** (75.32/slot · 0.1 / 52.5 ms) | **98.75 ± 10.97 tok/s** (53.36/slot · 0.0 / 79.1 ms) |
| **4 Slots** | **155.90 ± 6.14 tok/s** (**44.67/slot** · 0.2 / 67.3 ms) | **115.70 ± 15.49 tok/s** (**33.67/slot** · 0.1 / 107.4 ms) |

---

## 6. Mixed Concurrency Isolation (`v1.7.1`) & Chunk Pareto Frontier (`v1.0.0` Study)

### Production Default (`v1.7.1`, `chunk = 4096, chunk-shared = 1024, prefill-yield = 2`)
Evaluated strictly inside the mutual contention window (decoders continuously looped with `max_tokens = 512` to prevent early EOS idle tails; token counts proportionally weighted by server SSE `usage.completion_tokens`, `n = 3` trials):

| Profile | Qwen4-35B-A3B (Dec/Slot · Prefill Agg · Step p50/p95 · Max) | Qwen 3.8 Flash Next (Dec/Slot · Prefill Agg · Step p50/p95 · Max) |
|---|---|---|
| **3D + 1P** | **14.19 ± 1.04** · **2,248.0 ± 46.5** · 155.3 / 412.9 ms · **778.9 ms** | **9.76 ± 0.11** · **1,253.3 ± 8.1** · 262.8 / 753.2 ms · **818.3 ms** |
| **2D + 2P** | **16.32 ± 2.15** · **2,292.6 ± 26.7** · 53.1 / 406.1 ms · **444.6 ms** | **9.10 ± 0.55** · **1,298.9 ± 9.8** · 79.7 / 730.4 ms · **786.0 ms** |
| **1D + 3P** | **17.97 ± 3.06** · **2,411.8 ± 36.8** · 31.7 / 387.9 ms · **416.2 ms** | **13.93 ± 1.11** · **1,357.9 ± 35.0** · 52.7 / 699.8 ms · **732.6 ms** |

### Architectural Reference: Chunk Saturation Knee & Triad (`v1.0.0` Study on 125B, `docs/benchmarks/1.0.0/`)
Why `(chunk = 4096, chunk-shared = 1024)` is the production default (swept on `Qwen 3.8 Flash Next` 125B in `v1.0.0`, [`docs/benchmarks/1.0.0/benchmark_chunk_pareto.json`](benchmarks/1.0.0/benchmark_chunk_pareto.json)):

1. **Solo Compute Saturation Knee (`chunk`):** `4096` captures the RDNA 3.5 compute saturation knee (`1,819.5 tok/s` monotonic on 16k vs `1,668.0` at `2048` and `1,907.2` at `8192`).
2. **MoE Routing Mathematics (`chunk-shared`):** With 512 fine-grained experts and `top-k = 10`, `chunk-shared = 256` sends only ~5 tokens per expert (degrading prefill by `-58.5%` and bloating makespan from `20.8 s` to `56.1 s`), whereas `chunk-shared = 1024` sustains ~20 tokens per expert while bounding steady-state decode step p95 under ~750 ms on 125B (~400 ms on 35B).
3. **1D + 3P Max ITL:** During the ~44s prefill window, when the single decoder transitions between looped queries, an isolated prefill slot can execute one solo `4096`-token quantum (~2.3s on 125B) before the GpuArbiter detects renewed decode concurrency and returns to `chunk-shared = 1024`.

---

## 7. UMA Memory Footprint & Partitioning (128 GB Allocation)

On AMD Strix Halo, CPU and GPU share 128 GB Unified LPDDR5X DRAM on a 256-bit bus. Memory buffers are statically allocated and validated at engine startup to completely avoid Linux direct page reclaim storms:

| Memory Component | Qwen4-35B-A3B (`35B`) | Qwen 3.8 Flash Next (`125B`) | Engineering Function |
|---|---|---|---|
| **Model Weights (`weights.faf` + `vision.faf`)** | **~24.9 GiB** (19.5%) | **~66.3 GiB** (51.8%) | Resident in GPU-accessible DRAM ([35B](WEIGHTS_QWEN4_35B_A3B.md) / [125B](WEIGHTS_QWEN3.8_FLASH_NEXT.md)) |
| **KV Cache (4 slots × 262,144 tokens)** | ~13.7 GiB (10.7%) | ~20.4 GiB (15.9%) | Chunked Q8 PagedAttention KV buffers (1.05M total context) |
| **Prompt Cache RAM Tier (Hot Snapshots)** | **~69.0 GiB** (53.9%) | **~21.2 GiB** (16.6%) | In-memory KV snapshot tier for instant multi-turn agent switching (`low-memory = adapt`) |
| **Turn Resume Points & Delta History** | ~2.2 GiB (1.7%) | ~2.2 GiB (1.7%) | 32 in-RAM turn checkpoints + deltas for agent backtrack/edits |
| **PLE NVMe Streamer Row Cache** | 1.5 GiB (1.2%) | 1.5 GiB (1.2%) | 8,388,608 dynamic n-gram hot rows cached in RAM |
| **Working Scratch & Activation Buffers** | 0.4 GiB (0.3%) | 0.4 GiB (0.3%) | HIP streams, GEMM workspaces, and WMMA accumulators |
| **Kernel Headroom & Linux OS Safety Margin** | 16.0 GiB (12.5%) | 16.0 GiB (12.5%) | Protected headroom for kernel slabs, page tables, networking, and direct reclaim safety |
| **Total Physical DRAM** | **128.0 GiB** | **128.0 GiB** | **Guaranteed zero direct memory reclaim storms** |

---

## 8. OpenAI Responses API (`/v1/responses`) Multi-Turn Savings

The engine natively supports incremental session state via `previous_response_id` over both HTTP and WebSocket (`ws://`):

```mermaid
%%{init: {'sequence': {'mirrorActors': false}}}%%
sequenceDiagram
    autonumber
    actor Client as Codex CLI / OpenCode 2
    participant Engine as fastasfuck_server (/v1/responses)
    participant GPU as AMD Strix Halo (128 GB UMA)

    Note over Client,Engine: Turn 1: Cold Repository Ingestion (15,000 tokens)
    Client->>Engine: POST /v1/responses (full repository context, prompt_cache=on)
    Engine->>GPU: Full prefill (15,000 tokens @ ~1,789 tok/s = 8.4s)
    Engine-->>Client: Streaming response + response.id: "resp_step1"

    Note over Client,Engine: Turn 2: Agent Tool Execution (Delta: 35 tokens)
    Client->>Engine: POST /v1/responses (previous_response_id: "resp_step1", tool_output)
    Engine->>GPU: Reuses 100% of live KV cache on GPU (Delta prefill: 35 tokens @ 0.02s)
    Engine-->>Client: Instant streaming response (TTFT: 24 ms instead of 8.4 s)
```

- **Cold Turn (Turn 1):** Ingests 15,000 tokens of file contents and system prompts (~4.7 s on 35B, ~8.4 s on 125B).
- **Subsequent Turns (Turns 2..N):** Client sends only new tool outputs (`previous_response_id`). The server matches the live GPU session and prefills **only the 20–50 token delta in < 25 ms**, eliminating 99.8% of redundant prefill computation.

---

## 9. Reproducibility Standard Commands

All benchmark scripts are version-controlled in `tools/` and `tools/bench/` (run against a server started with `prompt-cache = off`):

```bash
MODEL=qwen4-35b-a3b   # or qwen3.8-flash-next
OUT=docs/benchmarks/1.7.1/$MODEL

# 1. Solo Sterile Benchmark (1 slot, T=0.0, n=5, prompt-cache=off)
python3 tools/bench/bench_solo_sterile.py --trials 5 --output $OUT/benchmark_solo_sterile_n5.json

# 2. Agentic Tool-Call Suite E1-E11 (1 slot, T=0.0, n=5, suffix-draft=on/off)
python3 tools/bench_agentic_tools.py --model $MODEL --suite B --trials 5 --out $OUT/benchmark_agentic_e1_e11.json

# 3. Prefill Context Scaling Benchmark on C++ codebase (4k-128k)
python3 tools/bench/bench_prefill_scaling.py --repo . --output $OUT/benchmark_prefill_scaling.json

# 4. Multi-Slot Concurrency Benchmark (1, 2, 4 slots, T=0.6, n=3)
python3 tools/bench/bench_multislot_scaling.py --trials 3 --output $OUT/benchmark_multislot_scaling.json

# 5. Mixed Concurrency Isolation Benchmark (3D + 1P / 2D + 2P / 1D + 3P)
python3 tools/bench/bench_mixed_concurrency.py --trials 3 --output $OUT/benchmark_mixed_4096_1024.json
```
