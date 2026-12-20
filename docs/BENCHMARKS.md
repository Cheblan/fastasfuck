# Comprehensive Production Benchmarks & Verification Suite (`1.8.0`)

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
| **Speculative Decoding** | Multi-Token Prediction (`mtp-draft = 7`, **`mtp-vocab-filter = en`** default since `1.8.0`), Two-Stage Act-PCA (`draft-head-2stage = on`, `lm-head-2stage = on`), Lossless **Suffix Drafting** (`suffix-draft = on`, `suffix-draft-max = 10`, `suffix-min-match = 4`) |
| **Serving Configuration** | `chunk = 4096`, `chunk-shared = 1024`, `prefill-yield = 2` (DRR GpuArbiter production default), `prompt-cache = off` for sterile runs |

Raw JSON artifacts:
- **1.8.0 (Current):** [`docs/benchmarks/1.8.0/qwen4-35b-a3b/`](benchmarks/1.8.0/qwen4-35b-a3b/) · [`docs/benchmarks/1.8.0/qwen3.8-flash-next/`](benchmarks/1.8.0/qwen3.8-flash-next/)
- **Historical baselines:** [`docs/benchmarks/1.7.1/`](benchmarks/1.7.1/) · [`docs/benchmarks/1.7.0/`](benchmarks/1.7.0/) · [`docs/benchmarks/1.5.0/`](benchmarks/1.5.0/) · [`docs/benchmarks/1.0.0/`](benchmarks/1.0.0/)

---

## 2. Single-Stream (Solo) Performance & Determinism (`1.8.0`)

- **Execution Profile:** 1 Active Slot, Greedy Decoding (`T = 0.0`, `top_p = 1.0`, `top_k = 1`, `seed = 2281488`).
- **Draft Vocabulary Filter:** Default `mtp-vocab-filter = en` (~93k English/code draft rows; full 248k verifier unchanged).
- **Sterile Condition:** Prompt-cache snapshot substitution disabled (`prompt-cache = off`). Clean cold prefill on every run.
- **Protocol:** `n = 5` consecutive measurement trials per prompt (+ 1 untimed hardware warmup ping).
- **Determinism Standard:** Dynamic SHA-256 hash match across all 5 trials (no hardcoded hashes).

| Task | Domain / Subject | Qwen4-35B-A3B (`tok/s`, TTFT, SHA-256) | Qwen 3.8 Flash Next (`tok/s`, TTFT, SHA-256) |
|---|---|---|---|
| **P1** | Systems & Concurrency (Python 3.12 DAG) | **108.70 ± 0.06** · 55.9 ms · `f03c69...` (100%) | **98.60 ± 0.11** · 83.4 ms · `d4e53a...` (100%) |
| **P2** | Formal Mathematics (Riemann-Lebesgue Lemma) | **133.61 ± 0.11** · 50.4 ms · `66350c...` (100%) | **105.67 ± 0.08** · 77.7 ms · `9f51ac...` (100%) |
| **P3** | Linux Kernel Internals (4-Level Page Walk) | **106.22 ± 0.09** · 56.6 ms · `f283ce...` (100%) | **76.93 ± 0.12** · 87.0 ms · `3edcbd...` (100%) |
| **P4** | Russian Technical Translation & Stylistics *(out-of-filter)* | **64.15 ± 0.02** · 54.3 ms · `9ea9b8...` (100%) | **45.70 ± 0.02** · 88.4 ms · `ce0bd7...` (100%) |
| **P5** | Adversarial Abstention & Tool Dispatch | **111.91 ± 0.02** · 55.1 ms · `3acc7e...` (100%) | **71.45 ± 0.01** · 91.4 ms · `59a66b...` (100%) |
| **P6** | Agentic Engine Architecture & DRR Arbiter | **104.79 ± 0.03** · 58.8 ms · `f3a11c...` (100%) | **72.41 ± 0.01** · 91.4 ms · `acc93d...` (100%) |
| **GRAND MEAN** | **EN Prompts (`P1–P3, P5–P6`; excl. P4)** | **113.05 tok/s** · **55.3 ms** · **100.000% MATCH** | **85.01 tok/s** · **86.2 ms** · **100.000% MATCH** |

*Note on `P4` (Russian) & `mtp-vocab-filter = en`:* Starting in `1.8.0`, all `deploy/*.conf` files and standard benchmark runs use `mtp-vocab-filter = en` by default, so **Grand Mean** is computed across `P1–P3, P5–P6` (excluding `P4`). Because Cyrillic tokens are not in the `en` draft shortlist, `P4` falls back more often to single-token steps (`64.15` / `45.70 tok/s` vs `101.35` / `72.12 tok/s` under `all` in `1.7.1`) while remaining 100% lossless (`100.000%` SHA-256 determinism). For Russian workloads, set `mtp-vocab-filter = en+ru`.

### 2.1 MTP Vocabulary Filter: Universal `all` vs Localized `en+ru` (Historical 1.0.0 Ablation on 125B)

The engine provides `--mtp-vocab-filter` to control the vocabulary coverage of the MTP draft head without affecting the full base model vocabulary (`--lm-head-2stage` / full Q8 verifier always evaluates the full 248,320-token vocabulary, preserving 100.000% Bit-Identity `H_all == H_en_ru`). On `1.0.0` (legacy Q4 draft head on 125B), pruning from `all` (248,320 rows, 357.6 MB) to `en+ru` (160,904 rows, 231.7 MB) cut draft latency from 2.11 ms to 1.57 ms (**+4.4% to +4.6%** decode throughput). With `--draft-head-2stage on` (default since `1.5.0`), the candidate shortlist already cuts draft latency further, while `en+ru` remains recommended for English/Russian production deployments.

---

## 3. Agentic Tool-Call Suite (`E1–E11`, `suffix-draft = off` vs `on`, `1.8.0`)

- **Execution Profile:** 1 Active Slot, `T = 0.0`, `n = 5` trials per case (`prompt-cache = off`, `suffix-draft-max = 10`, `suffix-min-match = 4`).
- **Script:** [`tools/bench_agentic_tools.py`](../tools/bench_agentic_tools.py) (`--suite B --trials 5`), covering `edit`, `edit_batch`, `apply_patch`, parallel `grep_search`/`read_file`/`bash`, full-file refactor (`E5`), and tool abstention (`E11`).
- **Determinism:** All 11 cases are **100.000% deterministic** across all 5 trials in both `suffix-draft = off` and `suffix-draft = on`.

| Case | Workflow | Qwen4-35B-A3B (`off` → `on`, Δ) | Qwen 3.8 Flash Next (`off` → `on`, Δ) |
|---|---|---|---|
| **E1** | `edit` (`kernels/hc.hip` check + comment) | 136.83 ± 0.13 → **150.45 ± 0.03** (**+9.95%**) | 125.01 ± 0.12 → 124.80 ± 0.14 (-0.16%) |
| **E2** | `edit` (multi-file `SuffixIndex` + config) | 209.64 ± 0.18 → 189.85 ± 0.11 (-9.44%) | 124.36 ± 0.10 → **141.22 ± 0.13** (**+13.56%**) |
| **E3** | `edit` (clang `-Wshorten-64-to-32` fix) | 143.38 ± 0.35 → **169.37 ± 0.04** (**+18.12%**) | 137.01 ± 0.06 → 127.02 ± 0.17 (-7.29%) |
| **E4** | `edit` (add 2 unit tests in `main()`) | 157.80 ± 0.28 → 153.78 ± 0.06 (-2.55%) | 147.31 ± 0.09 → **188.68 ± 0.59** (**+28.08%**) |
| **E5** | Full-file refactor (`suffix_draft.hpp`, no tools) | 185.45 ± 0.38 → **237.60 ± 0.09** (**+28.12%**) | 121.57 ± 0.13 → **147.56 ± 0.03** (**+21.38%**) |
| **E6** | `edit_batch` (3 batched replacements) | 185.57 ± 0.55 → **199.61 ± 0.53** (+7.57%) | 126.45 ± 0.24 → **129.50 ± 0.23** (+2.41%) |
| **E7** | `apply_patch` (unified diff on `server_config.cpp`) | 178.74 ± 0.39 → **184.02 ± 0.21** (+2.95%) | 152.41 ± 0.07 → 122.96 ± 0.10 (-19.32%) |
| **E8** | Parallel exploration (`grep_search` + `read_file` + `bash`) | 190.70 ± 0.34 → **190.87 ± 0.29** (+0.09%) | 140.91 ± 0.08 → 140.68 ± 0.18 (-0.17%) |
| **E9** | Compound `bash` (build + test + `git diff`) | 182.18 ± 0.39 → **225.98 ± 0.45** (**+24.04%**) | 139.75 ± 0.21 → **146.09 ± 0.18** (+4.53%) |
| **E10** | `edit` (`CMakePresets.json` `strix-asan`) | 194.74 ± 0.24 → **196.95 ± 0.28** (+1.14%) | 133.25 ± 0.14 → **134.19 ± 0.02** (+0.70%) |
| **E11** | Tool abstention (direct prose answer) | 112.25 ± 0.15 → 112.21 ± 0.13 (-0.04%) | 70.29 ± 0.07 → 70.26 ± 0.06 (-0.04%) |
| **GRAND MEAN** | **Mean (Geomean Ratio)** | **170.66 → 182.79 tok/s (+7.11%, `1.0670×`)** | **128.94 → 133.90 tok/s (+3.85%, `1.0323×`)** |

---

## 4. Prefill Context Scaling (`1.8.0`, 1 Slot)

Evaluated on non-repeating C++ source repository files (`serve/*.cpp`, `serve/*.hpp`) at `T = 0.0` (`chunk = 4096`, `prompt-cache = off`), comparing cold NVMe lookahead reads with warm RAM/PLE cache (`n = 5` for 4k–32k, `n = 3` for 64k–128k):

| Context Target | Evaluated Tokens | Qwen4-35B-A3B (Cold NVMe / Warm RAM / TTFT) | Qwen 3.8 Flash Next (Cold NVMe / Warm RAM / TTFT) |
|---|---|---|---|
| **4k Context** | 4,147 / 4,146 tok | 2,317.8 / **3,038.4 ± 352.8 tok/s** (1.47 s, n = 5) | 1,425.9 / **1,664.1 ± 116.0 tok/s** (2.65 s, n = 5) |
| **16k Context** | 15,684 / 15,682 tok | 3,004.8 / **3,279.6 ± 2.8 tok/s** (4.95 s, n = 5) | 1,685.4 / **1,791.1 ± 0.4 tok/s** (9.01 s, n = 5) |
| **32k Context** | 30,324 / 30,326 tok | 3,277.6 / **3,278.0 ± 1.1 tok/s** (9.41 s, n = 5) | 1,778.4 / **1,778.6 ± 0.4 tok/s** (17.28 s, n = 5) |
| **64k Context** | 60,399 tokens | 3,233.0 / **3,234.7 ± 1.1 tok/s** (18.57 s, n = 3) | 1,766.1 / **1,764.8 ± 0.6 tok/s** (34.01 s, n = 3) |
| **128k Context** | 124,853 / 124,857 tok | 3,090.8 / **3,089.5 ± 0.7 tok/s** (40.81 s, n = 3) | 1,716.5 / **1,716.9 ± 0.1 tok/s** (73.36 s, n = 3) |

*Note on I/O Lookahead:* On prompts ≥ 16k, Cold NVMe and Warm RAM prefill throughput are virtually identical (< 1% delta) because the engine's `set_lookahead` thread asynchronously reads chunk `k+1` from NVMe into pinned host memory while chunk `k` executes on the GPU compute units.

---

## 5. Multi-Slot Concurrency Scaling (`1.8.0`, 1, 2, 4 Slots)

- **Execution Profile:** Concurrent multi-agent execution across slots (`T = 0.6`, `n = 3` full measurement trials after untimed warmup).
- **Prompts:** Parallel dispatch over the EN prompt pool (`P1–P3, P5–P6`, excluding `P4` under default `mtp-vocab-filter = en`).

| Active Slots | Qwen4-35B-A3B (Agg / Per-Slot / ITL p50 / p95) | Qwen 3.8 Flash Next (Agg / Per-Slot / ITL p50 / p95) |
|---|---|---|
| **1 Slot** | **113.74 ± 13.16 tok/s** (119.46/slot · 0.1 / 29.1 ms) | **82.84 ± 6.65 tok/s** (87.23/slot · 0.1 / 41.7 ms) |
| **2 Slots** | **148.69 ± 15.30 tok/s** (85.23/slot · 0.1 / 44.4 ms) | **101.84 ± 17.45 tok/s** (57.30/slot · 0.1 / 72.5 ms) |
| **4 Slots** | **167.58 ± 6.87 tok/s** (**46.81/slot** · 0.2 / 66.9 ms) | **121.66 ± 14.86 tok/s** (**37.27/slot** · 0.2 / 103.0 ms) |

---

## 6. Mixed Concurrency Isolation (`1.8.0`) & Chunk Pareto Frontier (`1.0.0` Study)

### Production Default (`1.8.0`, `chunk = 4096, chunk-shared = 1024, prefill-yield = 2`)
Evaluated strictly inside the mutual contention window (decoders continuously looped with `max_tokens = 512` to prevent early EOS idle tails; token counts proportionally weighted by server SSE `usage.completion_tokens`, `n = 3` trials):

| Profile | Qwen4-35B-A3B (Dec/Slot · Prefill Agg · Step p50/p95 · Max) | Qwen 3.8 Flash Next (Dec/Slot · Prefill Agg · Step p50/p95 · Max) |
|---|---|---|
| **3D + 1P** | **15.47 ± 1.60** · **2,243.7 ± 57.7** · 66.6 / 402.9 ms · **470.8 ms** | **10.42 ± 0.96** · **1,257.4 ± 15.2** · 256.3 / 747.8 ms · **808.0 ms** |
| **2D + 2P** | **16.91 ± 0.64** · **2,326.5 ± 18.5** · 47.4 / 399.2 ms · **421.3 ms** | **9.66 ± 0.36** · **1,309.8 ± 3.7** · 76.2 / 732.8 ms · **767.1 ms** |
| **1D + 3P** | **20.89 ± 1.31** · **2,429.7 ± 21.1** · 31.0 / 384.6 ms · **400.9 ms** | **13.70 ± 1.05** · **1,362.3 ± 5.5** · 48.8 / 704.3 ms · **2,151.4 ms** |

### AR Multi-Slot Scaling (`--mtp off`) & `AR == MTP4` Greedy Parity (`1.7.1 → 1.8.0`)
In `1.8.0`, autoregressive (`--mtp off`) decode steps are batched across concurrent slots (`C1/C2/C4`, `T = 0.0`, `n = 3`) and `hc_down` / `attention_gqa` reductions are aligned so greedy `MTP4` matches `AR` bit-for-bit across all 8 test prompts (`P1–P6`, `4K Code`, `32K Prose`):

| Metric | Qwen4-35B-A3B (`1.7.1 → 1.8.0`) | Qwen 3.8 Flash Next (`1.7.1 → 1.8.0`) |
|---|---|---|
| **AR 1 Slot (`C1`)** | `66.21 → 68.35 tok/s` (`+3.2%`) | `42.98 → 44.23 tok/s` (`+2.9%`) |
| **AR 2 Slots (`C2`)** | `66.71 →` **`102.56 tok/s`** (**`+53.7%`**) | `43.28 →` **`65.64 tok/s`** (**`+51.7%`**) |
| **AR 4 Slots (`C4`)** | `66.59 →` **`138.88 tok/s`** (**`+108.6%`**) | `43.20 →` **`87.26 tok/s`** (**`+102.0%`**) |
| **`AR == MTP4` Greedy Parity** | `1/8 →` **`8/8 (100%)`** | `4/8 →` **`8/8 (100%)`** |

### Architectural Reference: Chunk Saturation Knee & Triad (`1.0.0` Study on 125B, `docs/benchmarks/1.0.0/`)
Why `(chunk = 4096, chunk-shared = 1024)` is the production default (swept on `Qwen 3.8 Flash Next` 125B in `1.0.0`, [`docs/benchmarks/1.0.0/benchmark_chunk_pareto.json`](benchmarks/1.0.0/benchmark_chunk_pareto.json)):

1. **Solo Compute Saturation Knee (`chunk`):** `4096` captures the RDNA 3.5 compute saturation knee (`1,819.5 tok/s` monotonic on 16k vs `1,668.0` at `2048` and `1,907.2` at `8192`).
2. **MoE Routing Mathematics (`chunk-shared`):** With 512 fine-grained experts and `top-k = 10`, `chunk-shared = 256` sends only ~5 tokens per expert (degrading prefill by `-58.5%` and bloating makespan from `20.8 s` to `56.1 s`), whereas `chunk-shared = 1024` sustains ~20 tokens per expert while bounding steady-state decode step p95 under ~750 ms on 125B (~400 ms on 35B).
3. **1D + 3P Max ITL:** During the ~44s prefill window, when the single decoder transitions between looped queries, an isolated prefill slot can execute one solo `4096`-token quantum (~2.3s on 125B) before the GpuArbiter detects renewed decode concurrency and returns to `chunk-shared = 1024`.

---

## 7. UMA Memory Footprint & Partitioning (128 GB Allocation)

On AMD Strix Halo, CPU and GPU share 128 GB Unified LPDDR5X DRAM on a 256-bit bus. Memory buffers are statically allocated and validated at engine startup to completely avoid Linux direct page reclaim storms:

| Memory Component | Qwen4-35B-A3B (`35B`) | Qwen 3.8 Flash Next (`125B`) | Engineering Function |
|---|---|---|---|
| **Model Weights (`weights.faf` + `vision.faf`)** | **~24.9 GiB** (19.5%) | **~66.3 GiB** (51.8%) | Resident in GPU-accessible DRAM ([35B](WEIGHTS_QWEN4_35B_A3B.md) / [125B](WEIGHTS_QWEN3.8_FLASH_NEXT.md)) |
| **Paged KV Cache Pool (`KvPagePool`, Q8, 4 slots)** | **~27.9 GiB** (21.8%) (`2M pool, 1M/slot`) | **~16.3 GiB** (12.7%) (`1M pool, 512k/slot`) | Pre-committed Q8 PagedAttention KV pool: 2,097,152 total / 1,048,576 per slot (35B) vs. 1,048,576 total / 524,288 per slot with YaRN 2x (125B) |
| **Prompt Cache RAM Tier (Hot Snapshots)** | **~57.2 GiB** (44.7%) | **~27.5 GiB** (21.5%) | In-memory KV snapshot tier for instant multi-turn agent switching (`low-memory = adapt`) |
| **Prompt Cache Checkpoints & Deltas** | ~2.2 GiB (1.7%) | ~2.2 GiB (1.7%) | Per-conversation turn checkpoints + delta snapshots in RAM/disk |
| **PLE NVMe Streamer Row Cache** | ~2.5 GiB (1.9%) | ~3.0 GiB (2.3%) | 16,777,216 dynamic n-gram hot rows cached in RAM (`ngram-cache-rows = 16777216`) |
| **Working Scratch, Staging & Per-Slot State** | ~5.3 GiB (4.1%) | ~4.7 GiB (3.7%) | KV8 prefill staging, QSA score buffers, per-slot GDN recurrent states, and `chunk = 8192` GEMM/WMMA workspaces |
| **Kernel Headroom & Linux OS Safety Margin** | 8.0 GiB (6.3%) | 8.0 GiB (6.3%) | Protected headroom for Linux kernel slabs, TCP sockets, and direct reclaim safety (`prompt-cache-ram-margin-gib = 8`, `amdgpu.gttsize=122880`) |
| **Total Physical DRAM** | **128.0 GiB** | **128.0 GiB** | **Guaranteed zero direct memory reclaim storms** |

---

## 8. OpenAI Responses API (`/v1/responses`) Multi-Turn Savings

The engine natively supports incremental session state via `previous_response_id` over both HTTP and WebSocket (`ws://`):

```mermaid
%%{init: {'sequence': {'mirrorActors': false}}}%%
sequenceDiagram
    autonumber
    actor Client as Codex CLI / OpenCode 2
    participant Engine as faf-server (/v1/responses)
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
OUT=docs/benchmarks/1.8.0/$MODEL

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
