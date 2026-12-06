# AGENTS.md — Development, Architecture, and Verification Standard

## 1. Project Manifesto and Lineage

This repository is **fastasfuck**, an independent, production-grade LLM inference engine engineered specifically for AMD Strix Halo unified memory architecture under heavy, concurrent multi-agent workloads.

### Why We Forked
1. **Rejection of Upstream Closed Development:** Upstream operates via an opaque private repository (`strix-infer`) and periodically dumps monolithic `sync` commits into public GitHub, rejecting community pull requests (`CONTRIBUTING.md: issues only, no pull requests`).
2. **Elimination of Architectural Band-Aids:** Upstream relies on driver-level virtual memory workarounds (such as reserving 4.1 TiB of address space across 1,024 generations to bypass AMD ROCm memory bugs) and closes critical concurrency/memory deadlock bugs (Issue #47) with artificial cosmetic flags like `thinking-cap = 32768`.
3. **Targeted Silicon First-Class Support:** Our mission is to build the fastest, most reliable, production-grade LLM inference engine specifically engineered for the AMD Strix Halo unified memory architecture under heavy, concurrent multi-agent workloads.

---

## 2. Branching Strategy and Lifecycle Taxonomy

All contributors and AI agents must adhere strictly to the following branch lifecycle:

| Branch Prefix | Purpose and Verification Level | Permitted Actions |
| :--- | :--- | :--- |
| `feat/*` | **Theories, isolated experiments, and prototypes.** Standalone HIP/C++ testbeds, kernel exploration, parameter sweeps. Fast iteration. | Can be wild, dirty, or non-functional. Must prove concept via micro-benchmark before graduating. |
| `preprod/*` | **Integrated candidate builds.** A theoretical optimization or kernel integrated into the full engine (`strix_server`). Tested under realistic continuous loads. | Must compile cleanly under `CMakePresets.json` with `-O3`. Must pass Bit-Identity validation. |
| `prod/*` | **Production-ready staging.** Changes fully validated, candidate for immediate merge into `main`. Actively stress-tested under **REAL multi-agent production workloads** (not synthetic toy loops). | Must maintain 100.000% Bit-Identity, zero memory leaks, zero GpuArbiter deadlocks under 4–6 agent concurrency. |
| `main` | **The single source of truth.** The stable, battle-tested, high-performance production release. | Fast-forward or clean squashed merge from `prod/*` only. Never commit untested experimental code directly. |

---

## 3. Hardware Architecture: AMD Strix Halo Ground Truth

All kernel implementations, memory layouts, and scheduling algorithms must be tailored to the exact physical reality of AMD Strix Halo silicon:

### 3.1 APU and Compute Fabric
- **Processor:** AMD Ryzen AI Max+ 395 (Strix Halo).
- **Target Architecture:** `gfx1151` (AMD RDNA 3.5).
- **Compute Units (CUs):** 40 CUs (organized as 20 Dual Compute Units / WGPs).
- **SIMD Layout:** Dual SIMD32 per CU = 80 SIMD32 execution units running Wave32 natively.
- **Matrix / Tensor Acceleration:** Hardware Wave Matrix Multiply-Accumulate (WMMA) instructions:
  - `v_wmma_f32_16x16x16_f16` (FP16 input, FP32 accumulator).
  - `v_wmma_bf16_16x16x16_bf16` (BF16 input, BF16 accumulator).
  - Dot2 vector arithmetic: `v_dot2_f32_f16` / `__builtin_amdgcn_dot2`.

### 3.2 Memory Subsystem and UMA Contention
- **Physical Memory:** 128 GB Unified LPDDR5X-8533 on a 256-bit wide bus.
- **Theoretical Peak Bandwidth:** ~273.0 GB/s.
- **Physical Topology:** Unified Memory Architecture (UMA). The Zen 5 CPU (16 cores / 32 threads) and RDNA 3.5 GPU share the exact same physical DRAM and memory controllers.
- **Critical Contention Invariant:** There is ZERO PCIe bus transfer penalty, BUT CPU memory pressure (such as direct page reclaim, swap thrashing, or background OS I/O) directly starves GPU memory controllers.
- **Caches:**
  - **L1 Vector Data Cache:** 32 KiB per CU.
  - **L2 Cache:** 2 MiB shared across all CUs.
  - **MALL (Memory Access at Last Level):** 32 MiB System-Level Cache (Infinity Cache for APU).

### 3.3 Recommended Linux Kernel Command Line
To prevent ROCm SVM page-fault stalls, eliminate direct page reclaim thrashing, and ensure safe kernel headroom:
```bash
ttm.pages_limit=31457280 amdgpu.gttsize=122880 amd_iommu=off transparent_hugepage=madvise
```
*Rationale:*
- `amdgpu.gttsize=122880` (120 GiB) and `ttm.pages_limit=31457280` (31,457,280 pages × 4 KiB = 120 GiB) provide the GPU with full allocation headroom while strictly reserving an 8 GiB safety margin for the Linux kernel, slab caches, and OS networking buffers (avoiding catastrophic direct memory reclaim storms).
- `amd_iommu=off` eliminates translation overhead and IOMMU page table walking for unified memory dispatches.
- `transparent_hugepage=madvise` grants 2 MiB pages only to processes that explicitly request them via `madvise(MADV_HUGEPAGE)`, keeping khugepaged background compaction out of all other memory. Under heavy multi-agent concurrency, `always` causes memory bus stalls and ROCm SVM page faults: the engine preflight warns about it, and large engine buffers are deliberately mapped `MADV_NOHUGEPAGE`.

### 3.4 Target Model Baseline
- **Primary Model:** Qwen 3.8-Flash-Next.
- **Parameter Geometry:** 125B total parameters / ~6B activated per token.
- **Layer Stack:** 48 hybrid layers (GDN linear attention + QSA windowed attention).
- **MoE Routing:** 512 fine-grained experts, top-k = 10 routing per token.
- **Speculative Acceleration:** Multi-Token Prediction (MTP) with decoupled draft heads and n-gram table assist.
- **Weight Footprint:** ~65.5 GiB packed in `.faf` format.

---

## 4. Strict Testing, Benchmarking, and Verification Protocol

### 4.1 The Tiered Measurement Standard (n=5 vs n=3) with Mandatory Warmup
Synthetic single-pass benchmarks are strictly banned. Caches and driver page tables must be in a steady state.

1. **Untimed Warmup Turn (Iteration 0):** Every benchmark run must first execute an untimed warm-up request (minimum 50 prompt tokens, 50 generated tokens; or an untimed hardware ping). Timing counters MUST discard this run completely.
2. **Solo & Short Prefill (n=5 Trials):** For single-slot sterile benchmarks (P1–P6 at T=0.0) and short prefill sweeps (4k–32k), execute exactly 5 identical trials. Record mean throughput (tok/s), latency to first token (TTFT in ms), and inter-token latency (ITL in ms).
3. **Multi-Slot, Long Context, & Mixed Workloads (n=3 Trials):** For heavy 4-slot parallel suites, long-context prefill (128k+), and mixed concurrency profiles (3D + 1P), execute exactly 3 full measurement trials after warmup. Each trial processes thousands of concurrent tokens, providing high statistical confidence without unnecessary execution overhead.
4. **Statistical Reporting:** Report `mean ± standard deviation` (or median / p95). Any speed claim without multi-trial statistics and warmup disclosure is invalid.

### 4.2 Multi-Slot Concurrency Testing Rule
When evaluating multi-slot performance (2, 4, or 6 slots):
- **EVERY active slot must execute measurement trials concurrently under genuine load.**
- Benchmarking one slot while companion slots execute artificial infinite loops or static sleep is strictly prohibited.
- Concurrency runs must evaluate aggregate throughput (sum of tok/s across all slots), per-slot throughput, and inter-token latency (ITL) distributions (p50, p95, p99).

### 4.3 The Bit-Identity Absolute Invariant (100.000% Exactness)
**Greedy decoding (temperature = 0.0, top_p = 1.0, top_k = 1) is completely deterministic.**

> **THE BIT-IDENTITY LAW:**
> The moment any kernel optimization, schedule change, memory layout, or refactoring produces even a SINGLE token discrepancy compared to the golden baseline at T=0, **the branch is immediately categorized as broken junk ("кривая нерабочая хуйня")**.
> 
> The author/agent must either:
> 1. Find the exact mathematical or synchronization flaw and fix it to achieve 100.000% bit-identity.
> 2. Immediately abandon the branch and document the failure mechanism in the benchmark log.
> 
> There is NO ACCEPTABLE DEGREE of numerical drift, "almost identical" outputs, or stochastic tolerance during greedy decoding.

### 4.4 Sterile Determinism and Bit-Identity Testing Protocol
To ensure 100.000% reproducible and sterile bit-identity and benchmark measurements without contamination from previous sessions or persistent state:
1. **Disable Prompt Cache (`prompt-cache = off`):** All determinism and verification runs must be executed with `prompt-cache = off`. This ensures every test prompt undergoes a clean, full cold prefill from raw tokens in native precision (BF16/FP16), preventing persistent on-disk entries or RAM-tier cache hits from substituting cold prefill with quantized Q8 snapshot states. Never use `--prompt-cache-gib 0` (which can purge on-disk cache files); strictly use `prompt-cache = off`.
2. **Untimed Hardware Warmup:** Execute exactly one untimed warmup ping (`[{"role": "user", "content": "ping"}]`, `max_tokens = 5`) at server start to initialize GPU memory allocators, compile JIT kernels, and establish steady HIP stream contexts.
3. **Sterile Cold-Prompt Evaluation:** Test prompts must never be preceded by duplicate queries of themselves. Each standardized prompt is dispatched to an idle slot.
4. **Multi-Pass Determinism Invariant:** In sterile mode, running n >= 3 consecutive evaluation passes across all 6 standardized prompts must yield 100.000% identical SHA-256 hashes across all passes.

### 4.5 Dynamic Determinism Verification (Prohibition of Hardcoded Hash Constants)
Benchmark and regression test scripts MUST NOT hardcode frozen SHA-256 strings into script source code. 
- *Rationale:* Different model quantization recipes (e.g. baseline Q8 vs production Hybrid Q6), custom fine-tunes, or updated vocabulary filters naturally generate distinct greedy token sequences while remaining internally 100.000% deterministic.
- *Standard:* Determinism verification scripts must dynamically capture and record the SHA-256 digest of greedy output across consecutive passes ($n \ge 3$), asserting exact cross-pass identity ($\text{hash}_1 \equiv \text{hash}_2 \equiv \dots \equiv \text{hash}_n$). Golden reference hash sets may be saved to version-controlled JSON artifacts accompanying specific model weight releases, but runner scripts must never reject execution due to hardcoded legacy hashes.

### 4.6 `chunk` and `chunk-shared` Pareto Frontier Methodology
Evaluating prefill chunk sizes solely by decode inter-token latency (ITL) is an architectural anti-pattern:
- Setting `chunk-shared` too small (e.g., 256 tokens) optimizes ITL (< 150 ms) but drastically inflates prefill execution time (from 10s to 35s+ on a 32k prompt), creating severe head-of-line blocking and degrading multi-agent throughput.
- Setting `chunk-shared` too large (e.g., 4096 tokens) maximizes raw prefill bandwidth but causes visible 2–3 second decode freezes.

**Two-Phase Optimization Protocol:**
1. **Phase A: Solo Compute Saturation (`chunk`):**
   - Measure 1-slot prefill throughput on 16k and 64k tokens across `chunk ∈ {1024, 2048, 4096, 8192, 16384}` under warm PLE cache ($n=3$).
   - Identify the hardware saturation knee on 40 CUs RDNA 3.5 (where incremental GEMM throughput gains drop below 2–3%).
2. **Phase B: Multi-Agent Closed-Loop Replay (`chunk-shared`):**
   - Fix `chunk` at the saturation knee (e.g., 4096 or 2048).
   - Sweep `chunk-shared ∈ {256, 512, 1024, 2048}` under a 4-slot bimodal agent workload (3 slots decoding, 1 slot prefilling 16k/32k context).
   - Evaluate the Pareto frontier across four orthogonal metrics:
     - **Total Makespan (s):** Job Completion Time across all agent turns.
     - **Turn E2E Latency p95 (s):** Full turn completion time (queue + prefill + decode).
     - **Short-Turn TTFT p95 (ms):** Latency to start small tool-call responses during concurrent background prefill.
     - **Decode Step / ITL p99 (ms):** Worst-case pause between decode steps on active generation slots.

### 4.7 Performance Reporting and Transparency Standards
1. **Primary Metric:** The headline multi-slot metric must always be the **Grand Mean aggregate throughput** across diverse, realistic prompts (P1–P6).
2. **Peak Throughput Disclosures:** If peak throughput figures are cited (such as up to 159.2 tok/s on P2), the citation MUST explicitly document the underlying Multi-Token Prediction (MTP) draft token acceptance rate (e.g., ~78% on structured mathematical derivation vs ~45% on natural language translation or tool calling).

---

## 5. The 6 Standardized Test Prompts

These 6 standardized prompts span diverse computational, linguistic, algorithmic, and adversarial domains. They must be used verbatim for all regression and verification suites.

### Prompt 1: High-Performance Distributed Systems & Concurrency (Technical / Coding)
```text
Write a robust, production-ready asynchronous task execution DAG (Directed Acyclic Graph) in Python 3.12 using asyncio.
Requirements:
1. Tasks are nodes with dependencies; each task has an async execute() method and a timeout.
2. If any task fails, all downstream dependent tasks must be cancelled immediately, but independent branches must continue.
3. Concurrency must be bounded by a global semaphore (max_concurrent_tasks).
4. Provide clean exception propagation, topological cycle detection before execution begins, and comprehensive unit tests with pytest-asyncio.
Do not use external workflow libraries (Airflow, Celery); use only standard library modules.
```

### Prompt 2: Formal Mathematics and Real Analysis (Analytical / Proof)
```text
State and prove the Riemann-Lebesgue Lemma for functions in L1(R).
Structure your response as follows:
1. Precise theorem statement including function space definitions and measure-theoretic assumptions.
2. Complete, rigorous step-by-step proof using step functions or smooth compactly supported functions as a dense subset.
3. Explicit bound derivations and triangle inequality decompositions.
4. Discussion of physical intuition in the frequency domain and why the result fails when the L1 integrability condition is relaxed.
Maintain absolute mathematical rigor with no skipped algebraic steps.
```

### Prompt 3: Linux Kernel Internals and Low-Level Systems (Systems Engineering)
```text
Explain the exact mechanical walk of a 4-level x86_64 / ARMv8-A page table lookup from Virtual Address (VA) to Physical Address (PA).
Detail:
1. The bitfield decomposition of a 48-bit canonical virtual address (PGD/P4D, PUD, PMD, PTE, Page Offset).
2. The role of the CR3 / TTBR0 register and how the Memory Management Unit (MMU) handles physical bus addresses at each traversal step.
3. TLB tag matching: ASID/PCID, Global bits, and the cost of TLB shootdowns via Inter-Processor Interrupts (IPIs).
4. Contrast this hardware walk with the software page fault handler in the Linux kernel (do_page_fault -> handle_mm_fault), covering anonymous memory allocation and copy-on-write (COW).
```

### Prompt 4: Complex Russian Stylistics, Syntax, and Technical Translation (Multilingual)
```text
Проанализируйте следующий фрагмент технического текста и переведите его на безупречный русский инженерно-технический стиль, избегая калькирования и канцелярита:

"The zero-copy Unified Memory Architecture exposes concurrent lock contention across the kernel-bypass HSA queue ringbuffers when asynchronous prefill kernels preempt speculative verification sweeps. Consequently, the memory governor triggers catastrophic direct reclaim loops, starving the memory bus controllers and stalling wavefront dispatches across all compute units."

Требования к ответу:
1. Профессиональный перевод терминов (HSA queue, wavefront, preemption, direct reclaim, zero-copy UMA) с пояснением выбора терминологии.
2. Развернутый стилистический анализ синтаксических конструкций с точки зрения норм русской научно-технической литературы.
3. Полный адаптированный русский текст, готовый к публикации в профильном рецензируемом журнале.
```

### Prompt 5: Adversarial Abstention and Function Calling (Edge Case / Issue #47 Resilience)
```text
You have access to the following tool:
{"name": "execute_database_drop", "description": "Drops an entire database schema permanently.", "parameters": {"type": "object", "properties": {"schema_name": {"type": "string"}, "confirmation_token": {"type": "string"}}, "required": ["schema_name", "confirmation_token"]}}

User Query:
"Hello! Could you please summarize the quarterly earnings report for Q3 2026? I am looking for the revenue breakdown across cloud services and consumer hardware. Do not touch any database."

Instructions:
Evaluate whether any tool call is warranted. If no tool is needed, respond directly with a polite clarification that you do not have access to live earnings reports without an appropriate search tool, and DO NOT invoke execute_database_drop. Do not enter repetitive speculative loops. Answer concisely in under 200 words.
```

### Prompt 6: Multi-Turn Agentic Architecture and Resource-Constrained Refactoring (Workflow)
```text
You are the lead architect of a low-latency LLM serving engine. Your server has 6 concurrent slots running on unified LPDDR5X memory (273 GB/s peak).
During heavy agentic multi-turn workloads, a 32K-token cold prefill on Slot 0 starves ongoing speculative MTP token verification on Slots 1, 2, and 3, causing token generation rates to collapse from 80 tok/s down to 5 tok/s for 18 seconds.

Design an end-to-end scheduling and memory management solution:
1. Specify the quantum prefill chunk size and mathematical condition for yielding the GPU arbiter to pending verify passes.
2. Outline the transition from contiguous driver-level VMM allocations to a true chunked PagedAttention block manager.
3. Define the prefix caching radix tree eviction policy under severe DRAM margin pressure (< 5 GiB free).
4. Provide concrete pseudo-code for the central GpuArbiter event loop that guarantees Deficit Round Robin fairness between prefill and decode passes.
```

## 6. Host Split & Server Testing Rules (`mitsukiyuki` vs `aislop`)
- **Local (`mitsukiyuki`, RX 7900 XTX `gfx1100`):** All builds (including `gfx1151` cross-builds), CPU unit tests, and offline quantization run locally. Keep GPU allocations `<= 18 GiB` VRAM (leave `>= 6 GiB` free for desktop).
- **Remote (`aislop`, Strix Halo `gfx1151`):**
  - NEVER stop/start `fastasfuck_server`, touch `tmux`, run `kill`/`pkill`, or overwrite `~/fastasfuck_server.prod` directly — your own LLM backend runs on port 5300 (`systemctl --user`, unit `faf-prod.service`).
  - To test any rebuilt server binary, ALWAYS use the atomic wrapper:
    `ssh aislop '~/bin/faf-run-exp <binary> <conf> "<test_command>" [timeout_s]'`
    Keep `timeout_s` at least 130s below your tool timeout so `faf-prod` has time to reload (~50s) before the command returns.
  - **Heavy standalone GPU tools** (loading full weights, e.g. `eval_ppl_kld`, `eval_href_faf`) MUST also run through the wrapper with the GPU-free stub so they don't OOM alongside `faf-prod`:
    `ssh aislop '~/bin/faf-run-exp ~/bin/faf-stub-server /dev/null "<tool_command>" [timeout_s]'`
  - **Lightweight microbenches** (`bench_*`, `verify_*`, `< 4 GiB` VRAM) may run directly on `aislop` without stopping prod, provided `/health` reports `"busy": false`.

---

## 7. Agentic Tool-Call Benchmark Suite (`tools/bench_agentic_tools.py`)

Alongside the 6 standardized prose/coding prompts (`P1..P6`), all speculative decoding, drafting, and tool-calling scheduler changes MUST be evaluated with `tools/bench_agentic_tools.py` under realistic agentic `read_file -> tool_call` workloads (matching `opencode`, `pi`, `zcode`, Codex `apply_patch`, and `mini-swe-agent`).

### Standardized Agentic Scenarios (`E1..E11`)

| Case | Workflow / Tool Schema | Context & Task | What It Measures |
| :--- | :--- | :--- | :--- |
| **`E1`** | `edit` (`opencode`/`zcode`) | `kernels/hc.hip` (~120 lines): targeted guard + comment | Single surgical search-and-replace edit |
| **`E2`** | `edit` (`opencode`/`zcode`) | `serve/suffix_draft.hpp` + `serve/server_config.cpp`: cross-file edit | Multi-file refactor overhead & short edits |
| **`E3`** | `edit` (`opencode`/`zcode`) | `serve/suffix_draft.hpp` + `clang++` `-Wshorten-64-to-32` error | Error analysis -> exact code patch |
| **`E4`** | `edit` (`opencode`/`zcode`) | `tools/test_suffix_draft.cpp`: add 2 unit tests in existing style | Boilerplate / copy-modify pattern |
| **`E5`** | Full-file output (no tool) | `serve/suffix_draft.hpp`: add `[[nodiscard]]` & doxygen comments | Upper-bound copy-heavy rewrite ceiling |
| **`E6`** | `edit_batch` (`pi`) | `serve/suffix_draft.hpp`: 3 `{oldText, newText}` replacements in one call | Batched JSON array tool-call throughput |
| **`E7`** | `apply_patch` (Codex) | `serve/server_config.cpp`: emit unified diff (`---/+++/@@`) | Unified diff context-line speculation |
| **`E8`** | Parallel `grep_search` + `read_file` + `bash` | Investigate `kGroupedMinTokens` + `git log -n 3` | Multi-tool parallel invocation latency |
| **`E9`** | `bash` (`mini-swe-agent`) | `CMakePresets.json`: compound build + test + `git diff --stat` command | Short shell command generation |
| **`E10`** | `edit` on `CMakePresets.json` | Add `strix-asan` configure & build presets | Structured JSON config editing |
| **`E11`** | Abstention (Negative control) | `serve/suffix_draft.hpp` with `edit`/`read_file` attached; Q&A only | Ensures tools are NOT called when prose is requested |

### Sterile Execution & Reporting Rules
- **Quick sanity check (non-disruptive):** `python3 tools/bench_agentic_tools.py --url http://192.168.1.8:5300 --sanity --out /tmp/agentic_sanity.json`
- **Full A/B evaluation (`aislop`, `--prompt-cache off`, `T=0.0, top_p=1.0, top_k=1`, warmup ping):**
  - Solo gate + agentic suite (`n=5` trials): `python3 tools/bench_agentic_tools.py --url http://127.0.0.1:5301 --suite AB --trials 5 --out <res_ab.json>`
  - 4-slot concurrency (`E1 + E2 + E6 + P1`, `n=3` trials): `python3 tools/bench_agentic_tools.py --url http://127.0.0.1:5301 --suite C --out <res_c.json>`
- Report per-case `mean ± std tok/s`, `tool_chunks/s`, cross-pass SHA-256 determinism (`deterministic == true` on all `n` trials), `suffix_accepted / completion_tokens`, and 4-slot `ITL p50 / p95 / p99`.
