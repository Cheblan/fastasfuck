# Archived — Moved to [Cheblan/faf](https://github.com/Cheblan/faf)

> **This repository is archived (read-only).** Active development, issues, PRs, CI, and releases (starting with **2.2.0**) now live at **[github.com/Cheblan/faf](https://github.com/Cheblan/faf)**.
>
> **Why we moved:** We wanted a clean standalone repository instead of keeping the old fork lineage and legacy history around — and GitHub wanted $4/mo just to unlock basic repo management features (instead of letting us detach/manage it cleanly), so recreating a fresh repo from scratch was faster and free. Classic GitHub.
>
> Old releases (`<= 2.1.1`) and commit history stay preserved here.

---

# faf

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-6f42c1"></a>
  <img alt="Platform: Arch Linux, AMD Strix Halo (gfx1151)" src="https://img.shields.io/badge/platform-Arch%20Linux%20%C2%B7%20Strix%20Halo%20gfx1151-1abc9c">
  <a href="https://huggingface.co/collections/Cheblan/faf-quantizations"><img alt="Hugging Face Collection" src="https://img.shields.io/badge/weights-Hugging%20Face%20Collection-ffcc4d"></a>
  <a href="https://github.com/Cheblan/faf"><img alt="Repository" src="https://img.shields.io/badge/github-faf-blue"></a>
</p>

<h2 align="center">High-Throughput Multi-Agent LLM Engine for AMD Strix Halo.<br>Unified Memory · Up to 1M Context · Native Responses API</h2>

<p align="center">
Engineered specifically for the AMD Strix Halo unified memory architecture.<br>
Designed for heavy concurrent coding workloads (OpenCode 2, Codex CLI, Cursor) without multi-second decode stalls.
</p>

## Supported Models

faf natively supports three production hybrid MoE models on AMD Strix Halo:

| Model | Backend | Geometry | Weights (`weights.faf` + `ngram.table` + `vision.faf`) | Default Config | Key Notes |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4moe` | 35B total / 3B active · 40 layers · 256 experts (top-8) | `24.0 GiB` + `19.4 GiB` + `0.84 GiB` | [`deploy/faf-server.qwen4-35b-a3b.conf`](deploy/faf-server.qwen4-35b-a3b.conf) | **1M native context**; fastest prefill & multi-slot throughput ([weights](docs/WEIGHTS_QWEN4_35B_A3B.md)) |
| **Qwen 3.8 Flash Next** | `qwen4exp` | 125B total / 6B active · 48 layers · 512 experts (top-10) | `65.5 GiB` + `48.3 GiB` + `0.84 GiB` | [`deploy/faf-server.qwen3.8-flash-next.conf`](deploy/faf-server.qwen3.8-flash-next.conf) | **262k native / 512k YaRN**; multi-step chained MTP ([weights](docs/WEIGHTS_QWEN3.8_FLASH_NEXT.md)) |
| **Mistral 5 Nano** | `mistral5` | 95.2B total / 6.7B active · 40 blocks (32 GDP + 8 DSA) · 512 experts (top-10) | `50.3 GiB` (`speedy`) or `52.0 GiB` (`near_native`) + `—` + `3.11 GiB` | [`deploy/faf-server.mistral5-nano.conf`](deploy/faf-server.mistral5-nano.conf) | **1M native context**; native lossless `MXFP4` experts ([weights](docs/WEIGHTS_MISTRAL5_NANO.md)) |

---

## Performance Summary

*Bare-metal Arch Linux / AMD Strix Halo (`gfx1151`, 128 GB LPDDR5X-8533) with `prompt-cache = off`, `kv-cache = q8`, `chunk = 8192`, `suffix-draft = on`, `draft-head-2stage = on`, `lm-head-2stage = on`, and `mtp-vocab-filter = en`. Solo & Prefill rows are **`2.1.0`** raw JSONs in [`docs/benchmarks/2.1.0/`](docs/benchmarks/2.1.0/) (`chunk-shared = 512, prefill-yield = 4`); Multi-Slot & Mixed rows are carried over from [`docs/benchmarks/2.0.0/`](docs/benchmarks/2.0.0/) (`chunk-shared = 1024, prefill-yield = 2`). Historical tables and methodology are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/WEIGHTS_MISTRAL5_NANO.md](docs/WEIGHTS_MISTRAL5_NANO.md).*

| Metric | Qwen4-35B-A3B (`ngram-in-ram = on`) | Thinking-Cap Qwen 3.8 FN (`ngram-in-ram = off`) | Mistral 5 Nano `speedy-ht4` |
|---|---|---|---|
| **Multi-Agent Decode (4 slots, `T = 0.6`, `2.0.0`)** | **183.16 tok/s** agg (**51.8/slot**) | **116.30 tok/s** agg (**33.6/slot**) | **125.80 tok/s** agg (**38.8/slot**) |
| **Multi-Agent Decode (2 slots, `T = 0.6`, `2.0.0`)** | **156.18 tok/s** agg (**88.0/slot**) | **101.54 tok/s** agg (**58.9/slot**) | **104.47 tok/s** agg (**59.4/slot**) |
| **Solo Decode (`T = 0.0`, EN Mean, `2.1.0`)** | **132.77 tok/s** (up to **156.0** on P2) | **89.06 tok/s** (up to **110.4** on P2) | **84.66 tok/s** (up to **97.2** on P1) |
| **Prefill Warm RAM (`16k / 32k / 128k`, `2.1.0`)** | **3,652.8 / 3,600.1 / 3,397.2 tok/s** | **1,938.4 / 1,921.9 / 1,856.8 tok/s** | **2,136.6 / 2,089.3 / 1,940.2 tok/s** |
| **Prefill Cold `4k` (`2.1.0`)** | **3,649.2 tok/s** *(vs `2,493.9` SSD)* | **1,882.7 tok/s** | **2,114.0 tok/s** |
| **Mixed Concurrency (`3D + 1P`, `1024/2`, `2.0.0`)** | **15.48 tok/s**/slot · **2,217.1 tok/s** prefill | **9.29 tok/s**/slot · **1,180.9 tok/s** prefill | **5.62 tok/s**/slot · **1,242.9 tok/s** prefill |
| **Bit-Identity (`T = 0.0`, `2.1.0`)** | **100.000% SHA-256** (`5/5` per run; `ram == ssd` `6/6`) | **100.000% SHA-256** (`5/5` per run) | **100.000% SHA-256** (`5/5` per run) |

*Notes:*
- *Within every version, all 6 prompts are 100.000% deterministic across all 5 greedy trials (`T = 0.0`). Cross-version SHA-256 sets intentionally differ between `2.0.0` and `2.1.0`: `qwen4-35b-a3b` switched to `chat-template = qwen4` (`0/6`, `P5 = 181 tok` vs `191`), `mistral5-nano` switched default prefill kernels to `gdp-precision = half-u` WY/UT WMMA and `attention-precision = fast` DSA v2 (`1/6` on both packs), and the `2.1.0` Qwen 3.8 FN run matches `1.8.0` on `P1` (`d4e53aafaf`) rather than `2.0.0` (`2bdbe9e3fb`, `1/6` — recorded against a different Qwen 3.8 checkpoint).*
- *With `ngram-in-ram = off` ([`qwen4-35b-a3b-ssd/`](docs/benchmarks/2.1.0/qwen4-35b-a3b-ssd/)): `132.01 tok/s` solo, `3,155.8 / 3,636.2 / 3,591.2 / 3,398.8 tok/s` warm (`4k / 16k / 32k / 128k`).*
- *On Mistral 5 Nano, `weights_near_native.faf` is benchmarked in [`docs/benchmarks/2.1.0/mistral5-nano-near-native/`](docs/benchmarks/2.1.0/mistral5-nano-near-native/) (`70.46 tok/s` solo / `2,004.9 / 2,035.2 / 1,915.2 tok/s` prefill at `16k / 32k / 128k` — slower than `speedy-ht4`, intended only for near-native weight fidelity). Newer configs default to `chunk-shared = 512, prefill-yield = 4`, raising Mistral 5 `3D + 1P` decode from `5.62 → 14.31 tok/s/slot` (`p95` `785.5 → 485.4 ms`).*

---

## Unified Memory Architecture (128 GB DRAM Allocation)

On AMD Strix Halo, the Zen 5 CPU and RDNA 3.5 GPU share physical LPDDR5X-8533 unified memory (~273 GB/s peak). Memory allocations are statically planned and verified at engine startup:

| Memory Component | Qwen4-35B-A3B (`35B`) | Qwen 3.8 Flash Next (`125B`) | Mistral 5 Nano (`95B`, `speedy_ht4`) | Engineering Function |
|---|---|---|---|---|
| **Model Weights (`weights.faf` + `vision.faf`)** | **~24.9 GiB** (19.5%) | **~66.3 GiB** (51.8%) | **~53.5 GiB** (41.8%) | Resident in GPU-accessible DRAM ([35B](docs/WEIGHTS_QWEN4_35B_A3B.md) / [125B](docs/WEIGHTS_QWEN3.8_FLASH_NEXT.md) / [Mistral 5](docs/WEIGHTS_MISTRAL5_NANO.md)) |
| **Paged KV Cache Pool (`KvPagePool`, Q8, 4 slots)** | **~27.9 GiB** (21.8%) (`2M pool, 1M/slot`) | **~16.3 GiB** (12.7%) (`1M pool, 512k/slot`) | **~15.5 GiB** (12.1%) (`2M pool, 1M/slot`) | Pre-committed Q8 PagedAttention KV pool (`2M` total / `1M` per slot on 35B & Mistral 5; `1M` total / `512k` per slot on 125B) |
| **Prompt Cache RAM Tier (Hot Snapshots)** | **~57.2 GiB** (44.7%) | **~27.5 GiB** (21.5%) | **~46.8 GiB** (36.6%) | In-memory KV snapshot tier for instant multi-turn agent switching (`low-memory = adapt`) |
| **Prompt Cache Checkpoints & Deltas** | ~2.2 GiB (1.7%) | ~2.2 GiB (1.7%) | ~2.2 GiB (1.7%) | Per-conversation turn checkpoints + delta snapshots in RAM/disk |
| **PLE NVMe Streamer Row Cache** | ~2.5 GiB (1.9%) | ~3.0 GiB (2.3%) | **0.0 GiB** (0.0%) | 16,777,216 dynamic n-gram hot rows cached in RAM (`ngram-cache-rows = 16777216`; Mistral 5 uses no n-gram table) |
| **Working Scratch, Staging & Per-Slot State** | ~5.3 GiB (4.1%) | ~4.7 GiB (3.7%) | ~2.0 GiB (1.6%) | KV8 prefill staging, QSA/DSA score buffers, per-slot GDN/GDP recurrent states, and `chunk = 8192` GEMM/WMMA workspaces |
| **Kernel Headroom & Linux OS Safety Margin** | 8.0 GiB (6.3%) | 8.0 GiB (6.3%) | 8.0 GiB (6.3%) | Protected headroom for Linux kernel slabs, TCP sockets, and direct reclaim safety (`prompt-cache-ram-margin-gib = 8`, `amdgpu.gttsize=122880`) |
| **Total Physical DRAM** | **128.0 GiB** | **128.0 GiB** | **128.0 GiB** | **Guaranteed zero direct memory reclaim storms** |

---

## Features

- **OpenAI Chat, Completions & Responses API (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`)** — HTTP (JSON/SSE) and WebSocket routes with stateful sessions (`previous_response_id`), `logprobs` / `top_logprobs`, `min_p`, presence/frequency/repetition penalties, `tool_choice: "required"`, `parallel_tool_calls`, batch / `n` / `best_of` / FIM (`suffix`, `echo`), plus `/tokenize` and `/detokenize`.
- **Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`)** — JSON and SSE for **Claude Code** and **opencode**: thinking blocks, tool use, base64 images, `stop_sequences`, `tool_choice`, `output_config` effort and JSON schema format, prompt-cache hits reported as `cache_read_input_tokens`. See [Anthropic Messages API](#anthropic-messages-api-claude-code-opencode).
- **Vision Input** — `image_url` content parts (base64 `data:` URLs) through the in-engine vision tower (Qwen3-VL / Pixtral ViT), on by default (`vision = on`).
- **Drop-in `.strixw` Compatibility** — natively loads legacy `.strixw` weight packages and tables out of the box with zero reconversion needed.
- **Deficit Round Robin (DRR) GpuArbiter** — quantum prefill slicing (`chunk-shared = 512`, `prefill-yield = 4`) guarantees non-blocking decode streaming during heavy repository prefill.
- **Multi-Token Prediction (MTP), Two-Stage Act-PCA & Suffix Drafting** — native decoupled draft heads with escalating margin gates, n-gram table assist, default-enabled two-stage Act-PCA vocabulary heads (`--draft-head-2stage`, `--lm-head-2stage`), and lossless model-free **Suffix Drafting** (`--suffix-draft`, including line-number-stripping `lookup_view`) for +27–104% speedup on code/tool-call turns.
- **Compact Structured Logging (`--log-level`, `--log-format`)** — single-line `text` or `json` logs with `req=<id> slot=<n>` on every line, concurrent peer overlap (`with=`/`peers`), `shared_chunks`, and [`tools/reqlog.sh`](tools/reqlog.sh) isolation.
- **Long Context (1M Native / 512k YaRN)** — **1M (`1,048,576`) native** on `Qwen4-35B-A3B` and `Mistral 5 Nano`, **262,144 native** (**512k** with `rope-yarn-factor = 2`) on `Qwen 3.8 Flash Next`; chunked Q8 KV cache keeps memory flat and attention fast at depth.

| Option | Default | Description |
| :--- | :---: | :--- |
| `--suffix-draft` | `on` | Lossless model-free suffix drafting (`suffix-draft-max = 10`, `suffix-min-match = 4`): reuses longest matching continuation from context when it agrees with MTP step 0. |
| `--draft-head-2stage` | `on` | Two-Stage Act-PCA draft head (`R=512, M=512`, exact Q8 gather). **100% lossless** (`KLD = 0.0000`) — verified by the exact main head. Cuts draft step time ~30–44% and saves ~126 MB VRAM vs legacy Q4 draft (`en+ru`). |
| `--lm-head-2stage` | `on` | Two-Stage Act-PCA verify LM head (`R=512, M=1536`, exact Q8 gather over the full vocab). Saves 2.2–2.7 ms per verify round (+6–12% end-to-end tok/s). On Mistral 5, also covers `top_k = 0` with `min_p > 0` via exact shortlist rows (falling back to full Q8 when uncovered, or for `top_p`-only, grammars, `logit_bias`, and FP32). |
| `--lm-head-lora` | `off` | **Currently accepts `lm_head`-only PEFT adapters (`target_modules = ["lm_head"]`)** — shipped as a fast targeted fix for the multilingual-leak issue (full multi-layer LoRA support is planned; attention/MLP/MoE adapters are rejected). Delta applies at runtime over the untouched quantized head and `--lm-head-2stage`; `--lm-head-lora-scale` (default `1`) sets strength. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md) Section 7. |

### Two-Stage Act-PCA Vocabulary Heads (`--draft-head-2stage`, `--lm-head-2stage`)

On Strix Halo (32 MiB MALL, 273 GB/s LPDDR5X), dense 248k-vocab projections (`676 MB` in Q8) thrash cache on every decode/verify step. Both heads are enabled by default and run a 3-stage GPU pipeline: project hidden states to a 512-dim Activation-PCA subspace, shortlist top candidates in Q4 (`35.3 MB` draft for `en+ru` / `74.1 MB` LM head — less memory combined than the legacy 1.2.2 Q4 draft head alone), then compute **exact Q8 dot products** on the shortlisted rows.

* **First startup:** runs a one-time ~5 s calibration and caches the orthonormal basis in `draft2s_pca_r512.bin` (~2.6 MB) next to `weights.faf` (the weights directory should be writable on first launch; otherwise the basis recomputes cleanly at startup). Subsequent starts reload from cache in ~0.2 s, and `mtp_calib_cache.json` profiles isolate automatically (`+2s_r512_m512`, `+lm2s_m1536`).
* **Accuracy & safety:**
  * `--draft-head-2stage` is **mathematically lossless** (`KLD = 0.0000`; the verifier rejects and resamples any draft miss cleanly) and raises draft Top-1 agreement vs. Q8 from 96.5% to 100%.
  * `--lm-head-2stage` is **bit-identical at `T = 0.0`** (6/6 SHA-256 parity vs. full Q8) and virtually exact on live decode (`0/936` misses at `T = 0.6`, `KLD ~ 3e-13`; `0/128` on `<think>` at `T = 1.0`, `KLD ~ 1.4e-13`).
  * **Why `KLD ~ 3e-13` is physical zero (not a math/WMMA error):** Stage 3 computes the exact same asymmetric Q8 `dot2` arithmetic against `lm_head.weight` as full Q8 — **not** WMMA (which would cause `~1e-3` TVD / `~1e-6` KLD). Because FP32 FMA reduction order differs slightly between the gather kernel and full-matrix kernel, logits shift by at most ~1 ULP in FP32 (`~1.19e-7`, giving `TVD ~ 1e-7`), and quadratic KL expansion near `q = p` yields `KLD ~ (1e-7)^2 ~ 1e-14..3e-13` (scaling by `(1/T)^2` between `T = 1.0` and `T = 0.6`).
  * **Automatic fallback:** any request using `top_p`-only (no `min_p` or `top_k`), `top_k > 20`, JSON schema/grammar masks, `logit_bias`, penalties, or FP32 automatically bypasses `lm_head_2s` and runs the full Q8 `lm_head`. (On Mistral 5, `top_k = 0` with `min_p > 0` uses exact shortlist rows and falls back to full Q8 if uncovered.)

**When to turn them off:**
* **`--lm-head-2stage off`**: disable if you run high-temperature (`T >= 1.0`) creative writing in CJK or rare scripts with `top_k <= 20` and want zero tail pruning, if you run strict reference perplexity/KLD evals against full Q8, or if all your traffic hits the auto-fallback path (`top_k = 0` / grammars) and you want to reclaim 74 MB of VRAM.
* **`--draft-head-2stage off`**: rarely needed — keep it on unless you are A/B-benchmarking against the legacy Q4 draft head.

For full details, see Section 5 of [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

---

## Vision Input

faf serves multimodal input on `/v1/chat/completions` and `/v1/responses`: a message can mix text with OpenAI-shaped `image_url` parts, and the image goes through the in-engine vision tower (Qwen3-VL on Qwen models; Pixtral ViT on Mistral 5 Nano) — no external encoder server:

```sh
curl -s localhost:5300/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,<...>"}},
    {"type": "text", "text": "What is in this image?"}]}]}'
```

- **On by default** — `vision = on`; the tower (`vision.faf`, 857 MB for Qwen / 3.11 GiB Pixtral BF16 for Mistral 5 Nano) loads from the weights directory and ships in the Hugging Face quantization repos. Without the file (or with `vision = off`), image parts return HTTP 400.
- **`data:` URLs only** — the server decodes base64 payloads inline and never fetches remote URLs; `file` / `file_id` parts return HTTP 400.
- **Responses API** — `input_image` parts work in user messages and in `function_call_output` output (a screenshot tool's result). A continuation through `previous_response_id` keeps the session's images: even after the slot is evicted, a cold prefill forwards real pixels over the stored image rows, and a repeat of the same image skips the decode (grid memo).
- **Bounded RAM** — `vision-preprocess-limit` (default 2, max 16) caps concurrent image preprocessing (decode, resize, patch packing) across request threads; requests over the limit get a retryable HTTP 503.
- **Telemetry** — `faf_agg_vision_images_total` / `faf_agg_vision_seconds_total` on `/metrics`, plus `vision=` in each request's debug `request` log line.

---

## OpenAI Responses API (HTTP & WebSocket)

faf natively supports the OpenAI Responses API (`/v1/responses`) over both HTTP (JSON/SSE) and WebSocket for low-latency coding agents like **Codex CLI** and **OpenCode 2**:

- **Incremental state with `previous_response_id`**: upload history only once. Subsequent turns send only new deltas (~10–30 tokens), reusing 100% of the live session KV cache on the GPU without redundant tokenization or prefill:
  - **Cold Turn (Turn 1):** Ingests 15,000 tokens of file contents (~4.1s on 35B, ~7.0s on Mistral 5, ~7.7s on 125B).
  - **Subsequent Turns (Turns 2..N):** Server matches live GPU session and prefills **only the 20–50 token delta in < 25 ms** (TTFT reduced by 99.8%).
- **WebSocket Route (`ws://localhost:5300/v1/responses`)**: maintains an active multi-turn connection, streaming granular token events (`response.output_text.delta`, `response.reasoning_text.delta`, `response.function_call_arguments.delta`) and handling non-blocking cancellation (`response.cancel`).
- **Reasoning Control**: control think blocks dynamically with `reasoning: {"effort": "none" | "low" | "medium" | "high"}`.
- **Flat & Nested Tool Calls**: natively handles flat and nested tool schemas with seamless `function_call_output` chaining.

---

## Anthropic Messages API (Claude Code, opencode)

faf serves the Anthropic Messages API — `POST /v1/messages` (JSON or SSE) and `POST /v1/messages/count_tokens` — so **Claude Code** and **opencode** can use it as their backend. A request is translated to a chat completions request and takes the `/v1/chat/completions` path (same template, prompt cache, tool-call parser and vision); the engine's output comes back as Anthropic content blocks and events.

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

You need an AMD Strix Halo machine with 128 GB of memory running Arch Linux (or compatible Linux distribution), and a fast NVMe drive (~45 GiB free for `Qwen4-35B-A3B`, ~55 GiB per pack for `Mistral 5 Nano`, or ~115 GiB free for `Qwen 3.8 Flash Next`).

### 1. Kernel Command Line Configuration
To prevent ROCm page-fault stalls and ensure safe allocation headroom, add the following parameters to your bootloader (e.g. in `/etc/default/grub` or systemd-boot loader entry) and reboot:

```bash
ttm.pages_limit=31457280 amdgpu.gttsize=122880 amd_iommu=off transparent_hugepage=madvise
```

### 2. Install Native Arch ROCm Packages & Build
faf builds natively on Arch Linux using official ROCm packages for `gfx1151` (tested with ROCm 10.1 / HIP 7.16):

> [!IMPORTANT]
> **Do not build from `main` for production use — always check out the latest release tag** (e.g. `2.1.0`).
> `main` is our rolling integration branch where new features land and subtle regressions can still surface before a release is cut. Release tags are fully verified production snapshots with no expected surprises — and if you ever hit a bug on a release tag, please open a GitHub Issue so we can fix it right away.

```sh
# Install native Arch ROCm packages
sudo pacman -S rocm-hip-sdk hip-runtime-amd rocm-llvm cmake ninja

git clone https://github.com/Cheblan/faf && cd faf
git checkout "$(git describe --tags --abbrev=0)"
cmake --preset prod && cmake --build --preset prod
```

Available CMake presets:
- `prod`: Release build of `faf-server` only (`build/prod/faf-server`).
- `test`: RelWithDebInfo build of `faf-server` and the `tests` suite (`build/test/`).
- `tools`: Release build of `.faf` / n-gram conversion and inspection utilities (`build/prod/`).
- `quant`: Offline HT4 trellis encoder libraries (`ht_trellis_hip`, `ht_trellis_cpu`; requires GCC 16 / `libstdc++ 16`).
- `profile`: Release build of `faf-server` with ROCTX ranges enabled (`build/profile/`).

### 3. Download Quantized Model Weights
Download pre-quantized weights, n-gram table, and tokenizer from the [Hugging Face Collection](https://huggingface.co/collections/Cheblan/faf-quantizations):

```sh
# Option A: Qwen4-35B-A3B (~44 GiB total; fastest prefill & multi-slot)
hf download Cheblan/Qwen4-35B-A3B-faf --local-dir /models/Qwen4-35B-A3B-faf --max-workers 16

# Option B: ThinkingCap Qwen 3.8 Flash Next 125B (~115 GiB total)
hf download Cheblan/ThinkingCap-Qwen3.8-Flash-Next-faf --local-dir /models/Thinking-Cap-Qwen-3.8-FN-faf --max-workers 16

# Option C: Mistral 5 Nano 95B-A7B (~54 GiB per pack; includes speedy_ht4, near_native, and Pixtral vision.faf)
hf download Cheblan/NemoChonk-Nano-95B-A7B-Preview-faf --local-dir /models/NemoChonk-Nano-95B-A7B-Preview-faf --max-workers 16
```

### 4. Run the Server
Serve an OpenAI-compatible API on port 5300 using the matching model config:

```sh
# Qwen4-35B-A3B:
build/prod/faf-server --config deploy/faf-server.qwen4-35b-a3b.conf

# Qwen 3.8 Flash Next (125B):
build/prod/faf-server --config deploy/faf-server.qwen3.8-flash-next.conf

# Mistral 5 Nano (95B-A7B):
build/prod/faf-server --config deploy/faf-server.mistral5-nano.conf
```

You can layer a personal override file on top of either default config so `git pull` stays conflict-free:

```sh
build/prod/faf-server --config deploy/faf-server.qwen4-35b-a3b.conf --config deploy/my.conf
```

#### Container (Podman / Docker)
The default `prompt-cache = on` writes snapshots to `/models/prompt-cache` using `O_DIRECT`. Mount `/models` read-write, or mount `/models` read-only with a separate writable NVMe cache directory:

```sh
# Pull the latest image first (`podman`/`docker run` defaults to `--pull=missing` and reuses cached `:latest`)
podman pull ghcr.io/cheblan/faf:latest  # or: docker pull ghcr.io/cheblan/faf:latest

# Option A: writable /models (simplest)
podman run -d --name faf \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  -p 5300:5300 \
  -v /path/to/models:/models:rw \
  ghcr.io/cheblan/faf:latest

# Option B: read-only /models + dedicated writable prompt-cache volume
podman run -d --name faf \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  -p 5300:5300 \
  -v /path/to/models:/models:ro \
  -v /path/to/prompt-cache:/cache:rw \
  ghcr.io/cheblan/faf:latest \
  --config /opt/faf/faf-server.conf --prompt-cache-dir /cache

# Option C: custom config overlay (mount host config into container and pass the container path)
podman run -d --name faf \
  --device /dev/kfd --device /dev/dri \
  --security-opt seccomp=unconfined \
  -p 5300:5300 \
  -v /path/to/models:/models:ro \
  -v /path/to/prompt-cache:/cache:rw \
  -v /path/to/my.conf:/etc/faf.conf:ro \
  ghcr.io/cheblan/faf:latest \
  --config /opt/faf/faf-server.conf --config /etc/faf.conf --prompt-cache-dir /cache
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
- **`Mistral 5 Nano` (`mistral5`):** Preserves all `512` routed experts in lossless native `MXFP4` (`E2M1+E8M0`), paired with either Block-16 LDLQ `HT4` body (`weights_speedy_ht4.faf`, `50.34 GiB`, `0.01617` OOD KLD) or `Q8_G64` body (`weights_near_native.faf`, `52.01 GiB`, `0.00336` OOD KLD — beating native `MXFP8`), built via `convert_mistral5` ([docs/WEIGHTS_MISTRAL5_NANO.md](docs/WEIGHTS_MISTRAL5_NANO.md)).
- **Quantize custom checkpoints or evaluate GPTQ vs. GPTAQ:** Run [`tools/quantize_qwen4moe_gptq.py`](tools/quantize_qwen4moe_gptq.py) (`Qwen4-35B-A3B`) or [`tools/quantize_qwen_gptq.py`](tools/quantize_qwen_gptq.py) (`Qwen 3.8 Flash Next`). See the model-specific weight guides above for the complete `.faf` precision schemas, ablation findings, and ROCm/Strix Halo quantization best practices.

---

## License

[AGPL-3.0](LICENSE). The engine server is licensed under AGPL-3.0. Licenses for served model weights are separate and governed by their respective authors.
