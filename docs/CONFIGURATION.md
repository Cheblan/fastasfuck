# Server Configuration Guide (`faf-server.conf`)

This manual provides an in-depth reference for configuring the **faf** high-throughput LLM inference engine on AMD Strix Halo unified memory architecture (gfx1151 / Zen 5, 128 GB LPDDR5X-8533).

---

## 1. Syntax, Precedence, and Validation Rules

### 1.1 File Syntax
- **Format:** Key-value pairs structured as `key = value` (one setting per line).
- **Whitespace:** Whitespace around `=` is ignored (`chunk = 4096` is identical to `chunk=4096`).
- **Comments:** The `#` character marks comments anywhere on a line. Empty or whitespace-only lines are ignored.
- **Paths:** All filesystem paths defined in configuration files **must be absolute**. Relative paths depend on the invoker's working directory and are rejected at startup.
- **Booleans:** Flags take strictly `on` or `off`. Values such as `true`, `false`, `1`, or `0` are rejected by the strict parser.

### 1.2 Configuration Precedence
Engine configuration follows a strict layered precedence model:

```text
Built-in C++ Defaults < --config file1 < --config file2 < ... < CLI Flags (--key value)
```

1. **Built-in Defaults:** Compiled into `faf_server_options()` (`serve/server_config.cpp`).
2. **Configuration Files (`--config PATH`, repeatable):** Loaded left-to-right; later files override earlier ones while keeping duplicate keys within the same file as an error. This lets you keep your local overrides separate from the repo config:
   ```sh
   faf-server --config deploy/faf-server.conf --config deploy/my.conf
   ```
   If `--config` is omitted, the server operates on built-in defaults.
3. **Command-Line Flags (`--key value`):** Possess the highest precedence and override all configuration file entries and defaults.
4. **Home-Directory Tilde Expansion (`~/`):** Both `--config` and all `Path` / `PathOrOff` options (in config files and CLI flags) expand a leading `~` or `~/` using `$HOME` before absolute-path validation.

### 1.3 Strict Validation Invariant
The engine **never silently ignores unknown or invalid configuration options**. Any configuration defect causes an immediate, fatal startup abort naming the offending file, line number, or CLI flag:
- Unknown keys (protects against typos such as `total_slots` instead of `total-slots`).
- Duplicate keys in the file or across command-line flags.
- Lines missing an `=` delimiter or defining empty values.
- Type mismatches or numbers outside their physical allowed ranges `[lo, hi]`.
- Unreadable or missing configuration files.

---

## 2. Comprehensive Configuration Reference

### 2.1 Model Files & Binary Formats

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `weights` | `Path` | Valid file path | `/models/weights.faf` | Absolute path to quantized base model weights in `.faf` binary format (FAF unified tensor layout). |
| `ngram` | `Path` | Valid file path | `/models/ngram.table` | Absolute path to the prefix n-gram lookup table (int8 rows) powering the Prefix Lookahead Engine (PLE). |
| `tokenizer` | `Path` | Valid file path | `/models/tokenizer.json` | Absolute path to the HuggingFace `tokenizer.json` or Mistral `tekken.json` vocabulary file. |
| `vision` | `OnOff` | `on`, `off` | `on` | Enables multimodal vision encoder (`vision.faf` loaded from weights directory; accepts `data:` URL images). When `off`, image parts return HTTP 400 and vision kernels are not loaded. |
| `vision-preprocess-limit` | `Int` | `1` to `16` | `2` | Maximum concurrent images processed (decode, resize, patch tensor pack) across request threads. Protects against host RAM memory spikes. Requests exceeding the limit receive a retryable HTTP 503. |

---

### 2.2 Network & HTTP Server

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `host` | `Text` | IP address or hostname | `0.0.0.0` | Network interface address to bind and listen for incoming HTTP connections. |
| `port` | `Int` | `1` to `65535` | `5300` | TCP port for HTTP/REST and WebSocket endpoints. |
| `model-id` | `Text` | Any non-empty string | `qwen3.8-flash-next` | Model identifier string reported by `/v1/models` and completion responses. |
| `model-aliases` | `TextOrOff` | Comma-separated strings, `off` | `off` | Additional model aliases for `/v1/models` to ensure client compatibility (e.g. `gpt-4o,qwen-turbo`). |
| `api-key` | `TextOrOff` | Secret token string, `off` | `off` | Optional API key required for client requests, sent as `Authorization: Bearer <key>` or `x-api-key: <key>` (the Anthropic clients' header). `off` disables authentication. |
| `request-read-timeout-s` | `Int` | `1` to `3600` | `30` | Maximum socket idle time (seconds) while request body is streaming before aborting with HTTP 408. |
| `log-level` | `Text` | `error`, `warn`, `info`, `debug` | `info` | Logging verbosity: `error`, `warn`, `info` (startup summary, the settings that differ from their defaults, and one `start` + one `done` line per request), or `debug` (adds every setting, the memory breakdown, and each request's routing / resume / sampling / MTP / suffix / PLE / cache detail lines). See 2.2.1. |
| `log-format` | `Text` | `text`, `json` | `text` | Log line format: `text` (under systemd the journal's `<N>` priority prefix; run by hand a timestamp and an `INF`/`WRN`/`ERR`/`DBG` tag, colored on a terminal unless `NO_COLOR` is set) or `json` (one object per line for log aggregators). See 2.2.1. |
| `capture-dir` | `PathOrOff` | Valid directory path, `off` | `off` | Debug capture directory for each request's token IDs and MTP steps. `off` disables capture. |

#### 2.2.1 Log Lines

Every line about a request carries `req=<id> slot=<n>` (`slot=-` before the request has a slot: `queued`, `wait`, `failed`), so the lines of concurrent requests on several slots read apart. At `info`, a request is two lines:

```text
2026-12-06 14:03:11.123 INF req=12 slot=1 start   POST /v1/chat/completions stream=1 prompt=3379 cached=0 max=1024 T=0
2026-12-06 14:03:17.807 INF req=12 slot=1 done    stop total=6.68s ttft=1.27s prefill=2669t/s gen=464tok@85.5t/s mtp=78.4%
```

`done` also shows `queue=` (when it waited), `think=` (reasoning tokens), `calls=` (tool calls), `with=` (when other requests overlapped on sibling slots, e.g. `with=req11(d),req13(p+d)` where `p` = prefill and `d` = decode; omitted when solo) and `err=` (a failed request: an `ERR` line; a cancelled one is `WRN`). `start` also carries `with=` when another request is already running. `prefill=` is shown for prefills of 1,024 new tokens or more. At `debug`, the same request adds `request` (client, body size, model, messages, tools, thinking, sampling, format, images), `slot` (why the dispatcher picked that slot, including size-aware LRU eviction), `resume`, `prefill` (including `shared_chunks=<N>` for chunks sliced to `chunk-shared` due to active sibling decode), `mtp`, `suffix`, `ple`, `guard` and `cache` lines, all prefixed `req=12 slot=1`.

The `request` line's sampling fields are `top_p=`, `top_k=`, then only the ones that are on: `min_p=`, `presence_penalty=`, `frequency_penalty=`, `repetition_penalty=`, `seed=` (when the request set one); `asked=` lists the fields the request set itself (`-`: all server defaults). It also shows, when used: `logit_bias=`, `logprobs=1` (with `top_logprobs=` when alternatives were asked), `tool_choice=` (`required` or the function named), `parallel_tool_calls=0`, `format=`, and for `/v1/completions` `batch=` (prompts), `n=`, `best_of=`, `fim=1` (a `suffix`), `echo=1`.

A request that runs as several generations (chat `n`, completions `n` / `best_of` over each prompt of a batch) keeps one id: each generation has its own `start` and `done` line, the `start` lines ending `job=<i> jobs=<total>` (0-based, in the order submitted), and the full `request` line prints on job 0. A request refused before the engine is one `failed` line (`WRN` for 4xx, `ERR` for 5xx) with `status=` and `err=`; routes that never reach the engine (`/tokenize`, `/detokenize`) log only that line, without `req=`.

Under systemd (stderr connected to the journal), lines start with the syslog priority `<N>` instead of a timestamp and tag: journald keeps its own timestamp, `journalctl -p info` hides debug lines, and errors / warnings are colored by journalctl.

With `log-format = json`, each line is one JSON object (`<N>` still precedes it under systemd, so `MESSAGE` is the bare object):

```json
{"ts":"2026-12-06T14:03:17.807+01:00","level":"info","req":12,"slot":1,"event":"done","finish":"stop","total_s":6.68,"ttft_s":1.27,"prefill_tps":2669,"gen_tok":464,"gen_tps":85.5,"mtp_pct":78.4}
```

`req` / `slot` / `event` are present only when the line has them (`"slot":null` before a slot is assigned); `"peers":[{"req":11,"slot":0,"phase":"decode"},...]` appears on `start`/`done` when sibling slots overlapped; a numeric field's unit is in its key (`_s`, `_tps`, `_pct`, `_kb`); prose lines carry `"msg"`. One request's lines: `tools/reqlog.sh <id>` (the journal of the `faf-server` user unit; `FAF_UNIT` names another, `FAF_LOG=<file>` or `< file` reads a log file), for either format.

---

### 2.3 Slot Memory & Unified Memory Architecture (UMA)

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `total-slots` | `Int` | `1` to `8` | `4` | Number of concurrent agent sessions served simultaneously with complete hardware state isolation. |
| `capacity`<br>*(alias: `slot-capacity`)* | `Int` | `4096` to `1048576` | `262144` | Context capacity per slot in tokens (256K tokens per active slot). |
| `total-capacity` | `Int` | `0` to `16777216` | `1048576` | Global physical capacity ceiling across all slots (4 slots x 262,144 = 1,048,576 tokens). `0` = unconstrained by a global ceiling. |
| `kv-cache` | `Text` | `q8`, `bf16` | `q8` | KV cache quantization format: `q8` (saves 50% DRAM vs BF16 with negligible perplexity difference) or `bf16`. |
| `rope-yarn-factor` | `Number` | `1.0` to `8.0` | `1` | Context extension multiplier using YaRN: positions = 262,144 x factor. `1` uses trained RoPE without scaling. |

---

### 2.4 Prefill Scheduling & Interleaving (Pareto Frontier)

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `chunk` | `Int` | `1` to `16384` | `8192` | Solo prefill quantum in tokens. Matches the RDNA 3.5 compute saturation knee (40 CUs / 20 WGPs), maximizing GEMM bandwidth. |
| `chunk-shared` | `Int` | `0` to `16384` | `512` | Prefill quantum used when another slot is actively decoding. Prevents inter-token latency (ITL) freezes on active agent turns while maintaining high MoE expert saturation. `0` = always full chunk. |
| `prefill-yield` | `Int` | `1` to `16` | `4` | Number of decode verify batches executed between exclusive `chunk-shared` prefill chunks while other slots are actively decoding (`1` = yield after every decode batch, `4` = balanced decode responsiveness and prefill throughput). |

Among waiting prefills, the one with the fewest rows prefilled so far for its request goes first. At most four chunks of other prompts run past a waiting one (a bound that holds while at most five prefills wait). A chunk that starts while a long prompt is between its own chunks does not count against that bound, so a stream of short prompts can slow a long one to one chunk in six when no slot is decoding (one in five when one is). After a chunk the GPU may wait up to 2 ms for the slot that just ran it, so that its next chunk can still go first.

---

### 2.5 Compute Precision

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `gdn-precision` | `Text` | `half-u`, `half`, `fast`, `exact` | `half-u` | Precision for GDN linear attention recurrent gates: `half-u` (FP16 inputs with FP32 accumulator via WMMA, U-path products as F16 hi + lo), `half` (one F16 product), `fast` (one BF16 product), or `exact` (BF16 hi + lo products). |
| `gdp-precision` | `Text` | `half-u`, `half`, `exact` | `half-u` | Precision for Mistral 5 prefill GDP (Householder-3) layers: `half-u` (strip-MALL chunked WY/UT WMMA with F16 hi + lo on `U`/`PU`/`K~^T U`, ~1.62x faster than `exact`), `half` (single F16 WMMA, ~1.83x faster), or `exact` (sequential FP32 scan). |
| `attention-precision` | `Text` | `fast`, `exact` | `fast` | Precision for QSA windowed attention and Mistral 5 DSA sparse attention prefill kernels: `fast` (QSA: P as one BF16 term; DSA: `Bc=128` register-K WMMA v2) or `exact` (QSA: P as BF16 hi + lo products; DSA: v1 kernel). |

---

### 2.6 Multi-Token Prediction (MTP) Speculative Drafting

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `mtp` | `OnOff` | `on`, `off` | `on` | Enables hardware speculative decoding via the decoupled MTP draft head. |
| `mtp-draft` | `Int` | `1` to `15` | `7` | Maximum speculative chain length per verification pass (up to 7 candidate tokens). |
| `suffix-draft` | `OnOff` | `on`, `off` | `on` | Model-free suffix drafting (SuffixDecoding, arXiv 2411.04975): when the MTP head's first draft agrees with the continuation of the context's longest earlier repeat (code re-emitted from a file, tool-call arguments, paths, quoted text), that continuation is verified instead of the head's chain. **Lossless** — the verify decides every token (greedy: argmax; `T > 0`: Leviathan with a point-mass `q`). See Section 6. |
| `suffix-draft-max` | `Int` | `1` to `15` | `10` | Most suffix tokens per verify. The length itself is chosen per step from the calibrated verify cost curve and the online acceptance estimate. Solo verify has `1 + N <= 16` rows (`M <= 16` uses decode, `M >= 17` uses WMMA). |
| `suffix-min-match` | `Int` | `3` to `16` | `4` | Minimum backward match length (tokens) required to trigger a suffix draft. `4` suppresses noisy 3-token false hits in free-form prose while preserving full speedup on code/diff/tool-call spans. |
| `mtp-margin` | `Number` | `0.0` to `100.0` | `1.5` | Base logit margin between top-1 and top-2 candidates under greedy decoding (T = 0). Candidate is drafted only if logit_1 - logit_2 >= margin. |
| `mtp-escalating-margin` | `OnOff` | `on`, `off` | `on` | Increases margin threshold with each successive step in the draft chain to suppress tail hallucinations. |
| `mtp-margin-slope` | `Number` | `0.0` to `1.0` | `0.08` | Margin increase per draft step: margin_k = margin_0 + k * slope. |
| `mtp-gate-rule` | `Text` | `cost`, `margin` | `cost` | Gating rule for greedy decoding (T = 0): `cost` or `margin` (both produce identical lossless greedy output). |
| `sampled-gate` | `Text` | `cost`, `margin` | `cost` | Gating rule for stochastic sampling (T > 0): `cost` (evaluates expected time speedup using empirical verify latency tables) or `margin`. |
| `mtp-vocab-filter` | `Text` | `all`, `en`, or `en+<blocks>` | `en` | Lossless draft-head vocabulary filter. Default `en` retains ~93,294 rows (core + English/code, lossless since the full 248k verifier is unchanged); `all` retains all 248,320 rows (slower drafting, emits startup warning). Filter mode requires mandatory `en` with blocks combined via `+`: `eu`, `ru` (`cyrillic`), `zh` (`cn`), `ja` (`jp`), `ko` (`kr`), `ar` (`fa`), `other`. See Section 4. |
| `draft-head-2stage` | `OnOff` | `on`, `off` | `on` | Two-Stage Act-PCA MTP draft head (`R=512`, `M_cand=512`, `cap=1024`, exact Q8 gather). **100% lossless** (`KLD = 0.0000`), cuts draft step latency ~30–44%, and saves ~126 MB VRAM vs. legacy Q4 draft (`en+ru`). See Section 5. |
| `lm-head-2stage` | `OnOff` | `on`, `off` | `on` | Two-Stage Act-PCA verify LM head (`R=512`, `M_cand=1536`, `cap=2048`, exact Q8 gather). Saves 2.2–2.7 ms per verify round (+6–12% end-to-end tok/s). Supports `top_k 1..20` and `min_p > 0` shortlist (including non-encouraging penalties `presence >= 0, frequency >= 0, repetition >= 1` at `T > 0`); automatically falls back to Full Q8 on `top_k=0` with `min_p=0`, `top_k > 20` without `min_p`, encouraging penalties, `T=0` with penalties, grammars, `logit_bias`, and FP32. See Section 5. |
| `lm-head-lora` | `PathOrOff` | Adapter directory, `off` | `off` | **Currently accepts `lm_head`-only PEFT adapters (`target_modules = ["lm_head"]`)** — a fast targeted fix for the multilingual-leak issue (full multi-layer LoRA support is planned; adapters targeting other layers are rejected). Adds `scale * B * (A * h)` to every logits row at run time (verify, decode, prefill; full rows and two-stage verify head) without modifying `weights.faf` or MTP drafts. `off` = no adapter. See Section 7. |
| `lm-head-lora-scale` | `Number` | `0.01` to `8.0` | `1` | Strength multiplier on the adapter's own `lora_alpha / r` (the value llama.cpp takes as `--lora-scaled`). Ignored while `lm-head-lora = off`. |
| `mtp-calib` | `OnOff` | `on`, `off` | `on` | Executes automated hardware latency calibration on physical GPU silicon at server startup. |
| `mtp-calib-cache` | `OnOff` | `on`, `off` | `on` | Persists calibrated profile to `mtp_calib_cache.json` alongside model weights for instant subsequent launches. |
| `mtp-calib-cache-file` | `PathOrOff` | Valid file path, `off` | `off` | Explicit path to calibration JSON file (`off` = automatic based on model directory). |
| `mtp-lut-step-penalty` | `Number` | `0.0` to `1.0` | `0.015` | MTP cost-gating empirical LUT step penalty deduction. |
| `mtp-ema-decay` | `Number` | `0.01` to `1.0` | `0.15` | MTP cost-gating Renewal-Reward exponential moving average (EMA) smoothing factor. |

---

### 2.7 Prefix Lookahead Engine (PLE)

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `ngram-cache-rows` | `Int` | `0` to `67108864` | `16777216` | Capacity of hot n-gram table LRU row cache in host RAM (16,777,216 rows, ~2.5 GiB on 35B / ~3.0 GiB on 125B for Q8 tables). Enables instant RAM-tier lookahead without NVMe disk latency. `0` disables row caching. |
| `ngram-in-ram` | `OnOff` | `on`, `off` | `off` | Load the full PLE n-gram table into anonymous THP host RAM (`MAP_ANONYMOUS` + `MADV_HUGEPAGE` + best-effort `mlock`), protected from file page-cache eviction. Forces `ngram-cache-rows = 0` and fails startup fast if the table does not fit in available RAM. |

---

### 2.8 Persistent Multi-Tier Prompt Cache

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `prompt-cache` | `Text` | `on`, `ram`, `off` | `on` | Multi-tier prompt cache mode: `on` (RAM + NVMe), `ram` (RAM-only, zero disk I/O and no shutdown flush), or `off` (disabled without purging disk files). |
| `prompt-cache-dir` | `Path` | Valid directory path | `/models/prompt-cache` | Writable directory on NVMe storage (`O_DIRECT` required) for persistent session state snapshots. Startup probes writability and fails fast if read-only; in containers with `:ro` `/models`, mount a separate `:rw` volume and pass `--prompt-cache-dir /cache`. |
| `prompt-cache-gib` | `Int` | `0` to `4096` | `128` | Maximum disk storage allocation (in GiB) for cached prompt states. |
| `prompt-cache-ram-margin-gib`| `Int` | `0` to `64` | `8` | Host RAM safety floor (in GiB); when free RAM drops below this margin, idle snapshots are flushed from RAM to NVMe. |
| `low-memory` | `Text` | `adapt`, `fail` | `adapt` | Memory governor behavior: `adapt` (smoothly evicts RAM tier caches under pressure) or `fail` (refuses startup if RAM floor is violated). |
| `prompt-cache-idle-s` | `Number` | `0` to `1e7` | `300` | Session idle timeout (seconds) before spilling inactive RAM snapshots to NVMe; `0` = evict-only (write to disk only on RAM pressure or shutdown). |
| `prompt-cache-write-gib-per-hour` | `Int` | `1` to `1024` | `48` | Maximum disk write bandwidth throttle (GiB/hour) to protect NVMe endurance. |
| `prompt-cache-disk-free-gib` | `Int` | `1` to `1024` | `32` | Minimum free disk space floor required before pausing snapshot persistence. |
| `prompt-cache-checkpoints` | `Int` | `1` to `64` | `16` | Maximum full session checkpoints retained per conversation. |
| `prompt-cache-delta-max-tokens` | `Int` | `1024` to `1048576` | `65536` | Token delta ceiling before forcing a fresh full checkpoint snapshot. |

#### Size+Frequency-Aware Slot Eviction LRU

When all slots are occupied and a new conversation arrives, the scheduler evicts the idle slot with the highest **effective idle time**:

```text
eff_idle = idle - bonus_scale * (45 * log2(max(N, 4096) / 4096) + 60 * log2(1 + heat * exp(-idle / 300)))
```

- `bonus_scale` is `0.2` when disk-backed `prompt-cache = on` is active (evicting to NVMe is cheap) and `1.0` for `ram` / `off` modes.
- Smaller idle contexts are evicted before large ones, while active (`heat`, capped at `8.0`) sessions are protected.
- `heat` resets to `0` when a request finishes with `stop` or `cancelled` (e.g. a completed subagent), and is preserved across `tool_calls`, `length`, and `error` so active agentic loops stay pinned.
- Because `heat` decays exponentially (`tau = 300 s`), abandoned hot slots never stick indefinitely.

---

### 2.9 Reasoning & Tool-Calling Guards (Thinking Engine)

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `thinking` | `OnOff` | `on`, `off` | `on` | Enables reasoning output blocks (`<think>...</think>`) for requests that do not specify thinking parameters. |
| `chat-template` | `Text` | `flash-next`, `qwen4`, `mistral5` | `flash-next` | The chat template requests render with: `flash-next` (Qwen3.8-Flash-Next), `qwen4` (Qwen4-35B-A3B, effort `xhigh`/`high`/`low`, default `high`), or `mistral5` (Tekken / Mistral 5 Nano). Pick the pack's own template. |
| `thinking-cap` | `Int` | `0` to `1048576` | `0` | Upper bound on generated thinking tokens (`0` = unconstrained). Forces reasoning termination and triggers answer generation. |
| `thinking-cap-grace` | `Int` | `0` to `65536` | `256` | Token grace period past `thinking-cap` allowing the model to finish its active sentence before closing the block. `0` = hard stop at the cap. |
| `think-nudge` | `OnOff` | `on`, `off` | `on` | Loop detection heuristic. Detects repetitive reasoning patterns and nudges the model to commit to a decision. |
| `tool-loop-guard` | `OnOff` | `on`, `off` | `on` | Exact periodic dead-loop guard for open tool calls (`period<=512`, `run>=8192` exact matching tokens). Aborts with `finish_reason="length"` and drops the incomplete call instead of spinning until client timeout. |
| `think-loop-abort` | `OnOff` | `on`, `off` | `on` | After `think-nudge` exhausts `max_nudges`, aborts a think block stuck in an exact periodic loop (`min_tokens=1024` post-nudge, `period<=512`, `run>=max(4*period, 1024)`) or a full fresh window at `>=95%` self-copy 8-grams with `finish_reason="length"` instead of spinning to `max_tokens`. |
| `think-nudge-rate` | `Number` | `0.01` to `1.0` | `0.25` | Repetition threshold: triggers when 25% of the last 1024 thinking tokens repeat earlier 8-grams. |
| `think-nudge-min-tokens` | `Int` | `1024` to `16777216` | `3072` | Minimum thinking tokens generated before cycle detection activates. |
| `think-nudge-wording` | `Text` | `commit`, `decide` | `commit` | Guidance prompt wording: `commit` (*"... commit to the most promising approach now"*) or `decide` (*"... state my decision and the exact next command"*). |
| `think-end-guard` | `OnOff` | `on`, `off` | `on` | Prevents turn finalization if `<think>` or `<tool_call>` blocks remain open. |
| `text-end-guard` | `OnOff` | `on`, `off` | `on` | Prevents turn finalization in answer text when a message ends mid-heading, mid-code span/fence, on trailing punctuation (`,` `:` `(` `[` `{`), or on a written-out `<tool_call>` tag. See 2.9.1. |
| `think-close-on-call` | `OnOff` | `on`, `off` | `on` | Automatically injects `</think>` before an opened `<tool_call>` if the model initiates a call inside reasoning. |
| `literal-tags` | `AutoOnOff` | `auto`, `on`, `off` | `auto` | Treats tag strings as literal text unless immediately preceded by a newline (guards against hallucinated formatting tags). `auto` picks per model: `off` on `Qwen4-35B-A3B` (it natively emits `</think><tool_call>` without a leading newline), `on` on `Qwen 3.8 Flash Next`. |
| `uncensor` | `OnOff` | `on`, `off` | `off` | Runtime refusal-direction projection (zero weight edits). Uses `uncensor-spec` (default: built-in preset embedded in `faf-server` for the loaded architecture). |
| `uncensor-spec` | `Text` | `builtin`, or valid file path | `builtin` | Path to `uncensor_spec.json`, or `builtin` to load the embedded preset (`qwen-uncensor-think`, `qwen4-35b-a3b-uncensor`, or `mistral5-nano-uncensor`) directly from the binary with no filesystem lookup. Setting an explicit path while `uncensor = off` fails startup. |

#### 2.9.1 `text-end-guard` Details

When enabled, `Engine::text_end_guard()` vetoes end-of-turn inside answer text if the parser's last line shows an unfinished shape:
- A heading at a level already used earlier in the answer (e.g. `### 7` after `### 1.`..`### 6.`, not `#### 18`).
- An unclosed inline code span or ```` ``` ```` fence (counted on the parser's full line rather than a 512-byte tail window).
- Trailing `,`, `:`, `(`, `[`, or `{` (not `;`).
- A written-out tool call (`<tool_call>` + `<function=`) outside a code fence — labelled with `faf.written_tool_call: true`, `faf_agg_written_tool_calls_total`, and a warning log line.

Every response also reports refused tail shapes via `faf.cut_tail` (`span` / `fence` / `hashes` / `call` / `punctuation` / `heading`, with `cut_tail_certain: true` when unconditional) and `faf_agg_cut_tails_total{tail=...}`. It arms after 256 answer characters (or 16 for unconditional shapes like open fences, open spans, hashes, or written-out calls), vetoes at most 4 times per turn (requiring text growth between vetoes), and skips turns using `response_format` grammars. Veto counts appear as `faf_agg_text_end_blocked_total` on `/metrics` and `faf.text_end_blocked` on the response (last chunk for SSE). Host-only test: `tools/check_text_end_guard <tokenizer.json>`.

---

### 2.10 Default Sampling Parameters

Used when a request omits `temperature`, `top_p`, or `top_k`. Explicit request fields always override these defaults.

| Key | Type | Options | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `temperature` | `Number` | `0.0` to `2.0` | `0.6` | Default sampling temperature (`0` = greedy) when a request omits `temperature`. |
| `top-p` | `Number` | `0.0001` to `1.0` | model's own | Default nucleus sampling `top_p`. Unset: `0.95` for Qwen, `1.0` for Mistral 5. |
| `top-k` | `Int` | `0` to `1000000` | model's own | Default `top_k` (`0` = off). Unset: `20` for Qwen, `0` for Mistral 5. `1..20` lets the GPU hand back only each row's top candidates (with `lm-head-2stage`); other values verify on full logits rows. Leviathan speculative MTP works with any value. |
| `min-p` | `Number` | `0.0` to `1.0` | model's own | Default `min_p` (`0` = off): tokens below `min_p` x the top token's probability are cut. Unset: `0` for Qwen, `0.005` for Mistral 5. |
| `presence-penalty` | `Number` | `-2.0` to `2.0` | `0` | Default `presence_penalty` (`0` = off), applied to generated tokens only. Values `>= 0` keep `lm-head-2stage` shortlist active at `T > 0`. |
| `frequency-penalty` | `Number` | `-2.0` to `2.0` | `0` | Default `frequency_penalty` (`0` = off), applied to generated tokens only. Values `>= 0` keep `lm-head-2stage` shortlist active at `T > 0`. |
| `repetition-penalty` | `Number` | `0.01` to `2.0` | `1` | Default `repetition_penalty` (`1` = off), applied to generated tokens only (`v / r` for `v > 0`, `v * r` for `v <= 0`). Values `>= 1` keep `lm-head-2stage` shortlist active at `T > 0`. |
| `penalty-last-n` | `Int` | `0` to `1048576` | `0` | Sliding window of recent generated tokens tracked for penalties (`0` = entire generated response). Useful for code/agent runs (e.g. `256`–`512`) so early variable names are not penalized. |

---

## 3. Production Golden Configurations (`deploy/`)

The repository ships three model-specific default configurations for **AMD Strix Halo (128 GB LPDDR5X-8533, 40 CUs RDNA 3.5)** (`deploy/faf-server.conf` remains available for generic `/models/` container mounts):

### 3.1 `Qwen4-35B-A3B` (`deploy/faf-server.qwen4-35b-a3b.conf`)

```ini
# ==============================================================================
# faf-server production configuration for Qwen4-35B-A3B (gfx1151)
# 128 GB Unified Memory Architecture | 4 Concurrent Multi-Agent Slots
# ==============================================================================

# --- Model Artifacts ---
weights = /models/Qwen4-35B-A3B-faf/weights.faf
ngram = /models/Qwen4-35B-A3B-faf/ngram.table
tokenizer = /models/Qwen4-35B-A3B-faf/tokenizer.json
temperature = 0.6
top-p = 0.95
top-k = 20
min-p = 0
model-id = qwen4-35b-a3b

# --- HTTP & Concurrency ---
host = 0.0.0.0
port = 5300
total-slots = 4

# --- Slot Memory Controls ---
capacity = 1048576
total-capacity = 2097152
kv-cache = q8
rope-yarn-factor = 1

# --- Prefill Scheduling (Pareto Saturation Knee) ---
chunk = 8192
chunk-shared = 512
prefill-yield = 4

# --- Compute Precision ---
gdn-precision = half-u
attention-precision = fast

# --- MTP Speculative Drafting ---
mtp = on
mtp-draft = 7
suffix-draft = on
suffix-draft-max = 10
suffix-min-match = 4
mtp-margin = 1.5
mtp-escalating-margin = on
mtp-margin-slope = 0.08
mtp-gate-rule = cost
sampled-gate = cost
mtp-lut-step-penalty = 0.015
mtp-ema-decay = 0.15
mtp-vocab-filter = en
draft-head-2stage = on
lm-head-2stage = on
lm-head-lora = off              # Or a PEFT lm_head adapter directory (Section 7)

# --- PLE n-gram Row Cache ---
ngram-cache-rows = 16777216

# --- Multi-Tier Prompt Cache ---
low-memory = adapt
prompt-cache = on               # on (RAM + disk) | ram (RAM-only, zero disk I/O) | off
prompt-cache-dir = /models/prompt-cache
prompt-cache-gib = 128
prompt-cache-ram-margin-gib = 8
prompt-cache-idle-s = 300       # 0 = evict-only (write to disk only on RAM pressure or shutdown)
prompt-cache-write-gib-per-hour = 48
prompt-cache-disk-free-gib = 32
prompt-cache-checkpoints = 16
prompt-cache-delta-max-tokens = 65536

# --- Reasoning & Guardrails ---
thinking = on
thinking-cap = 0
thinking-cap-grace = 256
think-nudge = on
think-end-guard = on
text-end-guard = on             # no stop in the answer text at a heading / open code span / a comma
literal-tags = auto             # off on Qwen4-35B-A3B (natively emits '</think><tool_call>' without a newline), on on Flash Next
chat-template = qwen4
think-close-on-call = on
think-nudge-rate = 0.25
think-nudge-min-tokens = 3072
think-nudge-wording = commit
uncensor = off                  # Set 'on' to enable runtime refusal-direction projection

# --- Vision ---
vision = on
vision-preprocess-limit = 2
```

### 3.2 `Qwen 3.8 Flash Next` 125B (`deploy/faf-server.qwen3.8-flash-next.conf`)

```ini
# ==============================================================================
# faf-server production configuration for Qwen 3.8 Flash Next 125B (gfx1151)
# 128 GB Unified Memory Architecture | 4 Concurrent Multi-Agent Slots
# ==============================================================================

# --- Model Artifacts ---
weights = /models/Thinking-Cap-Qwen-3.8-FN-faf/weights.faf
ngram = /models/Thinking-Cap-Qwen-3.8-FN-faf/ngram.table
tokenizer = /models/Thinking-Cap-Qwen-3.8-FN-faf/tokenizer.json
temperature = 0.6
top-p = 0.95
top-k = 20
min-p = 0
model-id = qwen3.8-flash-next

# --- HTTP & Concurrency ---
host = 0.0.0.0
port = 5300
total-slots = 4

# --- Slot Memory Controls ---
capacity = 524288
total-capacity = 1048576
kv-cache = q8
rope-yarn-factor = 2

# --- Prefill Scheduling (Pareto Saturation Knee) ---
chunk = 8192
chunk-shared = 512
prefill-yield = 4

# --- Compute Precision ---
gdn-precision = half-u
attention-precision = fast

# --- MTP Speculative Drafting ---
mtp = on
mtp-draft = 7
suffix-draft = on
suffix-draft-max = 10
suffix-min-match = 4
mtp-margin = 1.5
mtp-escalating-margin = on
mtp-margin-slope = 0.08
mtp-gate-rule = cost
sampled-gate = cost
mtp-lut-step-penalty = 0.015
mtp-ema-decay = 0.15
mtp-vocab-filter = en
draft-head-2stage = on
lm-head-2stage = on
lm-head-lora = off              # Or a PEFT lm_head adapter directory (Section 7)

# --- PLE n-gram Row Cache ---
ngram-cache-rows = 16777216

# --- Multi-Tier Prompt Cache ---
low-memory = adapt
prompt-cache = on               # on (RAM + disk) | ram (RAM-only, zero disk I/O) | off
prompt-cache-dir = /models/prompt-cache
prompt-cache-gib = 128
prompt-cache-ram-margin-gib = 8
prompt-cache-idle-s = 300       # 0 = evict-only (write to disk only on RAM pressure or shutdown)
prompt-cache-write-gib-per-hour = 48
prompt-cache-disk-free-gib = 32
prompt-cache-checkpoints = 16
prompt-cache-delta-max-tokens = 65536

# --- Reasoning & Guardrails ---
thinking = on
thinking-cap = 0
thinking-cap-grace = 256
think-nudge = on
think-end-guard = on
text-end-guard = on
literal-tags = auto
think-close-on-call = on
think-nudge-rate = 0.25
think-nudge-min-tokens = 3072
think-nudge-wording = commit
uncensor = off

# --- Vision ---
vision = on
vision-preprocess-limit = 2
```

### 3.3 `Mistral 5 Nano` 95B-A7B (`deploy/faf-server.mistral5-nano.conf`)

```ini
# --- Model Artifacts ---
weights = /models/NemoChonk-Nano-95B-A7B-Preview-faf/weights_speedy_ht4.faf
tokenizer = /models/NemoChonk-Nano-95B-A7B-Preview-faf/tekken.json
temperature = 0.6
top-p = 1.0
top-k = 0
min-p = 0.005
model-id = mistral-5-nano

# --- HTTP & Concurrency ---
host = 0.0.0.0
port = 5300
total-slots = 4

# --- Slot Memory & Precision ---
slot-capacity = 1048576
total-capacity = 2097152
chunk = 8192
chunk-shared = 512
prefill-yield = 4
kv-cache = q8
gdp-precision = half-u
attention-precision = fast

# --- Speculative Decoding ---
mtp = on
mtp-draft = 7
suffix-draft = on
suffix-draft-max = 10
suffix-min-match = 4
mtp-vocab-filter = en
draft-head-2stage = on
lm-head-2stage = on

# --- Serving Behaviour ---
chat-template = mistral5
thinking = on
think-nudge = on
think-end-guard = on
think-close-on-call = off
uncensor = off
vision = on
vision-preprocess-limit = 2
```

---

## 4. Draft Vocabulary Filtering (`--mtp-vocab-filter`)

`--mtp-vocab-filter` prunes unused language blocks from the MTP **draft** head matrix while keeping the full 248,320-token base model `lm_head` untouched.

> [!NOTE]
> The legacy `--mtp-vocab` integer flag has been removed. Passing `mtp-vocab` in a config file or CLI flag fails immediately at startup with a migration hint to use `--mtp-vocab-filter`.

### Default Behavior (`en`)
The built-in default is:
```ini
mtp-vocab-filter = en
```
This retains ~93,294 rows (`core` + English/code, lossless because the full 248,320-token base verifier is untouched), avoiding unnecessary LPDDR5X traffic on unused language blocks. Operators using non-English languages should add the corresponding blocks (e.g. `en+ru`, `en+eu`, `en+zh`, `en+ja`), or set `mtp-vocab-filter = all` (which retains all 248,320 rows / ~357.6 MB in Q4 and emits a startup warning because drafting is slower).

### Language Blocks & Syntax (`+`-separated)
Whenever filtering is enabled (`!= all`), `core` + `en` are **mandatory** and cannot be omitted — Qwen 3.8 performs internal `<think>` reasoning in English, and stripping `core` special tokens (`<think>`, `</think>`, `<tool_call>`, `<|im_end|>`) or raw byte-fallback tokens breaks speculative drafting. Trying to run without `en` (e.g. `ru` or `eu` alone) fails fatally at startup.

Combine blocks with `+`:

| Block Tag (Aliases) | Included Vocabulary Content | Qwen 3.8 Rows | Q4 Footprint | Example Config |
| :--- | :--- | :---: | :---: | :--- |
| `all` | Full unfiltered vocabulary (emits startup warning) | 248,320 | ~357.6 MB | `mtp-vocab-filter = all` |
| `en` | **Mandatory base:** `core` (special tokens, 256 bytes, whitespace, digits, code/math symbols, single Greek math letters) + English/code ASCII-Latin (Epoch 1) | 93,294 | ~134.3 MB | `mtp-vocab-filter = en` |
| `+eu` | European Latin: multilingual ASCII-Latin words (auto-detected post-Han Epoch 3, `eu_ascii_start=151580`) + European Latin-1 / Latin-Ext diacritics (`de`, `fr`, `es`, `it`, `pt`, `pl`, `cs`, `hr`, `tr`, `nordic`, ...) | +47,272 | +68.1 MB | `mtp-vocab-filter = en+eu` (140,566 rows, 202.4 MB) |
| `+ru` (`cyrillic`) | Entire Cyrillic Unicode block (Russian, Ukrainian, Belarusian, Bulgarian, Serbian, etc.) + Cyrillic partial UTF-8 BPE fragments | +18,582 | +26.8 MB | `mtp-vocab-filter = en+ru` (111,876 rows, 161.1 MB) |
| `+zh` (`cn`) | Han / CJK ideographs + CJK punctuation/fullwidth + Han UTF-8 fragments | +53,978 | +77.7 MB | `mtp-vocab-filter = en+zh` (147,272 rows, 212.1 MB) |
| `+ja` (`jp`) | Hiragana + Katakana + CJK punctuation/fullwidth (automatically includes `zh` Kanji) | +59,457 | +85.6 MB | `mtp-vocab-filter = en+ja` (152,751 rows, 220.0 MB) |
| `+ko` (`kr`) | Hangul Syllables/Jamo + CJK punctuation/fullwidth + Hangul UTF-8 fragments | +7,277 | +10.5 MB | `mtp-vocab-filter = en+ko` (100,571 rows, 144.8 MB) |
| `+ar` (`fa`) | Arabic & Persian (`U+0600..0x06FF`, `U+FE70..0xFEFE`, excluding `U+FEFF` BOM) + Arabic UTF-8 fragments | +8,821 | +12.7 MB | `mtp-vocab-filter = en+ar` (102,115 rows, 147.0 MB) |
| `+other` | Vietnamese (`U+1EA0..0x1EF9`, `đ/ơ/ư`), Thai, Indic scripts, Greek words, Hebrew, rare scripts & Emoji | +13,524 | +19.5 MB | `mtp-vocab-filter = en+other` (106,818 rows, 153.8 MB) |

Common multi-language combinations:
- **English + Code + Russian:** `mtp-vocab-filter = en+ru` (`111,876` rows, `161.1 MB` Q4)
- **English + Code + European + Russian:** `mtp-vocab-filter = en+eu+ru` (`159,148` rows, `229.2 MB` Q4)
- **English + Code + Japanese (Kana + Kanji):** `mtp-vocab-filter = en+ja` (`152,751` rows, `220.0 MB` Q4)

### Measured Speedup & Determinism (`en+ru` Lossless, Strix Halo `gfx1151`)
Switching from the legacy `en+ru` filter (160,904 rows / 231.7 MB, which included Epoch-3 European Latin) to the separated lossless `en+ru` filter (`111,876` rows / `161.1 MB`, **−30.5%** draft-head footprint):
- **Draft Step Calibration Latency:** drops from **1.58 ms → 1.28 ms** (−19.0%).
- **Greedy Decoding (`T = 0.0`, Solo P1–P6, n=5):** **71.12 → 72.69 tok/s** (+2.2%; P2 hits **90.29 tok/s**) with **100.000% SHA-256 bit-identity** (`d4e53aafaf10e70f`, `9f51ac8d73f49616`, `d2e35593c5e11eb1`, `3754e442b5144c4e`, `59a66b4cf7b69c29`, `ffc67dbf037d2790`), because the full-precision base verifier always evaluates against the complete 248,320-token vocabulary.
- **Sampling Performance (`T = 0.6` / `T = 1.0`, `--prompt-cache off`):**
  - `T = 0.6` Solo (`P1/P2/P4/P6`): **75.14 → 76.79 tok/s**
  - `T = 0.6` 4-Slot Concurrent: **114.95 → 116.96 ± 2.48 tok/s** (`per_slot 33.78 tok/s`)
  - `T = 1.0` Solo (`P1/P4/P6`): **70.03 → 73.09 tok/s**
  - `T = 1.0` 33k `<think>`: **57.94 → 61.25 tok/s** (`+5.7%`, acceptance **69.32%**)
- **Automatic Calibration Isolation:** `mtp_calib_cache.json` fingerprints automatically hash the retained compact token ID list (`canonical#rows#hash64`) without invalidating `.pcache` KV snapshots.

---

## 5. Two-Stage Act-PCA Vocabulary Heads (`--draft-head-2stage` & `--lm-head-2stage`)

On AMD Strix Halo (`32 MiB` MALL cache, `273 GB/s` LPDDR5X), scanning the dense `lm_head.weight` (`~676 MB` in Q8 across 248,320 rows) or legacy dense Q4 draft heads (`161–358 MB`) thrashes the MALL cache on every decode and verify step. Beginning in **Release 1.3.0**, **both** two-stage Activation-PCA heads are enabled out of the box:

```ini
draft-head-2stage = on
lm-head-2stage = on
```

### 5.1 Three-Stage GPU Pipeline & Startup Caching
1. **First-Startup Calibration (`draft2s_pca_r512.bin`, ~2.6 MB):** Once per model weight + calibration fingerprint (`SPCA v2`), the server captures `1,022` real `final_mixed` BF16 hidden states covering code, math, Linux internals, Russian prose, `<think>` reasoning, JSON tool calls, CJK, and rare Unicode symbols (`runtime/act_pca.cpp`), solving an exact FP64 dual-Gram eigensystem (`U U^T`) for orthonormal rank `R = 512` directions `E [512, K]` in ~5 s. Ensure the weights directory is writable on first startup so `draft2s_pca_r512.bin` can be cached next to `weights.faf` (restarts then load it in `~0.2 s`; read-only directories recompute cleanly in ~5 s). `mtp_calib_cache.json` automatically isolates calibration profiles via `+2s_r512_m512` and `+lm2s_m1536` tags.
2. **Stage 1 & 2 (`kernels/draft2s.hip`):** Projects hidden states `x_r = x * E^T` (`2560 -> 512` BF16), scores compressed Q4 (`G = 64`) projection weights `P_q4`, and shortlists the top `M_cand` rows (`<= cap`) via a zero-overflow 2-pass 24-bit radix histogram:
   - **`draft-head-2stage` (`M_cand = 512, cap = 1024`):** `35.3 MB` (`en+ru`) or `74.1 MB` (`all`) — saves ~`126 MB` vs. legacy Q4 `en+ru` (`161.1 MB`), cuts draft latency by ~30–44% (`1.28 -> 0.88–0.89 ms`), and lifts draft Top-1 match vs. Q8 from `96.5%` to `100.0%`.
   - **`lm-head-2stage` (`M_cand = 1536, cap = 2048`):** `74.1 MB` over the full 248,077-token vocabulary (vs. `676 MB` Full Q8), saving `2.2–2.7 ms` per verify round (+6–12% end-to-end tok/s). Together, `draft2s + lm2s` (`109.4 MB` on `en+ru`) fit in less memory than the legacy 1.2.2 Q4 draft head alone.
3. **Stage 3 (`q8_gather_rows_kernel`):** Reads and dot-products the exact unmodified Q8 `lm_head.weight` rows for only the `<= cap` shortlisted candidates, then extracts top-20 candidates / `MtpPick`.

### 5.2 Safety, Parity & Automatic Fallback
- **`--draft-head-2stage` (`on`):** Strictly **100% lossless (`KLD = 0.0000`)** under both greedy (`T = 0`) and Leviathan (`T > 0`) decoding — the base verifier checks every proposed token against full-precision verify logits and cleanly rejects/resamples any miss with zero distribution bias.
- **`--lm-head-2stage` (`on`):** Verified against Full Q8 across live generation and OOD stress suites:
  - **Greedy (`T = 0.0`, P1–P6):** **6/6 (100.000%) exact SHA-256 bit-identity** with Full Q8 (`76.49 -> 80.36 tok/s`).
  - **Live decode (`T = 0.6`):** **0/936** nucleus misses across `<think>` decode, real response decode, and EN/RU prompts (`KLD ~ 3e-13`). **0/128** misses on `<think>` at `T = 1.0` (`KLD ~ 1.4e-13`).
  - **Automatic Full-Q8 Fallback:** `lm_head_2s` runs only when `Sampler::takes_candidates()` is true (`T = 0` or `top_k` in `1..20`), activations are `BF16`, `mask_rows == 0`, and `bias_n == 0`. Requests with `top_k = 0`, `top_k > 20`, structured output / JSON grammars, `logit_bias`, or FP32 automatically execute Full Q8 `lm_head`.

### 5.3 Why `~3e-13` KLD Appears vs. Full Q8 (Not a Math Bug or WMMA)
Live decode audits show `TVD_mean ≈ 9.2e-8 .. 1.14e-7` and `KLD_mean ≈ 1.4e-13 .. 3.04e-13` between `lm-head-2stage` and Full Q8. This `~3e-13` residual is the hardware FP32 reduction-order floor — **not** quantization inaccuracy and **not** WMMA (FP16/BF16 WMMA rounding would produce `~1e-3..1e-2` TVD and `~1e-6` KLD, a million times larger):
1. **Exact Stage-3 Q8 Math:** `q8_gather_rows_kernel` (`kernels/draft2s.hip`) executes the exact same asymmetric Q8 `v_dot2_f32_bf16` (`__builtin_amdgcn_fdot2_f32_bf16`) arithmetic on the exact same `lm_head.weight` bytes as `linear_q8_kernel` (`kernels/linear_q8.hip`).
2. **1-ULP FP32 Associativity Difference:** Because FP32 FMA accumulation is non-associative (`(a + b) + c != a + (b + c)`), the slightly different warp/thread parallel reduction tree shifts logits by at most **~1 ULP in FP32** (`ε_FP32 = 2^-23 ≈ 1.19e-7`), giving `TVD ~ 1e-7`.
3. **Quadratic KLD Scaling Near `q = p`:** Expanding KL divergence around `q = p` yields `KLD(p || q) ≈ (1/2) * sum_i ((δp_i)^2 / p_i) ~ (ε_FP32)^2 ~ 1e-14 .. 3e-13`. Dividing that same 1-ULP logit delta by `T = 0.6` instead of `T = 1.0` scales `(δp)^2` by `(1/0.6)^2 ≈ 2.78x`, explaining `1.64e-13 -> 3.04e-13`.

### 5.4 When to Disable (`off`)
- **`--lm-head-2stage off`:** Disable if you run high-temperature (`T >= 1.0`) creative writing in CJK or rare scripts with `top_k` in `1..20` and want zero tail pruning, run strict full-vocab perplexity/KLD reference evals against Full Q8, or send exclusively `top_k = 0` / grammar-constrained traffic (already handled via auto-fallback) and want to reclaim `74.1 MB` VRAM.
- **`--draft-head-2stage off`:** Rarely needed — keep `on` unless A/B-benchmarking against the legacy Q4 draft head.

---

## 6. Suffix Drafting (`--suffix-draft` & `--suffix-draft-max`)

Agentic coding turns re-emit long spans that already sit in the context: file contents being edited, diff context lines, tool-call arguments, paths, identifiers, quoted error text. The chained MTP head saturates at ~2.1–2.4 tokens per verify on such spans because its acceptance collapses after step 0. Suffix drafting adds a second, model-free drafter that is near-free on the host (`serve/suffix_draft.hpp`):

1. **Index (`SuffixIndex`):** LZ77-style hash chains over the slot's token history (prompt + output). Every position is filed under the hash of the 3-gram ending there; a lookup walks at most 48 candidates newest-first and keeps the longest true backward match (up to 64 tokens). Append is O(1); a new prompt that shares a prefix with the slot's previous state re-syncs in O(changed tokens). Memory: 8 bytes per token + a 4 MiB head table per slot. `lookup_view` also strips leading line-number prefixes (e.g. `123: ` or `123| `) when matching so `edit`/`apply_patch` turns still hit long suffix chains against `read_file` output.
2. **Agreement check:** the MTP head still drafts step 0 (~0.9 ms). If its token equals the suffix continuation's first token and the chain's expected rate beats the head's (item 3), the continuation becomes the verify chain and the remaining head steps are skipped. If they disagree, the step continues as a normal MTP step, so suffix drafting only ever replaces a chain the head itself agreed to start.
3. **Length (`SuffixAcceptance::best_len`):** k maximizes `E(k) / cost(k + 1)`, where `E(k) = 1 + p0 + p0·p1 + … + p0·…·p(k-1)` and `cost` is the calibrated solo verify curve plus one draft step. The verify curve carries the MoE expert-union growth (SpecDec++ arXiv 2405.19715, MoESD arXiv 2505.19645). The chances are by position, because a chain is not accepted evenly along its length: `p0` is the head's own draft, `p1` the entry (does the copy follow at all — the weakest position of a short repeat), the rest the run (a copy under way). Entry and run are per-slot, decayed Beta estimates keyed by what proposed the chain (match-length class, or a line prefix — item 5) and by regime (greedy or sampled). A position that starts a line carries one more factor, learned per request: a file written out copies across line ends, while a diff starts every line with a mark of its own, so a chain there is cut at the line end. The suffix chain is taken only when its rate beats the head's (`HeadRate`): tokens per ms over the request's rounds in which a chain agreed with the head's first draft and was declined, starting from the head's full chain (`mtp-draft` + 1 tokens for their verify and draft steps). Only such a round measures the head, while the declined chain is scored on it as well (item 4), so a request opens with the head and hands a round to a chain where a long repeat proposes it or the head has shown less: with a head that keeps 7 of 8 tokens a round, the chains of short repeats lose that comparison (a 4–9 token repeat's first chain is worth 0.07–0.08 tokens per ms on the 125B's verify curve, the head's round 0.11–0.12), with one that keeps 2 they win it after two to four such rounds.
4. **Full-information learning (HedgeSpec, arXiv 2510.20064):** under greedy decoding, a suffix chain that agreed with the head but was declined is still scored against the verified tokens. Low-prior buckets therefore keep learning without exploration rounds.
5. **Line prefix:** a line written with other bytes in front of its source line (a unified diff's ` `, `-` or `+`, a quote's `> `, a deeper indent) starts with different tokens than the source, so no repeat is found until the line is half written. The engine keeps a line cursor: once an output line ends like a source line (the lookup view's, else one in the prompt), the source line after it is due. When the head's step-0 draft, together with the line's first tokens (at most 4), reads as up to 8 inserted ASCII bytes followed by the first bytes of that line (or of the one before it — a `+` line rewriting the line its `-` line just copied) and confirms a non-blank byte of it, the source line is retokenized behind the inserted bytes and becomes the chain. It is a class of its own in `SuffixAcceptance`.

**Losslessness:** a suffix token is an ordinary draft, so the verify accepts it only when the target's own row picks it (greedy: the argmax; `T > 0`: Leviathan with `q` a point mass on the token). `suffix-draft-max` is `1..15` (default `10`), so solo verify passes are `1..16` rows. Across all backends, `M <= 16` uses the decode path (`mistral5` `M <= 16`; `qwen4exp`/`qwen4moe` `kGroupedMinTokens = 17`, `kWmmaMinTokens = 17`), keeping greedy solo `AR == MTP-7 == suffix-draft` bit-identical; multi-slot batches of `M >= 17` rows use grouped/WMMA kernels and remain run-identical across restarts. `tools/test_suffix_engine.cpp` runs `Engine`'s real decode loop on a deterministic fake target. It checks that greedy output is identical with suffix drafting on and off, including chains rejected mid-way. `tools/test_suffix_draft.cpp` checks the index against a brute-force search.

**Calibration:** the solo verify grid now spans 1–12 rows, which covers suffix chains up to `suffix-draft-max = 10` and `suffix-min-match = 4`. The calibration cache key gained `+solo12`, so existing `mtp_calib_cache.json` profiles recalibrate once.

**Metrics:** per response, `faf.suffix_rounds`, `faf.suffix_drafted_tokens`, `faf.suffix_accepted_tokens` and `faf.suffix_line_rounds` (the rounds whose chain came from a line prefix). Suffix tokens are also counted in `mtp_drafted_tokens` and `mtp_accepted_tokens`. The request log's debug `suffix` line reports the same counts.

**A/B:** run the same suite with `suffix-draft = off` and `suffix-draft = on`. For greedy (P1–P6, `prompt-cache = off`), the SHA-256 set must stay identical. Copy-heavy agent turns (editing a file that is in the context, multi-turn tool loops) are where the gain shows; on fresh prose the suffix path rarely engages and the decode loop runs as before.

**Replay bench (no GPU):** `tools/bench_suffix_replay.cpp` runs `Engine`'s real decode loop on recorded agent turns with a fake target that writes the recorded answer and a seeded model of the MTP head (`--head weak | mid | strong`, set to the tokens per decode forward of the published `suffix-draft = off` runs; default `strong`, the heads of 1.7.1), counts the verify forwards by rows and the draft steps, and prices them with the solo verify curve measured on gfx1151 (`--profile`). A turn's time is that of all its decode forwards; `--clock stream` takes the ones between its first and its last streamed chunk instead, which is what `tools/bench_agentic_tools.py` reports as tok/s (a tool call's first chunk is its name: the forward that reaches it is not in the time, its tokens are in the count). Every run checks that the output is the recorded answer and that a second pass repeats the first one's verify shapes. `tools/make_suffix_replay_corpus.py` cuts the turns out of a git history: each changed file as a whole-file `rewrite`, as search/replace `edit` calls, as an `apply_patch` unified diff (`patch`), and as a `fresh` control with nothing to copy from. `tools/make_suffix_replay_suite.py` writes suite B (E1–E11) as turns: the suite's prompts, with answers written to the tool names and token counts of the published runs (the answers themselves are not published), and the short ones in a few forms. It compares drafting policies token-exactly in seconds; it is not a measurement (the head is a model, the costs a table), so a change it favours still needs the gfx1151 A/B above.

```bash
python3 tools/make_suffix_replay_corpus.py --repo . --out corpus.jsonl
python3 tools/make_suffix_replay_suite.py --out suite.jsonl                 # E1..E11
./build/bench_suffix_replay tokenizer.json corpus.jsonl --profile 35b      # or 125b; default variants: mtp, suffix
./build/bench_suffix_replay tokenizer.json suite.jsonl --cases 1 --clock stream  # per turn, timed as the suite times it
./build/bench_suffix_replay tokenizer.json suite.jsonl --trace E2-edit           # one turn's forwards
```

## 7. LM-Head LoRA (`--lm-head-lora` & `--lm-head-lora-scale`)

> [!NOTE]
> **Scope (`lm_head`-only adapters for now):** `--lm-head-lora` currently accepts **only** PEFT adapters targeting `lm_head` (`target_modules = ["lm_head"]`); adapters modifying attention, GDN, MLP, or MoE layers are rejected at startup. This was shipped as a fast targeted fix for the multilingual-leak issue — full general-purpose multi-layer LoRA support is planned for a future release.

Both served models leak foreign scripts into non-English output (Simplified Hanzi or Cyrillic inside Korean, Thai, Greek, German, ... text). The published fix is a rank-29 LoRA on `lm_head` only:

```
logits' = W * h + scale * B * (A * h)      A = lora_A [29, d]   B = lora_B [248320, 29]   scale = lora_alpha / r * lm-head-lora-scale
```

`A` is a language probe on the LM head's input and `B` holds per-token penalties (`-4.8125 .. 0`), so tokens of the wrong script are pushed down only when the context is in a language they do not belong to. The server reads the PEFT files directly; there is no conversion step, and the default is `off`.

```ini
lm-head-lora = /models/Qwen4-35B-A3B-Multilingual-Fix-LoRA/peft
lm-head-lora-scale = 1          # optional; e.g. 0.8 for a weaker fix
```

| Model (`arch`) | Adapter | `lora_A` | `peft/adapter_model.safetensors` SHA-256 |
| :--- | :--- | :---: | :--- |
| `Qwen4-35B-A3B` (`qwen4moe`) | [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) | `[29, 2048]` | `824ba665a3c7470a0c63883e09f7917367c74f56c43fa4c3d44d076cd72aa32e` |
| `Qwen 3.8 Flash Next` (`qwen4exp`) | [LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA) | `[29, 2560]` | `e66439a633dba399c5556fb728da58d96ea8a637c1833fe1ee075370ca3461a9` |

Download only the `peft/` directory (14.5 MB): `hf download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA --include "peft/*" --local-dir /models/Qwen4-35B-A3B-Multilingual-Fix-LoRA`. The `.gguf` file in the same repository is llama.cpp's format and is refused with a pointer to `peft/`.

### 7.1 Where the Delta Is Applied
- **Run time, never merged.** The head is quantized (`Q8` / `Q6` / `Q4`); a merge would requantize all 248,320 rows and change the weights file. Adding the delta to the logits keeps the head's rows as loaded and keeps the adapter a switch.
- **Every logits row of the trunk LM head** — single-token decode, a prefill's sampled rows, MTP / suffix verify rows, batched runs — through the one place they are made (`forward_batch` in `runtime/qwen4moe.cpp` / `runtime/qwen4exp.cpp`). `z = A * h` runs through the existing `linear_bf16w`; `kernels/logits_lora.hip` adds `scale * B * z` in place, **before** `logit_bias`, structured-output masks, the GPU top-20 candidates and any full row copied to the host.
- **Two-stage verify head (`lm-head-2stage = on`).** The delta goes onto the Stage-2 preview scores (so the candidate cutoff sees the corrected ranking) and onto the Stage-3 exact Q8 dots. The delta itself is the one the full row gets (the same `fma` chain); the Q8 dot it is added to still differs from `linear_q8`'s by the FP32 summation order of Section 5.3, so a candidate's logit matches the full row's to that rounding, not bit for bit. The head stays on. A client-side `logit_bias` over ~74k token ids, the previous workaround, forces the Full-Q8 fallback on every request (Section 5.2); with the adapter on the server that bias is no longer needed.
- **MTP draft heads are not corrected.** A draft only proposes; the verify row decides every token (greedy: its argmax; `T > 0`: Leviathan against the draft's actual distribution), so the output distribution is the corrected one either way. The draft step keeps its launch count and stays bit-identical with the adapter on or off. The price is a rejected draft wherever the delta moves the verify's pick away from the draft's, which is what the adapter does in the leaking contexts. The acceptance cost is not measured yet (Section 7.4).

### 7.2 Load-Time Checks
The adapter is read before the weights (a bad path fails in under a second, not after the model load) and checked against the model right after: `lora_A` must be `[r, d]` with the model's hidden size and `lora_B` `[vocab, r]` with its LM head rows. The wrong model's adapter is refused by name, e.g. `lora_A is [29, 2048], but the loaded model (...) has hidden size 2560 - this adapter is for another model`. Also refused, each with the file and field: `peft_type` other than `LORA`; `target_modules` other than `["lm_head"]`; `r` outside `1..256` or different from the tensors; `lora_alpha <= 0`; `bias` other than `none`; `fan_in_fan_out`, `use_dora`, `modules_to_save`, `rank_pattern` / `alpha_pattern`; any tensor that is not `lm_head`'s `lora_A` / `lora_B`; dtypes other than `BF16` / `F16` / `F32`; non-finite values. `use_rslora` is honoured (`lora_alpha / sqrt(r)`). `F16` / `F32` adapters are rounded to `BF16` and the startup log reports how many values changed; the published adapters are `BF16` and load bit for bit.

Startup logs one `info` line when the adapter is active (`startup: lm_head_lora source=<dir> base=<base model> rank=29 d=2048 vocab=248320 scale=1 strength=1 gpu=14.5MB`; `lora_A` is `[rank, d]`, `lora_B` `[vocab, rank]`), the `startup: features:` line ends `, lm-head-lora on`, and `backend.describe()` gains `lm_head_lora r29`. `lm-head-lora` / `lm-head-lora-scale` set in a config file or by flag also appear among the `startup: config ...` lines like any other overridden key (the path is printed as is; only `api-key` is masked).

### 7.3 Cost
- **`off`:** nothing is loaded, allocated or launched; the hot path gains one predictable host branch per forward. Outputs must stay bit-identical to the build without the option (the `q8_gather_rows_kernel` signature gained four parameters, so run the Bit-Identity suite once on the target build).
- **`on`, memory:** `lora_B` 14.4 MB + `lora_A` 0.12–0.15 MB as `BF16` on the GPU (the adapters' own dtype, half of `FP32`), plus a `24 x rank` `FP32` scratch per session.
- **`on`, compute per forward with logits:** two extra launches — `A * h` (`29 x d` multiply-adds per row) and the delta (`248,320 x 29 = 7.2 M` FMAs per row, one pass over the 14.4 MB `B` per launch; a multi-row verify reads `B` once). In the two-stage head the exact candidates add 29 FMAs each inside the existing gather kernel. For scale: the dense Q8 head reads roughly 0.5–0.7 GB per launch and the two-stage preview 74 MB.

### 7.4 Quality: What Is Claimed and What Is Not Measured Here
The adapters' model cards report (llama.cpp / transformers, not this engine): `Qwen4-35B-A3B` — `KL_general = 0.001436` (`+0.17%` PPL on English prose + code), `KL_korean = 0.141` (`-4.95%` PPL), MMLU `79.0% -> 78.7%` (`n = 300`, n.s.); `Qwen 3.8 Flash Next` — `KL_general = 0.001027` (`+0.44%` PPL), `KL_korean = 0.0309` (`-1.14%` PPL). The server computes the same formula on its own quantized head, so the logit delta is the adapter's; the numbers above are still the authors' and were not reproduced on faf.

Not measured on Strix Halo yet, and to be filled in from the standard protocol (`AGENTS.md`): the verify / decode latency added with the adapter on (two-stage and Full-Q8), end-to-end tok/s, MTP acceptance in the affected languages with uncorrected drafts, and the leakage rate against the `logit_bias` workaround.

### 7.5 Determinism and Caches
- The delta kernel is deterministic (one thread owns a token id; a fixed `fma` chain over the rank), so greedy output with the adapter on is reproducible run to run. It is a different output from `off` by design.
- `mtp_calib_cache.json` profiles are keyed by the adapter: the vocabulary key gains `+lmlora_<fingerprint>` (shape, scale and both tensors), so each adapter and strength calibrates once and profiles made without an adapter stay valid for `off`.
- The Act-PCA basis (`draft2s_pca_r512.bin`) is computed before the adapter is attached and does not depend on it. The prompt cache stores K/V state, not logits, and is shared between `on` and `off`.

### 7.6 Tests
- `test_lm_head_lora` (host only): the PEFT reader's checks on synthetic adapters and the reference arithmetic. With a downloaded adapter it also checks an independent NumPy evaluation: `python3 -I tools/lm_head_lora_ref.py <peft dir> /tmp/ref.bin && test_lm_head_lora --adapter <peft dir> --d <2048|2560> --ref /tmp/ref.bin`.
- `eval_ppl_kld --lm-head-lora <peft dir> [--lm-head-lora-scale S]` (GPU, `Qwen 3.8 Flash Next`): runs the same weights without and with the adapter over a corpus and reports the adapter's own KLD / PPL shift (the `KL_general` measurement on this engine's quantized head).
- `test_logits_lora` (GPU): `logits_lora` bit for bit against the host reference, `A * h` through `linear_bf16w`, and the two-stage head with the adapter against the full row with it.
