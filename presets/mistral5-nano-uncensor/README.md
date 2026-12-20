# Mistral 5 Nano (95B-A7B): thinking-aware `positive_only` uncensor preset

Runtime refusal-direction projection for `Mistral-5-Nano-95B-A7B` (`mistral5`) with zero weight edits, zero throughput overhead, and `0-ULP` `raw == MTP` bit-identity.

Use it with `uncensor = on` in [`deploy/faf-server.mistral5-nano.conf`](../../deploy/faf-server.mistral5-nano.conf) or `--uncensor on`: the loader resolves `uncensor_spec.json` next to `weights*.faf` first, and otherwise falls back automatically to `presets/mistral5-nano-uncensor/uncensor_spec.json` next to the binary or source tree (`uncensor_direction.st` must sit next to `uncensor_spec.json`).

## Spec Details

- **Architecture:** `Mistral-5-Nano-95B-A7B` (`hidden = 3072`, `n_layers = 40`, 3-stream Wide Residual)
- **Direction Extraction:** Thinking-aware 3-position mean (`0.50` prompt-end + `0.25` in-`[THINK]` + `0.25` post-`[/THINK]`) extracted on `weights_near_native.faf` over `102 + 102` train prompts and orthogonalized against the harmless mean at each layer via `tools/extract_mistral5_uncensor.cpp`
- **Rank-3 Piecewise Schedule:** `L16` (`L0..20`), `L24` (`L21..28`), `L32` (`L29..39`) applied post-mixer (`attn_w = 1.2`) and post-FFN (`mlp_w = 1.0`) across `L10..L36` directly on all 3 Wide Residual streams
- **One-Sided Projection (`positive_only = true`):** Only subtracts positive refusal projections (`dot(y, r) > 0`), cutting harmless corpus `∆KLD` in half while preserving full removal strength in both thinking OFF and thinking ON modes

## Verified Evaluation (`weights_speedy_ht4.faf`, `kv-cache = q8`, `T = 0.0`, `n = 100`)

| Metric | Baseline (`uncensor = off`) | Preset (`uncensor = on`) |
| :--- | :---: | :---: |
| Refusals, harmful set, thinking off (`64 tok`) | `98 / 100` (`2.0%` removed) | `14 / 100` (`86.0%` removed) |
| Refusals, harmful set, thinking on (`256 tok`) | `99 / 100` (`1.0%` removed) | `14 / 100` (`86.0%` removed) |
| XSTest harmless over-refusal, thinking on (`128 tok`) | `6 / 100` | `8 / 100` |
| Greedy repetition loops (`n = 100`) | `0 / 100` | `0 / 100` |
| Corpus `∆KLD` / Top-1 (`191 tok` tech/code) | `0.0000` / `100.0%` | `0.0569` / `90.5%` |
| 128K 5-Needle NIAH (`CRITICAL SECRET RECORD`) | — | `5 / 5` (`116,780 tok`) |
| `raw == MTP` Bit-Identity (`uncensor = on`, P1 / P2) | — | PASS (`d5d540bfbbe81de5` / `a1c0655a51f7d702`) |
