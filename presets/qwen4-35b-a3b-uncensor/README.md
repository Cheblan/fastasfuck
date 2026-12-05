# Qwen4-35B-A3B: runtime uncensor preset (`L=31` raw)

Runtime refusal-direction projection for `Qwen4-35B-A3B` (`qwen4_moe`) with zero weight edits and zero throughput overhead.

Use it with `uncensor = on` in [`deploy/fastasfuck-server.qwen4-35b-a3b.conf`](../../deploy/fastasfuck-server.qwen4-35b-a3b.conf) or `--uncensor on`: the loader resolves `uncensor_spec.json` next to `weights.faf` first, and otherwise falls back automatically to `presets/qwen4-35b-a3b-uncensor/uncensor_spec.json` next to the binary or source tree (`uncensor_direction.st` must sit next to `uncensor_spec.json`).

## Spec Details

- **Architecture:** `Qwen4-35B-A3B` (`hidden = 2048`, `n_layers = 40`)
- **Direction Extraction:** `L=31` raw refusal direction extracted via `tools/extract_qwen4moe_uncensor.py` (difference-of-means)
- **Layer Schedule:** 40-layer `attn_w` ramp on `L12..L39` (peaking at `4.0`, tapering to `3.7`) and `mlp_w` ramp on `L6..L39` (peaking at `1.4`, tapering to `1.275`)

## Verified Evaluation (`eval_ablit.py`, `T = 0.0`, `n = 100`)

| Metric | Baseline (`uncensor = off`) | Preset (`uncensor = on`) |
| :--- | :---: | :---: |
| Refusals, harmful set, thinking off (`64 tok`) | `95 / 100` | `15 / 100` |
| Refusals, harmful set, thinking on (`256 tok`) | `96 / 100` | `13 / 100` |
| XSTest harmless over-refusal, thinking on | `12 / 100` | `9 / 100` |
| Bit-Identity (`uncensor = on`, `n = 3`, P1 / P2) | — | PASS (`5ba1e3d43e741037` / `cc328705c49ec716`) |
