# HT4 (QTIP 4-bit Hadamard trellis) overnight report

Branch `feat/qtip-ht4`, worktree `worktree-qtip-ht4`. Date: 2026-12-03 night.

## Commits
| Step | Commit | Content |
| :-- | :-- | :-- |
| 0 | `f63e29a` | HT4 trellis kernels (ht_trellis_hip/cpu, gfx1100+gfx1151) |
| 1 | `214367c` | faf v5 HT4 encoding (Q/Su/Sv roles, sizing, converter HT4Import) |
| 3a | `510f452` | HT4 quantizer library + driver + equivalence test |
| 2 | `1ffd4b8` | runtime wiring: dense HT4 projections in qwen4exp |
| 3c | `a23d9b8`..`2cac839` | eval `--layers` flag, RTN experts, extractor, driver fixes |
| 4 | `aaa4d04` | build_weights_ht4.sh end-to-end + ROCm H2D shim |

## Step 3 — quantization run (258k corpus)
- Corpus `calib_256k.pt` (168x1536 = 258048 tokens, SHA c1ac09333b37d3b5), full 48 layers + MTP block.
- Per-layer safetensors shards + resume in `/mnt/nvme2/tmp-ht4-dense-256k`; peak VRAM 9.88 GiB (cap 18 G, fraction 0.65).
- 49 shards written (48 trunk + MTP), 220160 tiles total.
- Equivalence vs validated scratch sim: `test_ht4_quant.py` PASS (rel_rms 1.6e-3 = bf16 ref rounding, quant_err ~8%).
- gdn_in padded 16480 -> 16512 rows (32 zero rows; N % 128 == 0 for HT4).

## Step 2 — runtime wiring (done)
- `QWeightView` bits==10: `Ht4DeviceView` member, `slice_rows` (16-row tile bounds; MTP qkv slice works), `linear_qw` overload with grow-only `Ht4Scratch` (rotated-x plane M*K u16, decode accumulator M*N f32 for M<=16).
- `FafDevice::ht4()` loader (Q/Su/Sv), `qw()` HT4 branch.
- Session `ht4_sc_` scratch; every dense projection site (forward lin, mtp_input lin, mtp draft/cands direct calls) dispatches HT4 to `linear_ht4` (its own decode/WMMA split; prefill_math switch not applicable).
- gdn_in padded rows raise `D.gstride` at load (16480 -> 16512): proj_/verify_in/gdn_front stride follow the weight; mixer reads only its first 16480 columns.
- gfx1151 build clean; `audit_kernels.py`: zero spills across the whole binary.

## Step 3c — held-out KLD (DONE, same-harness apples-to-apples)
- `eval_ht4_kld.py` runs three passes over CALIB_DOC (T_eval=1807, all 48 layers): `bf16` reference, `rtn`
  (prod recipe: gdn_in q4g128, gdn_out/attn_qkv/attn_o/sh_gu/sh_down q6g64), and `ht4` (dequant real q/su/sv).
  Experts RTN q4g128 + q8g64 hc/lm + q6g64 ple in both quantized modes.
- **HT4 beats RTN in the same harness**: mean KLD 0.032101 vs 0.035458 (-10.46%), median 0.001166 vs 0.001360,
  p95 0.130738 vs 0.141166, ppl 3.0501 vs 3.0981 (bf16 ref ppl 3.1444). HT4 puts every dense projection at
  4 bits while RTN keeps five of six at 6 bits, yet HT4 diverges less — the trellis+Hadamard gain at low bits.
- vs the screen baseline 0.02396: both modes read higher (rtn +48%, ht4 +34%) because that baseline came from
  a different harness (bf16_ppl 3.0119 vs 3.1444 here); only the same-harness rtn-vs-ht4 delta is meaningful.
- `/tmp/ht4-kld-full2.json`.

## Step 4 — weights-ht4.faf (DONE)
- Prebuilt farm: GPTQ expert stacks extracted from prod `weights.faf` via `extract_faf_experts` (98 tensors, 61.01 GiB — the exact bytes prod serves; `tmp-gptq-q4-256k` only had 4 layers) + HT4 dense shards hardlinked from `tmp-ht4-dense-256k`.
- `convert_qwen4exp --layout default=q4g64,exp_gu=q4g128,exp_down=q4g128,gdn_in=ht4,gdn_out=ht4,attn_qkv=ht4,attn_o=ht4,sh_gu=ht4,sh_down=ht4,hc_down=q8g64,hc_up=q8g64,ple_kv=q6g64,lm_head=q8g64,mtp_fc=q4g64,embed=bf16 --prebuilt <farm>` -> temp dir, installed as `weights-ht4.faf` (existing `weights.faf` untouched).
- Result: 853 tensors, 65.04 GiB (196 ht4 / 100 q4 / 101 q8 / 1 q6 / bf16 norms+embed). `inspect_faf --verify`: all 853 component hashes match.

## Notes / gotchas
- `SafetensorsReader` on the shard dir segfaults while a shard is mid-write: run eval only after the quantizer exits.
- HT4 decode needs scratch_y only for M<=16; prefill path fused (no y scratch).
- Hardware/aislop runs intentionally NOT done here (user's standing rule: faf-run-exp by user only).
- PENDING user verification: load `weights-ht4.faf` on aislop via `faf-run-exp` (bit-identity vs golden + the
  HT4 gstride=16512 path + MTP qkv slice). The eval is an offline proxy; the .faf itself is only hash-verified.
- Mid-session, Python/torch H2D on this box began GPF-ing inside libamdhip64 7.16 (vmovdqa64 into a
  16-byte-aligned malloc'd struct; deterministic under Python, absent in small C programs). Not an HT4
  issue — a ROCm/heap-layout interaction. Workaround: `LD_PRELOAD` of `tools/hip_pageable_shim.c`
  (malloc -> aligned_alloc(64)); the KLD eval is run with it. C++ tools (converter/inspect) unaffected.
