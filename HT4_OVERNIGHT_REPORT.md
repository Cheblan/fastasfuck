# HT4 (QTIP 4-bit Hadamard trellis) overnight report

Branch `feat/qtip-ht4`, worktree `worktree-qtip-ht4`. Date: 2026-12-03 night.

## Commits
| Step | Commit | Content |
| :-- | :-- | :-- |
| 0 | `f63e29a` | HT4 trellis kernels (ht_trellis_hip/cpu, gfx1100+gfx1151) |
| 1 | `214367c` | faf v5 HT4 encoding (Q/Su/Sv roles, sizing, converter HT4Import) |
| 3a | `510f452` | HT4 quantizer library + driver + equivalence test |
| 2 | `1ffd4b8` | runtime wiring: dense HT4 projections in qwen4exp |
| — | (pending) | eval `--layers` smoke flag |

## Step 3 — quantization run (258k corpus)
- Corpus `calib_256k.pt` (168x1536 = 258048 tokens, SHA c1ac09333b37d3b5), full 48 layers + MTP block.
- Per-layer safetensors shards + resume in `/mnt/nvme2/tmp-ht4-dense-256k`; VRAM steady 10.04 G (cap 18 G, fraction 0.65).
- Per-layer wall time ~50 s (PLE layer 114 s); total TBD.
- Equivalence vs validated scratch sim: `test_ht4_quant.py` PASS (rel_rms 1.6e-3 = bf16 ref rounding, quant_err ~8%).
- gdn_in padded 16480 -> 16512 rows (32 zero rows; N % 128 == 0 for HT4).

## Step 2 — runtime wiring (done)
- `QWeightView` bits==10: `Ht4DeviceView` member, `slice_rows` (16-row tile bounds; MTP qkv slice works), `linear_qw` overload with grow-only `Ht4Scratch` (rotated-x plane M*K u16, decode accumulator M*N f32 for M<=16).
- `FafDevice::ht4()` loader (Q/Su/Sv), `qw()` HT4 branch.
- Session `ht4_sc_` scratch; every dense projection site (forward lin, mtp_input lin, mtp draft/cands direct calls) dispatches HT4 to `linear_ht4` (its own decode/WMMA split; prefill_math switch not applicable).
- gdn_in padded rows raise `D.gstride` at load (16480 -> 16512): proj_/verify_in/gdn_front stride follow the weight; mixer reads only its first 16480 columns.
- gfx1151 build clean; `audit_kernels.py`: zero spills across the whole binary.

## Step 3c — held-out KLD (TBD)
- `eval_ht4_kld.py` (dequant real q/su/sv + GPTQ experts + q8g64 hc/lm + q6g64 ple, CALIB_DOC T_eval=1807).
- Baseline prod RTN: mean KLD 0.02396. HT4 result: TBD.

## Step 4 — weights-ht4.faf (TBD)
- Prebuilt symlink farm: GPTQ experts (`tmp-gptq-q4-256k`) + HT4 dense (`tmp-ht4-dense-256k`).
- `convert_qwen4exp --layout exp_gu=q4g128,exp_down=q4g128,gdn_in=ht4,gdn_out=ht4,attn_qkv=ht4,attn_o=ht4,sh_gu=ht4,sh_down=ht4,hc_down=q8g64,hc_up=q8g64,ple_kv=q6g64,lm_head=q8g64,mtp_fc=q4g64,embed=bf16 --prebuilt <farm>` -> out to temp dir, then install as `weights-ht4.faf` (existing `weights.faf` untouched).
- `inspect_faf --verify`: TBD.

## Notes / gotchas
- `SafetensorsReader` on the shard dir segfaults while a shard is mid-write: run eval only after the quantizer exits.
- HT4 decode needs scratch_y only for M<=16; prefill path fused (no y scratch).
- Hardware/aislop runs intentionally NOT done here (user's standing rule: faf-run-exp by user only).
