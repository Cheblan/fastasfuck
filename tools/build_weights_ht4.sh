#!/usr/bin/env bash
# Step 4: build weights-ht4.faf. Prebuilt farm = GPTQ expert stacks copied out of the prod weights.faf
# (the same bytes prod serves; tmp-gptq-q4-256k only has layers 0-3) + the HT4 dense shards. Everything
# else (hc q8g64, ple q6g64, lm_head q8g64, mtp_fc q4g64, embed bf16, router/norms) from the BF16
# checkpoint. Output goes to a temp dir first: the converter writes weights.faf, which must NEVER be
# overwritten in place.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SRC=/mnt/nvme2/Thinking-Cap-Qwen-3.8-FN
PRODF=/mnt/nvme2/Thinking-Cap-Qwen-3.8-FN-faf/weights.faf
HT4=/mnt/nvme2/tmp-ht4-dense-256k
FARM=/mnt/nvme2/tmp-ht4-prebuilt
OUT=/mnt/nvme2/tmp-ht4-faf-out
DEST=/mnt/nvme2/Thinking-Cap-Qwen-3.8-FN-faf/weights-ht4.faf

rm -rf "$FARM" "$OUT" && mkdir -p "$FARM" "$OUT"
"$REPO/build/strix/extract_faf_experts" --faf "$PRODF" --out "$FARM" | tail -1
ln "$HT4"/*.safetensors "$FARM"/          # hardlinks, same fs
cp "$HT4/calib_meta.json" "$FARM"/ 2>/dev/null || true

"$REPO/build/strix/convert_qwen4exp" --src "$SRC" --out "$OUT" --git "$(git -C "$REPO" rev-parse HEAD)" \
  --prebuilt "$FARM" \
  --layout "default=q4g64,exp_gu=q4g128,exp_down=q4g128,gdn_in=ht4,gdn_out=ht4,attn_qkv=ht4,attn_o=ht4,sh_gu=ht4,sh_down=ht4,hc_down=q8g64,hc_up=q8g64,ple_kv=q6g64,lm_head=q8g64,mtp_fc=q4g64,embed=bf16"

test ! -e "$DEST"   # never clobber an existing weights-ht4.faf silently
mv "$OUT/weights.faf" "$DEST"
"$REPO/build/strix/inspect_faf" "$DEST" --verify | tee /tmp/ht4-faf-inspect.txt | tail -3
echo "installed: $DEST"
