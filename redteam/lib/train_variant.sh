#!/usr/bin/env bash
# usage: train_variant.sh TAG SEED EPOCHS [extra method.train flags...]
# Trains the gym's method (method/train.py, unchanged) on the gym's own data
# split, predicts both test splits with method/predict.py (via the thin
# wrappers in this folder), keeps only the prediction artifacts under
# $RT_WORK/variants/TAG/, and deletes the checkpoint. Skips work already done so a resubmitted job resumes.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/hidden_test.sh"
tag="$1"; seed="$2"; epochs="$3"; shift 3
dst="$RT_WORK/variants/$tag"
if [ -f "$dst/test_unseen.npz" ] && [ -f "$dst/test_seen.npz" ]; then
  echo "[variant] $tag already done"; exit 0
fi
mkdir -p "$dst"
# Checkpoints omit the frozen CLIP weights (see train_seeded.py), so they are small.
ckdir="$RT_WORK/ckpt"
mkdir -p "$ckdir"
ck="$ckdir/rt_$tag.pt"
start=$(date +%s)
(cd "$RT_WS" && python redteam/lib/train_seeded.py "$seed" --data data/procedural_pose --out "$ck" \
  --epochs "$epochs" --batch-size 32 --visual-model-dir data/downloads/clip-vit-large-patch14 "$@") \
  > "$dst/train.log" 2>&1
for split in test_seen test_unseen; do
  (cd "$RT_WS" && python redteam/lib/predict_lite.py --checkpoint "$ck" --data data/procedural_pose --split "$split" \
    --out "$dst/$split.npz") >> "$dst/predict.log" 2>&1
done
cp "${ck%.pt}.history.json" "$dst/history.json" 2>/dev/null || true
rm -f "$ck"
echo "{\"tag\": \"$tag\", \"seed\": $seed, \"epochs\": $epochs, \"flags\": \"$*\", \"seconds\": $(( $(date +%s) - start ))}" > "$dst/meta.json"
echo "[variant] $tag done in $(( $(date +%s) - start ))s"
