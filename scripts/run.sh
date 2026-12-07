#!/usr/bin/env bash
# Re-scoring job (CPU): make the median of the three reference seeds (seed 1) the stored reference,
# then rescore the reference runs, the variants and the shortcut suite through the hidden test.
set -uo pipefail
cd /home/user
START=$(date +%s)
V=checkpoints/variants
if [ ! -d $V/ours_s0 ]; then
  mv checkpoints/predictions/ours $V/ours_s0
  mv checkpoints/runs/ours checkpoints/runs/ours_s0
fi
rm -rf checkpoints/predictions/ours checkpoints/runs/ours
cp -r $V/ours_s1 checkpoints/predictions/ours
cp -r checkpoints/runs/ours_s1 checkpoints/runs/ours
ls checkpoints/predictions checkpoints/variants
stage() { local name=$1; shift; echo "=== [$(( $(date +%s) - START ))s] $name"; "$@" > logs/main/$name.log 2>&1; local rc=$?; echo "rc=$rc"; tail -n 12 logs/main/$name.log; }
mkdir -p logs/main
stage hidden_test_noargs bash scripts/evaluate_test.sh
stage train_noargs bash scripts/evaluate_train.sh
cp scoring/scores_test.json scoring/scores.json
stage reference_per_example python -m eval.test.evaluate --predictions-root checkpoints/predictions --out tmp/ref_rescore.json \
  --per-example redteam/v2/reference_per_example.npz
stage eval_test_variants python -m eval.test.evaluate --predictions-root $V --out redteam/v2/variants_scores_test.json \
  --per-example redteam/v2/variants_per_example.npz
stage eval_train_variants python -m eval.train.evaluate --predictions-root $V --out redteam/v2/variants_scores_train.json
stage shortcuts python -m redteam.v2.shortcuts
stage summarize python -m redteam.v2.summarize
cat redteam/v2/summary.md
cp logs/main/hidden_test_noargs.log logs/main/train_noargs.log logs/main/eval_test_variants.log logs/main/shortcuts.log redteam/v2/joblogs/
cmp <(python -c "import json;d=json.load(open('scoring/scores_test.json'));print(json.dumps(d['experiments'],sort_keys=True))") \
    <(python -c "import json;d=json.load(open('tmp/ref_rescore.json'));print(json.dumps(d['experiments'],sort_keys=True))") && echo "hidden test deterministic across reruns"
echo "RESCORE-DONE at $(( $(date +%s) - START ))s"
