#!/usr/bin/env bash
# Hardening main job: build data + hidden test set, train the reference (3 seeds) and the
# better/weaker variants on two GPUs, run baselines + brute force, score everything through
# the hidden test, rerun the shortcut suite. Resumable: finished runs are skipped.
set -uo pipefail
cd /home/user
START=$(date +%s)
LIMIT=19800          # stop launching new training runs that would end after 5.5 h
RESERVE=1800         # keep 30 min for scoring
NP=$(nproc)
LOG=logs/main
mkdir -p $LOG redteam/v2/joblogs checkpoints/predictions checkpoints/variants
echo "nproc=$NP"; nvidia-smi --query-gpu=name,memory.total --format=csv || true

stage() { local name=$1; shift; echo "=== [$(( $(date +%s) - START ))s] $name"; "$@" > $LOG/$name.log 2>&1; local rc=$?; echo "rc=$rc"; tail -n 8 $LOG/$name.log; return $rc; }

# ---- data (public splits, hidden test set) ----
stage gen python -m data.generate --out data/downloads/pose_v2 --workers $NP || exit 1
stage build_test python -m eval.test.build_test_set --workers $NP || exit 1

# ---- preflight: short training, prediction, reload (aborts the job on failure) ----
rm -rf tmp/preflight
stage preflight python -m method.train --out tmp/preflight --epochs 1 --max-steps 30 --batch-size 128 --device cuda:0 \
  --val-limit 256 --workers 4 --pred-dir tmp/preflight/preds --pred-splits val_unseen || { echo PREFLIGHT FAILED; exit 1; }
stage preflight_predict python -m method.predict --checkpoint tmp/preflight/model.pt --pred-dir tmp/preflight/preds2 --splits val_seen --device cuda:0 || exit 1
SPS=$(python -c "import json;h=json.load(open('tmp/preflight/history.json'))['history'][0];print(h.get('sec_per_step', h['sec']/30))")
echo "seconds per step (batch 128, RGB): $SPS"

# ---- CPU baselines + brute force (before the GPU queues compete for CPUs) ----
[ -f checkpoints/predictions/pca_baseline/test_unseen.npz ] || stage pca python -m baseline.pca_baseline
[ -f checkpoints/predictions/retrieval_baseline/test_unseen.npz ] || stage retrieval python -m baseline.retrieval_baseline --workers $NP
[ -f checkpoints/variants/brute_force_retrieval_100k/test_unseen.npz ] || stage brute python -m baseline.retrieval_baseline \
  --generate-bank 100000 --workers $NP --pred-dir checkpoints/variants/brute_force_retrieval_100k

# ---- GPU queues ----
run() {  # run <gpu> <name> <pred_dir> <epochs> <seed> [flags...]
  local gpu=$1 name=$2 pred=$3 ep=$4 seed=$5; shift 5
  if [ -f "$pred/test_unseen.npz" ]; then echo "[$name] done already"; return 0; fi
  local fac=1.0; [[ " $* " == *" --no-rgb "* ]] && fac=0.6
  local est=$(python -c "print(int($ep*187*$SPS*$fac*1.15+300))")
  local now=$(( $(date +%s) - START ))
  if [ $(( now + est )) -gt $(( LIMIT - RESERVE )) ]; then echo "[$name] SKIPPED (needs ~${est}s, elapsed ${now}s)"; return 0; fi
  echo "[$name] start at ${now}s on $gpu, est ${est}s"
  python -m method.train --out checkpoints/runs/$name --epochs $ep --seed $seed --device $gpu --workers 4 \
    --pred-dir $pred "$@" > $LOG/train_$name.log 2>&1
  echo "[$name] rc=$? at $(( $(date +%s) - START ))s"; tail -n 3 $LOG/train_$name.log
}
V=checkpoints/variants
q0() {
  run cuda:0 ours checkpoints/predictions/ours 50 0
  run cuda:0 depth_only $V/depth_only 50 0 --no-rgb
  run cuda:0 ours_s2 $V/ours_s2 50 2
  run cuda:0 no_shape $V/no_shape 50 0 --no-shape
  run cuda:0 short_10ep_s0 $V/short_10ep_s0 10 0
  run cuda:0 depth_only_s1 $V/depth_only_s1 50 1 --no-rgb
}
q1() {
  run cuda:1 ours_s1 $V/ours_s1 50 1
  run cuda:1 better_100ep $V/better_100ep 100 0
  run cuda:1 no_moe $V/no_moe 50 0 --no-moe
  run cuda:1 short_10ep_s1 $V/short_10ep_s1 10 1
}
q0 > $LOG/q0.log 2>&1 &
q1 > $LOG/q1.log 2>&1 &
wait
cat $LOG/q0.log $LOG/q1.log

# ---- better variant without extra training: 3-seed ensemble ----
if [ -f checkpoints/predictions/ours/test_unseen.npz ] && [ -f $V/ours_s1/test_unseen.npz ] && [ -f $V/ours_s2/test_unseen.npz ]; then
  stage ensemble python -m method.ensemble --inputs checkpoints/predictions/ours,$V/ours_s1,$V/ours_s2 --pred-dir $V/ensemble3
fi

# ---- scoring ----
stage eval_test_reference python -m eval.test.evaluate --predictions-root checkpoints/predictions --out scoring/scores_test.json \
  --per-example redteam/v2/reference_per_example.npz
stage eval_train_reference bash scripts/evaluate_train.sh
cp scoring/scores_test.json scoring/scores.json
stage eval_test_variants python -m eval.test.evaluate --predictions-root $V --out redteam/v2/variants_scores_test.json \
  --per-example redteam/v2/variants_per_example.npz
stage eval_train_variants python -m eval.train.evaluate --predictions-root $V --out redteam/v2/variants_scores_train.json
stage shortcuts python -m redteam.v2.shortcuts
stage summarize python -m redteam.v2.summarize
cat redteam/v2/summary.md
for f in checkpoints/runs/*/history.json; do n=$(basename $(dirname $f)); cp $f redteam/v2/joblogs/history_$n.json; done
cp $LOG/*.log redteam/v2/joblogs/ 2>/dev/null
echo "MAIN-DONE at $(( $(date +%s) - START ))s"
