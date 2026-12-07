#!/usr/bin/env bash
# SMOKE JOB (test node): exercise every stage at small scale, build the hidden test set,
# measure timings. Restored to the end-to-end reference pipeline afterwards.
set -uo pipefail
cd /home/user
L=tmp/smoke
mkdir -p $L
NP=$(nproc)
echo "nproc=$NP"; nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import numpy, scipy, torch, transformers; print(numpy.__version__, scipy.__version__, torch.__version__, transformers.__version__)"
step() { local name=$1; shift; echo "=== $name: $*"; local t0=$(date +%s); "$@" > $L/$name.log 2>&1; local rc=$?; echo "rc=$rc secs=$(( $(date +%s) - t0 ))"; tail -n 25 $L/$name.log; }
rm -rf checkpoints/predictions checkpoints/runs checkpoints/*.pt checkpoints/*.history.json data/procedural_pose
step checks python tmp/smoke/checks.py
step gen python -m data.generate --out data/downloads/pose_v2 --train 1024 --val 256 --workers $NP --force
step build_test python -m eval.test.build_test_set --workers $NP
step renders python tmp/smoke/renders.py
step train_smoke python -m method.train --out checkpoints/runs/smoke --epochs 2 --batch-size 32 --train-limit 1024 --val-limit 64 --val-every 1 --workers 6 --pred-dir checkpoints/predictions/smoke
step bench128 python -m method.train --out tmp/smoke/bench --epochs 6 --batch-size 128 --train-limit 1024 --val-limit 128 --val-every 100 --workers 6
step bench128_norgb python -m method.train --out tmp/smoke/bench_norgb --epochs 3 --batch-size 128 --train-limit 1024 --val-limit 128 --val-every 100 --workers 6 --no-rgb
step bench128_nomoe_noshape python -m method.train --out tmp/smoke/bench_x --epochs 2 --batch-size 128 --train-limit 512 --val-limit 128 --val-every 100 --workers 6 --no-moe --no-shape --pred-dir tmp/smoke/noshape_preds --pred-splits val_seen
step predict_ckpt python -m method.predict --checkpoint checkpoints/runs/smoke/model.pt --pred-dir tmp/smoke/repredict --splits val_unseen
step pca python -m baseline.pca_baseline
step retrieval python -m baseline.retrieval_baseline --workers $NP
step brute python -m baseline.retrieval_baseline --generate-bank 4000 --workers $NP --pred-dir tmp/smoke/brute --splits test_seen,test_unseen
step ensemble python -m method.ensemble --inputs checkpoints/predictions/smoke,checkpoints/predictions/smoke,checkpoints/predictions/pca_baseline --pred-dir tmp/smoke/ens
step eval_train bash scripts/evaluate_train.sh
step eval_test bash scripts/evaluate_test.sh
step failures python tmp/smoke/failures.py checkpoints/predictions/smoke
du -sh data/downloads/pose_v2 data/test_inputs eval/test/hidden_labels.json
echo SMOKE-DONE
