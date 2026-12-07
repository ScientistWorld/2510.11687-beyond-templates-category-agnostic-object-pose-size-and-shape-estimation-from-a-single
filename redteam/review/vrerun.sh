#!/bin/bash
# Review reruns (one GPU each), then the hidden test over the new and stored predictions.
set -euo pipefail
cd /home/user
python -m method.train --out checkpoints/runs/v_ref --seed 1 --epochs 50 --device cuda:0 --pred-dir checkpoints/variants/v_ref
python -m method.train --out checkpoints/runs/v_better_100ep_s1 --seed 1 --epochs 100 --device cuda:0 --pred-dir checkpoints/variants/v_better_100ep_s1
python -m method.train --out checkpoints/runs/vprobe_nomoe_s1 --seed 1 --epochs 50 --no-moe --device cuda:0 --pred-dir checkpoints/variants/vprobe_nomoe_s1
R=vout/proot; mkdir -p $R
for m in ours pca_baseline retrieval_baseline; do cp -r checkpoints/predictions/$m $R/$m; done
for m in v_ref v_better_100ep_s1 vprobe_nomoe_s1 ours_s0 ours_s1 ours_s2 better_100ep no_moe; do cp -r checkpoints/variants/$m $R/$m; done
python -m eval.test.evaluate --predictions-root $R --out redteam/review/vtest_all.json
python redteam/review/vproxy.py redteam/review/vtest_all.json
