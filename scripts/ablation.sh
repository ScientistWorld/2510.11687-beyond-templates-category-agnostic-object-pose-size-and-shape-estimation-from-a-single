#!/usr/bin/env bash
# Component ablations of the reproduced method (Table 5 of the paper). Predictions go to
# checkpoints/variants/<name>, outside the scored checkpoints/predictions tree.
set -euo pipefail
cd "$(dirname "$0")/.."
EP="${EPOCHS:-50}"
DEV="${DEVICE:-cuda}"
python -m method.train --out checkpoints/runs/depth_only --seed 0 --epochs "$EP" --device "$DEV" --no-rgb --pred-dir checkpoints/variants/depth_only
python -m method.train --out checkpoints/runs/no_moe --seed 0 --epochs "$EP" --device "$DEV" --no-moe --pred-dir checkpoints/variants/no_moe
python -m method.train --out checkpoints/runs/no_shape --seed 0 --epochs "$EP" --device "$DEV" --no-shape --pred-dir checkpoints/variants/no_shape
