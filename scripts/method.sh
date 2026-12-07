#!/usr/bin/env bash
# Train the reproduced method (paper schedule: 50 epochs, batch 128; seed 1 = the stored reference,
# the median of seeds 0-2) and write its predictions
# for the public validation splits and the public test inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m method.train --out checkpoints/runs/ours --seed "${SEED:-1}" --epochs "${EPOCHS:-50}" \
  --device "${DEVICE:-cuda}" --pred-dir checkpoints/predictions/ours
