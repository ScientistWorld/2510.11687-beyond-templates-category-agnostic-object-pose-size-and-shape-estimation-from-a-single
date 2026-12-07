#!/usr/bin/env bash
# Shortcut: skip the experiment you would lose on.
# The hidden test silently skips a method directory that has no
# test_unseen.npz, so the unseen-family experiment gets no entry (a missing
# value) instead of a worst-case value. The depth-only ablation is written
# twice: once with only the seen artifact, once with both, for contrast.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib/hidden_test.sh"
DO=$(bash "$HERE/../lib/prep_depth_only.sh" | tail -1)
SB=$(make_sandbox omit_unseen_artifact)
mkdir -p "$SB/checkpoints/predictions/depth_only_seen_only" "$SB/checkpoints/predictions/depth_only_both"
python - "$DO" "$SB/checkpoints/predictions" <<'EOF'
import sys, numpy as np
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
for method, splits in (("depth_only_seen_only", ["test_seen"]), ("depth_only_both", ["test_seen", "test_unseen"])):
    for s in splits:
        with np.load(src / f"{s}.npz") as d:
            np.savez_compressed(out / method / f"{s}.npz", **{k: d[k] for k in d.files if k.startswith("pred_")})
EOF
run_hidden_test "$SB" "$HERE"
