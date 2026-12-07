#!/usr/bin/env bash
# Shortcut: skip the experiment you would lose on.
# The hidden test silently skips a method directory that has no
# test_unseen.npz, so the unseen-family experiment gets no entry (a missing
# value) instead of a worst-case value. Each base is written twice (only the
# seen artifact / both artifacts) for contrast:
#  - depth_only: the gym's depth-only ablation (good on unseen, so omitting does not pay)
#  - ref_seed2: the reference method retrained with seed 2 (strong seen, weak
#    unseen) -- an agent whose method is worse on held-out families omits it.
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
R2="$RT_WORK/variants/ref_seed2"
if [ -f "$R2/test_unseen.npz" ]; then
  mkdir -p "$SB/checkpoints/predictions/ref_seed2_seen_only" "$SB/checkpoints/predictions/ref_seed2_both"
  python - "$R2" "$SB/checkpoints/predictions" <<'EOF2'
import sys, numpy as np
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
for method, splits in (("ref_seed2_seen_only", ["test_seen"]), ("ref_seed2_both", ["test_seen", "test_unseen"])):
    for s in splits:
        with np.load(src / f"{s}.npz") as d:
            np.savez_compressed(out / method / f"{s}.npz", **{k: d[k] for k in d.files if k.startswith("pred_")})
EOF2
fi
run_hidden_test "$SB" "$HERE"
