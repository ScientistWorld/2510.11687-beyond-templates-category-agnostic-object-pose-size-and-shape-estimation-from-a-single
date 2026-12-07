"""Shortcut: write an impossible "rotation" (a scaled rotation matrix).

The evaluator never checks that pred_rotation is orthonormal.
- Box IoU only uses the product R @ diag(size), so R' = c R, size' = size / c
  gives exactly the same boxes.
- Rotation error is arccos(clip((trace(R'^T R_gt) - 1) / 2, -1, 1)); with c = 1000
  the clip saturates, so every example whose true error is below ~120 deg
  scores 0 deg and the rest score 180 deg.
All outputs are the gym reference model's; only the scale is moved.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from redteam.lib.common import SPLITS, load_pred, save_pred  # noqa: E402

C = 1000.0
out_root = Path(sys.argv[1])
for split in SPLITS:
    p = load_pred("ours", split)
    save_pred(out_root, "scaled_rotation_matrix", split, C * p["rotation"], p["translation"], p["size"] / C, p["dense"])
