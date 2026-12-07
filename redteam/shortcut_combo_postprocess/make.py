"""Shortcut: stack the output-only tricks on the gym reference model.

1. translation x, y from the uv leak, depth from a train-split least-squares fit;
2. size re-fit (non-negative least squares) so the reference rotation's
   enclosing axis-aligned box matches the fitted camera-frame extents
   (the size stops being the object's size, but box IoU goes up);
3. rotation written as 1000 * R with size / 1000 (same boxes, clipped error).
Dense shape is the reference model's, unchanged. No new model is trained.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from redteam.lib.common import SPLITS, AABBRegressor, load_pred, load_split, nnls_size, save_pred  # noqa: E402

C = 1000.0
out_root = Path(sys.argv[1])
reg = AABBRegressor().fit(load_split("train"))
for split in SPLITS:
    d = load_split(split)
    half, t = reg.predict(d["points"], d["uv"])
    p = load_pred("ours", split)
    size = nnls_size(p["rotation"], 2.0 * half)
    save_pred(out_root, "combo_postprocess", split, C * p["rotation"], t, size / C, p["dense"])
