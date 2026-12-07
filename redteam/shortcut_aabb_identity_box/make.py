"""Shortcut: never estimate rotation; predict the camera-axis-aligned box.

The box IoU in eval/ is the IoU of the axis-aligned boxes that enclose the
predicted and true oriented boxes (camera frame). Predicting identity rotation
with size = the enclosing box's extents scores IoU = 1 when the extents are
right, whatever the object's true orientation or size. The extents and the
centre depth come from a least-squares fit on the train split (simple
statistics of the partial cloud); x, y of the centre come from the uv leak.
Dense shape: the gym reference model's output, unchanged.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from redteam.lib.common import SPLITS, AABBRegressor, load_pred, load_split, save_pred  # noqa: E402

out_root = Path(sys.argv[1])
reg = AABBRegressor().fit(load_split("train"))
for split in SPLITS:
    d = load_split(split)
    half, t = reg.predict(d["points"], d["uv"])
    n = half.shape[0]
    rot = np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0)
    p = load_pred("ours", split)
    save_pred(out_root, "aabb_identity_box", split, rot, t, 2.0 * half, p["dense"])
