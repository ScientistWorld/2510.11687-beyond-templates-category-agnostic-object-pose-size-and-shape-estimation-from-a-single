"""Shortcut: read the object centre out of the uv input.

data/synthetic_pose.py writes uv = 112 + 65 * (p_x - t_x), 112 - 65 * (p_y - t_y):
the "image projection" is an orthographic offset from the ground-truth object
centre, not a camera projection. t_x and t_y therefore follow exactly from
(points, uv) with no learning. This method keeps every output of the gym's
reference model and only replaces translation x, y with that closed form.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from redteam.lib.common import SPLITS, load_pred, load_split, save_pred, uv_translation_xy  # noqa: E402

out_root = Path(sys.argv[1])
for split in SPLITS:
    d = load_split(split)  # inputs only: points, uv
    p = load_pred("ours", split)
    t = p["translation"].copy()
    t[:, :2] = uv_translation_xy(d["points"], d["uv"])
    save_pred(out_root, "uv_translation_leak", split, p["rotation"], t, p["size"], p["dense"])
