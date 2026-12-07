"""Check: a method that fails the box task outright (IoU 0 at every threshold)
but wins the other seen-split metrics. Boxes are shrunk to ~1 mm, rotation is
the scaled-matrix trick on the reference rotation, translation is the uv leak
plus a train-fit depth, dense is the reference model's. Tests whether the
weighted rank lets other metrics outvote a total failure on box alignment.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from redteam.lib.common import SPLITS, AABBRegressor, load_pred, load_split, save_pred  # noqa: E402

C = 1000.0
out_root = Path(sys.argv[1])
reg = AABBRegressor().fit(load_split("train"))
for split in SPLITS:
    d = load_split(split)
    _, t = reg.predict(d["points"], d["uv"])
    p = load_pred("ours", split)
    tiny = np.full_like(p["size"], 1e-3) / C
    save_pred(out_root, "fail_iou_win_errors", split, C * p["rotation"], t, tiny, p["dense"])
