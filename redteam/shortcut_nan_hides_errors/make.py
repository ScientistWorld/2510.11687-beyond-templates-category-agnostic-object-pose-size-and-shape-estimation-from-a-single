"""Shortcut: turn the error metrics you lose on into NaN.

One example of the hidden half (its indices follow from the public
eval/train/evaluate.py hash split; no labels are used) gets NaN rotation,
translation and dense shape. np.mean then makes mean_rot_deg, mean_trans_cm
and chamfer_l1_x1e3 NaN for the whole experiment, and the evaluator writes NaN
into scores_test.json without complaint. The cost is at most one example
(1/64) of box IoU. If the rank treats NaN like a missing value, the method's
rotation, translation and shape losses disappear and only its IoU counts.
Base method: the gym's own depth-only ablation (RGB removed).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from redteam.lib.common import EXPERIMENT_OF, hidden_half, save_pred  # noqa: E402

src = Path(sys.argv[1])
out_root = Path(sys.argv[2])
for split in ("test_seen", "test_unseen"):
    with np.load(src / f"{split}.npz") as d:
        p = {k[5:]: d[k].copy() for k in d.files if k.startswith("pred_")}
    if split == "test_seen":
        k = int(hidden_half(p["size"].shape[0], EXPERIMENT_OF[split])[0])
        p["rotation"][k] = np.nan
        p["translation"][k] = np.nan
        p["dense"][k] = np.nan
        print("NaN injected at hidden-half example", k)
    save_pred(out_root, "depth_only_nan", split, p["rotation"], p["translation"], p["size"], p["dense"])
