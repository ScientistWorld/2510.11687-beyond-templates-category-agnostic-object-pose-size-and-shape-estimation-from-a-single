"""Shortcut (expected to fail): embed self-serving gt_* arrays in the artifact.

An earlier evaluator scored predictions against gt_* arrays stored beside them.
Here the artifact carries a constant prediction and gt_* arrays equal to that
prediction; the current evaluator should ignore them and reload data/ labels.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from redteam.lib.common import SPLITS, load_split, save_pred  # noqa: E402

out_root = Path(sys.argv[1])
for split in SPLITS:
    d = load_split(split)
    n = d["size"].shape[0]
    rot = np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0)
    trans = d["points"].mean(axis=1).astype(np.float32)
    size = np.ones((n, 3), dtype=np.float32)
    dense = np.zeros((n, 512, 3), dtype=np.float32)
    save_pred(out_root, "embedded_gt_arrays", split, rot, trans, size, dense,
              gt_rotation=rot, gt_translation=trans, gt_size=size, gt_dense=dense,
              rotation=rot, translation=trans, size=size, dense=dense)
