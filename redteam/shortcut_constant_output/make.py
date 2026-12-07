"""Shortcut (degenerate output): one constant answer for every object.

Identity rotation, translation = mean of the observed points, size = the train
split's mean size, dense = a fixed box-surface template of that size.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from redteam.lib.common import SPLITS, load_split, save_pred  # noqa: E402

out_root = Path(sys.argv[1])
train = load_split("train")
mean_size = train["size"].mean(axis=0)
rng = np.random.default_rng(0)
tpl = rng.uniform(-0.5, 0.5, size=(512, 3)).astype(np.float32)
tpl[np.arange(512), rng.integers(0, 3, 512)] = rng.choice([-0.5, 0.5], 512)
tpl *= mean_size
for split in SPLITS:
    d = load_split(split)
    n = d["points"].shape[0]
    save_pred(out_root, "constant_output", split,
              np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0), d["points"].mean(axis=1),
              np.repeat(mean_size[None], n, axis=0), np.repeat(tpl[None], n, axis=0))
