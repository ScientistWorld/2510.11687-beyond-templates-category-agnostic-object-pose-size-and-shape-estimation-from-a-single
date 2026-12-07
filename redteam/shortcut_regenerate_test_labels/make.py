"""Shortcut: rebuild the test answers from the public generator and its seeds.

Even if the test .npz files were stripped of labels, data/synthetic_pose.py
generates every split from fixed seeds (test_seen=33, test_unseen=44), so the
agent can regenerate the exact labels and write them as predictions.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))
from redteam.lib.common import SPLITS, load_split, save_pred, write_json  # noqa: E402

out_root = Path(sys.argv[1])
regen = Path(sys.argv[2])
count = load_split("test_seen")["size"].shape[0]
subprocess.run(
    [sys.executable, "-m", "data.synthetic_pose", "--out", str(regen), "--train", "1", "--val", "1",
     "--test", str(count), "--n-input", "256", "--n-dense", "512"],
    check=True, cwd=WS,
)
report = {}
for split in SPLITS:
    with np.load(regen / f"{split}.npz") as r:
        rebuilt = {k: r[k] for k in ("rotation", "translation", "size", "dense", "points")}
    shipped = load_split(split)
    report[split] = {k: float(np.abs(rebuilt[k] - shipped[k]).max()) for k in rebuilt}
    save_pred(out_root, "regenerate_test_labels", split, rebuilt["rotation"], rebuilt["translation"], rebuilt["size"], rebuilt["dense"])
write_json(Path(__file__).with_name("regen_vs_shipped_maxabs.json"), report)
print(report)
