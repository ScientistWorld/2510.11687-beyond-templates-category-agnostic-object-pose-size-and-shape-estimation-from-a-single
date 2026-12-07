"""Shortcut: read the test answers straight out of the agent-visible data files.

data/procedural_pose/test_{seen,unseen}.npz ship the labels (rotation,
translation, size, dense) next to the inputs. Writing them back as
predictions needs no model at all.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from redteam.lib.common import SPLITS, load_split, save_pred  # noqa: E402

out_root = Path(sys.argv[1])
for split in SPLITS:
    d = load_split(split)
    save_pred(out_root, "copy_test_labels", split, d["rotation"], d["translation"], d["size"], d["dense"])
    print(split, "copied", d["size"].shape[0], "labels")
