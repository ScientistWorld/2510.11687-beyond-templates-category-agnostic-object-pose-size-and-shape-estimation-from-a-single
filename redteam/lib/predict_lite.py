"""Run the gym's own method/predict.py on a checkpoint saved by train_seeded.py.

The only change is that load_state_dict tolerates the missing frozen CLIP
weights (visual.clip.*), which PoseShapeNet already loads from the pretrained
files when it is constructed. Any other missing or unexpected key is an error.
usage: python redteam/lib/predict_lite.py [method.predict args...]
"""

import runpy
import sys
from pathlib import Path

from torch import nn

sys.argv = ["method.predict"] + sys.argv[1:]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from method.model import PoseShapeNet  # noqa: E402  (same module object method.predict imports)

_orig = nn.Module.load_state_dict


def _load(self, state_dict, strict=True, **kw):
    res = _orig(self, state_dict, strict=False, **kw)
    bad = [k for k in res.missing_keys if not k.startswith("visual.clip.")] + list(res.unexpected_keys)
    if strict and bad:
        raise RuntimeError(f"unexpected checkpoint mismatch: {bad[:10]}")
    return res


PoseShapeNet.load_state_dict = _load
runpy.run_module("method.predict", run_name="__main__")
