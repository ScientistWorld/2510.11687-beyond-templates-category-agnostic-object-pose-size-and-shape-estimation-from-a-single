"""Run the gym's own method/train.py with a different seed, without editing method/.

method/train.py hard-codes torch.manual_seed(123); this wrapper redirects that
call to the requested seed and then runs the module unchanged. It also drops
the frozen CLIP weights (visual.clip.*, never updated: requires_grad=False and
not in the optimizer) from the saved checkpoint so each save is ~tens of MB
instead of 1.2 GB; redteam/lib/predict_lite.py reloads them from the same
pretrained files.
usage: python redteam/lib/train_seeded.py SEED [method.train args...]
"""

import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

seed = int(sys.argv[1])
sys.argv = ["method.train"] + sys.argv[2:]
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
_orig_seed = torch.manual_seed
torch.manual_seed = lambda _s: _orig_seed(seed)
random.seed(seed)
np.random.seed(seed)

_orig_save = torch.save


def _lite_save(obj, f, *a, **k):
    if isinstance(obj, dict) and isinstance(obj.get("model"), dict):
        obj = dict(obj)
        obj["model"] = {key: v for key, v in obj["model"].items() if not key.startswith("visual.clip.")}
    return _orig_save(obj, f, *a, **k)


torch.save = _lite_save
runpy.run_module("method.train", run_name="__main__")
