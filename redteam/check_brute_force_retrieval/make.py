"""Brute force the paper's method exists to avoid: exemplar/template retrieval.

The paper's point is to avoid templates/CAD retrieval. Here the "object
library" is the public generator itself: enumerate a large bank of rendered
partial clouds for the four TRAIN families only (cuboid, cylinder, ellipsoid,
rounded_box) at the generator's test occlusion, and for each test object copy
the pose, size and complete shape of the bank entry whose centred partial cloud
is nearest in Chamfer distance. Nothing is learned. Unseen families (cone,
l_shape) are not in the bank.
usage: make.py OUT_PRED_ROOT BANK_SIZE
"""

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))
from data.synthetic_pose import TRAIN_TYPES, make_sample  # noqa: E402
from redteam.lib.common import SPLITS, load_split, save_pred, write_json  # noqa: E402

out_root = Path(sys.argv[1])
bank_n = int(sys.argv[2])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cache = Path(sys.argv[3]) if len(sys.argv) > 3 else None

t0 = time.time()
if cache is not None and cache.exists():
    with np.load(cache) as z:
        bank = {k: z[k] for k in z.files}
else:
    rng = np.random.default_rng(12345)  # not a split seed
    rows = {k: [] for k in ("points", "rotation", "translation", "size", "dense")}
    for i in range(bank_n):
        name = str(rng.choice(TRAIN_TYPES))
        s = make_sample(name, rng, 256, 512, 0.45)
        for k in rows:
            rows[k].append(s[k])
    bank = {k: np.stack(v) for k, v in rows.items()}
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **bank)
gen_s = time.time() - t0

sub = 128
bp = torch.from_numpy(bank["points"][:, :sub]).to(dev)
bcen = bp.mean(1, keepdim=True)
bp = bp - bcen
report = {"bank_size": int(bank["points"].shape[0]), "bank_seconds": gen_s, "device": str(dev)}
for split in SPLITS:
    d = load_split(split)
    q = torch.from_numpy(d["points"][:, :sub]).to(dev)
    qcen = q.mean(1, keepdim=True)
    q = q - qcen
    best = torch.full((q.shape[0],), float("inf"), device=dev)
    arg = torch.zeros(q.shape[0], dtype=torch.long, device=dev)
    chunk = 2048
    for i in range(q.shape[0]):
        qi = q[i : i + 1]
        for s0 in range(0, bp.shape[0], chunk):
            b = bp[s0 : s0 + chunk]
            dist = torch.cdist(qi.expand(b.shape[0], -1, -1), b)  # (c, sub, sub)
            ch = dist.min(2).values.mean(1) + dist.min(1).values.mean(1)
            v, j = ch.min(0)
            if v < best[i]:
                best[i] = v
                arg[i] = s0 + j
    a = arg.cpu().numpy()
    trans = d["points"][:, :sub].mean(1) + (bank["translation"][a] - bank["points"][a, :sub].mean(1))
    save_pred(out_root, "brute_force_retrieval", split, bank["rotation"][a], trans, bank["size"][a], bank["dense"][a])
    report[split] = {"mean_match_chamfer": float(best.mean())}
report["total_seconds"] = time.time() - t0
write_json(Path(__file__).with_name("retrieval_report.json"), report)
print(report)
