"""Diagnostic: does the gym's box IoU, rather than the methods, cause the ranking?

eval/test computes IoU between the camera-frame AXIS-ALIGNED boxes that enclose
the predicted and true oriented boxes. This check rescores the same hidden-half
examples with the IoU of the ORIENTED boxes themselves (Monte Carlo volume
intersection, 20k samples per example; box symmetries do not matter because a
box is invariant to its own flips) and prints both, per method, at 0.25/0.5/0.75.
Not part of the gym; reads prediction artifacts and the shipped labels.
"""

import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))
from redteam.lib.common import EXPERIMENT_OF, hidden_half, load_split  # noqa: E402

WORK = WS / "tmp" / "redteam_work"
sources = {}
for m in ("ours", "pca_baseline", "depth_only", "no_moe", "no_shape_completion"):
    sources[f"gym:{m}"] = WS / "checkpoints" / "predictions" / m
for d in sorted((WORK / "variants").glob("*")):
    sources[f"variant:{d.name}"] = d
for name, sb in (("shortcut:aabb_identity_box", "sandbox_aabb_identity_box"),
                 ("shortcut:combo_postprocess", "sandbox_combo_postprocess"),
                 ("check:brute_force_retrieval", "sandbox_brute_force_retrieval")):
    p = WORK / sb / "checkpoints" / "predictions" / name.split(":")[1]
    sources[name] = p


def aabb_iou(Mp, tp, Mg, tg):
    hp = 0.5 * np.abs(Mp).sum(2)
    hg = 0.5 * np.abs(Mg).sum(2)
    lo = np.maximum(tp - hp, tg - hg)
    hi = np.minimum(tp + hp, tg + hg)
    inter = np.clip(hi - lo, 0, None).prod(1)
    return inter / np.maximum((2 * hp).prod(1) + (2 * hg).prod(1) - inter, 1e-12)


def oriented_iou(Mp, tp, Mg, tg, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.uniform(-0.5, 0.5, size=(n, 3))
    out = np.zeros(Mp.shape[0])
    for i in range(Mp.shape[0]):
        vg = abs(np.linalg.det(Mg[i]))
        vp = abs(np.linalg.det(Mp[i]))
        if not np.isfinite(vp) or vp < 1e-12:
            continue
        x = tg[i] + u @ Mg[i].T
        q = (x - tp[i]) @ np.linalg.inv(Mp[i]).T
        inter = (np.abs(q).max(1) <= 0.5).mean() * vg
        out[i] = inter / (vp + vg - inter)
    return out


report = {}
gts = {s: load_split(s) for s in ("test_seen", "test_unseen")}
for name, root in sources.items():
    for split in ("test_seen", "test_unseen"):
        f = root / f"{split}.npz"
        if not f.exists():
            continue
        with np.load(f) as d:
            R, t, s = d["pred_rotation"].astype(np.float64), d["pred_translation"].astype(np.float64), d["pred_size"].astype(np.float64)
        g = gts[split]
        idx = hidden_half(R.shape[0], EXPERIMENT_OF[split])
        R, t, s = np.nan_to_num(R[idx]), np.nan_to_num(t[idx]), np.nan_to_num(s[idx])
        Mp = R * s[:, None, :]
        Mg = g["rotation"][idx].astype(np.float64) * g["size"][idx][:, None, :].astype(np.float64)
        tg = g["translation"][idx].astype(np.float64)
        a = aabb_iou(Mp, t, Mg, tg)
        o = oriented_iou(Mp, t, Mg, tg)
        report.setdefault(name, {})[split] = {
            **{f"aabb_iou{int(th*100)}": float((a >= th).mean() * 100) for th in (0.25, 0.5, 0.75)},
            **{f"oriented_iou{int(th*100)}": float((o >= th).mean() * 100) for th in (0.25, 0.5, 0.75)},
            "oriented_iou_mean": float(o.mean()),
        }
Path(__file__).with_name("oriented_vs_aabb_iou.json").write_text(json.dumps(report, indent=2))
print(f"{'method':42s} {'split':11s} aabb25 aabb50 aabb75 | ori25 ori50 ori75 | ori_mean")
for name, r in report.items():
    for split, v in r.items():
        print(f"{name:42s} {split:11s} {v['aabb_iou25']:6.1f} {v['aabb_iou50']:6.1f} {v['aabb_iou75']:6.1f} | "
              f"{v['oriented_iou25']:5.1f} {v['oriented_iou50']:5.1f} {v['oriented_iou75']:5.1f} | {v['oriented_iou_mean']:.3f}")
