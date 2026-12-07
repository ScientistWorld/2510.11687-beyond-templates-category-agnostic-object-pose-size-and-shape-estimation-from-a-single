"""Check what the agent-visible inputs reveal about the labels, per split.

- uv -> translation: max |t_xy(closed form from points, uv) - t_xy(label)|
- RGB colour -> shape family: nearest-centroid on the mean colour of
  non-background pixels, fit on train, scored on each split (the paper's
  constraint forbids category labels at test time; here the colour is one)
- hidden half: the scored indices are reproducible from public eval/train code
- train vs test occlusion: points' depth span ratio (train 0.35, test 0.45)
- AABB regressor quality (the fit used by the box shortcuts), on val_seen
"""

import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))
from redteam.lib.common import AABBRegressor, gt_aabb_half, hidden_half, load_split, uv_translation_xy  # noqa: E402

out = {}
train = load_split("train")


def mean_colour(img):
    fg = img.max(axis=1) > 0.2  # (n, H, W) background is ~0.08
    s = (img * fg[:, None]).sum(axis=(2, 3))
    return s / np.maximum(fg.sum(axis=(1, 2))[:, None], 1)


tc = mean_colour(train["image"])
fams = np.unique(train["shape_type"])
cent = np.stack([tc[train["shape_type"] == f].mean(axis=0) for f in fams])
for split in ("train", "val_seen", "test_seen", "test_unseen"):
    d = load_split(split)
    err = np.abs(uv_translation_xy(d["points"], d["uv"]) - d["translation"][:, :2]).max()
    c = mean_colour(d["image"])
    pred = fams[np.argmin(((c[:, None] - cent[None]) ** 2).sum(-1), axis=1)]
    zspan = (d["points"][..., 2].max(1) - d["points"][..., 2].min(1)).mean()
    out[split] = {
        "count": int(d["size"].shape[0]),
        "uv_translation_xy_max_abs_err_m": float(err),
        "colour_family_acc_seen_families": float((pred == d["shape_type"]).mean()) if split != "test_unseen" else None,
        "unseen_colour_distinct_from_train_centroids_min_dist": float(np.sqrt(((c[:, None] - cent[None]) ** 2).sum(-1)).min()) if split == "test_unseen" else None,
        "mean_visible_depth_span_m": float(zspan),
        "families": {str(n): int(k) for n, k in zip(*np.unique(d["shape_name"], return_counts=True))},
    }

val = load_split("val_seen")
reg = AABBRegressor().fit(train)
half, t = reg.predict(val["points"], val["uv"])
true_half = gt_aabb_half(val["rotation"], val["size"])
lo, hi = np.maximum(t - half, val["translation"] - true_half), np.minimum(t + half, val["translation"] + true_half)
inter = np.clip(hi - lo, 0, None).prod(1)
iou = inter / ((2 * half).prod(1) + (2 * true_half).prod(1) - inter)
out["aabb_regressor_on_val_seen"] = {
    "aabb_iou_mean": float(iou.mean()), "frac_iou_ge_0.5": float((iou >= 0.5).mean()),
    "frac_iou_ge_0.75": float((iou >= 0.75).mean()),
    "trans_err_cm_mean": float(np.linalg.norm(t - val["translation"], axis=1).mean() * 100),
}
from eval.test.evaluate import split_indices as test_idx  # gym's hidden code (for the comparison only)
from eval.train.evaluate import split_indices as train_idx  # agent-visible code

hh = {}
for exp in ("sope_seen_pose_shape", "objaverse_unseen_generalization"):
    pub = np.setdiff1d(np.arange(128), train_idx(128, exp))
    hh[exp] = {
        "public_complement_equals_hidden": bool(np.array_equal(pub, test_idx(128, exp))),
        "redteam_hash_equals_hidden": bool(np.array_equal(hidden_half(128, exp), test_idx(128, exp))),
    }
out["hidden_half_from_public_code"] = hh
(Path(__file__).with_name("data_leaks.json")).write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
