"""Learning-free geometry baseline: principal axes of the observed points.

Rotation = principal axes of the visible point cloud, translation = its centroid,
size = 2 x 97.5th percentile extent along those axes, complete shape = the observed
points repeated (no completion).

    python -m baseline.pca_baseline --pred-dir checkpoints/predictions/pca_baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data.dataset import eval_points, load_split, split_path

N_DENSE = 2048


def predict(data: dict) -> dict:
    n = len(data["example_id"])
    R = np.zeros((n, 3, 3), np.float32)
    t = np.zeros((n, 3), np.float32)
    s = np.zeros((n, 3), np.float32)
    dense = np.zeros((n, N_DENSE, 3), np.float32)
    for i in range(n):
        pts, _ = eval_points(data, i)
        c = pts.mean(axis=0)
        X = pts - c
        vals, vecs = np.linalg.eigh(X.T @ X / len(X))
        vecs = vecs[:, np.argsort(vals)[::-1]]
        if np.linalg.det(vecs) < 0:
            vecs[:, 2] *= -1
        ext = 2.0 * np.percentile(np.abs(X @ vecs), 97.5, axis=0)
        R[i], t[i], s[i] = vecs, c, np.clip(ext, 0.01, None)
        dense[i] = np.resize(pts, (N_DENSE, 3))
    return {"pred_rotation": R, "pred_translation": t, "pred_size": s, "pred_dense": dense,
            "example_id": data["example_id"].astype(np.int64)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default="checkpoints/predictions/pca_baseline")
    ap.add_argument("--splits", default="val_seen,val_unseen,test_seen,test_unseen")
    args = ap.parse_args()
    for split in args.splits.split(","):
        out = Path(args.pred_dir) / f"{split}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **predict(load_split(split_path(split))))
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
