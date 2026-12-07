"""Combine the predictions of several independently trained runs (test-time ensemble).

Per example: the rotation of the medoid run (smallest summed geodesic distance to the other
runs) and its size and shape, with the translation averaged over runs and the shape shifted
accordingly.

    python -m method.ensemble --inputs dirA,dirB,dirC --pred-dir checkpoints/variants/ensemble3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def geodesic(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    tr = np.einsum("nij,nij->n", Ra, Rb)
    return np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))


def combine(arts: list[dict]) -> dict:
    R = np.stack([a["pred_rotation"] for a in arts]).astype(np.float64)
    t = np.stack([a["pred_translation"] for a in arts]).astype(np.float64)
    s = np.stack([a["pred_size"] for a in arts])
    d = np.stack([a["pred_dense"] for a in arts])
    k, n = R.shape[:2]
    cost = np.zeros((k, n))
    for i in range(k):
        for j in range(k):
            if i != j:
                cost[i] += geodesic(R[i], R[j])
    m = cost.argmin(axis=0)
    idx = np.arange(n)
    t_mean = t.mean(axis=0)
    shift = t_mean - t[m, idx]
    return {"pred_rotation": R[m, idx].astype(np.float32), "pred_translation": t_mean.astype(np.float32),
            "pred_size": s[m, idx].astype(np.float32),
            "pred_dense": (d[m, idx] + shift[:, None, :]).astype(np.float32),
            "example_id": arts[0]["example_id"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--splits", default="val_seen,val_unseen,test_seen,test_unseen")
    args = ap.parse_args()
    dirs = [Path(p) for p in args.inputs.split(",")]
    for split in args.splits.split(","):
        arts = []
        for d in dirs:
            with np.load(d / f"{split}.npz") as z:
                arts.append({k: z[k] for k in z.files})
        out = Path(args.pred_dir) / f"{split}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **combine(arts))
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
