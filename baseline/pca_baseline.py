from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def orthogonalize(r: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(r)
    out = u @ vt
    if np.linalg.det(out) < 0:
        out[:, -1] *= -1
    return out.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/procedural_pose")
    parser.add_argument("--split", default="test_seen")
    parser.add_argument("--out", default="checkpoints/predictions/pca_baseline/test_seen.npz")
    args = parser.parse_args()
    data = np.load(Path(args.data) / f"{args.split}.npz", allow_pickle=False)
    points = data["points"].astype(np.float32)
    rotations, translations, sizes, dense = [], [], [], []
    canonical_template = np.concatenate([np.eye(3), -np.eye(3)], axis=0).astype(np.float32) * 0.5
    for pts in points:
        trans = pts.mean(axis=0)
        centered = pts - trans
        cov = centered.T @ centered / max(len(centered), 1)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        vecs = orthogonalize(vecs[:, order])
        extent = np.percentile(np.abs(centered @ vecs), 95, axis=0) * 2.0
        rotations.append(vecs)
        translations.append(trans)
        sizes.append(np.clip(extent, 0.05, None))
        tiled = np.resize(canonical_template, data["dense"].shape[1] * 3).reshape(data["dense"].shape[1], 3)
        dense.append(tiled * extent)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        pred_rotation=np.stack(rotations),
        pred_translation=np.stack(translations),
        pred_size=np.stack(sizes),
        pred_dense=np.stack(dense).astype(np.float32),
        gt_rotation=data["rotation"],
        gt_translation=data["translation"],
        gt_size=data["size"],
        gt_dense=data["dense"],
        gt_points=data["points"],
        split=np.array(args.split),
    )
    out.with_suffix(".json").write_text(json.dumps({"split": args.split, "count": int(points.shape[0])}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
