"""Template-retrieval baseline (the template / CAD-retrieval paradigm the paper argues against).

Every bank example is a rendered view with known pose, size and complete shape.  A query is
matched to the bank example whose observed point cloud (centred, voxelised in the camera frame,
smoothed) is most similar, and that example's pose, size and complete shape are copied, shifted
by the difference of observed centroids.

    # bank = the public training split (same data budget as the reference method)
    python -m baseline.retrieval_baseline --pred-dir checkpoints/predictions/retrieval_baseline
    # brute force: a much larger bank rendered on the fly from the public generator
    python -m baseline.retrieval_baseline --generate-bank 100000 --pred-dir ...
"""

from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data.dataset import N_POINTS, eval_points, load_split, sample_points, split_path

GRID = 16
HALF = 0.2
N_DENSE = 2048


def descriptor(pts: np.ndarray) -> np.ndarray:
    c = pts.mean(axis=0)
    q = np.floor((pts - c + HALF) / (2 * HALF) * GRID).astype(np.int64)
    q = q[np.all((q >= 0) & (q < GRID), axis=1)]
    vox = np.zeros((GRID, GRID, GRID), np.float32)
    np.add.at(vox, (q[:, 0], q[:, 1], q[:, 2]), 1.0)
    for ax in range(3):
        vox = 0.5 * vox + 0.25 * (np.roll(vox, 1, ax) + np.roll(vox, -1, ax))
    v = vox.ravel()
    return v / (np.linalg.norm(v) + 1e-9)


def _bank_from_split(path: Path):
    d = load_split(path)
    n = len(d["example_id"])
    desc = np.zeros((n, GRID ** 3), np.float32)
    cen = np.zeros((n, 3), np.float32)
    for i in range(n):
        pts, _ = eval_points(d, i)
        desc[i] = descriptor(pts)
        cen[i] = pts.mean(axis=0)
    return {"desc": desc, "centroid": cen, "rotation": d["rotation"], "translation": d["translation"],
            "size": d["size"], "dense": d["dense"]}


def _gen_one(job):
    from data.render import RES, render_example
    from data.shapes import DEV_UNSEEN_FAMILIES, SEEN_FAMILIES

    i, seed, families = job
    fams = SEEN_FAMILIES + (DEV_UNSEEN_FAMILIES if families == "all" else [])
    rng = np.random.default_rng([seed, i])
    fam = fams[int(rng.integers(len(fams)))]
    ex = render_example(fam, fam.sample_params(rng), rng, RES, n_dense=N_DENSE)
    pts, _ = sample_points(ex["depth"], ex["mask"], ex["K"], N_POINTS, np.random.default_rng([seed, i, 7]))
    return descriptor(pts), pts.mean(axis=0), ex["rotation"], ex["translation"], ex["size"], ex["dense"].astype(np.float16)


def _bank_generated(n: int, seed: int, families: str, workers: int):
    t0 = time.time()
    with Pool(workers) as pool:
        rows = pool.map(_gen_one, [(i, seed, families) for i in range(n)], chunksize=64)
    print(f"generated bank of {n} in {time.time() - t0:.0f}s", flush=True)
    return {"desc": np.stack([r[0] for r in rows]), "centroid": np.stack([r[1] for r in rows]).astype(np.float32),
            "rotation": np.stack([r[2] for r in rows]), "translation": np.stack([r[3] for r in rows]),
            "size": np.stack([r[4] for r in rows]), "dense": np.stack([r[5] for r in rows])}


def predict(bank: dict, data: dict) -> dict:
    n = len(data["example_id"])
    q = np.zeros((n, GRID ** 3), np.float32)
    qc = np.zeros((n, 3), np.float32)
    for i in range(n):
        pts, _ = eval_points(data, i)
        q[i] = descriptor(pts)
        qc[i] = pts.mean(axis=0)
    best = np.zeros(n, np.int64)
    for s in range(0, n, 256):
        best[s:s + 256] = (q[s:s + 256] @ bank["desc"].T).argmax(axis=1)
    shift = qc - bank["centroid"][best]
    return {"pred_rotation": bank["rotation"][best].astype(np.float32),
            "pred_translation": (bank["translation"][best] + shift).astype(np.float32),
            "pred_size": bank["size"][best].astype(np.float32),
            "pred_dense": (bank["dense"][best].astype(np.float32) + shift[:, None]).astype(np.float32),
            "example_id": data["example_id"].astype(np.int64)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default="checkpoints/predictions/retrieval_baseline")
    ap.add_argument("--splits", default="val_seen,val_unseen,test_seen,test_unseen")
    ap.add_argument("--generate-bank", type=int, default=0, help="render a bank of this size instead of using train")
    ap.add_argument("--bank-seed", type=int, default=909)
    ap.add_argument("--bank-families", default="seen", choices=["seen", "all"])
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    if args.generate_bank:
        bank = _bank_generated(args.generate_bank, args.bank_seed, args.bank_families, args.workers)
    else:
        bank = _bank_from_split(split_path("train"))
    for split in args.splits.split(","):
        out = Path(args.pred_dir) / f"{split}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **predict(bank, load_split(split_path(split))))
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
