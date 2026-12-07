"""Generate the public splits of the procedural RGB-D pose/size/shape benchmark.

    python -m data.generate --out data/downloads/pose_v2

Splits (fixed seeds, fully reproducible):
  train       24000 examples of the 13 training families
  val_seen     1000 examples of the training families (new instances/views)
  val_unseen   1000 examples of 3 families never used for training
The hidden test splits are not produced here.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .render import N_DENSE, N_DENSE_EVAL, RES, render_example
from .shapes import DEV_UNSEEN_FAMILIES, SEEN_FAMILIES

SPLITS = {
    "train": (SEEN_FAMILIES, 1001, False),
    "val_seen": (SEEN_FAMILIES, 2002, True),
    "val_unseen": (DEV_UNSEEN_FAMILIES, 3003, True),
}
ARRAY_KEYS = ("rgb", "depth", "mask", "K", "rotation", "translation", "size", "sym_kind", "sym_n", "dense",
              "material_dropout")


def _one(job):
    split, i, seed, with_eval = job
    families = SPLITS[split][0]
    rng = np.random.default_rng([seed, i])
    fam = families[int(rng.integers(len(families)))]
    params = fam.sample_params(rng)
    ex = render_example(fam, params, rng, RES, N_DENSE, N_DENSE_EVAL if with_eval else 0)
    keep = {k: ex[k] for k in ARRAY_KEYS}
    keep["family"] = ex["family"]
    if with_eval:
        keep["dense_eval"] = ex["dense_eval"]
    return keep


def generate_split(split: str, count: int, out_dir: Path, workers: int) -> Path:
    families, seed, with_eval = SPLITS[split]
    jobs = [(split, i, seed, with_eval) for i in range(count)]
    t0 = time.time()
    if workers > 1:
        with Pool(workers) as pool:
            rows = pool.map(_one, jobs, chunksize=16)
    else:
        rows = [_one(j) for j in jobs]
    arrays = {k: np.stack([r[k] for r in rows]) for k in ARRAY_KEYS}
    if with_eval:
        arrays["dense_eval"] = np.stack([r["dense_eval"] for r in rows])
    arrays["family"] = np.array([r["family"] for r in rows])
    arrays["example_id"] = np.arange(count, dtype=np.int64)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{split}.npz"
    tmp = out_dir / f"{split}.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    fams, cnt = np.unique(arrays["family"], return_counts=True)
    print(json.dumps({"split": split, "count": count, "seconds": round(time.time() - t0, 1),
                      "families": dict(zip(fams.tolist(), cnt.tolist())),
                      "valid_depth_px_mean": float(((arrays["depth"] > 0).sum(axis=(1, 2))).mean()),
                      "mask_px_mean": float(arrays["mask"].sum(axis=(1, 2)).mean())}), flush=True)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/downloads/pose_v2")
    ap.add_argument("--train", type=int, default=24000)
    ap.add_argument("--val", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--splits", default="train,val_seen,val_unseen")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    counts = {"train": args.train, "val_seen": args.val, "val_unseen": args.val}
    for split in args.splits.split(","):
        path = out / f"{split}.npz"
        if path.exists() and not args.force:
            with np.load(path) as d:
                if d["example_id"].shape[0] == counts[split]:
                    print(f"{path} exists, skipping", flush=True)
                    continue
        generate_split(split, counts[split], out, args.workers)
    meta = {"res": RES, "n_dense": N_DENSE, "n_dense_eval": N_DENSE_EVAL, "train": args.train, "val": args.val,
            "seen_families": [f.name for f in SEEN_FAMILIES],
            "dev_unseen_families": [f.name for f in DEV_UNSEEN_FAMILIES]}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
