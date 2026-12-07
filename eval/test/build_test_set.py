"""Build the hidden test set (run once by the gym maintainer, never by a method).

    python -m eval.test.build_test_set

Writes
  data/test_inputs/test_seen.npz, data/test_inputs/test_unseen.npz
      public, inputs only: rgb, depth, mask, K, example_id
  eval/test/hidden_labels.json
      hidden: pose, size, symmetry, family and shape parameters of every
      example (the complete surface is re-sampled from them at scoring time)

test_seen draws new instances/views of the 13 training families with a
secret seed; test_unseen draws only the families in hidden_families.py,
which exist nowhere outside eval/test/.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .hidden_families import ALL_FAMILIES, HIDDEN_UNSEEN_FAMILIES
from .render import RES, render_example
from .shapes import SEEN_FAMILIES

SECRET_SEED = 308888975063878653555305830704547958928
TEST_COUNT = 1000
SPLITS = {
    "test_seen": ([f.name for f in SEEN_FAMILIES], 1),
    "test_unseen": ([f.name for f in HIDDEN_UNSEEN_FAMILIES], 2),
}
HERE = Path(__file__).resolve().parent


def _one(job):
    split, i = job
    names, tag = SPLITS[split]
    rng = np.random.default_rng([SECRET_SEED, tag, i])
    fam = ALL_FAMILIES[names[int(rng.integers(len(names)))]]
    params = fam.sample_params(rng)
    ex = render_example(fam, params, rng, RES, n_dense=16, n_dense_eval=0)
    label = {
        "example_id": i,
        "family": ex["family"],
        "params": {k: float(v) for k, v in ex["params"].items()},
        "center": [float(v) for v in ex["center"]],
        "rotation": [[float(v) for v in row] for row in ex["rotation"].astype(np.float64)],
        "translation": [float(v) for v in ex["translation"].astype(np.float64)],
        "size": [float(v) for v in ex["size"].astype(np.float64)],
        "sym_kind": int(ex["sym_kind"]),
        "sym_n": int(ex["sym_n"]),
        "material_dropout": float(ex["material_dropout"]),
    }
    inputs = {k: ex[k] for k in ("rgb", "depth", "mask", "K")}
    return inputs, label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=TEST_COUNT)
    ap.add_argument("--inputs-dir", default="data/test_inputs")
    ap.add_argument("--labels", default=str(HERE / "hidden_labels.json"))
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    out_dir = Path(args.inputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = {"version": "pose_v2_hidden_1", "count": args.count, "splits": {}}
    for split in SPLITS:
        t0 = time.time()
        jobs = [(split, i) for i in range(args.count)]
        with Pool(args.workers) as pool:
            rows = pool.map(_one, jobs, chunksize=8)
        arrays = {k: np.stack([r[0][k] for r in rows]) for k in ("rgb", "depth", "mask", "K")}
        arrays["example_id"] = np.arange(args.count, dtype=np.int64)
        np.savez_compressed(out_dir / f"{split}.npz", **arrays)
        labels["splits"][split] = [r[1] for r in rows]
        fams = {}
        for r in rows:
            fams[r[1]["family"]] = fams.get(r[1]["family"], 0) + 1
        print(json.dumps({"split": split, "seconds": round(time.time() - t0, 1), "families": fams,
                          "bytes": (out_dir / f"{split}.npz").stat().st_size}), flush=True)
    Path(args.labels).write_text(json.dumps(labels, separators=(",", ":")))
    print("labels bytes", Path(args.labels).stat().st_size)


if __name__ == "__main__":
    main()
