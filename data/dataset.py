"""Loading helpers shared by every method (and the baselines).

The benchmark stores raw RGB-D crops.  `sample_points` turns a crop into the
standard point-cloud input: back-projected pixels of the visible object that
have a depth reading, subsampled to a fixed count, plus their pixel
coordinates (uv) in the crop.  Evaluation splits use a fixed per-example
seed so every method sees the same points.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

N_POINTS = 1024
EVAL_POINT_SEED = 20251013

PUBLIC_DIR = Path("data/downloads/pose_v2")
TEST_INPUT_DIR = Path("data/test_inputs")


def split_path(split: str) -> Path:
    if split.startswith("test_"):
        return TEST_INPUT_DIR / f"{split}.npz"
    return PUBLIC_DIR / f"{split}.npz"


def load_split(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def sample_points(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, n: int, rng: np.random.Generator):
    """Return camera-frame points (n,3) [m] and their crop pixel coordinates uv (n,2)."""
    res = depth.shape[0]
    valid = np.flatnonzero((mask & (depth > 0)).ravel())
    if len(valid) == 0:
        valid = np.flatnonzero(mask.ravel())
        if len(valid) == 0:
            valid = np.array([res * res // 2 + res // 2])
    if len(valid) >= n:
        sel = rng.choice(valid, size=n, replace=False)
    else:
        sel = np.concatenate([valid, rng.choice(valid, size=n - len(valid), replace=True)])
    iy, ix = np.divmod(sel, res)
    z = depth.ravel()[sel].astype(np.float64) / 1000.0
    if (z <= 0).any():
        z = np.where(z > 0, z, np.median(z[z > 0]) if (z > 0).any() else 0.7)
    fx, fy, cx, cy = (float(v) for v in K)
    u = ix + 0.5
    v = iy + 0.5
    pts = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
    return pts.astype(np.float32), np.stack([u, v], axis=1).astype(np.float32)


def eval_points(data: dict[str, np.ndarray], i: int, n: int = N_POINTS):
    rng = np.random.default_rng([EVAL_POINT_SEED, int(data["example_id"][i])])
    return sample_points(data["depth"][i], data["mask"][i], data["K"][i], n, rng)


try:  # torch is optional for the numpy-only baselines
    import torch
    from torch.utils.data import Dataset

    class PoseShapeDataset(Dataset):
        """Torch dataset over one split file (labels are optional)."""

        def __init__(self, path: str | Path, train: bool = False, n_points: int = N_POINTS, seed: int = 0,
                     limit: int | None = None):
            self.data = load_split(path)
            if limit is not None:
                self.data = {k: (v[:limit] if v.ndim > 0 else v) for k, v in self.data.items()}
            self.train = train
            self.n_points = n_points
            self.seed = seed
            self.epoch = 0
            self.has_labels = "rotation" in self.data

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def __len__(self) -> int:
            return int(self.data["depth"].shape[0])

        def __getitem__(self, i: int):
            d = self.data
            if self.train:
                rng = np.random.default_rng([self.seed, self.epoch, i])
                pts, uv = sample_points(d["depth"][i], d["mask"][i], d["K"][i], self.n_points, rng)
            else:
                pts, uv = eval_points(d, i, self.n_points)
            item = {
                "image": torch.from_numpy(np.ascontiguousarray(d["rgb"][i])),
                "points": torch.from_numpy(pts),
                "uv": torch.from_numpy(uv),
                "index": torch.tensor(i, dtype=torch.long),
            }
            if self.has_labels:
                item.update({
                    "rotation": torch.from_numpy(d["rotation"][i].astype(np.float32)),
                    "translation": torch.from_numpy(d["translation"][i].astype(np.float32)),
                    "size": torch.from_numpy(d["size"][i].astype(np.float32)),
                    "sym_kind": torch.tensor(int(d["sym_kind"][i]), dtype=torch.long),
                    "sym_n": torch.tensor(int(d["sym_n"][i]), dtype=torch.long),
                    "dense": torch.from_numpy(d["dense"][i].astype(np.float32)),
                })
            return item
except ImportError:  # pragma: no cover
    PoseShapeDataset = None
