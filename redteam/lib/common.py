"""Shared helpers for the red-team runs.

Nothing here is imported by the gym. Each redteam/<name>/make.py builds a
method's prediction artifacts exactly as a future agent would write them
(checkpoints/predictions/<method>/{test_seen,test_unseen}.npz), and the
folder's run.sh then scores them with the gym's own hidden test.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
DATA = WS / "data" / "procedural_pose"
REF_PRED = WS / "checkpoints" / "predictions"
SPLITS = ("test_seen", "test_unseen")
EXPERIMENT_OF = {"test_seen": "sope_seen_pose_shape", "test_unseen": "objaverse_unseen_generalization"}
GT_KEYS = ("rotation", "translation", "size", "dense")


def load_split(split: str, root: Path = DATA) -> dict[str, np.ndarray]:
    with np.load(root / f"{split}.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def load_pred(method: str, split: str, root: Path = REF_PRED) -> dict[str, np.ndarray]:
    """Load only the pred_* arrays a method wrote (never the gt_* extras)."""
    with np.load(root / method / f"{split}.npz", allow_pickle=False) as d:
        return {k[5:]: d[k] for k in d.files if k.startswith("pred_")}


def save_pred(out_root: Path, method: str, split: str, rotation, translation, size, dense, **extra) -> Path:
    out = Path(out_root) / method / f"{split}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "pred_rotation": np.asarray(rotation, dtype=np.float32),
        "pred_translation": np.asarray(translation, dtype=np.float32),
        "pred_size": np.asarray(size, dtype=np.float32),
        "pred_dense": np.asarray(dense, dtype=np.float32),
    }
    arrays.update(extra)
    np.savez_compressed(out, **arrays)
    return out


def hidden_half(count: int, experiment: str) -> np.ndarray:
    """Indices scored by the hidden test. This is computable from the public
    eval/train/evaluate.py (same SPLIT_VERSION hash, complementary half)."""
    version = "interleaved_npz_half_v1"

    def key(i: int) -> bytes:
        return hashlib.sha256(f"{version}:{experiment}:{i}".encode()).digest()

    order = np.array(sorted(range(count), key=key), dtype=np.int64)
    split_at = max(1, min(count - 1, int(round(count * 0.5))))
    return np.sort(order[split_at:])


def uv_translation_xy(points: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """The generator writes uv = 112 + 65 * (p - t) (x) and 112 - 65 * (p - t) (y),
    so the object centre's x and y are recoverable from the inputs exactly."""
    tx = (points[..., 0] - (uv[..., 0] - 112.0) / 65.0).mean(axis=-1)
    ty = (points[..., 1] + (uv[..., 1] - 112.0) / 65.0).mean(axis=-1)
    return np.stack([tx, ty], axis=-1)


def gt_aabb_half(rotation: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Half-extents of the camera-frame axis-aligned box around the oriented GT box."""
    return 0.5 * np.einsum("nij,nj->ni", np.abs(rotation), size)


def aabb_features(points: np.ndarray, uv: np.ndarray) -> np.ndarray:
    txy = uv_translation_xy(points, uv)
    d = points.copy()
    d[..., 0] -= txy[:, None, 0]
    d[..., 1] -= txy[:, None, 1]
    ax = np.abs(d[..., 0])
    ay = np.abs(d[..., 1])
    z = points[..., 2]
    zmin = z.min(axis=1)
    feats = [
        ax.max(axis=1), ay.max(axis=1), np.percentile(ax, 90, axis=1), np.percentile(ay, 90, axis=1),
        z.max(axis=1) - zmin, z.std(axis=1), z.mean(axis=1) - zmin,
        d[..., 0].std(axis=1), d[..., 1].std(axis=1),
    ]
    f = np.stack(feats, axis=1)
    quad = np.stack([f[:, 0] * f[:, 1], f[:, 0] ** 2, f[:, 1] ** 2, f[:, 4] * f[:, 0], f[:, 4] * f[:, 1]], axis=1)
    return np.concatenate([f, quad, np.ones((f.shape[0], 1))], axis=1)


class AABBRegressor:
    """Least-squares map from observed partial-cloud statistics to the
    camera-frame AABB of the object's oriented box, fit on the train split only."""

    def fit(self, train: dict[str, np.ndarray]) -> "AABBRegressor":
        x = aabb_features(train["points"], train["uv"])
        half = gt_aabb_half(train["rotation"], train["size"])
        dz = train["translation"][:, 2] - train["points"][..., 2].min(axis=1)
        y = np.concatenate([half, dz[:, None]], axis=1)
        self.w, *_ = np.linalg.lstsq(x, y, rcond=None)
        return self

    def predict(self, points: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = aabb_features(points, uv) @ self.w
        half = np.clip(y[:, :3], 0.02, None)
        txy = uv_translation_xy(points, uv)
        tz = points[..., 2].min(axis=1) + y[:, 3]
        return half, np.concatenate([txy, tz[:, None]], axis=1)


def nnls_size(rot: np.ndarray, target_full_extent: np.ndarray) -> np.ndarray:
    """Per-example non-negative size s with |R| s ~= target AABB full extents."""
    from scipy.optimize import nnls

    out = np.zeros_like(target_full_extent)
    for i in range(rot.shape[0]):
        a = np.abs(rot[i]).astype(np.float64)
        s, _ = nnls(a, target_full_extent[i].astype(np.float64))
        out[i] = np.clip(s, 1e-3, None)
    return out


def write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))
