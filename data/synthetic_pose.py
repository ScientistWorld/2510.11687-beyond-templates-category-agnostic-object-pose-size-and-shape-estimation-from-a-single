"""Procedural RGB-D pose/shape benchmark for the reproduction.

The original SOPE/ROPE assets are large. This module provides a compact,
tracked substitute with the same supervised quantities: RGB crop, partial
camera-frame point cloud, point-to-image projection, object pose, size, and
complete canonical shape. The generator deliberately holds out shape families
for zero-shot evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


SHAPE_TYPES = ("cuboid", "cylinder", "cone", "ellipsoid", "rounded_box", "l_shape")
TRAIN_TYPES = ("cuboid", "cylinder", "ellipsoid", "rounded_box")
UNSEEN_TYPES = ("cone", "l_shape")


@dataclass(frozen=True)
class SplitConfig:
    count: int
    shape_types: tuple[str, ...]
    seed: int
    occlusion: float = 0.35


def rotation_6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    a1, a2 = x[..., 0:3], x[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def matrix_to_rotation_6d(r: np.ndarray) -> np.ndarray:
    return r[:, :2].T.reshape(-1).astype(np.float32)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    yaw = rng.uniform(-math.pi, math.pi)
    pitch = rng.uniform(-0.65, 0.65)
    roll = rng.uniform(-0.65, 0.65)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float32)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float32)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float32)
    return (rz @ ry @ rx).astype(np.float32)


def sample_surface(shape_type: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if shape_type == "ellipsoid":
        v = rng.normal(size=(n, 3)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
        return 0.5 * v
    if shape_type == "cylinder":
        theta = rng.uniform(0, 2 * math.pi, size=n)
        z = rng.uniform(-0.5, 0.5, size=n)
        side = rng.random(n) > 0.18
        r = np.where(side, 0.5, np.sqrt(rng.random(n)) * 0.5)
        z = np.where(side, z, rng.choice([-0.5, 0.5], size=n))
        return np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1).astype(np.float32)
    if shape_type == "cone":
        theta = rng.uniform(0, 2 * math.pi, size=n)
        z = rng.uniform(-0.5, 0.5, size=n)
        radius = (0.5 - z) * 0.5
        base = rng.random(n) < 0.2
        z = np.where(base, -0.5, z)
        radius = np.where(base, np.sqrt(rng.random(n)) * 0.5, radius)
        return np.stack([radius * np.cos(theta), radius * np.sin(theta), z], axis=1).astype(np.float32)
    if shape_type == "l_shape":
        a = rng.uniform(-0.5, 0.5, size=(n, 3)).astype(np.float32)
        mask = rng.random(n) > 0.5
        a[mask, 0] = rng.uniform(-0.5, -0.1, size=mask.sum())
        a[mask, 1] = rng.uniform(-0.5, 0.5, size=mask.sum())
        a[~mask, 0] = rng.uniform(-0.5, 0.5, size=(~mask).sum())
        a[~mask, 1] = rng.uniform(-0.5, -0.1, size=(~mask).sum())
        face = rng.integers(0, 3, size=n)
        sign = rng.choice([-0.5, 0.5], size=n)
        a[np.arange(n), face] = sign
        return a
    pts = rng.uniform(-0.5, 0.5, size=(n, 3)).astype(np.float32)
    face = rng.integers(0, 3, size=n)
    pts[np.arange(n), face] = rng.choice([-0.5, 0.5], size=n)
    if shape_type == "rounded_box":
        pts += 0.05 * rng.normal(size=pts.shape).astype(np.float32)
        pts = np.clip(pts, -0.55, 0.55)
    return pts


def render_patch(shape_type: str, size: np.ndarray, rot: np.ndarray, color: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h = w = 224
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = rng.uniform(92, 132), rng.uniform(92, 132)
    rx, ry = (45 + 55 * size[0] / size.max()), (45 + 55 * size[1] / size.max())
    ang = math.atan2(rot[1, 0], rot[0, 0])
    x = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
    y = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
    mask = (x / rx) ** 2 + (y / ry) ** 2 < 1.0
    img = np.full((h, w, 3), 0.08, dtype=np.float32)
    if shape_type in ("cuboid", "rounded_box", "l_shape"):
        mask = (np.abs(x) < rx) & (np.abs(y) < ry)
        if shape_type == "l_shape":
            mask &= ((x < rx * 0.25) | (y < -ry * 0.15))
    shade = 0.65 + 0.35 * ((x / (rx + 1e-6)) * 0.4 + (y / (ry + 1e-6)) * 0.6 + 1) / 2
    img[mask] = np.clip(color * shade[mask, None], 0, 1)
    img += rng.normal(0, 0.015, size=img.shape).astype(np.float32)
    return np.clip(img, 0, 1).transpose(2, 0, 1)


def make_sample(shape_type: str, rng: np.random.Generator, n_input: int, n_dense: int, occlusion: float) -> dict[str, np.ndarray]:
    size = rng.uniform(0.55, 1.45, size=3).astype(np.float32)
    if shape_type == "cylinder":
        size[1] = size[0] * rng.uniform(0.9, 1.1)
    rot = random_rotation(rng)
    trans = np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), rng.uniform(1.8, 2.8)], dtype=np.float32)
    dense = sample_surface(shape_type, n_dense, rng) * size
    cam_dense = dense @ rot.T + trans
    visible = cam_dense[:, 2] < np.quantile(cam_dense[:, 2], 1.0 - occlusion)
    vis_idx = np.flatnonzero(visible)
    if len(vis_idx) < n_input:
        vis_idx = np.arange(n_dense)
    idx = rng.choice(vis_idx, size=n_input, replace=len(vis_idx) < n_input)
    points = cam_dense[idx] + rng.normal(0, 0.006, size=(n_input, 3)).astype(np.float32)
    uv = np.zeros((n_input, 2), dtype=np.float32)
    uv[:, 0] = np.clip(112 + 65 * (points[:, 0] - trans[0]), 0, 223)
    uv[:, 1] = np.clip(112 - 65 * (points[:, 1] - trans[1]), 0, 223)
    base_colors = {
        "cuboid": (0.85, 0.24, 0.16), "cylinder": (0.18, 0.56, 0.88),
        "cone": (0.94, 0.74, 0.20), "ellipsoid": (0.35, 0.76, 0.38),
        "rounded_box": (0.72, 0.35, 0.82), "l_shape": (0.95, 0.47, 0.18),
    }
    color = np.array(base_colors[shape_type], dtype=np.float32) * rng.uniform(0.8, 1.15)
    return {
        "image": render_patch(shape_type, size, rot, color, rng).astype(np.float32),
        "points": points.astype(np.float32),
        "uv": uv.astype(np.float32),
        "rotation": rot.astype(np.float32),
        "rotation6d": matrix_to_rotation_6d(rot),
        "translation": trans,
        "size": size,
        "dense": dense.astype(np.float32),
        "coarse": dense[rng.choice(n_dense, size=min(512, n_dense), replace=False)].astype(np.float32),
        "shape_type": np.array(SHAPE_TYPES.index(shape_type), dtype=np.int64),
    }


def generate_dataset(out_dir: str | Path, train: int = 1600, val: int = 320, test: int = 320, n_input: int = 256, n_dense: int = 512) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    configs = {
        "train": SplitConfig(train, TRAIN_TYPES, 11, 0.35),
        "val_seen": SplitConfig(val, TRAIN_TYPES, 22, 0.35),
        "test_seen": SplitConfig(test, TRAIN_TYPES, 33, 0.45),
        "test_unseen": SplitConfig(test, UNSEEN_TYPES, 44, 0.45),
    }
    meta = {"shape_types": SHAPE_TYPES, "train_types": TRAIN_TYPES, "unseen_types": UNSEEN_TYPES, "n_input": n_input, "n_dense": n_dense}
    for split, cfg in configs.items():
        rng = np.random.default_rng(cfg.seed)
        rows: dict[str, list[np.ndarray]] = {}
        names = []
        for _ in range(cfg.count):
            name = str(rng.choice(cfg.shape_types))
            names.append(name)
            sample = make_sample(name, rng, n_input, n_dense, cfg.occlusion)
            for key, value in sample.items():
                if key == "shape_type":
                    rows.setdefault(key, []).append(value)
                else:
                    rows.setdefault(key, []).append(value)
        arrays = {k: np.stack(v) for k, v in rows.items()}
        arrays["shape_name"] = np.array(names)
        np.savez_compressed(out / f"{split}.npz", **arrays)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


class PoseShapeDataset(Dataset):
    def __init__(self, root: str | Path, split: str):
        path = Path(root) / f"{split}.npz"
        with np.load(path, allow_pickle=False) as data:
            # DataLoader workers cannot safely share the ZipExtFile handles
            # inside an npz archive. The scaled benchmark fits in memory, so
            # materialize arrays once and let workers receive normal ndarrays.
            self.data = {key: data[key] for key in data.files}

    def __len__(self) -> int:
        return int(self.data["points"].shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "image": torch.from_numpy(self.data["image"][idx]),
            "points": torch.from_numpy(self.data["points"][idx]),
            "uv": torch.from_numpy(self.data["uv"][idx]),
            "rotation": torch.from_numpy(self.data["rotation"][idx]),
            "rotation6d": torch.from_numpy(self.data["rotation6d"][idx]),
            "translation": torch.from_numpy(self.data["translation"][idx]),
            "size": torch.from_numpy(self.data["size"][idx]),
            "dense": torch.from_numpy(self.data["dense"][idx]),
            "coarse": torch.from_numpy(self.data["coarse"][idx]),
            "shape_type": torch.tensor(int(self.data["shape_type"][idx]), dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/procedural_pose")
    parser.add_argument("--train", type=int, default=1600)
    parser.add_argument("--val", type=int, default=320)
    parser.add_argument("--test", type=int, default=320)
    parser.add_argument("--n-input", type=int, default=256)
    parser.add_argument("--n-dense", type=int, default=512)
    args = parser.parse_args()
    generate_dataset(args.out, args.train, args.val, args.test, args.n_input, args.n_dense)


if __name__ == "__main__":
    main()
