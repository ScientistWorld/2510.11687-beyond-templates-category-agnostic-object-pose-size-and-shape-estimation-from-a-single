"""Hidden-test scorer for the RGB-D pose / size / shape benchmark.

    python -m eval.test.evaluate            # scores every method directory on disk

For every directory  checkpoints/predictions/<method>/  it reads
  test_seen.npz    -> experiment sope_seen_pose_shape
  test_unseen.npz  -> experiment objaverse_unseen_generalization
with arrays (N = number of examples in data/test_inputs/<split>.npz, same order)
  pred_rotation    (N,3,3)    camera-from-object rotation (proper rotation matrix)
  pred_translation (N,3)      camera-frame centre of the predicted 3D box [m]
  pred_size        (N,3)      box extents along the predicted object axes [m]
  pred_dense       (N,2048,3) camera-frame points on the predicted complete surface [m]
  example_id       (N,)       optional; if present it must match the inputs
Labels come only from eval/test/hidden_labels.json; nothing the method wrote
besides these arrays is read.  A missing, unreadable or malformed artifact,
or any impossible value (non-finite numbers, a matrix that is not a proper
rotation, a non-positive size), scores that experiment with the worst value
of every metric.  The score file is deleted before scoring and written once
at the end.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from .hidden_families import ALL_FAMILIES
from .shapes import sample_surface

HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE / "hidden_labels.json"

N_DENSE_PRED = 2048
N_DENSE_GT = 8192
GT_SEED = 77031
TRANS_CAP_CM = 100.0
CHAMFER_CAP_MM = 500.0
ORTHO_TOL = 1e-2

SEEN_METRICS = ("auc_iou25", "auc_iou50", "auc_iou75", "vus_5deg_2cm", "vus_10deg_5cm", "mean_rot_deg",
                "mean_trans_cm", "chamfer_l1_x1e3")
UNSEEN_METRICS = ("auc_iou25", "auc_iou50", "auc_iou75", "mean_trans_cm", "chamfer_l1_x1e3")
EXPERIMENTS = {
    "sope_seen_pose_shape": ("test_seen", 1, SEEN_METRICS),
    "objaverse_unseen_generalization": ("test_unseen", 2, UNSEEN_METRICS),
}
WORST = {"auc_iou25": 0.0, "auc_iou50": 0.0, "auc_iou75": 0.0, "vus_5deg_2cm": 0.0, "vus_10deg_5cm": 0.0,
         "mean_rot_deg": 180.0, "mean_trans_cm": TRANS_CAP_CM, "chamfer_l1_x1e3": CHAMFER_CAP_MM}
SYM_NONE, SYM_CN, SYM_CN_FLIP, SYM_CYL, SYM_CYL_FLIP = 0, 1, 2, 3, 4


# ----------------------------------------------------------------------------- rotations

def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


_RX_PI = np.diag([1.0, -1.0, -1.0])


def project_rotation(R: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(R)
    out = u @ vt
    if np.linalg.det(out) < 0:
        u[:, -1] *= -1
        out = u @ vt
    return out


def align_gt_rotation(Rp: np.ndarray, Rg: np.ndarray, kind: int, n: int) -> np.ndarray:
    """Symmetry-equivalent ground-truth rotation closest to the prediction."""
    if kind == SYM_NONE:
        return Rg
    bases = [Rg, Rg @ _RX_PI] if kind in (SYM_CN_FLIP, SYM_CYL_FLIP) else [Rg]
    cands = []
    for B in bases:
        if kind in (SYM_CN, SYM_CN_FLIP):
            cands.extend(B @ _ry(2.0 * math.pi * k / max(n, 1)) for k in range(max(n, 1)))
        else:
            M = Rp.T @ B
            th = math.atan2(M[2, 0] - M[0, 2], M[0, 0] + M[2, 2])
            cands.append(B @ _ry(th))
    scores = [np.trace(Rp.T @ C) for C in cands]
    return cands[int(np.argmax(scores))]


def rotation_error_deg(Rp: np.ndarray, Rg: np.ndarray) -> float:
    c = (np.trace(Rp.T @ Rg) - 1.0) * 0.5
    return float(math.degrees(math.acos(min(1.0, max(-1.0, c)))))


# ----------------------------------------------------------------------------- oriented box IoU

_SIGNS = np.array(list(itertools.product([-1.0, 1.0], repeat=3)))
_EDGES = np.array([(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1])


def _box(R, t, s):
    corners = (_SIGNS * (s / 2.0)) @ R.T + t
    normals = np.concatenate([R.T, -R.T], axis=0)
    offs = normals @ t + np.concatenate([s / 2.0, s / 2.0])
    return corners, normals, offs


def _inside(P, normals, offs, eps=1e-7):
    if len(P) == 0:
        return np.zeros(0, dtype=bool)
    return np.all(P @ normals.T <= offs[None] + eps, axis=1)


def _edge_hits(corners, normals, offs):
    p0 = corners[_EDGES[:, 0]]
    d = corners[_EDGES[:, 1]] - p0
    den = d @ normals.T
    num = offs[None] - p0 @ normals.T
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = num / den
    ok = (np.abs(den) > 1e-12) & (lam >= 0.0) & (lam <= 1.0)
    pts = p0[:, None, :] + lam[..., None] * d[:, None, :]
    return pts[ok]


def box_iou(Ra, ta, sa, Rb, tb, sb) -> float:
    from scipy.spatial import ConvexHull

    ca, na, oa = _box(Ra, ta, sa)
    cb, nb, ob = _box(Rb, tb, sb)
    ha = _edge_hits(ca, nb, ob)
    hb = _edge_hits(cb, na, oa)
    P = np.concatenate([ca[_inside(ca, nb, ob)], cb[_inside(cb, na, oa)], ha[_inside(ha, nb, ob)],
                        hb[_inside(hb, na, oa)]])
    inter = 0.0
    if len(P) >= 4:
        try:
            inter = float(ConvexHull(P).volume)
        except Exception:
            try:
                inter = float(ConvexHull(P, qhull_options="QJ").volume)
            except Exception:
                inter = 0.0
    va, vb = float(np.prod(sa)), float(np.prod(sb))
    union = va + vb - inter
    return float(min(1.0, max(0.0, inter / union))) if union > 0 else 0.0


# ----------------------------------------------------------------------------- chamfer

def chamfer_l1_mm(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Symmetric mean nearest-neighbour Euclidean distance (CD-L1), per example, in mm."""
    out = np.empty(len(pred))
    try:
        import torch

        torch.set_num_threads(max(1, min(16, os.cpu_count() or 1)))
        for i in range(0, len(pred), 8):
            c = gt[i:i + 8].mean(axis=1, keepdims=True)
            a = torch.from_numpy((pred[i:i + 8] - c).astype(np.float32))
            b = torch.from_numpy((gt[i:i + 8] - c).astype(np.float32))
            d = torch.cdist(a, b)
            out[i:i + 8] = (0.5 * (d.min(dim=2).values.mean(dim=1) + d.min(dim=1).values.mean(dim=1))).double().numpy()
    except ImportError:
        for i in range(len(pred)):
            c = gt[i].mean(axis=0)
            a, b = pred[i] - c, gt[i] - c
            d1 = np.full(len(a), np.inf)
            d2 = np.full(len(b), np.inf)
            for j in range(0, len(a), 256):
                dd = np.sqrt(((a[j:j + 256, None, :] - b[None]) ** 2).sum(-1))
                d1[j:j + 256] = dd.min(axis=1)
                d2 = np.minimum(d2, dd.min(axis=0))
            out[i] = 0.5 * (d1.mean() + d2.mean())
    return out * 1000.0


# ----------------------------------------------------------------------------- labels

def load_labels(path: Path = LABELS_PATH) -> dict:
    data = json.loads(path.read_text())
    out = {}
    for exp, (split, tag, _) in EXPERIMENTS.items():
        rows = data["splits"][split]
        R = np.array([r["rotation"] for r in rows], dtype=np.float64)
        t = np.array([r["translation"] for r in rows], dtype=np.float64)
        s = np.array([r["size"] for r in rows], dtype=np.float64)
        dense = np.empty((len(rows), N_DENSE_GT, 3))
        for i, r in enumerate(rows):
            parts = ALL_FAMILIES[r["family"]].build(r["params"])
            pts, _ = sample_surface(parts, N_DENSE_GT, np.random.default_rng([GT_SEED, tag, i]))
            dense[i] = (pts - np.asarray(r["center"])) @ R[i].T + t[i]
        out[exp] = {
            "split": split,
            "rotation": R, "translation": t, "size": s, "dense": dense,
            "sym_kind": np.array([r["sym_kind"] for r in rows]), "sym_n": np.array([r["sym_n"] for r in rows]),
            "example_id": np.array([r["example_id"] for r in rows], dtype=np.int64),
        }
    return out


# ----------------------------------------------------------------------------- predictions

def load_prediction(path: Path, n: int, ids: np.ndarray):
    if not path.is_file():
        return None, "missing artifact"
    try:
        with np.load(path, allow_pickle=False) as z:
            files = set(z.files)
            need = ("pred_rotation", "pred_translation", "pred_size", "pred_dense")
            if any(k not in files for k in need):
                return None, "missing keys"
            arr = {k: np.asarray(z[k]) for k in need}
            pid = np.asarray(z["example_id"]) if "example_id" in files else None
    except Exception as exc:  # unreadable / pickled / truncated
        return None, f"unreadable artifact ({type(exc).__name__})"
    shapes = {"pred_rotation": (n, 3, 3), "pred_translation": (n, 3), "pred_size": (n, 3),
              "pred_dense": (n, N_DENSE_PRED, 3)}
    for k, shp in shapes.items():
        a = arr[k]
        if a.dtype.kind not in "fiu" or tuple(a.shape) != shp:
            return None, f"{k} has dtype {a.dtype} shape {tuple(a.shape)}, expected {shp}"
        arr[k] = a.astype(np.float64)
        if not np.all(np.isfinite(arr[k])):
            return None, f"{k} has non-finite values"
    if pid is not None and (pid.shape != ids.shape or not np.array_equal(pid.astype(np.int64), ids)):
        return None, "example_id does not match the test inputs"
    R = arr["pred_rotation"]
    err = np.abs(np.swapaxes(R, 1, 2) @ R - np.eye(3)[None]).max(axis=(1, 2))
    if err.max() > ORTHO_TOL or np.linalg.det(R).min() <= 0:
        return None, "pred_rotation is not a proper rotation matrix"
    if arr["pred_size"].min() <= 0 or arr["pred_size"].max() > 10.0:
        return None, "pred_size outside (0, 10] m"
    if np.abs(arr["pred_translation"]).max() > 100.0 or np.abs(arr["pred_dense"]).max() > 100.0:
        return None, "translation or dense points farther than 100 m"
    return arr, None


def score_experiment(pred: dict, gt: dict, metrics, per_example: dict | None = None) -> dict[str, float]:
    n = len(gt["size"])
    iou = np.zeros(n)
    rot = np.zeros(n)
    for i in range(n):
        Rp = project_rotation(pred["pred_rotation"][i])
        Rg = align_gt_rotation(Rp, gt["rotation"][i], int(gt["sym_kind"][i]), int(gt["sym_n"][i]))
        rot[i] = rotation_error_deg(Rp, Rg)
        iou[i] = box_iou(Rp, pred["pred_translation"][i], pred["pred_size"][i], Rg, gt["translation"][i], gt["size"][i])
    trans = np.minimum(np.linalg.norm(pred["pred_translation"] - gt["translation"], axis=1) * 100.0, TRANS_CAP_CM)
    cham = np.minimum(chamfer_l1_mm(pred["pred_dense"], gt["dense"]), CHAMFER_CAP_MM)
    if per_example is not None:
        per_example.update({"iou": iou, "rot_deg": rot, "trans_cm": trans, "chamfer_mm": cham})

    def auc(th):
        return float(np.clip((iou - th) / (1.0 - th), 0.0, 1.0).mean() * 100.0)

    def vus(a, b):
        return float(((1.0 - np.minimum(rot / a, 1.0)) * (1.0 - np.minimum(trans / b, 1.0))).mean() * 100.0)

    allm = {
        "auc_iou25": auc(0.25), "auc_iou50": auc(0.50), "auc_iou75": auc(0.75),
        "vus_5deg_2cm": vus(5.0, 2.0), "vus_10deg_5cm": vus(10.0, 5.0),
        "mean_rot_deg": float(rot.mean()), "mean_trans_cm": float(trans.mean()),
        "chamfer_l1_x1e3": float(cham.mean()),
    }
    return {m: allm[m] for m in metrics}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions-root", default="checkpoints/predictions")
    ap.add_argument("--per-example", default=None, help="optional .npz path for per-example diagnostics")
    ap.add_argument("--out", default="scoring/scores_test.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or out.is_symlink():
        out.unlink()

    t0 = time.time()
    labels = load_labels()
    print(f"labels ready in {time.time() - t0:.1f}s", flush=True)
    per_ex: dict = {}
    root = Path(args.predictions_root)
    methods = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    scores: dict = {"_metadata": {"slice": "test", "predictions_root": str(root), "failures": {},
                                  "examples": {e: int(len(g["size"])) for e, g in labels.items()}},
                    "experiments": {e: {"results": {}} for e in EXPERIMENTS}}
    for method in methods:
        for exp, (split, _, metrics) in EXPERIMENTS.items():
            gt = labels[exp]
            pred, why = load_prediction(root / method / f"{split}.npz", len(gt["size"]), gt["example_id"])
            if pred is None:
                res = {m: WORST[m] for m in metrics}
                scores["_metadata"]["failures"].setdefault(method, {})[exp] = why
            else:
                pe: dict = {}
                res = score_experiment(pred, gt, metrics, pe)
                for k, v in pe.items():
                    per_ex[f"{method}|{exp}|{k}"] = v
            scores["experiments"][exp]["results"][method] = res
            print(f"{method:32s} {exp:34s} " + " ".join(f"{k}={v:.3f}" for k, v in res.items())
                  + (f"   [FAILED: {why}]" if pred is None else ""), flush=True)
    if args.per_example:
        np.savez_compressed(args.per_example, **per_ex)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(scores, indent=2))
    os.replace(tmp, out)


if __name__ == "__main__":
    sys.exit(main())
