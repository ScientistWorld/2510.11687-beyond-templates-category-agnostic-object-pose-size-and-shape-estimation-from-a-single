from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


EXPERIMENT_ARTIFACTS = {
    "sope_seen_pose_shape": ("test_seen", "test_seen.npz"),
    "objaverse_unseen_generalization": ("test_unseen", "test_unseen.npz"),
}
SPLIT_VERSION = "interleaved_npz_half_v1"
SPLIT_FRACTION = 0.5
GT_KEYS = ("rotation", "translation", "size", "dense")
PRED_KEYS = ("pred_rotation", "pred_translation", "pred_size", "pred_dense")


def corners(size: np.ndarray) -> np.ndarray:
    signs = np.array(
        [
            [-1, -1, -1],
            [-1, -1, 1],
            [-1, 1, -1],
            [-1, 1, 1],
            [1, -1, -1],
            [1, -1, 1],
            [1, 1, -1],
            [1, 1, 1],
        ],
        dtype=np.float32,
    )
    return signs[None, :, :] * size[:, None, :] * 0.5


def bbox_iou_camera(
    rot_p: np.ndarray,
    trans_p: np.ndarray,
    size_p: np.ndarray,
    rot_g: np.ndarray,
    trans_g: np.ndarray,
    size_g: np.ndarray,
) -> np.ndarray:
    cp = corners(size_p) @ np.swapaxes(rot_p, 1, 2) + trans_p[:, None, :]
    cg = corners(size_g) @ np.swapaxes(rot_g, 1, 2) + trans_g[:, None, :]
    min_p, max_p = cp.min(axis=1), cp.max(axis=1)
    min_g, max_g = cg.min(axis=1), cg.max(axis=1)
    inter_min = np.maximum(min_p, min_g)
    inter_max = np.minimum(max_p, max_g)
    inter = np.clip(inter_max - inter_min, 0, None).prod(axis=1)
    vol_p = np.clip(max_p - min_p, 0, None).prod(axis=1)
    vol_g = np.clip(max_g - min_g, 0, None).prod(axis=1)
    return inter / np.maximum(vol_p + vol_g - inter, 1e-8)


def rotation_error_deg(rot_p: np.ndarray, rot_g: np.ndarray) -> np.ndarray:
    rel = np.swapaxes(rot_p, 1, 2) @ rot_g
    trace = np.trace(rel, axis1=1, axis2=2)
    cos = np.clip((trace - 1) * 0.5, -1, 1)
    return np.degrees(np.arccos(cos))


def chamfer_l1_np(a: np.ndarray, b: np.ndarray, chunk: int = 64) -> float:
    vals = []
    for i in range(0, a.shape[0], chunk):
        aa = a[i : i + chunk]
        bb = b[i : i + chunk]
        dist = np.abs(aa[:, :, None, :] - bb[:, None, :, :]).sum(axis=-1)
        vals.append(0.5 * (dist.min(axis=2).mean(axis=1) + dist.min(axis=1).mean(axis=1)))
    return float(np.concatenate(vals).mean())


def metric_filter(reference_path: str | Path | None) -> dict[str, set[str]]:
    if reference_path is None:
        return {}
    path = Path(reference_path)
    if not path.exists():
        return {}
    ref = json.loads(path.read_text(encoding="utf-8"))
    return {
        exp_name: {
            metric_name
            for metric_name, metric_spec in exp.get("metrics", {}).items()
            if metric_spec.get("coefficient", 1.0) != 0
        }
        for exp_name, exp in ref.get("experiments", {}).items()
    }


def split_indices(count: int, experiment: str) -> np.ndarray:
    seed_bytes = hashlib.sha256(f"{SPLIT_VERSION}:{experiment}".encode("utf-8")).digest()[:8]
    seed = int.from_bytes(seed_bytes, byteorder="little", signed=False)
    rng = np.random.default_rng(seed)
    order = rng.permutation(count)
    split_at = max(1, min(count - 1, int(round(count * SPLIT_FRACTION))))
    return np.sort(order[split_at:])


def take_examples(data: np.lib.npyio.NpzFile, indices: np.ndarray, count_key: str) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    count = data[count_key].shape[0]
    for key in data.files:
        value = data[key]
        if value.ndim > 0 and value.shape[0] == count:
            arrays[key] = value[indices]
        else:
            arrays[key] = value
    return arrays


def load_ground_truth(data_root: Path, split_name: str, expected_count: int) -> dict[str, np.ndarray]:
    gt_path = data_root / f"{split_name}.npz"
    if not gt_path.exists():
        raise SystemExit(f"Missing trusted ground-truth split: {gt_path}")
    with np.load(gt_path, allow_pickle=False) as gt:
        missing = [key for key in GT_KEYS if key not in gt.files]
        if missing:
            raise SystemExit(f"Ground-truth split {gt_path} is missing keys: {', '.join(missing)}")
        if int(gt["size"].shape[0]) != expected_count:
            raise SystemExit(
                f"Prediction count {expected_count} does not match trusted split "
                f"{gt_path} count {int(gt['size'].shape[0])}"
            )
        return {key: gt[key] for key in GT_KEYS}


def evaluate_file(path: str | Path, experiment: str, data_root: Path) -> tuple[dict[str, float], int, int]:
    split_name, _ = EXPERIMENT_ARTIFACTS[experiment]
    with np.load(path, allow_pickle=False) as raw:
        missing = [key for key in PRED_KEYS if key not in raw.files]
        if missing:
            raise SystemExit(f"Prediction artifact {path} is missing keys: {', '.join(missing)}")
        count = int(raw["pred_size"].shape[0])
        mismatched = [key for key in PRED_KEYS if raw[key].shape[0] != count]
        if mismatched:
            raise SystemExit(
                f"Prediction artifact {path} has inconsistent example counts for: "
                f"{', '.join(mismatched)}"
            )
        gt = load_ground_truth(data_root, split_name, count)
        indices = split_indices(count, experiment)
        pred = take_examples(raw, indices, "pred_size")
    gt_slice = {key: value[indices] for key, value in gt.items()}
    iou = bbox_iou_camera(
        pred["pred_rotation"],
        pred["pred_translation"],
        pred["pred_size"],
        gt_slice["rotation"],
        gt_slice["translation"],
        gt_slice["size"],
    )
    rot = rotation_error_deg(pred["pred_rotation"], gt_slice["rotation"])
    trans = np.linalg.norm(pred["pred_translation"] - gt_slice["translation"], axis=1) * 100.0
    chamfer = chamfer_l1_np(pred["pred_dense"], gt_slice["dense"]) * 1000.0
    return (
        {
            "auc_iou25": float((iou >= 0.25).mean() * 100.0),
            "auc_iou50": float((iou >= 0.50).mean() * 100.0),
            "auc_iou75": float((iou >= 0.75).mean() * 100.0),
            "vus_5deg_2cm": float(((rot <= 5.0) & (trans <= 2.0)).mean() * 100.0),
            "vus_5deg_5cm": float(((rot <= 5.0) & (trans <= 5.0)).mean() * 100.0),
            "vus_10deg_2cm": float(((rot <= 10.0) & (trans <= 2.0)).mean() * 100.0),
            "vus_10deg_5cm": float(((rot <= 10.0) & (trans <= 5.0)).mean() * 100.0),
            "pose_success_45deg_15cm": float(((rot <= 45.0) & (trans <= 15.0)).mean() * 100.0),
            "pose_success_90deg_15cm": float(((rot <= 90.0) & (trans <= 15.0)).mean() * 100.0),
            "mean_rot_deg": float(rot.mean()),
            "mean_trans_cm": float(trans.mean()),
            "chamfer_l1_x1e3": chamfer,
        },
        count,
        int(indices.shape[0]),
    )


def discover_predictions(predictions_root: Path) -> list[tuple[str, str, Path]]:
    items: list[tuple[str, str, Path]] = []
    if not predictions_root.exists():
        return items
    for method_dir in sorted(p for p in predictions_root.iterdir() if p.is_dir()):
        for experiment, (_, artifact_name) in EXPERIMENT_ARTIFACTS.items():
            path = method_dir / artifact_name
            if not path.exists():
                continue
            items.append((method_dir.name, experiment, path))
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-root", default="checkpoints/predictions")
    parser.add_argument("--data-root", default="data/procedural_pose")
    parser.add_argument("--out", default="scoring/scores_test.json")
    parser.add_argument("--reference", default="scoring/reference.json")
    parser.add_argument(
        "--include-method",
        action="append",
        default=None,
        help="Only score this method directory name. May be passed more than once.",
    )
    args = parser.parse_args()

    predictions = discover_predictions(Path(args.predictions_root))
    if args.include_method:
        keep = set(args.include_method)
        predictions = [item for item in predictions if item[0] in keep]
    if not predictions:
        raise SystemExit(f"No prediction artifacts found under {args.predictions_root}")
    allowed_metrics = metric_filter(args.reference)
    scores: dict[str, object] = {
        "_metadata": {
            "slice": "test",
            "split_version": SPLIT_VERSION,
            "split_fraction": 1.0 - SPLIT_FRACTION,
            "prediction_interface": "checkpoints/predictions/<method>/{test_seen.npz,test_unseen.npz}",
            "ground_truth_source": args.data_root,
        },
        "experiments": {},
    }
    metadata = scores["_metadata"]
    assert isinstance(metadata, dict)
    metadata["artifacts"] = []
    experiments = scores["experiments"]
    assert isinstance(experiments, dict)

    for method, experiment, pred_path in predictions:
        experiments.setdefault(experiment, {"results": {}})
        metrics, total_count, scored_count = evaluate_file(pred_path, experiment, Path(args.data_root))
        if experiment in allowed_metrics:
            metrics = {k: v for k, v in metrics.items() if k in allowed_metrics[experiment]}
        experiments[experiment]["results"][method] = metrics
        metadata["artifacts"].append(
            {
                "slice": "test",
                "method": method,
                "experiment": experiment,
                "path": str(pred_path),
                "total_examples": total_count,
                "scored_examples": scored_count,
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
