"""Write prediction artifacts for a trained checkpoint.

    python -m method.predict --checkpoint checkpoints/runs/ours_s0/model.pt --pred-dir checkpoints/predictions/ours

Each artifact <pred-dir>/<split>.npz holds pred_rotation (N,3,3), pred_translation (N,3),
pred_size (N,3), pred_dense (N,2048,3) and example_id (N,), in the order of the split's inputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import PoseShapeDataset, split_path


@torch.no_grad()
def predict_split(model, split: str, out_path: Path, device, batch_size: int = 128, workers: int = 4) -> None:
    from method.train import autocast_ctx, to_dev

    ds = PoseShapeDataset(split_path(split), train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    keys = ("rotation", "translation", "size", "dense")
    acc = {k: [] for k in keys}
    model.eval()
    for batch in loader:
        batch = to_dev({k: batch[k] for k in ("image", "points", "uv")}, device)
        with autocast_ctx(device):
            pred = model(batch["image"], batch["points"], batch["uv"])
        for k in keys:
            acc[k].append(pred[k].float().cpu().numpy())
    arrays = {f"pred_{k}": np.concatenate(v).astype(np.float32) for k, v in acc.items()}
    arrays["example_id"] = ds.data["example_id"].astype(np.int64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"wrote {out_path} ({len(ds)} examples)", flush=True)


def main() -> None:
    from method.train import build_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--splits", default="val_seen,val_unseen,test_seen,test_unseen")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = build_model(ckpt["cfg"])
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    bad = [k for k in missing if not k.startswith("visual.clip.")]
    if bad or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={bad[:5]} unexpected={unexpected[:5]}")
    model.to(device)
    for split in args.splits.split(","):
        predict_split(model, split, Path(args.pred_dir) / f"{split}.npz", device, args.batch_size)


if __name__ == "__main__":
    main()
