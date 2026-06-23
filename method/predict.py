from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader

from data.synthetic_pose import PoseShapeDataset
from method.model import PoseShapeNet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/full_model.pt")
    parser.add_argument("--data", default="data/procedural_pose")
    parser.add_argument("--split", default="test_seen")
    parser.add_argument("--out", default="checkpoints/predictions/full_model/test_seen.npz")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    train_args = ckpt.get("args", {})
    model = PoseShapeNet(
        visual_model_dir=train_args.get("visual_model_dir", "data/downloads/clip-vit-large-patch14"),
        use_rgb=not train_args.get("no_rgb", False),
        use_moe=not train_args.get("no_moe", False),
        use_shape_head=not train_args.get("no_shape_head", False),
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    ds = PoseShapeDataset(args.data, args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    preds: dict[str, list[np.ndarray]] = {k: [] for k in ["rotation", "translation", "size", "dense", "coarse"]}
    gts: dict[str, list[np.ndarray]] = {k: [] for k in ["rotation", "translation", "size", "dense", "points"]}
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            points = batch["points"].to(device, non_blocking=True)
            uv = batch["uv"].to(device, non_blocking=True)
            with autocast(enabled=device.type == "cuda"):
                pred = model(image, points, uv)
            for key in preds:
                preds[key].append(pred[key].detach().cpu().numpy())
            for key in gts:
                gts[key].append(batch[key].numpy())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"pred_{k}": np.concatenate(v, axis=0) for k, v in preds.items()}
    arrays.update({f"gt_{k}": np.concatenate(v, axis=0) for k, v in gts.items()})
    arrays["split"] = np.array(args.split)
    arrays["checkpoint"] = np.array(str(args.checkpoint))
    np.savez_compressed(out, **arrays)
    manifest = {"checkpoint": args.checkpoint, "split": args.split, "count": int(arrays["pred_size"].shape[0])}
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
