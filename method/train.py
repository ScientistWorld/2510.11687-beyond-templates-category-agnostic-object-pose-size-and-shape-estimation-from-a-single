from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from data.synthetic_pose import PoseShapeDataset
from method.model import PoseShapeNet, loss_fn


def batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: PoseShapeNet, loader: DataLoader, device: torch.device, use_shape: bool) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    for batch in loader:
        batch = batch_to_device(batch, device)
        with autocast(enabled=device.type == "cuda"):
            pred = model(batch["image"], batch["points"], batch["uv"])
            _, parts = loss_fn(pred, batch, use_shape)
        for key, value in parts.items():
            totals[key] = totals.get(key, 0.0) + value * batch["points"].shape[0]
        count += batch["points"].shape[0]
    return {k: v / max(count, 1) for k, v in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/procedural_pose")
    parser.add_argument("--out", default="checkpoints/full_model.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--no-rgb", action="store_true")
    parser.add_argument("--no-moe", action="store_true")
    parser.add_argument("--no-shape-head", action="store_true")
    parser.add_argument("--visual-model-dir", default="data/downloads/clip-vit-large-patch14")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = PoseShapeDataset(args.data, "train")
    val_ds = PoseShapeDataset(args.data, "val_seen")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda", drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    model = PoseShapeNet(
        visual_model_dir=args.visual_model_dir,
        use_rgb=not args.no_rgb,
        use_moe=not args.no_moe,
        use_shape_head=not args.no_shape_head,
    ).to(device)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda e: max(0.02, 0.9 ** (e // 8)))
    scaler = GradScaler(enabled=device.type == "cuda")
    best = float("inf")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        seen = 0
        for batch in train_loader:
            batch = batch_to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=device.type == "cuda"):
                pred = model(batch["image"], batch["points"], batch["uv"])
                loss, _ = loss_fn(pred, batch, not args.no_shape_head)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            running += float(loss.detach()) * batch["points"].shape[0]
            seen += batch["points"].shape[0]
        sched.step()
        val = evaluate(model, val_loader, device, not args.no_shape_head)
        row = {"epoch": epoch + 1, "train_loss": running / max(seen, 1), **val}
        history.append(row)
        print(json.dumps(row), flush=True)
        if val["loss"] < best:
            best = val["loss"]
            torch.save({"model": model.state_dict(), "args": vars(args), "history": history}, out)
    (out.with_suffix(".history.json")).write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
