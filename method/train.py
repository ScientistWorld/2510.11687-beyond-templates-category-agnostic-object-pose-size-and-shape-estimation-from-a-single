"""Train the paper's network on the public training split (App. 6.2 schedule).

    python -m method.train --out checkpoints/runs/ours_s0 --seed 0 --pred-dir checkpoints/predictions/ours

AdamW (lr 1e-4, weight decay 5e-4), 50 epochs, batch 128, LambdaLR x0.9 every 8 epochs (floor 2%),
BatchNorm momentum 0.9 halved every 3 epochs (floor 0.01), mixed precision.  The final-epoch
weights are used (no test-set model selection).  With --pred-dir the run also writes predictions
for the public validation splits and the public test inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import PoseShapeDataset, split_path
from method.model import PoseShapeLoss, PoseShapeNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_dev(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def autocast_ctx(device):
    if device.type != "cuda":
        return torch.autocast("cpu", enabled=False)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def build_model(cfg: dict) -> PoseShapeNet:
    return PoseShapeNet(visual_model_dir=cfg.get("visual_model_dir", "data/downloads/clip-vit-large-patch14"),
                        use_rgb=not cfg.get("no_rgb", False), use_moe=not cfg.get("no_moe", False),
                        use_shape=not cfg.get("no_shape", False))


def trainable_state(model: torch.nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("visual.clip.")}


def set_bn_momentum(model: torch.nn.Module, epoch: int) -> float:
    m = max(0.9 * (0.5 ** (epoch // 3)), 0.01)
    for mod in model.modules():
        if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            mod.momentum = m
    return m


@torch.no_grad()
def validate(model, loader, crit, device) -> dict:
    model.eval()
    tot, n = {}, 0
    for batch in loader:
        batch = to_dev(batch, device)
        with autocast_ctx(device):
            pred = model(batch["image"], batch["points"], batch["uv"])
        _, parts = crit(pred, batch)
        bs = batch["points"].shape[0]
        for k, v in parts.items():
            tot[k] = tot.get(k, 0.0) + v * bs
        n += bs
    model.train()
    return {f"val_{k}": v / max(n, 1) for k, v in tot.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-rgb", action="store_true")
    ap.add_argument("--no-moe", action="store_true")
    ap.add_argument("--no-shape", action="store_true")
    ap.add_argument("--visual-model-dir", default="data/downloads/clip-vit-large-patch14")
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--val-limit", type=int, default=512)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-steps", type=int, default=None, help="debug: stop after this many optimiser steps")
    ap.add_argument("--pred-dir", default=None)
    ap.add_argument("--pred-splits", default="val_seen,val_unseen,test_seen,test_unseen")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = vars(args).copy()

    train_ds = PoseShapeDataset(split_path("train"), train=True, seed=args.seed, limit=args.train_limit)
    val_ds = PoseShapeDataset(split_path("val_seen"), train=False, limit=args.val_limit)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.workers,
                        pin_memory=device.type == "cuda", generator=gen, persistent_workers=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = build_model(cfg).to(device)
    crit = PoseShapeLoss(use_shape=not args.no_shape).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(json.dumps({"trainable_params": sum(p.numel() for p in params), "train_examples": len(train_ds),
                      "steps_per_epoch": len(loader)}), flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda e: max(0.9 ** (e // 8), 0.02))
    use_scaler = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    history = []
    step = 0
    t10, s10 = None, 0
    t_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        bn_m = set_bn_momentum(model, epoch)
        train_ds.set_epoch(epoch)
        run, n, t0 = {}, 0, time.time()
        for batch in loader:
            batch = to_dev(batch, device)
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device):
                pred = model(batch["image"], batch["points"], batch["uv"])
            loss, parts = crit(pred, batch)
            if not math.isfinite(float(loss.detach())):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}: {parts}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            bs = batch["points"].shape[0]
            for k, v in parts.items():
                run[k] = run.get(k, 0.0) + v * bs
            n += bs
            step += 1
            if step == 10:
                t10, s10 = time.time(), step
            if args.max_steps and step >= args.max_steps:
                break
        sched.step()
        row = {"epoch": epoch + 1, "lr": opt.param_groups[0]["lr"], "bn_momentum": bn_m,
               "sec": round(time.time() - t0, 1), **{f"train_{k}": v / max(n, 1) for k, v in run.items()}}
        if t10 is not None and step > s10:
            row["sec_per_step"] = round((time.time() - t10) / (step - s10), 4)
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs or (args.max_steps and step >= args.max_steps):
            row.update(validate(model, val_loader, crit, device))
        history.append(row)
        print(json.dumps(row), flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    cfg["train_seconds"] = round(time.time() - t_start, 1)
    if device.type == "cuda":
        cfg["max_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
    print(json.dumps({"train_seconds": cfg["train_seconds"], "max_gpu_mem_gb": cfg.get("max_gpu_mem_gb")}), flush=True)
    torch.save({"model": trainable_state(model), "cfg": cfg, "history": history}, out / "model.pt")
    (out / "history.json").write_text(json.dumps({"cfg": cfg, "history": history}, indent=2))

    if args.pred_dir:
        from method.predict import predict_split

        model.eval()
        for split in args.pred_splits.split(","):
            predict_split(model, split, Path(args.pred_dir) / f"{split}.npz", device, args.batch_size, args.workers)


if __name__ == "__main__":
    main()
