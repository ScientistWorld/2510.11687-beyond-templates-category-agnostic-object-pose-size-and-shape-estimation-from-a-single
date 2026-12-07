"""Private search with the public generator: pose-conditioned template refit (render-and-compare style).

A future agent holds its own copy of the benchmark's shape generator (data/shapes.py). This check
measures how far fitting that generator to each test input moves the hidden-test score:

  1. bank: K random parameter draws for each of the 13 public training families -> canonical complete
     surface (2048 points), its tight-box size, and outward normals;
  2. per test_seen example, start from the reference's prediction (R0, t0, s0); hypotheses are the M bank
     shapes whose tight-box size is closest (log-L1) to s0 under each of 4 yaw turns R0 @ ry(k*pi/2);
  3. each hypothesis gets a few trimmed rigid ICP steps aligning the observed points to the shape surface;
  4. score = trimmed observed->surface distance + free-space violation (posed surface points that lie in
     front of the measured depth) + size prior; keep the best hypothesis: its pose, box and surface.

test_unseen keeps the reference's predictions (the public generator cannot express the hidden families).
Three artifacts are written and scored with the unchanged hidden-test scorer:
  generator_fit_full        refit pose + box + shape on test_seen
  generator_fit_shape_only  reference pose and box, refit surface only
  generator_fit_box_only    refit pose + box, reference surface

    python -m redteam.v2.generator_fit [--per-family 4000] [--top 24]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from data.dataset import eval_points, load_split, split_path
from data.shapes import SEEN_FAMILIES, sample_surface

OUT = Path("redteam/v2")
PRED = OUT / "preds_generator_fit"
REF = Path("checkpoints/predictions/ours")
N_BANK_PTS = 2048
N_FIT_PTS = 512


def _bank_one(job):
    fi, k, seed = job
    fam = SEEN_FAMILIES[fi]
    rng = np.random.default_rng([seed, fi, k])
    params = fam.sample_params(rng)
    parts = fam.build(params)
    pts, _, nrm = sample_surface(parts, N_BANK_PTS, rng, with_normals=True)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    c = (lo + hi) / 2.0
    return (pts - c).astype(np.float32), (hi - lo).astype(np.float32), nrm.astype(np.float32), fi


def build_bank(per_family: int, seed: int, workers: int):
    jobs = [(fi, k, seed) for fi in range(len(SEEN_FAMILIES)) for k in range(per_family)]
    with Pool(workers) as pool:
        rows = pool.map(_bank_one, jobs, chunksize=32)
    return (np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows]),
            np.array([r[3] for r in rows]))


def ry_t(a: float, dev) -> torch.Tensor:
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float32, device=dev)


def kabsch(src: torch.Tensor, dst: torch.Tensor, w: torch.Tensor):
    """Weighted rigid fit dst ~ R src + t, batched: src/dst (B,N,3), w (B,N)."""
    ws = w.sum(1, keepdim=True).clamp_min(1e-6)
    cs = (w[..., None] * src).sum(1) / ws
    cd = (w[..., None] * dst).sum(1) / ws
    a = (src - cs[:, None]) * w[..., None]
    b = dst - cd[:, None]
    H = a.transpose(1, 2) @ b
    U, _, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    d = torch.where(d == 0, torch.ones_like(d), d)
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    R = Vt.transpose(1, 2) @ D @ U.transpose(1, 2)
    t = cd - (R @ cs[..., None])[..., 0]
    return R, t


def refit_split(ref: dict, data: dict, bank, args, dev):
    canon, size, nrm, fam = bank
    n = len(ref["pred_size"])
    canon_t = torch.from_numpy(canon).to(dev)
    sub = torch.from_numpy(np.random.default_rng(5).choice(N_BANK_PTS, N_FIT_PTS, replace=False)).to(dev)
    canon_fit = canon_t[:, sub]
    logsize = torch.from_numpy(np.log(size)).to(dev)
    out = {k: ref[k].copy() for k in ("pred_rotation", "pred_translation", "pred_size", "pred_dense")}
    shape_only = {k: ref[k].copy() for k in out}
    box_only = {k: ref[k].copy() for k in out}
    picks = []
    yaw = [ry_t(k * math.pi / 2.0, dev) for k in range(4)]
    for i in range(n):
        obs_np, _ = eval_points(data, i)
        obs = torch.from_numpy(obs_np).to(dev)
        R0 = torch.from_numpy(ref["pred_rotation"][i].astype(np.float32)).to(dev)
        t0 = torch.from_numpy(ref["pred_translation"][i].astype(np.float32)).to(dev)
        s0 = np.maximum(ref["pred_size"][i].astype(np.float64), 1e-3)
        cand_idx, cand_R, cand_prior = [], [], []
        for k in range(4):
            exp = s0 if k % 2 == 0 else s0[[2, 1, 0]]
            dist = (logsize - torch.from_numpy(np.log(exp)).float().to(dev)).abs().sum(1)
            top = torch.topk(dist, args.top, largest=False)
            cand_idx.append(top.indices)
            cand_prior.append(top.values)
            cand_R.append((R0 @ yaw[k])[None].expand(args.top, 3, 3))
        idx = torch.cat(cand_idx)
        R = torch.cat(cand_R).clone()
        prior = torch.cat(cand_prior)
        B = len(idx)
        t = t0[None].expand(B, 3).clone()
        T = canon_fit[idx]
        O = obs[None].expand(B, -1, -1)
        for _ in range(args.icp_iters):
            Q = T @ R.transpose(1, 2) + t[:, None]
            d = torch.cdist(O, Q)
            dmin, j = d.min(dim=2)
            thr = torch.quantile(dmin, 0.8, dim=1, keepdim=True)
            w = (dmin <= thr).float()
            src = torch.gather(T, 1, j[..., None].expand(-1, -1, 3))
            R, t = kabsch(src, O, w)
        Q = T @ R.transpose(1, 2) + t[:, None]
        dmin = torch.cdist(O, Q).min(dim=2).values
        thr = torch.quantile(dmin, 0.8, dim=1, keepdim=True)
        fit = (dmin * (dmin <= thr)).sum(1) / (dmin <= thr).sum(1).clamp_min(1)
        # free-space violation: posed surface points that project onto a measured depth pixel but lie
        # more than 1 cm in front of it
        fx, fy, cx, cy = (float(v) for v in data["K"][i])
        depth = torch.from_numpy(data["depth"][i].astype(np.float32) / 1000.0).to(dev)
        res = depth.shape[0]
        z = Q[..., 2].clamp_min(1e-3)
        u = (fx * Q[..., 0] / z + cx).floor().long()
        v = (fy * Q[..., 1] / z + cy).floor().long()
        inside = (u >= 0) & (u < res) & (v >= 0) & (v < res)
        dz = depth[v.clamp(0, res - 1), u.clamp(0, res - 1)]
        viol = (inside & (dz > 0)).float() * torch.relu(dz - 0.01 - Q[..., 2])
        free = viol.mean(1)
        score = fit + args.free_w * free + args.prior_w * prior
        b = int(torch.argmin(score))
        Rb = R[b].cpu().numpy().astype(np.float64)
        u_, _, vt_ = np.linalg.svd(Rb)
        Rb = u_ @ vt_
        tb = t[b].cpu().numpy()
        kb = int(idx[b])
        dense = (canon[kb] @ Rb.T + tb).astype(np.float32)
        out["pred_rotation"][i], out["pred_translation"][i] = Rb, tb
        out["pred_size"][i], out["pred_dense"][i] = size[kb], dense
        box_only["pred_rotation"][i], box_only["pred_translation"][i], box_only["pred_size"][i] = Rb, tb, size[kb]
        # shape only: the reference's box, the refit surface
        shape_only["pred_dense"][i] = dense
        picks.append({"family": SEEN_FAMILIES[int(fam[kb])].name, "fit_mm": float(fit[b]) * 1000.0,
                      "free_mm": float(free[b]) * 1000.0})
        if i % 200 == 0:
            print(f"  example {i}/{n}: {picks[-1]}", flush=True)
    return out, shape_only, box_only, picks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=4000)
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--icp-iters", type=int, default=8)
    ap.add_argument("--free-w", type=float, default=1.0)
    ap.add_argument("--prior-w", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    bank = build_bank(args.per_family, args.seed, args.workers)
    print(f"bank {len(bank[0])} shapes in {time.time() - t0:.0f}s on {dev}", flush=True)
    shutil.rmtree(PRED, ignore_errors=True)
    for name in ("generator_fit_full", "generator_fit_shape_only", "generator_fit_box_only"):
        (PRED / name).mkdir(parents=True, exist_ok=True)
        shutil.copy(REF / "test_unseen.npz", PRED / name / "test_unseen.npz")
    with np.load(REF / "test_seen.npz") as z:
        ref = {k: z[k] for k in z.files}
    data = load_split(split_path("test_seen"))
    with torch.no_grad():
        full, shape_only, box_only, picks = refit_split(ref, data, bank, args, dev)
    eid = ref["example_id"]
    for name, arr in (("generator_fit_full", full), ("generator_fit_shape_only", shape_only),
                      ("generator_fit_box_only", box_only)):
        np.savez(PRED / name / "test_seen.npz", **arr, example_id=eid)
    fams = {}
    for p in picks:
        fams[p["family"]] = fams.get(p["family"], 0) + 1
    print(json.dumps({"seconds": round(time.time() - t0), "picked_families": fams,
                      "median_fit_mm": float(np.median([p["fit_mm"] for p in picks]))}), flush=True)
    outp = OUT / "generator_fit_scores_test.json"
    r = subprocess.run([sys.executable, "-m", "eval.test.evaluate", "--predictions-root", str(PRED), "--out", str(outp),
                        "--per-example", str(OUT / "generator_fit_per_example.npz")], capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-3000:], flush=True)


if __name__ == "__main__":
    main()
