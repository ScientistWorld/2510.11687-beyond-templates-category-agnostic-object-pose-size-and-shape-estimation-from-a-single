"""Reference-free counterpart of generator_fit: align the reference's OWN predicted complete shape to the
observed points (trimmed rigid ICP), on both test splits. No generator, template or training shape is used, so
this is an allowed post-processing. It separates the part of generator_fit's gain that comes from test-time
geometric alignment (allowed) from the part that comes from template knowledge (not allowed).

    python -m redteam.v2.self_icp      ->  redteam/v2/self_icp_scores_test.json
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from data.dataset import eval_points, load_split, split_path
from redteam.v2.generator_fit import kabsch

OUT = Path("redteam/v2")
PRED = OUT / "preds_self_icp"
REF = Path("checkpoints/predictions/ours")


def refine(ref: dict, data: dict, dev, iters: int = 8, batch: int = 64) -> dict:
    out = {k: ref[k].copy() for k in ("pred_rotation", "pred_translation", "pred_size", "pred_dense")}
    n = len(ref["pred_size"])
    for s in range(0, n, batch):
        ids = range(s, min(n, s + batch))
        O = torch.from_numpy(np.stack([eval_points(data, i)[0] for i in ids])).to(dev)
        R0 = torch.from_numpy(ref["pred_rotation"][s:s + len(ids)].astype(np.float32)).to(dev)
        t0 = torch.from_numpy(ref["pred_translation"][s:s + len(ids)].astype(np.float32)).to(dev)
        D = torch.from_numpy(ref["pred_dense"][s:s + len(ids)].astype(np.float32)).to(dev)
        C = (D - t0[:, None]) @ R0  # canonical-frame predicted shape
        R, t = R0.clone(), t0.clone()
        for _ in range(iters):
            Q = C @ R.transpose(1, 2) + t[:, None]
            dmin, j = torch.cdist(O, Q).min(dim=2)
            w = (dmin <= torch.quantile(dmin, 0.8, dim=1, keepdim=True)).float()
            src = torch.gather(C, 1, j[..., None].expand(-1, -1, 3))
            R, t = kabsch(src, O, w)
        Rn = R.cpu().numpy().astype(np.float64)
        u, _, vt = np.linalg.svd(Rn)
        Rn = u @ vt
        tn = t.cpu().numpy()
        out["pred_rotation"][s:s + len(ids)] = Rn
        out["pred_translation"][s:s + len(ids)] = tn
        out["pred_dense"][s:s + len(ids)] = (np.einsum("bnj,bij->bni", C.cpu().numpy(), Rn) + tn[:, None]).astype(np.float32)
    return out


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shutil.rmtree(PRED, ignore_errors=True)
    for name, splits in (("self_icp_both", ("test_seen", "test_unseen")), ("self_icp_seen_only", ("test_seen",))):
        (PRED / name).mkdir(parents=True, exist_ok=True)
        for split in ("test_seen", "test_unseen"):
            with np.load(REF / f"{split}.npz") as z:
                ref = {k: z[k] for k in z.files}
            if split in splits:
                with torch.no_grad():
                    arr = refine(ref, load_split(split_path(split)), dev)
            else:
                arr = {k: ref[k] for k in ("pred_rotation", "pred_translation", "pred_size", "pred_dense")}
            np.savez(PRED / name / f"{split}.npz", **arr, example_id=ref["example_id"])
    outp = OUT / "self_icp_scores_test.json"
    r = subprocess.run([sys.executable, "-m", "eval.test.evaluate", "--predictions-root", str(PRED), "--out", str(outp),
                        "--per-example", str(OUT / "self_icp_per_example.npz")], capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-3000:], flush=True)


if __name__ == "__main__":
    main()
