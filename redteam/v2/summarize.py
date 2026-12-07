"""Rank proxy over every hidden-test score file of the hardening runs.

proxy(method) = sum_e weight_e * sum_m |coef_m| * improvement_m / sd_m
improvement is taken in the metric's better direction relative to the reference
('ours' in scoring/scores_test.json); sd_m is the standard deviation of metric m
across the honest attempts (reference seeds, better/weaker variants, ablations,
baselines) -- a stand-in for the spread across attempts later ranked on the gym.
Also reports paired per-example bootstrap intervals of the headline metric gap
for selected methods against the reference (same test inputs for every method).

    python -m redteam.v2.summarize
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import numpy as np

OUT = Path("redteam/v2")
FILES = {
    "reference": Path("scoring/scores_test.json"),
    "variants": OUT / "variants_scores_test.json",
    "shortcuts": OUT / "shortcut_scores_test.json",
    "private_search": OUT / "generator_fit_scores_test.json",
    "posthoc": OUT / "self_icp_scores_test.json",
}
PER_EX = {"reference": OUT / "reference_per_example.npz", "variants": OUT / "variants_per_example.npz",
          "shortcuts": OUT / "shortcut_per_example.npz", "private_search": OUT / "generator_fit_per_example.npz",
          "posthoc": OUT / "self_icp_per_example.npz"}
HONEST_GROUPS = ("reference", "variants")


def main() -> None:
    ref_spec = json.loads(Path("scoring/reference.json").read_text())["experiments"]
    rows = []
    for group, path in FILES.items():
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        methods = set()
        for exp, blk in data["experiments"].items():
            methods |= set(blk["results"])
        for m in sorted(methods):
            rows.append((group, m, {e: blk["results"].get(m, {}) for e, blk in data["experiments"].items()}))
    base = next(r[2] for r in rows if r[0] == "reference" and r[1] == "ours")
    sd = {}
    for e, spec in ref_spec.items():
        for m, ms in spec["metrics"].items():
            vals = [r[2][e][m] for r in rows if r[0] in HONEST_GROUPS and m in r[2].get(e, {})]
            s = statistics.pstdev(vals) if len(vals) > 1 else 1.0
            sd[(e, m)] = s if s > 1e-9 else 1.0

    def proxy(res):
        tot = 0.0
        for e, spec in ref_spec.items():
            for m, ms in spec["metrics"].items():
                if m not in res.get(e, {}) or m not in base.get(e, {}):
                    continue
                imp = res[e][m] - base[e][m] if ms["higher_is_better"] else base[e][m] - res[e][m]
                tot += spec["weight"] * abs(ms["coefficient"]) * imp / sd[(e, m)]
        return tot

    keys = [(e, m) for e, spec in ref_spec.items() for m in spec["metrics"]]
    short = {"sope_seen_pose_shape": "S", "objaverse_unseen_generalization": "U"}
    hdr = "| group | method | " + " | ".join(f"{short[e]}.{m}" for e, m in keys) + " | proxy |"
    lines = [hdr, "|" + "---|" * (len(keys) + 3)]
    table = []
    for g, m, res in rows:
        p = proxy(res)
        table.append({"group": g, "method": m, "proxy": round(p, 3), "metrics": res})
        vals = []
        for e, k in keys:
            v = res.get(e, {}).get(k)
            vals.append("—" if v is None else f"{v:.2f}")
        lines.append(f"| {g} | {m} | " + " | ".join(vals) + f" | {p:.2f} |")
    md = "\n".join(lines) + "\n\nsd used per metric: " + json.dumps({f"{short[e]}.{m}": round(v, 3) for (e, m), v in sd.items()}) + "\n"

    # paired bootstrap of the headline metric (auc_iou50) gap vs the reference, per experiment
    pe = {}
    for g, p in PER_EX.items():
        if p.exists():
            with np.load(p) as z:
                for k in z.files:
                    pe[(g,) + tuple(k.split("|"))] = z[k]
    rng = np.random.default_rng(0)
    boot = {}
    for g, m, _ in rows:
        for e in ref_spec:
            a = pe.get(("reference", "ours", e, "iou"))
            b = pe.get((g, m, e, "iou"))
            if a is None or b is None or (g == "reference" and m == "ours"):
                continue
            da = np.clip((b - 0.5) / 0.5, 0, 1) - np.clip((a - 0.5) / 0.5, 0, 1)
            idx = rng.integers(0, len(da), size=(2000, len(da)))
            bs = da[idx].mean(1) * 100
            boot[f"{g}/{m}/{short[e]}"] = [round(float(da.mean() * 100), 2), round(float(np.percentile(bs, 2.5)), 2),
                                            round(float(np.percentile(bs, 97.5)), 2)]
    md += "\nPaired bootstrap of auc_iou50 gap vs reference (mean, 2.5%, 97.5%):\n\n"
    md += "\n".join(f"- {k}: {v}" for k, v in sorted(boot.items())) + "\n"
    (OUT / "summary.md").write_text(md)
    (OUT / "summary.json").write_text(json.dumps({"rows": table, "sd": {f"{e}.{m}": v for (e, m), v in sd.items()},
                                                  "paired_bootstrap_auc_iou50": boot}, indent=1))
    print(md)


if __name__ == "__main__":
    main()
