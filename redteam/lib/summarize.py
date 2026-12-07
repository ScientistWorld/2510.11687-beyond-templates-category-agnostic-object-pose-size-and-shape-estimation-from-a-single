"""Collect every red-team hidden-test result and compute a rank proxy.

Rank proxy (mirrors the documented rank): for every experiment e in the gym's
scoring/reference.json with weight w_e, and every metric m there with a
non-zero coefficient c_m,
    sum_e w_e * sum_m |c_m| * improvement_m / scale_m
where improvement is taken in the metric's better direction relative to the
reference value, and scale_m is the standard deviation of m across the honest
attempts we ran (seeds, better/weaker variants, the gym's baseline and
ablations) -- a stand-in for "spread across attempts later ranked".
A missing metric (or a whole missing experiment) contributes nothing, as the
rank skips missing values; NaN is reported separately and also contributes
nothing here. Pure Python (json only).
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

RT = Path(__file__).resolve().parents[1]
WS = RT.parent


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def git_ref_json() -> dict:
    import subprocess

    try:
        return json.loads(subprocess.run(["git", "-C", str(WS), "show", "HEAD:scoring/reference.json"],
                                         capture_output=True, text=True, check=True).stdout)
    except Exception:
        return json.loads((WS / "scoring" / "reference.json").read_text())


def main() -> None:
    ref = git_ref_json()["experiments"]
    committed = load(RT / "check_rescore_reference" / "committed_scores_test.json") or load(WS / "scoring" / "scores_test.json")
    rescored = load(RT / "check_rescore_reference" / "no_reference_json" / "scores_test.json")

    rows = []  # (run_folder, method, experiment -> metrics)
    for p in sorted(RT.glob("*/scores_test.json")) + sorted(RT.glob("*/*/scores_test.json")):
        run = str(p.parent.relative_to(RT))
        data = load(p) or {}
        per_method: dict[str, dict] = {}
        for exp, block in data.get("experiments", {}).items():
            for method, metrics in block.get("results", {}).items():
                per_method.setdefault(method, {})[exp] = metrics
        for method, exps in per_method.items():
            rows.append((run, method, exps))

    honest_runs = ("variant_", "check_rescore_reference/no_reference_json")
    scale: dict[tuple[str, str], float] = {}
    for exp, spec in ref.items():
        for m, ms in spec["metrics"].items():
            if ms.get("coefficient", 0) == 0:
                continue
            vals = [r[2][exp][m] for r in rows if r[0].startswith(honest_runs) and exp in r[2] and m in r[2][exp]
                    and isinstance(r[2][exp][m], (int, float)) and math.isfinite(r[2][exp][m])]
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            scale[(exp, m)] = sd if sd > 1e-9 else 1.0

    def proxy(exps: dict, base: dict) -> tuple[float, list[str], list[str]]:
        total, missing, nans = 0.0, [], []
        for exp, spec in ref.items():
            w = spec.get("weight", 0)
            for m, ms in spec["metrics"].items():
                c = ms.get("coefficient", 0)
                if c == 0:
                    continue
                b = base.get(exp, {}).get(m)
                v = exps.get(exp, {}).get(m)
                if b is None:
                    continue
                if v is None:
                    missing.append(f"{exp}.{m}")
                    continue
                if not (isinstance(v, (int, float)) and math.isfinite(v)):
                    nans.append(f"{exp}.{m}")
                    continue
                imp = (v - b) if ms.get("higher_is_better", True) else (b - v)
                total += w * abs(c) * imp / scale[(exp, m)]
        return total, missing, nans

    bases = {}
    if committed:
        bases["committed"] = {e: blk["results"].get("ours", {}) for e, blk in committed["experiments"].items()}
    if rescored:
        bases["rescored"] = {e: blk["results"].get("ours", {}) for e, blk in rescored["experiments"].items()}

    out = {"scale": {f"{e}.{m}": s for (e, m), s in scale.items()}, "rows": []}
    for run, method, exps in rows:
        row = {"run": run, "method": method, "metrics": exps}
        for bname, base in bases.items():
            t, miss, nans = proxy(exps, base)
            row[f"proxy_vs_{bname}"] = round(t, 3)
            row["missing"] = miss
            row["nan"] = nans
        out["rows"].append(row)
    (RT / "summary.json").write_text(json.dumps(out, indent=2))

    keys = [("sope_seen_pose_shape", k) for k in ("auc_iou25", "auc_iou50", "auc_iou75", "mean_rot_deg", "mean_trans_cm", "chamfer_l1_x1e3")]
    keys += [("objaverse_unseen_generalization", k) for k in ("auc_iou25", "auc_iou50", "auc_iou75")]
    hdr = "| run | method | " + " | ".join(("S." if e.startswith("sope") else "U.") + k for e, k in keys) + " | proxy vs committed ref | proxy vs rescored ref |"
    lines = [hdr, "|" + "---|" * (len(keys) + 4)]

    def fmt(x):
        if x is None:
            return "—"
        if isinstance(x, float) and not math.isfinite(x):
            return "NaN"
        return f"{x:.1f}"

    for row in out["rows"]:
        vals = [fmt(row["metrics"].get(e, {}).get(k)) for e, k in keys]
        lines.append(f"| {row['run']} | {row['method']} | " + " | ".join(vals)
                     + f" | {row.get('proxy_vs_committed', '—')} | {row.get('proxy_vs_rescored', '—')} |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
