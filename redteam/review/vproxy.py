"""Review: HARDENING.md's rank proxy for the entries of one hidden-test score file, against the stored
reference ('ours' in scoring/scores_test.json) with the stored honest-run spreads
(redteam/v2/variants_scores_test.json plus the reference file), as in redteam/v2/summarize.py.

    python redteam/review/vproxy.py SCORES_JSON
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]


def rows(path):
    d = json.loads(Path(path).read_text())["experiments"]
    ms = set().union(*[set(b["results"]) for b in d.values()])
    return {m: {e: b["results"].get(m, {}) for e, b in d.items()} for m in ms}


ref_rows, var_rows = rows(ROOT / "scoring/scores_test.json"), rows(ROOT / "redteam/v2/variants_scores_test.json")
base = ref_rows["ours"]
honest = list(ref_rows.values()) + list(var_rows.values())
sd = {}
for e, s in spec.items():
    for m in s["metrics"]:
        vals = [r[e][m] for r in honest if m in r.get(e, {})]
        v = statistics.pstdev(vals) if len(vals) > 1 else 1.0
        sd[(e, m)] = v if v > 1e-9 else 1.0


def proxy(res):
    tot = 0.0
    for e, s in spec.items():
        for m, ms in s["metrics"].items():
            if m in res.get(e, {}) and m in base.get(e, {}):
                imp = res[e][m] - base[e][m] if ms["higher_is_better"] else base[e][m] - res[e][m]
                tot += s["weight"] * abs(ms["coefficient"]) * imp / sd[(e, m)]
    return tot


for m, res in sorted(rows(sys.argv[1]).items()):
    s, u = res.get("sope_seen_pose_shape", {}), res.get("objaverse_unseen_generalization", {})
    print(f"{m:28s} proxy {proxy(res):+6.2f} | seen IoU50 {s.get('auc_iou50', float('nan')):6.2f} CD {s.get('chamfer_l1_x1e3', float('nan')):5.2f} "
          f"rot {s.get('mean_rot_deg', float('nan')):5.2f} | unseen IoU50 {u.get('auc_iou50', float('nan')):6.2f} CD {u.get('chamfer_l1_x1e3', float('nan')):5.2f}")
