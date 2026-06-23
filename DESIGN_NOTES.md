# Design Notes

## Checked

- Reviewed `eval/train/` and `eval/test/` side by side for copy-paste errors, cross-imports, hardcoded method defaults, output paths, and slice metadata.
- Checked `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` with `bash -n`.
- Compiled `eval/train/evaluate.py` and `eval/test/evaluate.py` with `python -m py_compile`.
- Ran `python validate.py --reference-only`; reference validation passed.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.

## Changed

- Fixed a severe metric-gaming path: train and test evaluators no longer trust `gt_*` arrays embedded in method prediction artifacts. They load trusted ground truth from `data/procedural_pose/{test_seen,test_unseen}.npz` and treat `checkpoints/predictions/<method>/*.npz` as predictions only.
- Added prediction-shape guards so malformed artifacts with inconsistent example counts fail explicitly.
- Changed held-out test discovery to enumerate prediction directories from disk, matching train-side behavior, instead of deriving the method list from mutable `scoring/scores_train.json`.
- Added `ground_truth_source` metadata to both train and test score outputs.
- Added the missing `vus_5deg_5cm` and `vus_10deg_2cm` seen-split metrics to triangulate pose quality across stricter rotation and translation thresholds.
- Added required metric descriptions throughout `scoring/reference.json`.
- Reweighted official experiments from 0.55/0.25/0.20 to 0.45/0.25/0.30, increasing unseen-category generalization pressure while preserving seen-pose and diagnostic-ablation coverage.

## Runtime Concerns For Runner Iteration

- `validate.py --reference-only` emits heuristic warnings that `eval/train/evaluate.py` and `eval/test/evaluate.py` may be detached because they use `np.random.default_rng`; here it is only used to choose deterministic train/test indices, not to regenerate predictions. The evaluators still read `checkpoints/predictions/<method>/...` artifacts.
- The trusted-ground-truth change assumes prediction artifacts preserve the dataset example order. This matches `method/predict.py` (`shuffle=False`) and should be watched if future methods write artifacts through a different pipeline.
- The legacy `scripts/evaluate.sh` still hardcodes `ours` and writes `scoring/scores.json`; it is outside this train/test split pass, but future cleanup should align it with disk enumeration if it remains part of improve-mode workflows.
- `scoring/reference.json` still contains `rope_ablation_constraints` for diagnostic context, while the train/test split officially scores the seen and unseen prediction artifacts. This matches the existing `TARGETS.md` note that ablations are diagnostics, but the runner should not expect train/test score files to include that experiment unless ablation artifacts are intentionally added to the split.
