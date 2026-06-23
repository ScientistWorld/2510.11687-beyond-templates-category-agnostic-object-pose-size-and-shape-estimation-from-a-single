# Progress

## What Works

The workspace now contains a scaled, reusable reproduction environment. The method implementation in `method/` follows the paper's computational structure: frozen dense visual features, point-wise RGB-D fusion, DGCNN-style graph tokenization, Transformer blocks with top-2 MoE routing, direct 6D pose/translation/size regression, and a shape branch with candidate prediction, confidence selection, and local folding refinement.

`data/synthetic_pose.py` generates a compact procedural RGB-D benchmark with seen and held-out shape families. `baseline/pca_baseline.py` provides a geometry-only baseline, and `eval/metrics.py` scores saved prediction artifacts without importing method code.

Continuation audit on 2026-06-23 confirmed the method/eval separation and tightened scoring integrity: `reference.json` now contains only paper-reported metrics, while the local PCA sanity baseline is evaluated outside `scoring/scores.json` so `validate.py --compare` checks only paper-aligned method names.

## Results Achieved

Job `292da1a7-c5c` trained the scaled paper-method model for 2 epochs, generated predictions, and produced valid scored artifacts after filtering metrics to the reference schema. This establishes `method_runs`.

Current reproduced scores from the smoke run:

- `sope_seen_pose_shape/ours`: `auc_iou50=21.875`, `auc_iou25=69.792`, `chamfer_l1_x1e3=246.873`.
- `objaverse_unseen_generalization/ours`: `auc_iou50=20.833`, `auc_iou25=64.583`.

The local PCA sanity baseline from the same job had `auc_iou50=34.375` on seen families and `13.542` on unseen families. The method is better on unseen IoU50 and shape Chamfer, but not yet on the seen primary metric, so `core_claim` is not claimed.

## Deviations from Paper

The official method code and checkpoint are not released. ObjaversePose is described as future release material and could not be found publicly. Full SOPE/ROPE/HANDAL reproduction is possible in principle for later work, but the first runnable environment uses a procedural substitute to validate the core computation under the same input/output contract.

The default visual backbone is CLIP-L/14 from the paper's own visual-backbone ablation family rather than RADIOv2.5-L. The RADIOv2.5-L URL was verified and documented in `scripts/download.sh` for future extension, but the current implementation uses CLIP hidden patch features because they are already available in the shared cache and simpler to run offline.

The evaluator uses camera-frame 3D bounding-box overlap computed from predicted pose and size, joint pose thresholds, and Chamfer-L1. It is designed to match the paper's metric intent, though the procedural split is not numerically comparable to SOPE/ROPE.

## What Remains

Run the longer residual-head experiment and inspect whether the method beats the PCA sanity baseline on the seen primary metric while retaining its unseen and shape advantages. After a successful core result, add ablation jobs for depth-only, no-MoE, and no-shape-completion variants.

## Issues Encountered

The login-node Python environment lacks `numpy`, so local smoke execution was limited. Dependencies are declared in `environment/setup.sh` and will be installed in the job container.

The first audit found two packaging issues before any completed run: baseline predictions were being written into the primary score file under method names absent from `reference.json`, and some reference metrics were inferred rather than reported by the paper. Both were fixed before submitting the first smoke job.

Job `ee034845-2d2` failed with `zipfile.BadZipFile: Bad CRC-32 for file 'image.npy'` from PyTorch DataLoader workers reading a shared open `.npz` archive. `PoseShapeDataset` now materializes archive arrays during initialization, and `scripts/run.sh` clears stale generated data/predictions before each smoke run.

Job `292da1a7-c5c` exited nonzero only because `scores.json` included extra metrics for an experiment whose paper reference reports IoU only. `eval.metrics` now restricts emitted metrics to those declared for each experiment in `scoring/reference.json`.
