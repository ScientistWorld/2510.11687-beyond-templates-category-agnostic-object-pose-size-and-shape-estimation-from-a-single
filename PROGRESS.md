# Progress

## What Works

The workspace now contains a scaled, reusable reproduction environment. The method implementation in `method/` follows the paper's computational structure: frozen dense visual features, point-wise RGB-D fusion, DGCNN-style graph tokenization, Transformer blocks with top-2 MoE routing, direct 6D pose/translation/size regression, and a shape branch with candidate prediction, confidence selection, and local folding refinement.

`data/synthetic_pose.py` generates a compact procedural RGB-D benchmark with seen and held-out shape families. `baseline/pca_baseline.py` provides a geometry-only baseline, and `eval/metrics.py` scores saved prediction artifacts without importing method code.

Continuation audit on 2026-06-23 confirmed the method/eval separation and tightened scoring integrity: `reference.json` now contains only paper-reported metrics, while the local PCA sanity baseline is evaluated outside `scoring/scores.json` so `validate.py --compare` checks only paper-aligned method names.

## Results Achieved

No compute job has completed yet. The current turn is submitting the first GPU test run to train and evaluate the full model against the PCA baseline.

## Deviations from Paper

The official method code and checkpoint are not released. ObjaversePose is described as future release material and could not be found publicly. Full SOPE/ROPE/HANDAL reproduction is possible in principle for later work, but the first runnable environment uses a procedural substitute to validate the core computation under the same input/output contract.

The default visual backbone is CLIP-L/14 from the paper's own visual-backbone ablation family rather than RADIOv2.5-L. The RADIOv2.5-L URL was verified and documented in `scripts/download.sh` for future extension, but the current implementation uses CLIP hidden patch features because they are already available in the shared cache and simpler to run offline.

The evaluator uses camera-frame 3D bounding-box overlap computed from predicted pose and size, joint pose thresholds, and Chamfer-L1. It is designed to match the paper's metric intent, though the procedural split is not numerically comparable to SOPE/ROPE.

## What Remains

Run the submitted job, inspect `scoring/scores.json`, and iterate if the method does not beat the PCA baseline on the primary metrics. After a successful core result, add ablation jobs for depth-only, no-MoE, and no-shape-completion variants.

## Issues Encountered

The login-node Python environment lacks `numpy`, so local smoke execution was limited. Dependencies are declared in `environment/setup.sh` and will be installed in the job container.

The first audit found two packaging issues before any completed run: baseline predictions were being written into the primary score file under method names absent from `reference.json`, and some reference metrics were inferred rather than reported by the paper. Both were fixed before submitting the first smoke job.
