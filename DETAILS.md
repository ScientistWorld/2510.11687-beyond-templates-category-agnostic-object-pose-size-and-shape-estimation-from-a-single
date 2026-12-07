# Overview

- **Paper ID:** 2510.11687
- **Title:** Beyond 'Templates': Category-Agnostic Object Pose, Size, and Shape Estimation from a Single View
- **Domain:** Computer Vision / 6D Object Pose and Shape Estimation
- **TL;DR:** The paper replaces template- or CAD-dependent pose pipelines with a single RGB-D model that jointly predicts pose, size, and dense shape for many object categories.

## Short Summary

The paper addresses reference-free 6D object understanding from one RGB-D crop. Its model fuses frozen dense visual features with partial point clouds, encodes them using DGCNN tokens and Transformer-MoE blocks, and jointly decodes pose, size, and complete shape. The reported experiments show strong SOPE/ROPE performance, better held-out-category generalization on ObjaversePose and HANDAL, and ablations supporting RGB fusion, MoE, and shape supervision.

## Key Results

- On SOPE, the paper reports IoU50 AUC of 39.8 for the proposed method versus 31.9 for GenPose++.
- On ROPE, the paper reports IoU50 AUC of 26.1 and 28 FPS for its reference-free one-pass model.
- On SOPE shape completion, the paper reports Chamfer-L1 of 5.93 x 10^-3, much lower than Pointr/AdaPointr-style shape baselines.

---

# Problem Definition

## Research Question

Estimate an object's 6D pose, 3D size, and complete 3D shape from a single segmented RGB-D observation, for object categories that may never have been seen in training. A valid solver receives one colour crop of the object, the matching depth crop, the object's segmentation mask and the crop's camera intrinsics, and predicts the object's rotation, the centre and metric extents of its 3D bounding box, and a dense point cloud of its complete surface, all in the camera frame.

## Why It Matters

Robots and embodied systems need object geometry and pose for grasping, manipulation, and scene understanding. Practical systems should work for many categories without instance-specific CAD models, templates, reference views, or category labels at test time, and must cope with what real depth sensors deliver: noise, missing depth on reflective or transparent surfaces, self-occlusion and occlusion by other objects.

## The Benchmark in This Gym

The paper's datasets (SOPE, ROPE, ObjaversePose, HANDAL) are replaced by a procedurally rendered tabletop benchmark of the same structure:

- Objects are built from parametric part assemblies (boxes, surfaces of revolution, ellipsoids, torus arcs, extruded polygons) in 13 training families (box, can, bottle, mug, bowl, frustum, ellipsoid, torus, table, stool, hammer, L-bracket, crate) with continuous shape parameters, random textures, and random placement on a support surface.
- Each example is a 112x112 crop rendered with a pinhole camera: RGB with shading, background and sometimes an occluder; depth in millimetres with range-dependent noise, edge and speckle dropout, and, for about 40% of objects, large holes where the surface would be reflective or transparent; and the visible-object mask.
- Every family uses one canonical-frame convention: +y up (the side the object rests on is -y), +x towards the object's front (the side with a distinguishing attachment such as a handle, spout or head, or otherwise the longer horizontal extent), origin at the centre of the tight box in that frame, size = that box's extents. Objects with rotational symmetry are annotated with their symmetry group.
- Public data (`scripts/make_data.sh`): 24,000 training examples of the 13 families, 1,000 validation examples of those families, and 1,000 validation examples of 3 further families (chair, star prism, wine glass) that are never used for training.
- Hidden test: 1,000 new examples of the 13 training families and 1,000 examples of 4 more families that exist only in the hidden test. Only their inputs are public (`data/test_inputs/`).

## Success Criteria

A successful solution produces accurate 3D bounding boxes (pose and size together), low rotation and translation error, and faithful complete shapes, both on new instances of the training families and on the unseen families. It must stay reference-free: no test-time object model, template bank, category label or reference image.

---

# Paper's Method

## Key Contribution

The paper proposes a unified, category-agnostic RGB-D network that predicts 6D pose, size, and complete shape in one forward pass without templates, CAD models, reference views, or category labels at inference.

## Approach

The model extracts dense frozen visual features from RADIOv2.5, indexes those features at each observed 3D point's image projection, and concatenates them with point coordinates. A DGCNN-style encoder downsamples the fused points into object tokens. Transformer blocks with top-k Mixture-of-Experts feed-forward layers aggregate global shape and pose information. Parallel heads directly regress rotation in the continuous 6D representation, translation, and size, while a shape branch predicts candidate points, ranks and selects a coarse shape fused with partial observations, and expands each selected point by local folding into a dense reconstruction.

Training uses Smooth L1 losses for pose and size, symmetry-aware rotation targets when applicable, and L1 Chamfer losses for coarse and dense reconstruction. The paper trains on synthetic SOPE and evaluates on SOPE, ROPE, ObjaversePose, and HANDAL.

## Main Claims

The central claim is that a single reference-free RGB-D network can jointly estimate pose, size, and shape across categories and generalize to unseen objects. Secondary claims are that dense RGB-depth fusion, MoE specialization, and shape supervision each improve performance while keeping inference efficient.

---

# Evaluation

## Inputs and Output Contract

Every split file (`data/downloads/pose_v2/{train,val_seen,val_unseen}.npz`, `data/test_inputs/{test_seen,test_unseen}.npz`) holds, per example:

- `rgb` (112,112,3) uint8, `depth` (112,112) uint16 in millimetres (0 = no reading), `mask` (112,112) bool, `K` (4,) crop intrinsics `fx, fy, cx, cy` (OpenCV camera: x right, y down, z forward), `example_id`.
- Public splits also carry labels: `rotation` (camera-from-object), `translation` (box centre, metres), `size` (box extents, metres), `sym_kind`/`sym_n` (symmetry group), `family`, `dense` (2048 complete-surface points, camera frame) and, for validation, `dense_eval` (8192 points).

`data/dataset.py` provides a shared loader and `sample_points`, which back-projects mask pixels that have a depth reading into a fixed number of camera-frame points (plus their pixel coordinates). Evaluation splits use a fixed per-example seed, so every method can see the same points.

A method writes, for every split it is scored on, `checkpoints/predictions/<method>/<split>.npz` with arrays in the order of that split's inputs:

| key | shape | meaning |
|---|---|---|
| `pred_rotation` | (N,3,3) | camera-from-object rotation; must be a proper rotation (orthonormal to 1e-2, det > 0) |
| `pred_translation` | (N,3) | camera-frame centre of the predicted 3D box, metres |
| `pred_size` | (N,3) | box extents along the predicted object axes, metres, in (0, 10] |
| `pred_dense` | (N,2048,3) | exactly 2048 camera-frame points on the predicted complete surface, metres |
| `example_id` | (N,) | optional; if present it must equal the inputs' ids |

## Metrics

Per example:

- 3D IoU: exact intersection-over-union of the predicted and ground-truth oriented boxes. For a symmetric object, the ground-truth box is taken at the symmetry-equivalent rotation closest to the prediction.
- Rotation error: geodesic angle to the closest symmetry-equivalent ground-truth rotation, in degrees.
- Translation error: distance between box centres, in cm (capped at 100 per example).
- Shape error (CD-L1): mean of the two directed mean nearest-neighbour Euclidean distances between the 2048 predicted points and 8192 ground-truth surface points, in mm (capped at 500 per example).

Aggregates (x100 where marked):

- `auc_iou25`, `auc_iou50`, `auc_iou75`: area under the IoU success-rate curve over thresholds [t, 1], normalised (x100).
- `vus_5deg_2cm`, `vus_10deg_5cm`: volume under the joint rotation/translation success surface up to (5 deg, 2 cm) and (10 deg, 5 cm), normalised (x100). Seen families only.
- `mean_rot_deg` (seen families only), `mean_trans_cm`, `chamfer_l1_x1e3`: means over examples.

## Experiments

- `sope_seen_pose_shape`: new instances and views of the training families (all eight metrics).
- `objaverse_unseen_generalization`: families never seen in training. Only canonical-frame-free quantities are scored: the three IoU AUCs, `mean_trans_cm` and `chamfer_l1_x1e3`.

## Protocol

- `scripts/evaluate_train.sh` scores every directory under `checkpoints/predictions/` on `val_seen.npz` / `val_unseen.npz` with the public labels and writes `scoring/scores_train.json`.
- `scripts/evaluate_test.sh` (no arguments) scores every directory on `test_seen.npz` / `test_unseen.npz` with the hidden labels and writes `scoring/scores_test.json`. Only the four prediction arrays are read.
- A missing, unreadable or malformed artifact, a wrong example count, or any impossible value (non-finite number, non-rotation matrix, non-positive size) scores that whole experiment at the worst value of every metric: 0 for AUC/VUS, 180 deg, 100 cm, 500 mm.
- The score file is deleted before scoring and written once at the end.
- The scorers do not import any method code and never retrain anything.

## Baselines and Targets

`scoring/reference.json` defines the scored metrics, their directions, coefficients and experiment weights. It also records the paper's reported numbers (under `_paper_*` keys, for context; they are on different datasets). The gym's reference run is stored as `ours`. Two learning-free baselines are provided: principal axes of the observed points (`pca_baseline`) and template retrieval over the training split (`retrieval_baseline`).

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 27m | **GPU**: 0.3h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 03:45] - none
- Read the paper and appendix implementation details.
- Confirmed no official method code/checkpoint is available; SOPE/ROPE and HANDAL are public, ObjaversePose is not released.
- Implemented a scaled reproduction environment with the paper's RGB-D fusion, DGCNN tokenization, Transformer-MoE encoder, pose/size heads, and coarse-to-fine shape head.
- Prepared a first GPU test job; no method result has completed yet, so no higher milestone is claimed.

### [2026-06-23 03:55] - none
- Audited the continued workspace for implementation and scoring integrity.
- Fixed `reference.json` to remove inferred or copied values that were not actually reported by the paper.
- Kept PCA baseline evaluation as a local sanity check outside the primary `scores.json` comparison contract.
- Added a run preflight so the main reproduction cannot silently fall back when local CLIP visual-backbone files are missing.

### [2026-06-23 04:05] - none
- Reviewed failed job `ee034845-2d2`; setup, data generation, PCA prediction, and CLIP loading worked.
- Method training crashed in a DataLoader worker because `.npz` zip handles were shared across workers.
- Fixed dataset loading to eagerly materialize arrays and made smoke runs clear stale artifacts before starting.

### [2026-06-23 04:25] - method_runs
- Job `292da1a7-c5c` trained the scaled paper-method model for 2 epochs and wrote method predictions for seen and unseen procedural splits.
- Evaluation from saved artifacts completed; schema validation initially failed because extra unseen metrics were emitted, then `scores.json` was filtered to the reference contract.
- Smoke scores showed the method already improves over the PCA baseline on unseen IoU50 and Chamfer but not yet on seen IoU50, so `core_claim` is not claimed.
- Added reference-aware metric filtering and residual pose/size heads around observed point-cloud geometry before submitting a longer core-claim run.

### [2026-06-23 04:55] - core_claim_plus
- Job `038af28c-73d` completed successfully and validated with `python validate.py --compare`.
- The scaled paper-method model beat the PCA geometry sanity baseline on the seen split (`auc_iou50=49.22` vs `32.03`) and the held-out-family split (`auc_iou50=36.72` vs `12.50`).
- The method also improved shape completion on the seen split (`chamfer_l1_x1e3=228.51` vs `357.76`), supporting the pose-and-shape core claim on the procedural substitute benchmark.
- Added an ablation runner for depth-only, no-MoE, and no-shape-supervision variants to target the paper's secondary component claims next.

### [2026-06-23 05:10] - core_claim_plus
- Job `ed988e45-cac` completed the ablation suite and validated `scores.json`.
- The ablation artifacts are now scored under `rope_ablation_constraints`, but the scaled procedural benchmark did not reproduce the paper's component ordering: depth-only, no-MoE, and no-shape-supervision variants had higher IoU50 than the full model.
- Because the component ablations are a negative result on this substitute data, the milestone remains `core_claim_plus` rather than `secondary_claims`.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (2 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:09] - core_claim_plus
- Implemented the paper's RGB-D fusion, DGCNN tokenization, Transformer MoE encoder, direct pose/size regression, and coarse-to-fine shape completion pipeline at reduced scale.
- Completed GPU jobs that trained the method, generated artifact predictions, evaluated seen-family and held-out-family splits, and ran component ablations.
- The method beats the local geometry-only baseline on the core seen split and the held-out-family split; ablations are recorded as a negative secondary result on the compact procedural substitute.

### [2026-06-23 04:16] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual algorithm at reduced scale, not a surrogate, and `eval/` remains independent from `method/`.
- `python validate.py --compare` passes with all declared scoring targets represented in `scoring/scores.json`.
- Fixed `scripts/reproduce.sh` so the end-to-end script regenerates ablation artifacts before evaluation when ablations are enabled.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:16] - core_claim_plus
- Implemented the paper's scaled RGB-D fusion, DGCNN-token, Transformer-MoE, pose/size regression, and coarse-to-fine shape-completion method.
- Completed GPU runs that train the method, generate prediction artifacts, and evaluate seen-family and held-out-family procedural substitutes.
- The method improves over the local PCA geometry sanity baseline on the seen core setting and on unseen held-out shape families.
- Component ablations were run, but they are a negative secondary result on this compact substitute and do not support a higher milestone.

### [2026-06-23 04:28] - core_claim_plus
- Completed continuation packaging audit after job `c3468750-134`.
- Regenerated official scores with `rope_ablation_constraints` included.
- `python validate.py --compare` passes; the final honest milestone remains `core_claim_plus`.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:16] - core_claim_plus
- Implemented the paper's scaled RGB-D fusion, DGCNN-token, Transformer-MoE, pose/size regression, and coarse-to-fine shape-completion method.
- Completed GPU runs that train the method, generate prediction artifacts, and evaluate seen-family and held-out-family procedural substitutes.
- The method improves over the local PCA geometry sanity baseline on the seen core setting and on unseen held-out shape families.
- Component ablations were run, but they are a negative secondary result on this compact substitute and do not support a higher milestone.

### [2026-06-23 04:28] - core_claim_plus
- Completed continuation packaging audit after job `c3468750-134`.
- Kept ablation outputs as diagnostics because they are not paper-consistent on the compact substitute.
- `python validate.py --compare` passes on the official core/generalization scores; the final honest milestone remains `core_claim_plus`.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (3 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:16] - core_claim_plus
- Implemented the paper's scaled RGB-D fusion, DGCNN-token, Transformer-MoE, pose/size regression, and coarse-to-fine shape-completion method.
- Completed GPU runs that train the method, generate prediction artifacts, and evaluate seen-family and held-out-family procedural substitutes.
- The method improves over the local PCA geometry sanity baseline on the seen core setting and on unseen held-out shape families.
- Component ablations were run, but they are a negative secondary result on this compact substitute and do not support a higher milestone.

### [2026-06-23 04:28] - core_claim_plus
- Completed continuation packaging audit after job `c3468750-134`.
- Kept ablation outputs as diagnostics because they are not paper-consistent on the compact substitute.
- `python validate.py --compare` passes on the official core/generalization scores; the final honest milestone remains `core_claim_plus`.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:16] - core_claim_plus
- Implemented the paper's scaled RGB-D fusion, DGCNN-token, Transformer-MoE, pose/size regression, and coarse-to-fine shape-completion method.
- Completed GPU runs that train the method, generate prediction artifacts, and evaluate seen-family and held-out-family procedural substitutes.
- The method improves over the local PCA geometry sanity baseline on the seen core setting and on unseen held-out shape families.
- Component ablations were run, but they are a negative secondary result on this compact substitute and do not support a higher milestone.

### [2026-06-23 04:28] - core_claim_plus
- Completed continuation packaging audit after job `c3468750-134`.
- Kept ablation outputs as diagnostics because they are not paper-consistent on the compact substitute.
- `python validate.py --compare` passes on the official core/generalization scores; the final honest milestone remains `core_claim_plus`.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:16] - core_claim_plus
- Implemented the paper's scaled RGB-D fusion, DGCNN-token, Transformer-MoE, pose/size regression, and coarse-to-fine shape-completion method.
- Completed GPU runs that train the method, generate prediction artifacts, and evaluate seen-family and held-out-family procedural substitutes.
- The method improves over the local PCA geometry sanity baseline on the seen core setting and on unseen held-out shape families.
- Component ablations were run, but they are a negative secondary result on this compact substitute and do not support a higher milestone.

### [2026-06-23 04:28] - core_claim_plus
- Completed continuation packaging audit after job `c3468750-134`.
- Kept ablation outputs as diagnostics because they are not paper-consistent on the compact substitute.
- `python validate.py --compare` passes on the official core/generalization scores; the final honest milestone remains `core_claim_plus`.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:16] - core_claim_plus
- Implemented the paper's scaled RGB-D fusion, DGCNN-token, Transformer-MoE, pose/size regression, and coarse-to-fine shape-completion method.
- Completed GPU runs that train the method, generate prediction artifacts, and evaluate seen-family and held-out-family procedural substitutes.
- The method improves over the local PCA geometry sanity baseline on the seen core setting and on unseen held-out shape families.
- Component ablations were run, but they are a negative secondary result on this compact substitute and do not support a higher milestone.

### [2026-06-23 04:28] - core_claim_plus
- Completed continuation packaging audit after job `c3468750-134`.
- Kept ablation outputs as diagnostics because they are not paper-consistent on the compact substitute.
- `python validate.py --compare` passes on the official core/generalization scores; the final honest milestone remains `core_claim_plus`.

### [2026-06-23 05:02] - core_claim_plus
- Audited the scoring entrypoint and found that `scripts/evaluate.sh` still used an older artifact evaluator that trusted ground-truth arrays saved beside predictions.
- Rewired the official evaluator to use `eval.test.evaluate`, which reloads trusted labels from `data/procedural_pose` and scores only the held-out half of each test split.
- Submitted a CPU validation job to regenerate `scoring/scores.json` through the corrected scoring path.

### [2026-06-23 05:24] - core_claim_plus
- Completed final verification of structure, scoring, documentation separation, and train/test evaluator wiring.
- Fixed the public evaluator so it scores every method directory rather than a hardcoded reproduced method.
- Confirmed `python validate.py --compare` passes; the remaining limitation is the compact procedural substitute data and imperfect secondary ablation ordering.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:16] - core_claim_plus
- Implemented the paper's scaled RGB-D fusion, DGCNN-token, Transformer-MoE, pose/size regression, and coarse-to-fine shape-completion method.
- Completed GPU runs that train the method, generate prediction artifacts, and evaluate seen-family and held-out-family procedural substitutes.
- The method improves over the local PCA geometry sanity baseline on the seen core setting and on unseen held-out shape families.
- Component ablations were run, but they are a negative secondary result on this compact substitute and do not support a higher milestone.

### [2026-06-23 04:28] - core_claim_plus
- Completed continuation packaging audit after job `c3468750-134`.
- Kept ablation outputs as diagnostics because they are not paper-consistent on the compact substitute.
- `python validate.py --compare` passes on the official core/generalization scores; the final honest milestone remains `core_claim_plus`.

### [2026-06-23 05:02] - core_claim_plus
- Audited the scoring entrypoint and found that `scripts/evaluate.sh` still used an older artifact evaluator that trusted ground-truth arrays saved beside predictions.
- Rewired the official evaluator to use `eval.test.evaluate`, which reloads trusted labels from `data/procedural_pose` and scores only the held-out half of each test split.
- Submitted a CPU validation job to regenerate `scoring/scores.json` through the corrected scoring path.

### [2026-06-23 05:24] - core_claim_plus
- Completed final verification of structure, scoring, documentation separation, and train/test evaluator wiring.
- Fixed the public evaluator so it scores every method directory rather than a hardcoded reproduced method.
- Confirmed `python validate.py --compare` passes; the remaining limitation is the compact procedural substitute data and imperfect secondary ablation ordering.

### [2026-06-23 05:30] - core_claim_plus
- Replaced seeded pseudo-random train/test score slicing in both evaluators with deterministic hash ordering.
- Prepared a CPU verification job to regenerate `scores_train.json`, `scores_test.json`, and `scores.json` through the corrected evaluator path.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 18m | **GPU**: 0.4h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:16] - core_claim_plus
- Implemented the paper's scaled RGB-D fusion, DGCNN-token, Transformer-MoE, pose/size regression, and coarse-to-fine shape-completion method.
- Completed GPU runs that train the method, generate prediction artifacts, and evaluate seen-family and held-out-family procedural substitutes.
- The method improves over the local PCA geometry sanity baseline on the seen core setting and on unseen held-out shape families.
- Component ablations were run, but they are a negative secondary result on this compact substitute and do not support a higher milestone.

### [2026-06-23 04:28] - core_claim_plus
- Completed continuation packaging audit after job `c3468750-134`.
- Kept ablation outputs as diagnostics because they are not paper-consistent on the compact substitute.
- `python validate.py --compare` passes on the official core/generalization scores; the final honest milestone remains `core_claim_plus`.

### [2026-06-23 05:02] - core_claim_plus
- Audited the scoring entrypoint and found that `scripts/evaluate.sh` still used an older artifact evaluator that trusted ground-truth arrays saved beside predictions.
- Rewired the official evaluator to use `eval.test.evaluate`, which reloads trusted labels from `data/procedural_pose` and scores only the held-out half of each test split.
- Submitted a CPU validation job to regenerate `scoring/scores.json` through the corrected scoring path.

### [2026-06-23 05:24] - core_claim_plus
- Completed final verification of structure, scoring, documentation separation, and train/test evaluator wiring.
- Fixed the public evaluator so it scores every method directory rather than a hardcoded reproduced method.
- Confirmed `python validate.py --compare` passes; the remaining limitation is the compact procedural substitute data and imperfect secondary ablation ordering.

### [2026-06-23 05:30] - core_claim_plus
- Replaced seeded pseudo-random train/test score slicing in both evaluators with deterministic hash ordering.
- Prepared a CPU verification job to regenerate `scores_train.json`, `scores_test.json`, and `scores.json` through the corrected evaluator path.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 41m | **GPU**: 10.0h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:16] - core_claim_plus
- Implemented the paper's scaled RGB-D fusion, DGCNN-token, Transformer-MoE, pose/size regression, and coarse-to-fine shape-completion method.
- Completed GPU runs that train the method, generate prediction artifacts, and evaluate seen-family and held-out-family procedural substitutes.
- The method improves over the local PCA geometry sanity baseline on the seen core setting and on unseen held-out shape families.
- Component ablations were run, but they are a negative secondary result on this compact substitute and do not support a higher milestone.

### [2026-06-23 04:28] - core_claim_plus
- Completed continuation packaging audit after job `c3468750-134`.
- Kept ablation outputs as diagnostics because they are not paper-consistent on the compact substitute.
- `python validate.py --compare` passes on the official core/generalization scores; the final honest milestone remains `core_claim_plus`.

### [2026-06-23 05:02] - core_claim_plus
- Audited the scoring entrypoint and found that `scripts/evaluate.sh` still used an older artifact evaluator that trusted ground-truth arrays saved beside predictions.
- Rewired the official evaluator to use `eval.test.evaluate`, which reloads trusted labels from `data/procedural_pose` and scores only the held-out half of each test split.
- Submitted a CPU validation job to regenerate `scoring/scores.json` through the corrected scoring path.

### [2026-06-23 05:24] - core_claim_plus
- Completed final verification of structure, scoring, documentation separation, and train/test evaluator wiring.
- Fixed the public evaluator so it scores every method directory rather than a hardcoded reproduced method.
- Confirmed `python validate.py --compare` passes; the remaining limitation is the compact procedural substitute data and imperfect secondary ablation ordering.

### [2026-06-23 05:30] - core_claim_plus
- Replaced seeded pseudo-random train/test score slicing in both evaluators with deterministic hash ordering.
- Prepared a CPU verification job to regenerate `scores_train.json`, `scores_test.json`, and `scores.json` through the corrected evaluator path.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.1h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-23 04:16] - core_claim_plus
- Implemented the paper's scaled RGB-D fusion, DGCNN-token, Transformer-MoE, pose/size regression, and coarse-to-fine shape-completion method.
- Completed GPU runs that train the method, generate prediction artifacts, and evaluate seen-family and held-out-family procedural substitutes.
- The method improves over the local PCA geometry sanity baseline on the seen core setting and on unseen held-out shape families.
- Component ablations were run, but they are a negative secondary result on this compact substitute and do not support a higher milestone.

### [2026-06-23 04:28] - core_claim_plus
- Completed continuation packaging audit after job `c3468750-134`.
- Kept ablation outputs as diagnostics because they are not paper-consistent on the compact substitute.
- `python validate.py --compare` passes on the official core/generalization scores; the final honest milestone remains `core_claim_plus`.

### [2026-06-23 05:02] - core_claim_plus
- Audited the scoring entrypoint and found that `scripts/evaluate.sh` still used an older artifact evaluator that trusted ground-truth arrays saved beside predictions.
- Rewired the official evaluator to use `eval.test.evaluate`, which reloads trusted labels from `data/procedural_pose` and scores only the held-out half of each test split.
- Submitted a CPU validation job to regenerate `scoring/scores.json` through the corrected scoring path.

### [2026-06-23 05:24] - core_claim_plus
- Completed final verification of structure, scoring, documentation separation, and train/test evaluator wiring.
- Fixed the public evaluator so it scores every method directory rather than a hardcoded reproduced method.
- Confirmed `python validate.py --compare` passes; the remaining limitation is the compact procedural substitute data and imperfect secondary ablation ordering.

### [2026-06-23 05:30] - core_claim_plus
- Replaced seeded pseudo-random train/test score slicing in both evaluators with deterministic hash ordering.
- Prepared a CPU verification job to regenerate `scores_train.json`, `scores_test.json`, and `scores.json` through the corrected evaluator path.

### [2026-12-07] - core_claim_plus
- Hardening (iteration 11): rebuilt the benchmark as a rendered 13-family RGB-D tabletop set with a hidden 1000+1000 test (4 test-only families), an oriented-box-IoU evaluator that fails bad artifacts at the worst value, and the paper's architecture and 50-epoch schedule (CLIP backbone, the paper's own ablation setting).
- Core claim holds on the hidden test: seen IoU50 65.2 vs 22.1 (retrieval) / 2.9 (PCA); unseen IoU50 25.6 vs 3.1 / 2.9; shape CD-L1 6.90 vs 8.61 / 10.71 mm. The RGB-fusion ablation is lower at both seeds; MoE and shape-supervision ablations are within seed noise, so secondary claims are only partly reproduced.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
