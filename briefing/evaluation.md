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
