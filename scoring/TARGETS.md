# Targets

Every target below is a scored metric in `scoring/scores_test.json` (and `scores_train.json` on the public validation splits).

## sope_seen_pose_shape

- `auc_iou50` (primary), `auc_iou25`, `auc_iou75`: oriented 3D box IoU AUCs, higher is better.
- `vus_5deg_2cm`, `vus_10deg_5cm`: joint rotation/translation success volumes, higher is better.
- `mean_rot_deg` (symmetry-aware), `mean_trans_cm`: lower is better.
- `chamfer_l1_x1e3`: complete-shape CD-L1 in mm, lower is better. This is the constraint that keeps pose improvements honest about shape.

## objaverse_unseen_generalization

- `auc_iou50` (primary), `auc_iou25`, `auc_iou75`: higher is better.
- `mean_trans_cm`, `chamfer_l1_x1e3`: lower is better.

## Reference levels (hidden test, stored reference run)

| experiment | auc_iou50 | auc_iou75 | mean_rot_deg | chamfer_l1_x1e3 |
|---|---|---|---|---|
| seen | 65.2 | 36.1 | 5.9 | 6.90 |
| unseen | 25.6 | 5.2 | n/a | 10.59 |

Both experiments leave large headroom: no metric is near its bound, and a longer-trained version of the same method already scores clearly higher. The paper's own numbers (different datasets and scale) are kept for context under `_paper_*` keys in `reference.json`; they are not targets.

The constraint side is part of the target. A valid improvement keeps the complete-shape error and the reference-free setting (see `CONSTRAINTS.md`); every metric is scored, so gains on boxes bought with worse shapes or poses are not free.
