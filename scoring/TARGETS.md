# Targets

Optimize `auc_iou50` first on `sope_seen_pose_shape`, then preserve performance on `objaverse_unseen_generalization`.

Reported metrics:

- `auc_iou25`, `auc_iou50`, `auc_iou75`: higher is better.
- `vus_5deg_2cm`, `vus_5deg_5cm`, `vus_10deg_5cm`: higher is better.
- `mean_rot_deg`, `mean_trans_cm`: lower is better.
- `chamfer_l1_x1e3`: lower is better.

The core target is not just pose alignment. A valid improvement must also report shape reconstruction and cannot ignore the reference-free constraint.

The paper's ROPE component ablations are retained in `scoring/reference.json` and can be generated as `tmp/ablation_diagnostics.json`. They are not official optimization targets for this scaled procedural gym because the completed run showed their magnitudes are not paper-consistent.
