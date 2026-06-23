# Targets

Optimize `auc_iou50` first on `sope_seen_pose_shape`, then preserve performance on `objaverse_unseen_generalization`.

Reported metrics:

- `auc_iou25`, `auc_iou50`, `auc_iou75`: higher is better.
- `vus_5deg_2cm`, `vus_5deg_5cm`, `vus_10deg_5cm`: higher is better.
- `mean_rot_deg`, `mean_trans_cm`: lower is better.
- `chamfer_l1_x1e3`: lower is better.

The core target is not just pose alignment. A valid improvement must also report shape reconstruction and cannot ignore the reference-free constraint.

The paper's ROPE component ablations are retained as `rope_ablation_constraints` scores when the corresponding prediction artifacts exist. They are constraint metrics, not a higher-milestone claim for the current reproduction, because the completed run showed their ordering is not paper-consistent on the compact procedural substitute.
