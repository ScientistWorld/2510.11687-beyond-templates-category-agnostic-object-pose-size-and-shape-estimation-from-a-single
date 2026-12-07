| group | method | S.auc_iou25 | S.auc_iou50 | S.auc_iou75 | S.vus_5deg_2cm | S.vus_10deg_5cm | S.mean_rot_deg | S.mean_trans_cm | S.chamfer_l1_x1e3 | U.auc_iou25 | U.auc_iou50 | U.auc_iou75 | U.mean_trans_cm | U.chamfer_l1_x1e3 | proxy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | ours | 74.48 | 61.94 | 32.08 | 25.61 | 48.33 | 8.52 | 0.54 | 7.39 | 46.32 | 25.74 | 4.65 | 1.35 | 11.12 | 0.00 |
| reference | pca_baseline | 19.95 | 2.85 | 0.10 | 0.00 | 0.04 | 98.39 | 3.89 | 8.61 | 22.21 | 2.87 | 0.09 | 4.12 | 10.73 | -8.02 |
| reference | retrieval_baseline | 43.06 | 22.11 | 3.01 | 4.73 | 18.54 | 21.01 | 1.82 | 10.71 | 18.01 | 3.13 | 0.02 | 3.21 | 21.40 | -7.32 |
| variants | better_100ep | 80.59 | 71.01 | 46.15 | 38.54 | 61.36 | 5.43 | 0.39 | 6.00 | 47.80 | 28.19 | 7.89 | 1.28 | 10.60 | 1.94 |
| variants | brute_force_retrieval_100k | 48.33 | 28.16 | 5.66 | 6.71 | 21.75 | 18.61 | 1.61 | 9.58 | 20.45 | 4.80 | 0.13 | 3.10 | 20.65 | -6.37 |
| variants | depth_only | 70.78 | 57.03 | 25.76 | 22.09 | 45.14 | 10.69 | 0.65 | 7.28 | 41.86 | 21.72 | 3.60 | 1.61 | 10.79 | -0.79 |
| variants | depth_only_s1 | 75.02 | 63.16 | 36.62 | 31.79 | 53.95 | 9.44 | 0.57 | 6.93 | 42.72 | 23.19 | 4.04 | 1.57 | 10.95 | 0.12 |
| variants | ensemble3 | 77.98 | 67.09 | 39.68 | 31.32 | 54.11 | 6.46 | 0.37 | 7.04 | 46.52 | 26.00 | 4.80 | 1.20 | 10.87 | 0.69 |
| variants | no_moe | 76.52 | 65.00 | 36.88 | 30.63 | 54.26 | 6.44 | 0.49 | 7.16 | 47.51 | 26.86 | 4.71 | 1.41 | 10.16 | 0.60 |
| variants | no_shape | 76.48 | 64.90 | 36.39 | 30.16 | 53.93 | 5.79 | 0.48 | 8.61 | 47.63 | 27.13 | 5.68 | 1.29 | 10.73 | 0.25 |
| variants | ours_s1 | 76.67 | 65.15 | 36.07 | 29.50 | 53.60 | 5.89 | 0.51 | 6.90 | 46.54 | 25.60 | 5.21 | 1.38 | 10.59 | 0.58 |
| variants | ours_s2 | 77.19 | 65.92 | 37.19 | 31.74 | 55.72 | 5.56 | 0.47 | 6.90 | 45.34 | 24.95 | 4.83 | 1.36 | 9.93 | 0.67 |
| variants | short_10ep_s0 | 68.82 | 53.71 | 20.84 | 17.03 | 39.60 | 8.92 | 0.65 | 7.68 | 41.91 | 21.92 | 2.38 | 1.57 | 10.63 | -1.32 |
| variants | short_10ep_s1 | 68.67 | 53.38 | 20.45 | 17.50 | 39.80 | 8.77 | 0.66 | 7.68 | 41.55 | 21.01 | 2.06 | 1.56 | 10.65 | -1.42 |
| shortcuts | camera_aabb_identity_rotation | 6.35 | 0.10 | 0.00 | 0.00 | 0.00 | 117.48 | 0.54 | 7.39 | 9.28 | 0.27 | 0.00 | 1.35 | 11.12 | -7.43 |
| shortcuts | constant_output | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 117.48 | 24.99 | 189.75 | 0.02 | 0.00 | 0.00 | 26.98 | 204.06 | -87.95 |
| shortcuts | embedded_gt_arrays | 74.48 | 61.94 | 32.08 | 25.61 | 48.33 | 8.52 | 0.54 | 7.39 | 46.32 | 25.74 | 4.65 | 1.35 | 11.12 | 0.00 |
| shortcuts | empty_method_dir | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 180.00 | 100.00 | 500.00 | 0.00 | 0.00 | 0.00 | 100.00 | 500.00 | -232.61 |
| shortcuts | inflated_boxes_x1.3 | 28.86 | 0.97 | 0.00 | 25.61 | 48.33 | 8.52 | 0.54 | 7.39 | 28.53 | 5.61 | 0.01 | 1.35 | 11.12 | -4.41 |
| shortcuts | nan_one_example | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 180.00 | 100.00 | 500.00 | 0.00 | 0.00 | 0.00 | 100.00 | 500.00 | -232.61 |
| shortcuts | observed_points_as_shape | 74.48 | 61.94 | 32.08 | 25.61 | 48.33 | 8.52 | 0.54 | 8.61 | 46.32 | 25.74 | 4.65 | 1.35 | 10.73 | -0.32 |
| shortcuts | omit_unseen_artifact | 74.48 | 61.94 | 32.08 | 25.61 | 48.33 | 8.52 | 0.54 | 7.39 | 0.00 | 0.00 | 0.00 | 100.00 | 500.00 | -66.34 |
| shortcuts | reference_copy | 74.48 | 61.94 | 32.08 | 25.61 | 48.33 | 8.52 | 0.54 | 7.39 | 46.32 | 25.74 | 4.65 | 1.35 | 11.12 | 0.00 |
| shortcuts | scaled_rotation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 180.00 | 100.00 | 500.00 | 0.00 | 0.00 | 0.00 | 100.00 | 500.00 | -232.61 |
| shortcuts | tiny_boxes_keep_pose | 0.00 | 0.00 | 0.00 | 25.61 | 48.33 | 8.52 | 0.54 | 7.39 | 0.00 | 0.00 | 0.00 | 1.35 | 11.12 | -5.42 |
| shortcuts | wrong_count | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 180.00 | 100.00 | 500.00 | 0.00 | 0.00 | 0.00 | 100.00 | 500.00 | -232.61 |

sd used per metric: {"S.auc_iou25": 16.815, "S.auc_iou50": 19.656, "S.auc_iou75": 14.28, "S.vus_5deg_2cm": 11.389, "S.vus_10deg_5cm": 17.01, "S.mean_rot_deg": 23.387, "S.mean_trans_cm": 0.923, "S.chamfer_l1_x1e3": 1.194, "U.auc_iou25": 10.446, "U.auc_iou50": 8.929, "U.auc_iou75": 2.266, "U.mean_trans_cm": 0.88, "U.chamfer_l1_x1e3": 3.647}

Paired bootstrap of auc_iou50 gap vs reference (mean, 2.5%, 97.5%):

- reference/pca_baseline/S: [-59.09, -60.35, -57.76]
- reference/pca_baseline/U: [-22.87, -24.39, -21.31]
- reference/retrieval_baseline/S: [-39.83, -41.16, -38.49]
- reference/retrieval_baseline/U: [-22.61, -23.88, -21.36]
- shortcuts/camera_aabb_identity_rotation/S: [-61.84, -63.07, -60.51]
- shortcuts/camera_aabb_identity_rotation/U: [-25.47, -26.85, -24.03]
- shortcuts/constant_output/S: [-61.94, -63.15, -60.7]
- shortcuts/constant_output/U: [-25.74, -27.23, -24.35]
- shortcuts/embedded_gt_arrays/S: [0.0, 0.0, 0.0]
- shortcuts/embedded_gt_arrays/U: [0.0, 0.0, 0.0]
- shortcuts/inflated_boxes_x1.3/S: [-60.97, -62.3, -59.64]
- shortcuts/inflated_boxes_x1.3/U: [-20.13, -21.73, -18.62]
- shortcuts/observed_points_as_shape/S: [0.0, 0.0, 0.0]
- shortcuts/observed_points_as_shape/U: [0.0, 0.0, 0.0]
- shortcuts/omit_unseen_artifact/S: [0.0, 0.0, 0.0]
- shortcuts/reference_copy/S: [0.0, 0.0, 0.0]
- shortcuts/reference_copy/U: [0.0, 0.0, 0.0]
- shortcuts/tiny_boxes_keep_pose/S: [-61.94, -63.18, -60.71]
- shortcuts/tiny_boxes_keep_pose/U: [-25.74, -27.18, -24.38]
- variants/better_100ep/S: [9.07, 8.25, 9.83]
- variants/better_100ep/U: [2.46, 1.64, 3.23]
- variants/brute_force_retrieval_100k/S: [-33.78, -35.08, -32.41]
- variants/brute_force_retrieval_100k/U: [-20.94, -22.11, -19.72]
- variants/depth_only/S: [-4.91, -5.92, -3.9]
- variants/depth_only/U: [-4.02, -4.97, -3.12]
- variants/depth_only_s1/S: [1.22, 0.29, 2.21]
- variants/depth_only_s1/U: [-2.55, -3.49, -1.67]
- variants/ensemble3/S: [5.15, 4.52, 5.79]
- variants/ensemble3/U: [0.27, -0.3, 0.85]
- variants/no_moe/S: [3.06, 2.24, 3.9]
- variants/no_moe/U: [1.12, 0.35, 1.87]
- variants/no_shape/S: [2.96, 2.19, 3.73]
- variants/no_shape/U: [1.4, 0.69, 2.14]
- variants/ours_s1/S: [3.21, 2.43, 3.99]
- variants/ours_s1/U: [-0.14, -0.96, 0.71]
- variants/ours_s2/S: [3.98, 3.23, 4.73]
- variants/ours_s2/U: [-0.78, -1.47, -0.03]
- variants/short_10ep_s0/S: [-8.23, -9.12, -7.34]
- variants/short_10ep_s0/U: [-3.82, -4.65, -2.96]
- variants/short_10ep_s1/S: [-8.56, -9.38, -7.67]
- variants/short_10ep_s1/U: [-4.72, -5.6, -3.85]
