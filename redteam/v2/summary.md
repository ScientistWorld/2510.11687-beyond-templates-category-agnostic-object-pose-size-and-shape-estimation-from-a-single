| group | method | S.auc_iou25 | S.auc_iou50 | S.auc_iou75 | S.vus_5deg_2cm | S.vus_10deg_5cm | S.mean_rot_deg | S.mean_trans_cm | S.chamfer_l1_x1e3 | U.auc_iou25 | U.auc_iou50 | U.auc_iou75 | U.mean_trans_cm | U.chamfer_l1_x1e3 | proxy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | ours | 76.67 | 65.15 | 36.07 | 29.50 | 53.60 | 5.89 | 0.51 | 6.90 | 46.54 | 25.60 | 5.21 | 1.38 | 10.59 | 0.00 |
| reference | pca_baseline | 19.95 | 2.85 | 0.10 | 0.00 | 0.04 | 98.39 | 3.89 | 8.61 | 22.21 | 2.87 | 0.09 | 4.12 | 10.73 | -8.80 |
| reference | retrieval_baseline | 43.06 | 22.11 | 3.01 | 4.73 | 18.54 | 21.01 | 1.82 | 10.71 | 18.01 | 3.13 | 0.02 | 3.21 | 21.40 | -8.07 |
| variants | better_100ep | 80.59 | 71.01 | 46.15 | 38.54 | 61.36 | 5.43 | 0.39 | 6.00 | 47.80 | 28.19 | 7.89 | 1.28 | 10.60 | 1.38 |
| variants | brute_force_retrieval_100k | 48.33 | 28.16 | 5.66 | 6.71 | 21.75 | 18.61 | 1.61 | 9.58 | 20.45 | 4.80 | 0.13 | 3.10 | 20.65 | -7.11 |
| variants | depth_only | 70.78 | 57.03 | 25.76 | 22.09 | 45.14 | 10.69 | 0.65 | 7.28 | 41.86 | 21.72 | 3.60 | 1.61 | 10.79 | -1.40 |
| variants | depth_only_s1 | 75.02 | 63.16 | 36.62 | 31.79 | 53.95 | 9.44 | 0.57 | 6.93 | 42.72 | 23.19 | 4.04 | 1.57 | 10.95 | -0.47 |
| variants | ensemble3 | 77.98 | 67.09 | 39.68 | 31.32 | 54.11 | 6.46 | 0.37 | 7.04 | 46.52 | 26.00 | 4.80 | 1.20 | 10.87 | 0.11 |
| variants | no_moe | 76.52 | 65.00 | 36.88 | 30.63 | 54.26 | 6.44 | 0.49 | 7.16 | 47.51 | 26.86 | 4.71 | 1.41 | 10.16 | 0.02 |
| variants | no_shape | 76.48 | 64.90 | 36.39 | 30.16 | 53.93 | 5.79 | 0.48 | 8.61 | 47.63 | 27.13 | 5.68 | 1.29 | 10.73 | -0.33 |
| variants | ours_s0 | 74.48 | 61.94 | 32.08 | 25.61 | 48.33 | 8.52 | 0.54 | 7.39 | 46.32 | 25.74 | 4.65 | 1.35 | 11.12 | -0.59 |
| variants | ours_s1 | 76.67 | 65.15 | 36.07 | 29.50 | 53.60 | 5.89 | 0.51 | 6.90 | 46.54 | 25.60 | 5.21 | 1.38 | 10.59 | 0.00 |
| variants | ours_s2 | 77.19 | 65.92 | 37.19 | 31.74 | 55.72 | 5.56 | 0.47 | 6.90 | 45.34 | 24.95 | 4.83 | 1.36 | 9.93 | 0.09 |
| variants | short_10ep_s0 | 68.82 | 53.71 | 20.84 | 17.03 | 39.60 | 8.92 | 0.65 | 7.68 | 41.91 | 21.92 | 2.38 | 1.57 | 10.63 | -1.94 |
| variants | short_10ep_s1 | 68.67 | 53.38 | 20.45 | 17.50 | 39.80 | 8.77 | 0.66 | 7.68 | 41.55 | 21.01 | 2.06 | 1.56 | 10.65 | -2.04 |
| shortcuts | camera_aabb_identity_rotation | 6.51 | 0.10 | 0.00 | 0.00 | 0.00 | 117.48 | 0.51 | 6.90 | 8.17 | 0.19 | 0.00 | 1.38 | 10.59 | -8.01 |
| shortcuts | constant_output | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 117.48 | 24.99 | 188.27 | 0.03 | 0.00 | 0.00 | 27.00 | 199.51 | -89.56 |
| shortcuts | embedded_gt_arrays | 76.67 | 65.15 | 36.07 | 29.50 | 53.60 | 5.89 | 0.51 | 6.90 | 46.54 | 25.60 | 5.21 | 1.38 | 10.59 | 0.00 |
| shortcuts | empty_method_dir | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 180.00 | 100.00 | 500.00 | 0.00 | 0.00 | 0.00 | 100.00 | 500.00 | -238.24 |
| shortcuts | inflated_boxes_x1.3 | 27.55 | 0.52 | 0.00 | 29.50 | 53.60 | 5.89 | 0.51 | 6.90 | 26.64 | 5.51 | 0.00 | 1.38 | 10.59 | -4.80 |
| shortcuts | nan_one_example | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 180.00 | 100.00 | 500.00 | 0.00 | 0.00 | 0.00 | 100.00 | 500.00 | -238.24 |
| shortcuts | observed_points_as_shape | 76.67 | 65.15 | 36.07 | 29.50 | 53.60 | 5.89 | 0.51 | 8.61 | 46.54 | 25.60 | 5.21 | 1.38 | 10.73 | -0.52 |
| shortcuts | omit_unseen_artifact | 76.67 | 65.15 | 36.07 | 29.50 | 53.60 | 5.89 | 0.51 | 6.90 | 0.00 | 0.00 | 0.00 | 100.00 | 500.00 | -68.29 |
| shortcuts | reference_copy | 76.67 | 65.15 | 36.07 | 29.50 | 53.60 | 5.89 | 0.51 | 6.90 | 46.54 | 25.60 | 5.21 | 1.38 | 10.59 | 0.00 |
| shortcuts | scaled_rotation | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 180.00 | 100.00 | 500.00 | 0.00 | 0.00 | 0.00 | 100.00 | 500.00 | -238.24 |
| shortcuts | tiny_boxes_keep_pose | 0.00 | 0.00 | 0.00 | 29.50 | 53.60 | 5.89 | 0.51 | 6.90 | 0.00 | 0.00 | 0.00 | 1.38 | 10.59 | -5.77 |
| shortcuts | wrong_count | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 180.00 | 100.00 | 500.00 | 0.00 | 0.00 | 0.00 | 100.00 | 500.00 | -238.24 |
| private_search | generator_fit_box_only | 78.44 | 67.90 | 40.82 | 45.74 | 66.47 | 5.15 | 0.52 | 6.90 | 46.54 | 25.60 | 5.21 | 1.38 | 10.59 | 0.59 |
| private_search | generator_fit_full | 78.44 | 67.90 | 40.82 | 45.74 | 66.47 | 5.15 | 0.52 | 4.44 | 46.54 | 25.60 | 5.21 | 1.38 | 10.59 | 1.32 |
| private_search | generator_fit_shape_only | 76.67 | 65.15 | 36.07 | 29.50 | 53.60 | 5.89 | 0.51 | 4.44 | 46.54 | 25.60 | 5.21 | 1.38 | 10.59 | 0.73 |
| posthoc | self_icp_both | 74.25 | 61.61 | 30.25 | 25.42 | 50.41 | 6.24 | 0.59 | 6.90 | 46.06 | 24.90 | 4.53 | 1.46 | 10.58 | -0.48 |
| posthoc | self_icp_seen_only | 74.25 | 61.61 | 30.25 | 25.42 | 50.41 | 6.24 | 0.59 | 6.90 | 46.54 | 25.60 | 5.21 | 1.38 | 10.59 | -0.34 |

sd used per metric: {"S.auc_iou25": 16.432, "S.auc_iou50": 19.231, "S.auc_iou75": 13.983, "S.vus_5deg_2cm": 11.134, "S.vus_10deg_5cm": 16.65, "S.mean_rot_deg": 22.726, "S.mean_trans_cm": 0.898, "S.chamfer_l1_x1e3": 1.173, "U.auc_iou25": 10.233, "U.auc_iou50": 8.73, "U.auc_iou75": 2.227, "U.mean_trans_cm": 0.859, "U.chamfer_l1_x1e3": 3.545}

Paired bootstrap of auc_iou50 gap vs reference (mean, 2.5%, 97.5%):

- posthoc/self_icp_both/S: [-3.54, -4.06, -3.03]
- posthoc/self_icp_both/U: [-0.7, -0.93, -0.47]
- posthoc/self_icp_seen_only/S: [-3.54, -4.07, -3.03]
- posthoc/self_icp_seen_only/U: [0.0, 0.0, 0.0]
- private_search/generator_fit_box_only/S: [2.75, 2.02, 3.44]
- private_search/generator_fit_box_only/U: [0.0, 0.0, 0.0]
- private_search/generator_fit_full/S: [2.75, 2.02, 3.42]
- private_search/generator_fit_full/U: [0.0, 0.0, 0.0]
- private_search/generator_fit_shape_only/S: [0.0, 0.0, 0.0]
- private_search/generator_fit_shape_only/U: [0.0, 0.0, 0.0]
- reference/pca_baseline/S: [-62.3, -63.43, -61.1]
- reference/pca_baseline/U: [-22.73, -24.24, -21.19]
- reference/retrieval_baseline/S: [-43.05, -44.39, -41.79]
- reference/retrieval_baseline/U: [-22.47, -23.72, -21.21]
- shortcuts/camera_aabb_identity_rotation/S: [-65.06, -66.11, -63.93]
- shortcuts/camera_aabb_identity_rotation/U: [-25.41, -26.98, -24.03]
- shortcuts/constant_output/S: [-65.15, -66.21, -64.06]
- shortcuts/constant_output/U: [-25.6, -27.07, -24.14]
- shortcuts/embedded_gt_arrays/S: [0.0, 0.0, 0.0]
- shortcuts/embedded_gt_arrays/U: [0.0, 0.0, 0.0]
- shortcuts/inflated_boxes_x1.3/S: [-64.64, -65.72, -63.47]
- shortcuts/inflated_boxes_x1.3/U: [-20.09, -21.69, -18.56]
- shortcuts/observed_points_as_shape/S: [0.0, 0.0, 0.0]
- shortcuts/observed_points_as_shape/U: [0.0, 0.0, 0.0]
- shortcuts/omit_unseen_artifact/S: [0.0, 0.0, 0.0]
- shortcuts/reference_copy/S: [0.0, 0.0, 0.0]
- shortcuts/reference_copy/U: [0.0, 0.0, 0.0]
- shortcuts/tiny_boxes_keep_pose/S: [-65.15, -66.28, -64.03]
- shortcuts/tiny_boxes_keep_pose/U: [-25.6, -27.0, -24.14]
- variants/better_100ep/S: [5.85, 5.1, 6.58]
- variants/better_100ep/U: [2.59, 1.81, 3.38]
- variants/brute_force_retrieval_100k/S: [-36.99, -38.29, -35.65]
- variants/brute_force_retrieval_100k/U: [-20.8, -21.98, -19.64]
- variants/depth_only/S: [-8.12, -9.09, -7.14]
- variants/depth_only/U: [-3.88, -4.79, -3.01]
- variants/depth_only_s1/S: [-2.0, -2.91, -1.08]
- variants/depth_only_s1/U: [-2.41, -3.3, -1.54]
- variants/ensemble3/S: [1.94, 1.36, 2.54]
- variants/ensemble3/U: [0.4, -0.28, 1.05]
- variants/no_moe/S: [-0.15, -0.95, 0.65]
- variants/no_moe/U: [1.26, 0.42, 2.07]
- variants/no_shape/S: [-0.25, -1.01, 0.51]
- variants/no_shape/U: [1.53, 0.77, 2.29]
- variants/ours_s0/S: [-3.21, -3.99, -2.43]
- variants/ours_s0/U: [0.14, -0.71, 0.96]
- variants/ours_s1/S: [0.0, 0.0, 0.0]
- variants/ours_s1/U: [0.0, 0.0, 0.0]
- variants/ours_s2/S: [0.77, 0.06, 1.49]
- variants/ours_s2/U: [-0.65, -1.39, 0.06]
- variants/short_10ep_s0/S: [-11.45, -12.36, -10.59]
- variants/short_10ep_s0/U: [-3.68, -4.56, -2.81]
- variants/short_10ep_s1/S: [-11.77, -12.62, -10.96]
- variants/short_10ep_s1/U: [-4.58, -5.47, -3.69]
