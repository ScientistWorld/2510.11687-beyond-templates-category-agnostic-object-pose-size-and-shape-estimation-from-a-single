# Evaluation

## Metrics

Pose and size are evaluated with 3D bounding-box IoU success rates at 0.25, 0.50, and 0.75. Rotation and translation are evaluated with joint success rates at 5 degrees / 2 cm and 10 degrees / 5 cm, plus mean rotation error in degrees and mean translation error in centimeters. Shape completion is evaluated with L1 Chamfer distance multiplied by 1000.

## Baselines and Targets

The published targets for comparable pose, size, and shape metrics are recorded in `scoring/reference.json`. This gym also includes a simple partial-point-cloud baseline as a local sanity check. The primary reproduced comparison is whether a reference-free solver improves pose-size alignment and shape completion on the procedural seen and held-out splits.

## Evaluation Protocol

Methods must write prediction artifacts under `checkpoints/predictions/<method>/<split>.npz` containing `pred_rotation`, `pred_translation`, `pred_size`, and `pred_dense`. `scripts/evaluate.sh` reads these artifacts, reloads trusted labels from `data/procedural_pose`, and writes `scoring/scores.json`; it does not rerun training or import method code. The same generated data splits are used for all methods.
