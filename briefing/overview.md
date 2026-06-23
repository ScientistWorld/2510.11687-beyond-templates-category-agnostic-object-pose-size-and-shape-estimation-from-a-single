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
