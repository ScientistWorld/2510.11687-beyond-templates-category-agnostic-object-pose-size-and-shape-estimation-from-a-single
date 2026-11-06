# Beyond 'Templates': Category-Agnostic Object Pose, Size, and Shape Estimation from a Single View

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.11687"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.11687-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.11687](https://arxiv.org/abs/2510.11687) |
|:---|:---|
| **Domain** | Computer Vision / 6D Object Pose and Shape Estimation |
| **TL;DR** | The paper replaces template- or CAD-dependent pose pipelines with a single RGB-D model that jointly predicts pose, size, and dense shape for many object categories. |

## Summary

The paper addresses reference-free 6D object understanding from one RGB-D crop. Its model fuses frozen dense visual features with partial point clouds, encodes them using DGCNN tokens and Transformer-MoE blocks, and jointly decodes pose, size, and complete shape. The reported experiments show strong SOPE/ROPE performance, better held-out-category generalization on ObjaversePose and HANDAL, and ablations supporting RGB fusion, MoE, and shape supervision.

## Problem

Estimate an object's 6D pose, 3D size, and complete 3D shape from a single segmented RGB-D observation. A valid solver receives one RGB crop, a partial object point cloud, and point-to-image correspondences, then predicts the object rotation, translation, metric extents, and a dense complete point cloud.

## The paper's method

The paper proposes a unified, category-agnostic RGB-D network that predicts 6D pose, size, and complete shape in one forward pass without templates, CAD models, reference views, or category labels at inference.

## Key results of the paper

- On SOPE, the paper reports IoU50 AUC of 39.8 for the proposed method versus 31.9 for GenPose++.
- On ROPE, the paper reports IoU50 AUC of 26.1 and 28 FPS for its reference-free one-pass model.
- On SOPE shape completion, the paper reports Chamfer-L1 of 5.93 x 10^-3, much lower than Pointr/AdaPointr-style shape baselines.

## Run it

```bash
pip install sciworld
sw research 2510.11687 --mode innovate --agent claude-code
sw evaluate 2510.11687
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

