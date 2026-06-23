# Paper's Method

## Key Contribution

The paper proposes a unified, category-agnostic RGB-D network that predicts 6D pose, size, and complete shape in one forward pass without templates, CAD models, reference views, or category labels at inference.

## Approach

The model extracts dense frozen visual features from RADIOv2.5, indexes those features at each observed 3D point's image projection, and concatenates them with point coordinates. A DGCNN-style encoder downsamples the fused points into object tokens. Transformer blocks with top-k Mixture-of-Experts feed-forward layers aggregate global shape and pose information. Parallel heads directly regress rotation in the continuous 6D representation, translation, and size, while a shape branch predicts candidate points, ranks and selects a coarse shape fused with partial observations, and expands each selected point by local folding into a dense reconstruction.

Training uses Smooth L1 losses for pose and size, symmetry-aware rotation targets when applicable, and L1 Chamfer losses for coarse and dense reconstruction. The paper trains on synthetic SOPE and evaluates on SOPE, ROPE, ObjaversePose, and HANDAL.

## Main Claims

The central claim is that a single reference-free RGB-D network can jointly estimate pose, size, and shape across categories and generalize to unseen objects. Secondary claims are that dense RGB-depth fusion, MoE specialization, and shape supervision each improve performance while keeping inference efficient.
