# Experiments

## sope_seen_pose_shape

Measures pose, size, and complete-shape prediction on object families seen during training. This is the minimum experiment for the core claim because it checks both the benefit metrics and the shape-completion constraint.

## objaverse_unseen_generalization

Measures the same output contract on held-out object families. It is a scaled substitute for the paper's unavailable ObjaversePose release and tests whether a method learned category-agnostic behavior rather than memorizing training families.

## Diagnostic Ablations

The completed reproduction also generated component-ablation prediction artifacts. These are intentionally kept as diagnostics rather than official score targets because their ordering does not match the paper on the compact procedural substitute.
