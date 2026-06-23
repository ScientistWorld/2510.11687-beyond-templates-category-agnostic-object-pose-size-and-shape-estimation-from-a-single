# Experiments

## sope_seen_pose_shape

Measures pose, size, and complete-shape prediction on object families seen during training. This is the minimum experiment for the core claim because it checks both the benefit metrics and the shape-completion constraint.

## rope_ablation_constraints

Records the paper's ablation targets for the components that should matter: RGB-depth input, expert routing, and shape supervision. The current procedural reproduction includes these results when prediction artifacts exist, but treats them as a negative secondary result because the ablation ordering did not match the paper closely enough to support the secondary claim.

## objaverse_unseen_generalization

Measures the same output contract on held-out object families. It is a scaled substitute for the paper's unavailable ObjaversePose release and tests whether a method learned category-agnostic behavior rather than memorizing training families.
