# Problem Definition

## Research Question

Estimate an object's 6D pose, 3D size, and complete 3D shape from a single segmented RGB-D observation. A valid solver receives one RGB crop, a partial object point cloud, and point-to-image correspondences, then predicts the object rotation, translation, metric extents, and a dense complete point cloud.

## Why It Matters

Robots and embodied systems need object geometry and pose for grasping, manipulation, and scene understanding. Practical systems should work for many categories without instance-specific CAD models, templates, reference views, or category labels at test time.

## Success Criteria

A successful solution should produce accurate 3D bounding-box alignment, low rotation and translation error, and faithful complete shape reconstruction on seen and held-out object families. It should also preserve the reference-free constraint: no test-time object model, category label, or reference image is allowed.
