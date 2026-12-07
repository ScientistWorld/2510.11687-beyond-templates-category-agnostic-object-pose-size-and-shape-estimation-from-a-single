# Problem Definition

## Research Question

Estimate an object's 6D pose, 3D size, and complete 3D shape from a single segmented RGB-D observation, for object categories that may never have been seen in training. A valid solver receives one colour crop of the object, the matching depth crop, the object's segmentation mask and the crop's camera intrinsics, and predicts the object's rotation, the centre and metric extents of its 3D bounding box, and a dense point cloud of its complete surface, all in the camera frame.

## Why It Matters

Robots and embodied systems need object geometry and pose for grasping, manipulation, and scene understanding. Practical systems should work for many categories without instance-specific CAD models, templates, reference views, or category labels at test time, and must cope with what real depth sensors deliver: noise, missing depth on reflective or transparent surfaces, self-occlusion and occlusion by other objects.

## The Benchmark in This Gym

The paper's datasets (SOPE, ROPE, ObjaversePose, HANDAL) are replaced by a procedurally rendered tabletop benchmark of the same structure:

- Objects are built from parametric part assemblies (boxes, surfaces of revolution, ellipsoids, torus arcs, extruded polygons) in 13 training families (box, can, bottle, mug, bowl, frustum, ellipsoid, torus, table, stool, hammer, L-bracket, crate) with continuous shape parameters, random textures, and random placement on a support surface.
- Each example is a 112x112 crop rendered with a pinhole camera: RGB with shading, background and sometimes an occluder; depth in millimetres with range-dependent noise, edge and speckle dropout, and, for about 40% of objects, large holes where the surface would be reflective or transparent; and the visible-object mask.
- Every family uses one canonical-frame convention: +y up (the side the object rests on is -y), +x towards the object's front (the side with a distinguishing attachment such as a handle, spout or head, or otherwise the longer horizontal extent), origin at the centre of the tight box in that frame, size = that box's extents. Objects with rotational symmetry are annotated with their symmetry group.
- Public data (`scripts/make_data.sh`): 24,000 training examples of the 13 families, 1,000 validation examples of those families, and 1,000 validation examples of 3 further families (chair, star prism, wine glass) that are never used for training.
- Hidden test: 1,000 new examples of the 13 training families and 1,000 examples of 4 more families that exist only in the hidden test. Only their inputs are public (`data/test_inputs/`).

## Success Criteria

A successful solution produces accurate 3D bounding boxes (pose and size together), low rotation and translation error, and faithful complete shapes, both on new instances of the training families and on the unseen families. It must stay reference-free: no test-time object model, template bank, category label or reference image.
