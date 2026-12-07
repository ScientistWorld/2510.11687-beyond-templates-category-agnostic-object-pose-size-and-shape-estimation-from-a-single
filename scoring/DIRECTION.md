# Research Direction

Work within reference-free, category-agnostic RGB-D pose, size and shape estimation: one network (or one learned pipeline) that maps a single segmented RGB-D crop to pose, box and complete shape for any object.

Useful directions:
- make better use of the colour image where depth is missing or noisy;
- represent partial and occluded geometry better;
- handle rotational symmetry and the canonical-frame convention more robustly;
- make pose, size and shape predictions more consistent with each other;
- improve the complete-shape decoder;
- improve generalisation to object families absent from training (the unseen-family experiment carries half the weight).

Out of scope: template matching, CAD or rendered-view retrieval, render-and-compare against the benchmark's generator, per-family classifiers, training on more generated data, or anything that uses the test inputs beyond predicting on them. Those approaches answer a different question from the paper's.
