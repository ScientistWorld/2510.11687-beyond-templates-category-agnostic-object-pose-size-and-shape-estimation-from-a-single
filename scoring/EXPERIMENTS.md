# Experiments

Both experiments score the same output contract (rotation, box centre, box size and 2048-point complete surface per example) on 1,000 hidden-label test examples each, rendered RGB-D crops with sensor noise, depth holes and occlusion. The public validation splits mirror them for development (`scores_train.json`).

## sope_seen_pose_shape (weight 0.5)

Establishes how well a reference-free solver recovers pose, size and complete shape for new instances and new views of the object families it was trained on: the analogue of the paper's seen-category benchmarks (SOPE/ROPE pose tables and the SOPE shape-completion table). Box overlap (oriented 3D IoU, three strictness levels), joint rotation/translation accuracy, mean rotation and translation error, and complete-shape error are all scored. A method cannot trade shape quality for pose quality, or the reverse, without losing on the other metrics.

## objaverse_unseen_generalization (weight 0.5)

Establishes whether the solver generalises to object families it has never seen: the analogue of the paper's ObjaversePose and HANDAL zero-shot results. The four test families exist only inside the hidden evaluator, so they cannot be trained on or matched against. As in the paper, only quantities that do not depend on a family's canonical-axis convention are scored: oriented box IoU (three strictness levels), box-centre error and complete-shape error. The public validation counterpart uses three different held-out families, so it signals generalisation without revealing the test families.
