# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-23 04:16] - core_claim_plus
- Implemented the paper's scaled RGB-D fusion, DGCNN-token, Transformer-MoE, pose/size regression, and coarse-to-fine shape-completion method.
- Completed GPU runs that train the method, generate prediction artifacts, and evaluate seen-family and held-out-family procedural substitutes.
- The method improves over the local PCA geometry sanity baseline on the seen core setting and on unseen held-out shape families.
- Component ablations were run, but they are a negative secondary result on this compact substitute and do not support a higher milestone.

### [2026-06-23 04:28] - core_claim_plus
- Completed continuation packaging audit after job `c3468750-134`.
- Kept ablation outputs as diagnostics because they are not paper-consistent on the compact substitute.
- `python validate.py --compare` passes on the official core/generalization scores; the final honest milestone remains `core_claim_plus`.
