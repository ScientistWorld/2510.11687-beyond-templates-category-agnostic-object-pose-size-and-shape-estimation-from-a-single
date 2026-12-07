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

### [2026-06-23 05:02] - core_claim_plus
- Audited the scoring entrypoint and found that `scripts/evaluate.sh` still used an older artifact evaluator that trusted ground-truth arrays saved beside predictions.
- Rewired the official evaluator to use `eval.test.evaluate`, which reloads trusted labels from `data/procedural_pose` and scores only the held-out half of each test split.
- Submitted a CPU validation job to regenerate `scoring/scores.json` through the corrected scoring path.

### [2026-06-23 05:24] - core_claim_plus
- Completed final verification of structure, scoring, documentation separation, and train/test evaluator wiring.
- Fixed the public evaluator so it scores every method directory rather than a hardcoded reproduced method.
- Confirmed `python validate.py --compare` passes; the remaining limitation is the compact procedural substitute data and imperfect secondary ablation ordering.

### [2026-06-23 05:30] - core_claim_plus
- Replaced seeded pseudo-random train/test score slicing in both evaluators with deterministic hash ordering.
- Prepared a CPU verification job to regenerate `scores_train.json`, `scores_test.json`, and `scores.json` through the corrected evaluator path.

### [2026-12-07] - core_claim_plus
- Hardening (iteration 11): rebuilt the benchmark as a rendered 13-family RGB-D tabletop set with a hidden 1000+1000 test (4 test-only families), an oriented-box-IoU evaluator that fails bad artifacts at the worst value, and the paper's architecture and 50-epoch schedule (CLIP backbone, the paper's own ablation setting).
- Core claim holds on the hidden test: seen IoU50 65.2 vs 22.1 (retrieval) / 2.9 (PCA); unseen IoU50 25.6 vs 3.1 / 2.9; shape CD-L1 6.90 vs 8.61 / 10.71 mm. The RGB-fusion ablation is lower at both seeds; MoE and shape-supervision ablations are within seed noise, so secondary claims are only partly reproduced.

