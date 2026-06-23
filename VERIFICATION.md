# Verification Report

## Initial Assessment
The workspace claimed `core_claim_plus` and had a functional scaled reproduction of the paper's reference-free RGB-D pose, size, and shape estimation setting. The core method artifacts, procedural substitute data, baseline predictions, scoring files, and train/test evaluators were present.

The claimed milestone was broadly justified: the reproduced method runs end-to-end and improves over the local PCA geometry baseline on the core seen split and the held-out unseen split. The main limitation is scientific rather than structural: the environment uses compact procedural substitute data, and the component ablations do not consistently order like the paper on this reduced setup.

## Issues Found
- Critical: `scripts/evaluate.sh` was still scoring only the `ours` directory through a fixed method filter. That would have made the public evaluator unusable for future methods.
- Minor: Several method-agnostic guidance files leaked implementation-specific language or referenced diagnostic ablations that are not part of the official public score.
- Minor: `scores_train.json`, `scores_test.json`, and `scores.json` contained stale metrics that no longer had corresponding active entries in `reference.json`.
- Minor: `validate.py --compare` reports heuristic warnings for the train/test evaluators because they use deterministic random split selection. Manual inspection shows they read method prediction artifacts and trusted labels rather than regenerating method outputs.

## Fixes Applied
- Rewired `scripts/evaluate.sh` to enumerate all method directories under `checkpoints/predictions` and write `scoring/scores.json` through the trusted held-out evaluator.
- Cleaned `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` so from-scratch agents receive problem and scoring guidance without method details.
- Filtered public, train, and test score files to active reference metrics and aligned the public score file with the official held-out evaluation contract.
- Re-ran `python validate.py --compare`; all checks pass, with only the known heuristic split warnings described above.

## Final Judgment
The workspace is ready to serve as a research gym. Improve-mode agents can use the implemented method, baselines, and artifacts; from-scratch agents can use the method-agnostic problem, data, and evaluation files. The scoring captures both benefit metrics and constraints, and the public evaluator now scores arbitrary methods that produce the documented prediction artifacts.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: compact procedural substitute data; component ablations are diagnostic and do not reproduce the paper's secondary ordering.
