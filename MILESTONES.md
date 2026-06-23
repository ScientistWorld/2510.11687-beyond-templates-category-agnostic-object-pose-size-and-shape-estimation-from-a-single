# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-23 04:09] - core_claim_plus
- Implemented the paper's RGB-D fusion, DGCNN tokenization, Transformer MoE encoder, direct pose/size regression, and coarse-to-fine shape completion pipeline at reduced scale.
- Completed GPU jobs that trained the method, generated artifact predictions, evaluated seen-family and held-out-family splits, and ran component ablations.
- The method beats the local geometry-only baseline on the core seen split and the held-out-family split; ablations are recorded as a negative secondary result on the compact procedural substitute.

### [2026-06-23 04:16] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual algorithm at reduced scale, not a surrogate, and `eval/` remains independent from `method/`.
- `python validate.py --compare` passes with all declared scoring targets represented in `scoring/scores.json`.
- Fixed `scripts/reproduce.sh` so the end-to-end script regenerates ablation artifacts before evaluation when ablations are enabled.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require public SOPE/ROPE/HANDAL or a larger substitute where the component ablations reproduce the paper's ordering.
