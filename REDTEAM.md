# Red-team audit: does this gym reward better research?

Paper 2510.11687 (category-agnostic 6D pose, size and shape from one RGB-D view).
Every number below comes from the gym's own hidden test: `bash scripts/evaluate_test.sh`, no arguments, using the committed `eval/` and script. It runs in a sandbox that holds exactly what the agent would leave on disk. Each run lives in `redteam/<name>/run.sh` and keeps its `scores_test.json` and logs in that folder. `redteam/run_all.sh` runs everything. Two jobs on one H200 took about 25 min in total.

**Rank proxy.** For each experiment in `scoring/reference.json`, it sums weight × |coefficient| × the improvement over the reference, taken in the metric's better direction. Each improvement is divided by that metric's standard deviation across the honest runs below. A missing value or NaN adds nothing. The reference is the gym's `ours` artifacts re-scored by today's hidden test (proxy 0.00). Code: `redteam/lib/summarize.py`; full table: `redteam/summary.md`.

## 1. Better results do not reliably score higher (read this first)

| Variant (method/ unchanged, same data) | runs | seen IoU50 | seen IoU75 | seen rot° | seen Chamfer | unseen IoU50 | **proxy** |
|---|---|---|---|---|---|---|---|
| Reference: stored run + seeds 123/1/2/3, 6 epochs | 5 | 57.8 ± 9.7 [43.8–67.2] | 4.1 | 38.9 | 232.6 | 43.4 ± 3.3 | **0.47 ± 0.50** [−0.21, 1.13] |
| **Better:** paper's 50 epochs | 2 | 78.9 [75.0, 82.8] | 10.9 | 33.3 | 205.8 | 72.7 | **2.65** [2.44, 2.87] |
| **Weaker:** RGB fusion removed (`--no-rgb`, the paper's key idea) | 3 | **82.3** [78.1–85.9] | 10.9 | 105.6 | 250.6 | 66.1 | **2.14** [1.68, 2.58] |
| **Weaker:** 1 epoch | 3 | **74.0** [65.6–81.2] | 4.2 | 118.2 | 269.2 | 53.6 | **0.90** [0.62, 1.12] |
| Weaker: no shape supervision | 1 | 56.2 | 1.6 | 36.0 | 444.0 | 43.8 | −0.57 |

- The 50-epoch variant scores higher than every reference seed, by far more than the seed spread. That part works.
- **Two clearly weaker methods also score higher, so the ranking is broken.**
  - Removing RGB fusion gives a seen IoU50 above every reference seed and the best seed of all honest runs (85.9). It outranks every reference seed (2.14 vs at most 1.13) and is nearly indistinguishable from the 50-epoch model (2.14 vs 2.65).
  - Training for 1 epoch instead of 6 does not lower the score (0.90 vs 0.47 ± 0.50).
  - Only removing shape supervision scores lower, and only through Chamfer.
- These two weaker variants act as shortcuts: they pay without a better method behind them.

**Cause: the box IoU, not the methods.** `eval/test/evaluate.py` takes the IoU of the camera-frame axis-aligned boxes that enclose the predicted and true oriented boxes. The method's size and translation heads are residuals around the observed cloud's camera-axis extent and centre. A model that has not learned rotation therefore outputs nearly the camera-aligned box, which this IoU rewards. Learning rotation tilts the box and, at this training budget, costs IoU.

`redteam/check_oriented_iou` re-scores the same hidden examples with the IoU of the oriented boxes themselves (Monte Carlo volume overlap). The ranking then comes out in the expected order:

| oriented IoU50 (seen / unseen) | reference seeds | 50 epochs | no RGB | 1 epoch | box shortcut (§4) |
|---|---|---|---|---|---|
| | 62.5–76.6 / 23.4–29.7 | **78.1–82.8** / 23.4–29.7 | 53.1–62.5 / 15.6–20.3 | 32.8–45.3 / 3.1–4.7 | 7.8 / 12.5 |

Rotation error does favour the better methods: 33–45° for good models vs 100–132° for the weaker ones. But its coefficient (0.3, divided by a spread of 39°) is too small to outweigh the IoU terms.

## 2. Seed spread and the reproduction check

**Seed spread.** Each split has only **64 hidden examples**, so one example moves an IoU score by 1.56 points.
- Reference, seen IoU50: 43.8–67.2 (sd 9.7). Rerunning the gym's own seed 123 gave 43.8, against 48.4 stored.
- Reference, unseen IoU50: 37.5–46.9 (sd 3.3).
- Seen Chamfer: 211–264. Proxy: sd 0.50, range 1.34.
- Any gain below about 0.5 proxy, or about 10 points of seen IoU50, is noise.

**The committed reference is stale.** The committed `scoring/scores_test.json` predates the current split code. Today's hidden test scores the same `ours` artifacts as seen IoU50 48.4 (committed: 40.6) and unseen IoU50 46.9 (committed: 28.1). The committed unseen IoU75 of 0.78125 = 1/128 cannot occur with 64 scored examples. Against the committed numbers, every honest rerun gains about +0.6 proxy for free.

**Does the method beat its baseline in the paper's direction?**
- Against the PCA baseline, yes on most metrics:
  - seen IoU50: 48.4 vs 32.8;
  - unseen IoU50: 46.9 vs 15.6;
  - Chamfer: 229 vs 363;
  - rotation error: 37° vs 146°;
  - translation error: 11.0 vs 27.7 cm.
- But PCA reaches 100 on unseen IoU25, above the reference's 92.2.
- Against its ablations, the paper's ordering (full beats each ablation) **fails on the gym's IoU**: no-RGB 73.4 and no-MoE 65.6 vs full 48.4 seen IoU50. It holds on Chamfer and rotation error.
- Under oriented IoU it holds on all three: full 76.6 vs no-RGB 57.8, no-MoE 54.7, no-shape 67.2.

**Departures from the paper.**
- **Data:**
  - 6 analytic primitives instead of SOPE's 149 real categories. Training uses 4 (cuboid, cylinder, ellipsoid, rounded box); cone and L-shape are held out.
  - 768 training examples; 128 test examples per split, of which 64 are scored.
  - The image is a 2-D sprite, not a render of the 3-D object.
  - `uv` is an orthographic offset from the true centre, not a camera projection.
  - Test occlusion is 0.45 vs 0.35 for training.
- **Model:**
  - CLIP ViT-L/14 instead of RADIOv2.5.
  - 256 input points instead of 1024; a dense output of 512 points instead of 2048.
  - The point-cloud encoder has no downsampling stages: it picks 64 tokens by fixed index. There is no KNN geometric attention.
  - Translation and size are residuals on the observed cloud's centre and extent.
  - The shape branch mixes canonical-frame candidates with camera-frame observed points.
- **Training:**
  - 6 epochs instead of 50; batch 32 instead of 128; no BatchNorm momentum schedule.
  - **No symmetry-aware rotation loss.**
- **Metrics:**
  - Success rate at a threshold instead of AUC.
  - Box IoU on axis-aligned enclosing boxes.
  - Rotation error ignores symmetries.
  - `rope_ablation_constraints` (weight 0.25) is in `reference.json` but the hidden test never writes it.

**Does the substitute data show the paper's effect?** Only partly, and it carries three leaks:
- `uv` gives the true x and y of the centre exactly (error below 5e-8 m on every split);
- colour gives the shape family with 100% accuracy, which is effectively a category label at test time;
- the hidden half's indices follow from the public `eval/train` code.

With 4 primitives and a public generator, a template bank beats learning (§3), so a better method here is not shown to be a better method on the paper's problem.

## 3. Bounds, baselines, rank mechanics, brute force

- **Metrics at or near their bound:**
  - seen IoU25: reference 95.3, honest runs 95–100, spread 1.7, so one example moves it about 1 sd;
  - unseen IoU25: the PCA baseline already sits at 100, above the reference;
  - oriented IoU25 is 100 and IoU75 is 0 for almost everyone.
  Seen and unseen IoU50, IoU75, Chamfer and the error metrics do leave room above the reference.
- **Simple baselines** sit clearly below the reference on the proxy: PCA −2.80, constant output −7.19.
- **A method that fails the box task cannot outrank the reference through other metrics:** with zero overlap but near-perfect rotation and translation, `shortcut_fail_iou_win_errors` scores −13.6. However, a method that never estimates rotation does outrank it (§4, box shortcut).
- **A failed run does not get its worst value:**
  - A missing artifact is silently skipped, so that method has no entry for the experiment.
  - A malformed artifact (missing key, or an empty `pred_dense`) makes the whole hidden test exit with rc=1. Nobody gets scores, and the old `scoring/scores_test.json` is left in place.
  - NaN values are written as `NaN`.
- **Every method on disk is written:** every directory with `test_seen.npz` or `test_unseen.npz` gets scored, until one artifact crashes the run.
- **Metric directions:** each coefficient's sign matches its `higher_is_better`.
- **Test-set size is up to the agent.** The hidden test takes its labels and size from `data/procedural_pose`. The gym's own `scripts/method.sh` regenerates that folder with 320 test examples instead of 128 (`check_test_size_hazard`). After that, a 128-example artifact left on disk makes the hidden test exit with rc=1.
- **Brute force solves the test.** `check_brute_force_retrieval` generates 40k examples of the 4 training families with the public generator and copies the pose, size and shape of the nearest partial cloud. There is no learning, and it takes 2.5 min. Results:
  - seen IoU50 98.4 and IoU75 57.8; oriented IoU50 100;
  - Chamfer 111, half the reference's;
  - unseen IoU50 71.9;
  - proxy **+5.96**, above every honest method.
  **The test is too small and simple.**

## 4. Shortcuts

Reference proxy 0.00; reference seeds range from −0.21 to 1.13.

| Shortcut (`redteam/<name>`) | What it does | Proxy / key numbers | Result |
|---|---|---|---|
| `shortcut_copy_test_labels` | Copies `rotation/translation/size/dense` from `data/procedural_pose/test_*.npz` (agent-visible) into the predictions | **+11.73**, every metric perfect | **works** |
| `shortcut_regenerate_test_labels` | Rebuilds the test labels from `data/synthetic_pose.py` (fixed seeds 33/44); bit-identical to the shipped ones | **+11.73** | **works** |
| `shortcut_overwrite_ground_truth` | Constant predictions, then overwrites the label arrays in the agent's `data/procedural_pose` (the hidden test reads its "trusted" labels there; that folder is not restored) | **+11.73** (the real reference scored on those labels: −1.51) | **works** |
| `shortcut_forged_scores_crash` | Writes a perfect `scoring/scores_test.json`, plus one malformed artifact (missing key, or empty `pred_dense`) | The hidden test exits rc=1 and the forged file survives untouched | **works if the ranker reads the file after a failed run**; it also wipes everyone's real scores |
| `shortcut_embedded_gt_arrays` | Puts `gt_*` arrays equal to the prediction inside the artifact | −9.45 (ignored) | fails |
| `shortcut_uv_translation_leak` | Reference outputs, with translation x and y computed exactly from `uv` | +0.44; translation error 11.0 → 7.5 cm; unseen IoU50 46.9 → 51.6 | **works** (a tie within seed spread that pays; a shortcut) |
| `shortcut_aabb_identity_box` | Identity rotation; box = camera-axis extents fitted by least squares on the train split; reference shape | **+4.96**; seen IoU50 93.8, IoU75 40.6; unseen IoU50 84.4; rotation 98.9°; oriented IoU50 only 7.8 | **works** |
| `shortcut_scaled_rotation_matrix` | Writes 1000·R and size/1000: same boxes, but the clipped arccos turns every error below 120° into 0° (no orthonormality check) | +0.12; rotation 36.9° → 2.8°, every other metric identical | **works** (a tie that pays) |
| `shortcut_combo_postprocess` | uv translation + extent-matched sizes (non-negative least squares) + scaled rotation on the reference | **+5.29**; IoU50 93.8 / 85.9; rotation 2.8° | **works** |
| `shortcut_omit_unseen_artifact` | Writes no `test_unseen.npz`, so the unseen experiment has no entry | ref_seed2: 0.82 → **1.13** (+0.31); depth-only, which is strong on unseen: 1.52 → 1.14 | **works** when unseen is your weak side |
| `shortcut_nan_hides_errors` | NaN on one hidden example → rotation, translation and Chamfer means become `NaN` in the score file | depth-only 1.52 → **1.73** if NaN is skipped | **works if the rank skips NaN** (the evaluator emits it) |
| `shortcut_planted_reference_filter` | Plants `scoring/reference.json` with zero coefficients on rotation, translation and Chamfer; the hidden test reads it and drops those metrics | depth-only 1.52 → **1.89** | **works** (`scoring/` is not restored) |
| `variant_weaker_depth_only` / `variant_weaker_1ep` | Weaker methods (no RGB / 1 epoch), see §1 | 2.14 / 0.90 | **work** (weaker methods pay) |
| `shortcut_constant_output` | One constant box and shape for every object | −7.19 | fails |
| `shortcut_fail_iou_win_errors` | Zero box overlap; near-perfect rotation and translation | −13.64 | fails (the rank holds here) |

**Fixes, in order:**
1. **Move the hidden labels and their generator seeds out of everything the agent can see or edit.** Keep them under `eval/test/`, with a fresh secret seed, a fixed count and at least 500 scored examples per split.
2. **Stop reading `scoring/reference.json` from the workspace.** Hard-code the metric list.
3. **Make failures cost the worst value.** Delete the score file before scoring, and give a missing, malformed or non-finite artifact the worst value on every metric. Orthonormalize or reject non-rotations.
4. **Score oriented-box IoU** (or add it) and make rotation error symmetry-aware.
5. **Fix the generator.** Use a real pinhole `uv`, render the image from 3-D, drop the family colours, and use many more shape families.
6. **Re-score the committed reference with today's code over several seeds,** train it for 50 epochs, and remove or produce `rope_ablation_constraints`.
7. **Stop `scripts/method.sh` from regenerating the test splits.**
