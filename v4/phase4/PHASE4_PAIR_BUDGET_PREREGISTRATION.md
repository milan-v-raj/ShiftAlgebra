# Phase 4 Preregistration: Pair-Calibration Budget on CIFAR-100

**Protocol ID:** `V4-P4-CIFAR100-PAIR-BUDGET-001`
**Status:** prospective design; confirmation outcomes remain unopened.
**Relationship to Phase 3C:** independent of official CIFAR-10-C. Phase 3C may be supplied and reported later, but it does not change this protocol.
**Relationship to Phases 3A/3B:** neither method, data, gate, nor interpretation will be changed. Phase 4 is a separate calibration-cost study.

## Research question

Can the composition forecaster retain useful performance when each new model is calibrated with five bidirectional pair groups (10 directed pair measurements) instead of all 15 groups (30 directed measurements)? This is a **calibration-efficiency** experiment under the existing CIFAR-100 clean-room corruption setup. It is not an official corruption-benchmark experiment and will not be described as real-world or official CIFAR-C validation.

## Why this follows the current evidence

Earlier CIFAR-100 experiments found that a selected five-pair calibration could beat average random five-pair designs in the synthetic-transformation setting. Phases 3A/3B used all 30 directed pairs. The present study tests the five-pair idea in the six common-corruption proxy setting, using fresh model lineages, fresh image slices, and new target words. It does **not** redesign the Phase-3A/3B method to fix their selection-regret outcomes.

## Frozen benchmark

- **Dataset:** canonical CIFAR-100 fine labels, with the existing GitHub transport/checksum validation. The full CIFAR-100 training set trains the new lightweight models.
- **Fresh held-out test slices:** 10 images per class at canonical per-class offsets 60–69 for development and 70–79 for confirmation (1,000 examples each). The manifest audit records Phase-2F offsets 0–39, Phase-2G offsets 40–59, and Phase-3A offsets 80–99, leaving these slices unused in those V4 test partitions.
- **Fresh model banks:** six existing lightweight architecture families × three existing training recipes × two snapshots, giving 18 new lineages and 36 snapshots per split. Development seeds begin at 81,100; confirmation seeds begin at 82,100. CPU-only training, two threads, two epochs.
- **Corruptions:** the same six deterministic clean-room operators and fixed parameters used by Phases 3A/3B: brightness, Gaussian noise, JPEG-style compression, motion blur, pixelation, and shot noise approximation. This deliberately shares the earlier corruption implementation; it is not independent implementation replication.
- **Targets:** 60 unseen target words per split, length 4–6, arranged as 30 exact reversal pairs. A deterministic hash ranking selects words after excluding target reversal groups in the earlier CIFAR-100 manifests. Development and confirmation target sets are disjoint.
- **Behavior vector:** margin, penultimate-feature drift, ECE, balanced accuracy, overall accuracy, and mean confidence. Accuracy selection regret, controlled model rank, and all six coordinate errors are reported. Balanced and overall accuracy remain duplicate coordinates on the balanced image partition, consistent with earlier protocols.

The exact seeds, word lists, pair groups, random designs, image offsets, code-level counts, and provenance are generated in `PHASE4_MANIFEST.json` by `python -m v4.phase4.manifest` and checked by the standard-library tests.

## Calibration conditions and methods

Every model has identity and six single-corruption calibration measurements. The evaluation pipeline also records all 30 directed pairs to provide a full-pair reference and ground truth for the calibration-budget analysis. For the **confirmation forecaster**, however, only its frozen pair subset is exposed:

1. `g0`: identity, singles, and metadata; no pairs.
2. **Selected-five:** five unordered corruption groups, each measured in both directions (10 directed conditions). The five groups are chosen using the deterministic forward-selection algorithm below, using development data only.
3. **Random-five:** 20 pair-group designs generated from the pre-frozen seed, each with five groups (10 directed conditions). Each design gets its own ridge fit using development data only; report the confirmation mean, median, and range/interval across the 20 designs.
4. **All-pairs:** all 15 unordered groups in both directions (30 directed conditions).

For all methods, the six metric-specific `q` exponents are selected from the frozen grid using development outcomes with the full-pair symmetric formula, then held fixed across pair budgets. Ridge regularization is fixed at `alpha=1.0`. This controls the scaling hyperparameter while testing pair access. Fit coefficients, feature scales, the selected-five design, and all random-design fits are generated from development data only.

### Selected-five design algorithm

Start with no pair groups. At each of five steps, evaluate every remaining group added to the current set. For each candidate, fit six metric-specific ridge forecasters on development target rows and calculate the development macro normalized six-coordinate MAE using development-only target standard deviations. Add the group with the lowest score; break exact ties by lexical group name. Stop at five groups. This algorithm and its tie-breaking rule are fixed before development is evaluated. Its development score is used for selection only and is not reported as confirmation evidence.

## Prospective information boundary

- Development behavior may be used to choose the five pair groups, fit `q`, scales, ridge coefficients, and baseline models.
- Before any confirmation behavior is evaluated, commit and push this protocol, generated manifest, code, and a hash-sealed fitted-method file.
- Confirmation target-composition outcomes are never used for selection, fitting, or feature construction. The primary composition forecaster sees only the identity, singles, and its frozen pair subset for each confirmation model.
- Confirmation outcomes are opened once. No retuning or gate changes follow, whatever the results.
- Full confirmation pair conditions are measured by the evaluator for comparison and auditing, but are not exposed to the selected-five predictor. The report will distinguish the calibration information used by the predictor from measurements retained by the evaluator for scoring.

## Outcomes and decision rule

The **primary contrast** is selected-five minus all-pairs macro normalized MAE on the confirmation bank, with a paired hierarchical bootstrap interval across architecture family, lineage within family, and reversal group. Also report the selected-five contrast against `g0` and against the mean of the 20 frozen random-five designs. Report the complete six-coordinate vector, controlled model-rank Spearman, accuracy top-1 selection regret, and the number of pair measurements per new model.

There is intentionally **no equivalence or non-inferiority claim**: a defensible practical margin has not been established. The five-pair method is described as useful only if its confirmation error improves over `g0` and over the pre-generated random-five mean under the frozen interval analysis. Otherwise, report the result as no evidence for selected-pair utility. In all cases, report its distance from the all-pairs reference and the full metric/regret vector. Regret is a mandatory outcome, not a knob for method tuning.

## Literature baselines and information regimes

- The clean/model/word `g0` baseline and the existing independent-retention, envelope, and unfitted symmetric-pair formulas remain in the R2 target-free regime.
- Include a source-only Accuracy-on-the-Line-style baseline: fit one global least-squares line in probit-accuracy space using all development model-by-target rows (identity accuracy as the predictor and composed-target accuracy as the response), clip probabilities to `[1e-5, 1-1e-5]`, then apply using confirmation identity accuracy only. It receives no target-composition behavior.
- ATC is **not** an apples-to-apples target-free comparator: it uses unlabeled images from the actual composed target. It may be included separately as an information-advantaged R3 reference only after the official implementation and required per-example confidence outputs are verified. Test-time adaptation changes the model and is a different task, so it is not a primary comparator.
- The current Phase-3A/3B committed tables contain aggregate behavior, not per-example logits/confidences; they are insufficient to run ATC/AC/DoC faithfully. No literature baseline will be mislabeled or approximated from those aggregate tables.

## Frozen gates / reportable conclusions

The analysis is pre-specified as a calibration-cost curve rather than a universal-method test. A selected-five utility statement requires both frozen confirmation contrasts—selected-five versus `g0`, and selected-five versus the random-five mean—to favor selected-five with their 95% hierarchical intervals excluding zero. If either condition fails, no selected-pair advantage is claimed. The comparison with all-pairs remains descriptive with its interval; without a pre-justified margin, it cannot establish equivalence. A failed criterion is retained as a no-go for the selected-five claim, not fixed by revisiting Phase 3A/3B.

## Reproduction and stop conditions

1. Generate/verify the manifest and run tests before data are opened.
2. Acquire CIFAR-100 transport files from the exact GitHub commits recorded in the existing provenance, then verify the canonical test MD5 and all 10,000 test-pixel matches.
3. Train and evaluate only the development bank; choose the design and fit all methods. Commit/push the frozen method and its source hashes.
4. Train/hash confirmation checkpoints and commit/push the sealed ledger with `behavior_opened: false`.
5. Evaluate confirmation once, forecast, analyze, and independently verify.
6. If provenance, image partitions, training, or method-hash checks fail, stop before confirmation opening and report the operational blocker. Do not substitute official CIFAR-C claims or alter Phases 3A/3B.

**Resource cap:** CPU-only, at most two threads; target system budget 2 CPU cores, 3.8 GB RAM, and 20 GB disk. Datasets and checkpoints remain ignored and are never added to Git.
