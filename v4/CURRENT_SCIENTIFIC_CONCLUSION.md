# Current Scientific Conclusion

**Updated:** 2026-10-07, after Phase 3B and the Phase-3C feasibility review

**Phase 3C status:** not run; official data and checkpoint access blocked (see [`phase3c/FEASIBILITY_AND_STOP_REPORT.md`](phase3c/FEASIBILITY_AND_STOP_REPORT.md)).

## Bottom line

The evidence supports a **conditional, calibration-dependent composition-forecasting result**, not a universal non-commutative Shift Algebra and not reliable model selection under realistic corruptions.

The strongest positive evidence comes from the CIFAR-100 synthetic-corruption phases: Phase 2F passed its sealed six-coordinate gate, and Phase 2G passed strict no-refit transfer to six unseen lightweight architecture families. The more realistic-corruption tests provide a crucial qualification: Phase 3A on CIFAR-100 and prospective Phase 3B on CIFAR-10 both improved the full-vector error and controlled-rank measures, but **both preregistered all-required gates failed 6/7** because model-selection regret was strictly worse than the clean/metadata baseline.

## Findings to report

### Positive, but bounded, full-vector forecasting evidence

- **Phase 2F (CIFAR-100, synthetic corruption):** macro normalized six-coordinate MAE fell **0.554 → 0.254**; controlled model-rank Spearman rose **0.302 → 0.811**; accuracy top-1 regret fell **1.560 → 0.382 pp**. The sealed full-vector gate passed 5/5.
- **Phase 2G (CIFAR-100, strict no-refit architecture transfer):** the frozen Phase-2F method transferred to six unseen lightweight architecture families; macro normalized MAE fell **0.912 → 0.326**, rank rose **0.054 → 0.779**, and regret fell **2.872 → 0.307 pp**. The strict-transfer gate passed 6/6.
- These are positive results for the tested CIFAR-100 transformation system, model bank, and substantial per-model pair-calibration regime. They do not establish transfer to official corruption suites, natural shifts, larger public checkpoints, or settings without calibration.

### Realistic-corruption evidence: error and ranking improve; selection gate fails

- **Phase 3A (CIFAR-100):** macro normalized MAE fell **0.576501 → 0.471656** and controlled rank rose **0.191236 → 0.613512**. Accuracy top-1 regret worsened **0.1083 → 0.1367 pp**. The unchanged conjunctive gate failed 6/7.
- **Phase 3B (CIFAR-10):** macro normalized MAE fell **0.517437 → 0.362973** and controlled rank rose **0.184997 → 0.666781**. Accuracy top-1 regret worsened **0.7125 → 0.7275 pp**. The unchanged conjunctive gate failed 6/7.
- In each phase, all six coordinate MAEs, the aggregate hierarchical error interval, and all six family-level improvement signs favored the fitted symmetric method. The regret difference is small in absolute terms, but no tolerance was preregistered; it is therefore a real failure under the frozen gate.
- Phase 3A and 3B agree on **6/6 metric-improvement directions and 7/7 gate directions**. This is descriptive replication across CIFAR-100 and CIFAR-10, not independent-corruption-implementation replication: both use the same clean-room corruption source, and the model/recipe families are related.

### Other outcomes that limit the claim

- Phase 1 and Phase 1B failed their one-model long-word forecasting gates.
- Phase 2H's order-awareness gate failed. Order effects are not a headline contribution.
- WCON remains a separate possible V5 program and is outside these results.
- Official CIFAR-C, ImageNet-C, natural-shift, and modern public-checkpoint evaluations have not been completed.

## Information-access boundary

The forecasting task uses per-model behavior from identity, single-corruption, and directed-pair calibration conditions, plus static metadata. Composed-target behavior is withheld from fitting and forecast features. This is **not** a no-calibration or zero-information method; paper text should specify the calibration budget and should use “target-free” only to describe the withheld target-composition outcomes.

## Phase 3C: no scientific result

Phase 3C was assessed as the next official CIFAR-10-C test but not run: the archive and candidate pretrained checkpoint bundle were absent locally and their download hosts were not reachable from this sandbox. No Phase-3C protocol was frozen, confirmation behavior was not opened, and no gate was computed. This is an operationally missing experiment—not a pass, failure, or evidence against the method. Do not replace it with a clean-room proxy and label that official CIFAR-C.

## Paper framing

A defensible working title is:

> **Composition-Aware Forecasting of Image-Corruption Behavior: Positive Error and Ranking Results, Unresolved Model Selection**

The central claim should be conditional: composition-aware calibration improves behavior-error and controlled-ranking forecasts in the tested settings; selection benefit is established in the Phase-2F/G synthetic CIFAR-100 protocols but did **not** meet the frozen regret criterion in either realistic-corruption confirmation. The paper should lead with the mixed result, retain the two failed 6/7 gates, state the substantial pair-calibration requirement, and explicitly mark official CIFAR-C as untested. The full paper-facing draft abstract and feasibility record are in the [Phase-3C stop report](phase3c/FEASIBILITY_AND_STOP_REPORT.md).

Do not claim a universal algebraic law, broadly reliable model selection under realistic shifts, official CIFAR-C/ImageNet-C performance, natural-shift generalization, modern-model transfer, or independent corruption-implementation replication.
