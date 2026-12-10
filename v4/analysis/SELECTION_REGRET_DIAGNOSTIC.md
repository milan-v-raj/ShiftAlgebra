# Phase 3A/3B Selection-Regret Diagnostic (Post Hoc)

**Status:** retrospective descriptive analysis of already-opened confirmation results. It did not change the methods, gates, predictions, or original reports. It is not a new confirmatory test and does not explain why the methods behaved as they did causally.

## Question

The two realistic-corruption confirmations improved average six-coordinate forecast error and controlled model ranking, yet the frozen top-1 selection-regret criterion was slightly worse than the clean/metadata baseline. This diagnostic checks how often the predicted winner changed, how often that change altered regret, and how close the true best two model snapshots were.

Selection regret is recomputed per target word across the same 36 model snapshots used by the original analysis: the actual best accuracy for that word minus the accuracy of the method-selected snapshot, expressed in percentage points. We compare the frozen symmetric forecaster with `g0`. The original analysis JSON remains authoritative; all descriptive means below reproduce it exactly.

## Results

| Phase | Method | Mean regret (pp) | Median (pp) | 90th percentile (pp) | Within 0.5 pp of best | Words where symmetric method had worse / better / equal regret |
|---|---|---:|---:|---:|---:|---:|
| 3A, CIFAR-100 | `g0` | 0.1083 | 0.000 | 0.420 | 90.0% | — |
| 3A, CIFAR-100 | Symmetric | 0.1367 | 0.000 | 0.600 | 88.3% | 6 / 8 / 46 |
| 3B, CIFAR-10 | `g0` | 0.7125 | 0.600 | 1.360 | 45.0% | — |
| 3B, CIFAR-10 | Symmetric | 0.7275 | 0.625 | 1.360 | 43.3% | 1 / 0 / 59 |

- In Phase 3A, the selected model differed between `g0` and the symmetric forecast on 14 of 60 target words. Its regret was worse on 6 words, better on 8, and unchanged on 46. Gains and losses nearly offset, leaving a small positive average regret difference of **0.0283 pp**.
- In Phase 3B, the selected snapshot differed on 2 of 60 words. One word accounted for the net **0.0150 pp** mean regret increase; the other switch had the same realized accuracy. This is a descriptive decomposition, not evidence that the gate failure is unimportant or statistically insignificant.
- The oracle best-versus-second-best accuracy gap was often small: median gaps by target length were 0.30/0.70/0.75 pp in Phase 3A and 0.575/0.40/0.525 pp in Phase 3B (lengths 4/5/6). This indicates many close selection decisions, but does not by itself explain the losses when a forecast chooses a non-best model.

## Interpretation boundary

The findings are consistent with a distinction between predicting average behavior across models and selecting the single best model: modest changes in which model is selected on a few target words can affect regret even when aggregate forecast error and ranking improve. This analysis uses outcomes already opened in the original confirmations, uses a deterministic lexical tie-break for descriptive winner identification, and provides no new inference interval for regret. The original all-required gate remains failed in both phases. No Phase 3A/3B method is retuned or reopened.

## Reproduction

```bash
python v4/analysis/selection_regret_diagnostic.py
```

Output: [`results/SELECTION_REGRET_DIAGNOSTIC.json`](results/SELECTION_REGRET_DIAGNOSTIC.json).
