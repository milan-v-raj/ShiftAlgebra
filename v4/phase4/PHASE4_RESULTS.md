# Phase 4 results — Pair-calibration budget on CIFAR-100

**Protocol:** `V4-P4-CIFAR100-PAIR-BUDGET-001`
**Status:** confirmation evaluated once; analysis completed under the frozen method.
**Pre-confirmation freeze:** method/source commit `5033dc9` (pushed); sealed checkpoint ledger commit `781d10e` (pushed with `behavior_opened: false`). The final ledger now records the single opening and the confirmation behavior hash.
**Frozen method SHA-256:** `b97ae41e6d90e9c101d8bf46c1b17b19bff40f2c8057843a42c306a88f003f7a`.

## Bottom line

The pre-registered selected-five utility gate **was not met**. Selected-five improved the six-metric macro normalized MAE over `g0`, but did not establish improvement over the mean of the 20 random-five designs under the frozen hierarchical interval rule. It also underperformed the all-pairs forecaster on the primary error measure. These are the confirmation results; no method, pair selection, or Phase 3A/3B result was retuned afterward.

## Confirmation results

| Forecaster | Pair groups exposed | Directed pairs | Macro normalized MAE ↓ | Macro controlled rank ↑ | Accuracy MAE (pp) ↓ | Accuracy top-1 regret (pp) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `g0` | 0 | 0 | 0.55685 | 0.31192 | 1.35837 | 0.86667 |
| Selected-five | 5 | 10 | 0.41725 | 0.66538 | 0.96597 | 0.03833 |
| All-pairs | 15 | 30 | **0.39514** | **0.69978** | **0.88577** | **0.03833** |
| Source-only AOTL-style line | n/a | 0 | n/a | n/a (raw 0.64057*) | 1.69786 | 0.86667 |

Accuracy MAE and selection regret are in percentage points. The six-metric macro normalized MAE uses development-only target standard deviations. For `g0`, selected-five, and all-pairs, controlled rank is the macro controlled Spearman measure specified by the project analysis code. The AOTL-style row reports only its raw per-target model-rank Spearman (`*`), not a controlled rank, so those rank values are not directly comparable. Balanced accuracy duplicates overall accuracy on these balanced slices.

### Frozen paired contrasts

Differences below are **selected-five minus comparator**; negative favors selected-five.

| Contrast | Difference | Hierarchical paired 95% CI | Interpretation |
|---|---:|---:|---|
| Selected-five − `g0` | −0.13961 | [−0.19410, −0.08594] | Selected-five improves over identity/singles-only under this measure. |
| Selected-five − all-pairs | +0.02210 | [+0.00058, +0.05453] | All-pairs has lower error; no non-inferiority margin was pre-registered. |
| Selected-five − random-five mean | −0.01829 | [−0.03736, +0.00054] | Point estimate favors selected-five, but the interval crosses zero. |

The 20 random-five designs had mean macro normalized MAE **0.43554**, median **0.43270**, and range **0.41321–0.45551**. The gate required selected-five to improve over both `g0` and the random-five mean with both interval upper bounds below zero. The `g0` comparison met that condition; the random-five comparison did not, so the combined gate is **not passed**.

The selected pair groups, fixed from development only, were:

- `Brightness|GaussianNoise`
- `Brightness|MotionBlur`
- `Brightness|Pixelate`
- `GaussianNoise|Pixelate`
- `MotionBlur|ShotNoise`

## Design and information boundary

Each split used 18 fresh lineages / 36 snapshots (six lightweight families, three recipes, two epochs), 60 held-out target words, and 1,000 images per condition. The confirmation evaluator recorded 97 conditions per snapshot (identity, six singles, 30 directed pairs, and 60 target words), producing 3,492 behavior rows. The frozen forecasters were filtered to their assigned pair budgets. Thus, this evaluates **pair-information access for forecasting**; the confirmation experiment still measured all pairs to provide ground truth, and the row does not claim a reduced total measurement cost for the experiment itself.

The source-only baseline is an Accuracy-on-the-Line-style global probit fit from development identity accuracy to development target accuracy, applied to confirmation identity accuracy only. It receives no target-composition behavior. Target-unlabeled ATC/AC/DoC-style methods were not run: this behavior table does not contain their required per-example confidence outputs. Such methods also have a different information regime and are not treated as apples-to-apples source-only forecasters.

## Scope and limitations

- The operators are the project's clean-room common-corruption implementations shared with Phases 3A/3B. This is **not** official CIFAR-C/ImageNet-C validation and is not an independent corruption-code replication.
- Models were intentionally lightweight and trained for two epochs; mean final training accuracy in the confirmation bank was 12.49% (range 8.45%–15.04%). This is a low-accuracy model regime, which limits broad claims about forecasting stronger production models.
- Each condition used the fixed 1,000-image balanced slice (10 per class). The hierarchical intervals resample architecture family, lineage within family, and reversal group; they do not resample images from the fixed slice.
- The CIFAR-100 test-pickle MD5 matches the recorded canonical value, and the 10,000 image-folder test pixels were verified against it. Training images came from the pinned image-folder transport commit; a separate canonical training-archive checksum was not computed in this run.
- Phase 3A/3B files and outcomes were not changed. Phase 3C remains **not run**; these results are not its substitute.

## Audit files

- `FROZEN_PHASE4_METHODS.json` — fitted coefficients, selected pair groups, development-only tuning record, and code/protocol hashes.
- `CONFIRMATION_CHECKPOINT_LEDGER.json` — checkpoint hashes, frozen-method hash, and one-time opening record. Checkpoint binaries remain ignored and out of Git.
- `results/confirmation-behavior.csv` — measured confirmation behavior and the recorded behavior hash.
- `results/confirmation-forecast.csv` / `results/forecast.json` — frozen-method predictions and hashes.
- `results/PHASE4_ANALYSIS.json` — full metric table, all random designs, contrasts, intervals, and the pre-registered gate result.
