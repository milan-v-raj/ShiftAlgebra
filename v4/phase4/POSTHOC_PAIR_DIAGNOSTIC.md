# Phase 4 post-hoc pair sensitivity diagnostic

**Status:** exploratory, post-hoc, fixed-coefficient sensitivity analysis; not confirmatory. The preregistered Phase 4 result and its failed selected-five utility gate are unchanged.

## Method

For each unordered pair group, both directed confirmation inputs were removed from the relevant frozen forecaster, one group at a time. The development-fitted coefficients were held fixed; no refitting, pair reselection, interval testing, or significance claim was performed. Positive change in macro normalized MAE means that deletion worsened the fixed forecaster on the confirmation slice. Pair groups appear together in target words, so the changes are not independent causal effects. Because coefficients were fit with the full corresponding design, these deletions also create an input-distribution shift.

## What the fixed models were sensitive to

Full all-pairs macro normalized MAE was **0.39514**. Removing the following groups produced the largest increases:

| Removed unordered group | Change in macro normalized MAE | Target-word exposure | In selected five? |
|---|---:|---:|:---:|
| `MotionBlur|ShotNoise` | +0.10856 | 44 / 60 | Yes |
| `GaussianNoise|MotionBlur` | +0.07003 | 44 / 60 | No |
| `Pixelate|ShotNoise` | +0.02255 | 42 / 60 | No |
| `Brightness|ShotNoise` | +0.01562 | 44 / 60 | No |
| `GaussianNoise|Pixelate` | +0.01234 | 42 / 60 | Yes |
| `Brightness|GaussianNoise` | +0.01116 | 46 / 60 | Yes |

The frozen selected-five model's largest sensitivity was also `MotionBlur|ShotNoise`: deleting it increased its macro normalized MAE by **+0.11181**. Deleting its other four groups increased error by **+0.00310 to +0.01451**. Under these fixed-coefficient deletions, selected-five's accuracy regret point estimate remained 0.03833 pp; that does not imply the other forecast coordinates were unaffected.

The all-pairs model was particularly sensitive to `MotionBlur|ShotNoise` and `GaussianNoise|MotionBlur`; the latter was not in the development-selected five. Removing several JPEG-related groups changed the all-pairs error only slightly in the improving direction (largest decrease: −0.00188 for `JPEGCompression|ShotNoise`). These are model-sensitivity observations, not evidence that a different subset would generalize better after refitting.

## Interpretation and limits

The diagnostic suggests that the frozen all-pairs predictor relied heavily on the MotionBlur–ShotNoise interaction, and that GaussianNoise–MotionBlur is a candidate worth testing in a **new** study. It does not show that adding this group to the selected-five design would improve a newly fitted forecaster: that comparison requires refitting and independent confirmation. There are no confidence intervals, multiple-comparison corrections, or causal claims here. The original Phase 4 comparison remains the confirmatory result.

Full per-group and per-metric deltas, including all-pairs and selected-five deletions, are in `results/POSTHOC_PAIR_DIAGNOSTIC.json`; the script is `posthoc_pair_diagnostic.py`.
