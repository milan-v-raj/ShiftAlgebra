# Phase 5 — Within-CIFAR-100 forecast-quality study

**Primary goal:** improve forecasts of held-out composition behavior, measured as six-metric macro normalized MAE. Pair-measurement budget and model-selection regret are secondary.

## Protocol status and scope

This branch contains the prospective Phase-5 design, frozen method fit, training/evaluation code, and analysis protocol. The selected design uses a fixed within-CIFAR-100 image split: 48,000 images for model training and 2,000 reserved images (20 per class). The reserved sample was seen by historical Phase-4 models, so it is **model-unseen for Phase 5**, not globally unseen. This is not independent-dataset validation and is not official CIFAR-C evaluation.

The approval for this phase covered pre-freeze integrity checks and protocol freeze/push only. It did **not** authorize full-bank training, Phase-5 checkpoint creation, calibration behavior measurement, or reserved-image target behavior evaluation. The 18-lineage bank remains untrained until the user separately authorizes it. The training script requires `--run-bank`; do not pass that flag without separate authorization.

## Frozen design

- Six CIFAR-100-compatible families, initialized from scratch: ResNet-18, WideResNet-28-4, DenseNet-121, MobileNetV3-Large, EfficientNet-B0, ConvNeXt-Tiny.
- Three Phase-4 recipes per family: `erm_flip`, `label_smooth`, `noise_aug`; 18 independent lineages total.
- 20 epochs, one final epoch-20 snapshot per lineage, AdamW at learning rate 0.003 and weight decay 0.0001.
- Approved CPU settings: two threads, batch 128, channels-last. DenseNet uses the documented 3×3 stride-2 stem, no max-pool, and bottleneck activation checkpointing.
- Training normalization moments are computed from the 48,000-image complement only. The manifest records every training and reserved image ID, class, pixel SHA256, and split-rank SHA256.
- Calibration is identity, six singles, and all 30 directed pairs. Targets are 60 frozen words in 30 reversal groups, 10 groups each at lengths four, five, and six. This is 97 conditions per lineage and 1,746 behavior rows across 18 lineages.

## Primary method comparison

The candidate is a pair-typed ridge basis: Phase-4 `g0` covariates and independent/envelope components plus 15 masked symmetric and 15 target-order-aligned directional pair residuals. A directed residual is pair behavior minus both single effects plus identity. The reference is aggregate full-pair ridge, fitted with the same historical data and the same full-pair calibration information. Phase-4 frozen full-pair and `g0` forecasters are additional labeled references.

The fitting and setting-selection data are already-opened Phase-4 development and confirmation outcomes, treated as historical development data only. Nested blocked CV and the candidate basis are post-hoc development evidence, not independent confirmation. Phase-5 target-composition behavior remains evaluation-only and cannot be used for fitting, tuning, or feature changes.

The primary contrast is candidate minus reference on six-metric macro normalized MAE using scales frozen from Phase-4 development targets. Improvement is declared only if the paired hierarchical 95% interval lies entirely below zero. The fixed image sample is not resampled; the interval resamples architecture family, lineage within family, and target reversal group. All four methods and unfavorable outcomes are to be reported.

## Safe command sequence

- `python -m v4.phase5.manifest` regenerates the prospective manifest and hashes. It reads image pixels for deterministic partition identity only; it does not measure model behavior.
- `python -m v4.phase5.nested_cv` runs post-hoc development-only nested CV on already-opened Phase-4 outcomes. It never reads Phase-5 reserved behavior and is not confirmation.
- `python -m v4.phase5.freeze_methods --audit-only` performs the pre-freeze split/source checks and historical fit without writing frozen protocol files.
- `python -m v4.phase5.freeze_methods` freezes the audited method and manifest. Commit and push the complete protocol on the active branch.
- Full-bank training is a separate future action: only after explicit user authorization may `python -m v4.phase5.train_bank --run-bank` be run.
- Calibration/target evaluation are also separately authorized. The evaluator requires a pushed training/checkpoint ledger; target evaluation further requires pushed calibration artifacts and frozen forecasts and consumes the one-shot ledger before target forward passes.

The Phase-4 tree and earlier-phase results remain unchanged. See `FORECAST_QUALITY_PLAN.md` for detailed methods and boundaries, and `CPU_OPTIMIZATION_REPORT.md` for the training-only feasibility record.
