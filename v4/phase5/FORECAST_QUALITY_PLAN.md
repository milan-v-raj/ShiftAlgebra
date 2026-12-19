# Phase 5 forecast-quality protocol

**Study scope:** a within-CIFAR-100 image split and a project-written synthetic transformation system. This is not independent-dataset validation and does not use official CIFAR-C.

## Objective and user-approved design

The primary goal is better forecasts of classifier behavior on held-out transformation compositions. Pair-calibration efficiency and model-selection regret are secondary. The primary endpoint is six-metric macro normalized MAE, with scales frozen from Phase-4 development targets.

- Reserve 20 CIFAR-100 training images per fine class (2,000 total); use the other 48,000 images for all new Phase-5 model training. A deterministic SHA256-ranked image list fixes membership. Historical Phase-4 models trained on the full dataset, so the reserved pixels are unseen only by Phase-5 models.
- Train six new model families from scratch, without pretrained weights: ResNet-18, WideResNet-28-4, DenseNet-121, MobileNetV3-Large, EfficientNet-B0, and ConvNeXt-Tiny. All are adapted for 32×32 CIFAR-100 inputs and a 100-class head.
- Reuse the three Phase-4 recipes (`erm_flip`, `label_smooth`, `noise_aug`), giving 18 lineages. Train 20 epochs per model and retain one epoch-20 snapshot.
- Use the approved batch size 128, two CPU threads, channels-last memory format, and documented DenseNet-121 adaptation: 3×3 stride-2 stem, no max-pool, bottleneck activation checkpointing.
- Compute normalization moments only from the 48,000 training complement. Use the Phase-4 augmentation recipe implementation and AdamW (learning rate 0.003, weight decay 0.0001).

The pinned image source is a GitHub transport and lacks an independently verified canonical training-archive checksum. The manifest therefore records all image IDs and pixel hashes, pinned transport commit IDs, and the full split aggregate hash. The existing Phase-4 audit verified the canonical test image pixels; that is separate from the Phase-5 training split provenance limitation.

## Conditions and information boundary

For each of 18 lineages, the calibration information consists of identity, six singles, and all 30 directed two-operation measurements. Target words comprise 30 reversal groups—10 groups each of lengths four, five, and six—with both directions frozen for each group (60 words total). Target reversal groups are excluded from prior manifests. The complete roster is 97 conditions per lineage and 1,746 behavior rows.

The forecaster may use only identity, singles, directed pairs, model metadata, and fixed Phase-4 scales. It must not read target-composition outcomes. The fixed class-balanced reserved sample contains 20 images per class. The primary interval resamples model family, lineage within family, and target reversal group; it does not resample the fixed images.

## Candidate, reference, and fitting boundary

The candidate is a pair-typed ridge basis. It extends Phase-4 `g0` covariates and independent/envelope components with 15 masked symmetric pair residuals and 15 order-aligned directional pair residuals. For an ordered pair, the residual is `M(i∘j) − M(i) − M(j) + M(clean)`. The reference is aggregate full-pair ridge. Both get the same identity/single/directed-pair calibration measurements.

The pair-typed basis was chosen after exploratory work on already-opened Phase-4 outcomes. Nested blocked CV is development evidence only. Phase-4 development and confirmation outcomes are both reused as historical development data for the final Phase-5 candidate/reference fit; this is declared, hash-bound, and not presented as new confirmation. New Phase-5 family indicators are all zero because all six family names are unseen by the historical Phase-4 fit. Parameter count, epoch, word descriptors, and shared recipe indicators remain populated.

## Primary analysis

1. Compute each of the six native-coordinate MAEs for candidate and reference.
2. Divide each coordinate's MAE by the corresponding Phase-4 development target scale frozen before Phase-5 outcomes; average the six normalized errors.
3. Compute the paired difference `pair_basis_ridge − aggregate_full_pair_ridge`.
4. Use the predeclared hierarchical paired bootstrap with 10,000 draws and seed 72,501: resample six architecture families, then lineages within each sampled family, and target reversal groups. Keep paired method outcomes together. The image sample is fixed.
5. Call forecast error improved only when the 95% interval upper bound is below zero. Report point estimate, interval, all methods, all six coordinates, controlled model-rank Spearman, and accuracy top-one selection regret. Do not claim non-inferiority or equivalence without a separately frozen margin.

## Feasibility record

The prior isolated training-only CPU pilots used the actual 48,000-image complement, batch 128, channels-last, and two threads. The reported step means projected approximately **234,496 seconds (65.14 hours)** of optimizer-step work across all 18 lineages. This excludes full-epoch data loading, checkpoint I/O, and evaluation and is not a wall-time guarantee. No new training or model pilot is authorized as part of the current freeze-only scope. Full measurements and limitations are in `CPU_OPTIMIZATION_REPORT.md` and the hash-bound pilot summary JSON.

## Freeze and authorization sequence

1. Generate and audit the manifest, image IDs/pixel hashes, target words, data-source commits, all code/report hashes, and historical-method fit.
2. Freeze and push the complete protocol, source, manifest, candidate/reference coefficients and scales, metadata mapping, clipping, and analysis.
3. **Do not** train the full bank, create checkpoints, evaluate calibration behavior, or evaluate reserved-image target behavior under the freeze-only approval.
4. If separately authorized later: train all 18 lineages; hash checkpoints; commit/push the unopened training/checkpoint ledger; evaluate identity/single/directed-pair calibration only; push calibration artifacts; save and push forecasts for every frozen target; then open/score targets once with the frozen analysis.
5. Do not rerun or change Phase 4. Do not revise the frozen protocol after target outcomes are opened.
