# Phase 4 — Pair-calibration budget study

Phase 4 tested whether five bidirectional pair groups (10 directed measurements) retain useful composition forecasts relative to all 15 groups (30 directed measurements), using fresh CIFAR-100 model lineages, fresh per-class image slices, and unseen length-4–6 target words. It uses the existing clean-room corruption operators; it is **not** official CIFAR-C/ImageNet-C validation and is not independent corruption-implementation replication.

## Frozen protocol and method

- [`PHASE4_PAIR_BUDGET_PREREGISTRATION.md`](PHASE4_PAIR_BUDGET_PREREGISTRATION.md) — question, methods, analysis, information boundary, and no-retuning rules.
- [`PHASE4_MANIFEST.json`](PHASE4_MANIFEST.json) — deterministic model roster, seeds, image offsets, target words, and random pair designs.
- [`FROZEN_PHASE4_METHODS.json`](FROZEN_PHASE4_METHODS.json) — development-only `q` values, fitted coefficients, selected-five design, all 20 random-design fits, source hashes, and the development behavior hash.
- [`PHASE4_RESULTS.md`](PHASE4_RESULTS.md) — concise confirmation report; full metrics and intervals are in `results/PHASE4_ANALYSIS.json`.
- [`POSTHOC_PAIR_DIAGNOSTIC.md`](POSTHOC_PAIR_DIAGNOSTIC.md) — exploratory fixed-coefficient pair deletions; this does not change the frozen confirmation result or gate.

## Execution state

- Development and confirmation banks were each trained as 18 fresh lineages / 36 snapshots (two epochs per lineage). Each split has 97 conditions over 1,000 images and 3,492 measured behavior rows.
- The fitted method and code were pushed before confirmation behavior was opened. The checkpoint ledger was also pushed with `behavior_opened: false`; confirmation behavior was then evaluated exactly once. The ledger now contains the opening state and behavior hash.
- **The preregistered selected-five utility gate was not met.** Selected-five improved over `g0`, but did not establish improvement over the mean of 20 random-five designs; it also had higher macro normalized MAE than all-pairs. See `PHASE4_RESULTS.md` and `results/PHASE4_ANALYSIS.json`.
- CIFAR-100 test-pickle MD5 matches the recorded canonical value and all 10,000 test image pixels match it. Training images came from the pinned GitHub image-folder transport commit; a separate canonical training-archive checksum was not computed.
- Dataset/cache files and checkpoint binaries remain outside Git under ignored `data/` and `checkpoints_v4/` paths. Phase 3A/3B remain unchanged. Phase 3C remains **not run**.

## Audit and rerun

The confirmation behavior, frozen forecast CSV, JSON analysis, checkpoint ledger, and frozen method file are the audit record. The primary scripts are:

```text
python -m v4.phase4.forecast
python -m v4.phase4.analyze
```

The forecast/analyze scripts verify the frozen method, source hashes, opened behavior hash, and output hashes. They must not be used to retune the fitted method after confirmation.
