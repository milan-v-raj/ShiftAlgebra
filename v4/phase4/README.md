# Phase 4 — Pair-calibration budget study

Phase 4 tests whether five bidirectional pair groups (10 directed measurements) can retain useful composition forecasts relative to all 15 groups (30 directed measurements), using fresh CIFAR-100 model lineages, fresh per-class image slices, and unseen length-4–6 target words. It uses the existing clean-room corruption operators; it is **not** official CIFAR-C/ImageNet-C validation and is not independent corruption-implementation replication.

## Frozen protocol and method

- [`PHASE4_PAIR_BUDGET_PREREGISTRATION.md`](PHASE4_PAIR_BUDGET_PREREGISTRATION.md) — question, methods, analysis, information boundary, and no-retuning rules.
- [`PHASE4_MANIFEST.json`](PHASE4_MANIFEST.json) — deterministic model roster, seeds, image offsets, target words, and random pair designs.
- [`FROZEN_PHASE4_METHODS.json`](FROZEN_PHASE4_METHODS.json) — development-only `q` values, fitted coefficients, selected-five design, all 20 random-design fits, source hashes, and the development behavior hash.
- `manifest.py`, `method.py`, `freeze_methods.py`, `forecast.py`, `analyze.py`, and `integrity.py` — generation, fitting, sealed confirmation guard, and frozen analysis.

The fitted method file is local and must be committed and pushed with its pinned source before confirmation-bank behavior is evaluated. The confirmation checkpoint ledger must also be committed with `behavior_opened: false` before the single permitted opening.

## Execution state

- **Development complete:** 18 fresh lineages / 36 snapshots trained for two epochs each; 97 conditions measured over 1,000 images; 3,492 behavior rows saved under `results/`.
- **Method fit and frozen using development only:** five selected pair groups are `Brightness|GaussianNoise`, `Brightness|MotionBlur`, `Brightness|Pixelate`, `GaussianNoise|Pixelate`, and `MotionBlur|ShotNoise`. The development macro normalized MAE is recorded for audit only; it is not confirmation evidence.
- **Confirmation unopened:** no confirmation bank has been trained, no confirmation behavior has been evaluated, and no Phase-4 confirmation outcome exists. Do not modify the frozen method or selection rule after the confirmation ledger is sealed.
- CIFAR-100 test transport evidence is recorded in `v4/phase2f/DATA_PROVENANCE.json`: the test-pickle MD5 matches the recorded canonical value and all 10,000 test image pixels match it. Training images came from the pinned GitHub image-folder transport commit in that provenance; no separate canonical training-archive checksum was computed here.
- Checkpoints and dataset/cache files remain outside Git under ignored `checkpoints_v4/` and `data/` paths. No model bank was downloaded for Phase 3C; Phase 3C remains not run.

## Next steps

1. Review the protocol, frozen method, and development artifacts.
2. Commit and push the Phase-4 source, manifest, frozen method, and audit-sized development outputs; do not include dataset binaries or checkpoints.
3. Train the confirmation bank only from the committed frozen method; commit/push its checkpoint-hash ledger with `behavior_opened: false`.
4. Evaluate confirmation once, then run `forecast.py` and `analyze.py`. Retain all outcomes without retuning.

The Phase 4 standard-library and method tests can be run with:

```text
python -m unittest v4.phase4.test_manifest v4.phase4.test_method -v
```
