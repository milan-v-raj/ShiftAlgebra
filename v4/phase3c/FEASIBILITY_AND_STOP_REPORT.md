# Phase 3C Feasibility Review and Stop Decision

**Assessment date:** 2026-10-07

**Requested direction:** official CIFAR-10-C evaluation with a broader pretrained CIFAR-10 model bank, inference-only where practical

**Decision:** **NOT RUN — required benchmark data and model weights are not accessible in this execution environment**

**Scientific result:** none; this is an operational stop, not a failed Phase-3C scientific gate.

## Executive decision

Phase 3C was the next proposed test of whether the favorable error and ranking pattern from Phases 3A/3B survives an independent, official corruption implementation. I checked the available workspace and the permitted acquisition routes. The official CIFAR-10-C arrays and usable pretrained checkpoints are absent locally; the public source code is reachable on GitHub, but the dataset and a documented pretrained model bank point to external download hosts that this sandbox cannot reach. The system Python also has no PyTorch, NumPy, SciPy, or Pillow environment installed.

Because the target data and model bank are prerequisites—not optional conveniences—I did **not** substitute the clean-room corruptions, retrain a new bank, change the method, or report proxy results as Phase 3C. No Phase-3C protocol was frozen, no confirmation behavior was opened, and no Phase-3C gate was evaluated.

## Feasibility checks

| Requirement | Check | Finding |
|---|---|---|
| Official CIFAR-10-C archive | Searched the workspace for NumPy corruption arrays and checked the available public source route | No CIFAR-10-C archive or corruption arrays are present locally. The accessible [`hendrycks/robustness`](https://github.com/hendrycks/robustness) repository contains CIFAR-C generation code, not the full benchmark archive. |
| Archive download | Probed the public Zenodo record/file URL | The request failed at TLS connection with `SSL_ERROR_SYSCALL`. The execution environment permits outbound access to GitHub and package indexes, not the Zenodo data host. |
| Pretrained CIFAR-10 model bank | Checked the local workspace and the public [`huyvnphan/PyTorch_CIFAR10`](https://github.com/huyvnphan/PyTorch_CIFAR10) model source | No `.pt`, `.pth`, or `.ckpt` files are present locally. The repository documents its 933 MB weight bundle on Box and a Google Drive backup; its GitHub tree contains model code, not the checkpoints. |
| Runtime dependencies | Checked system Python 3.11.2 | `torch`, `torchvision`, `numpy`, `scipy`, and `Pillow` are not installed; there is no `.venv`. These packages could be installed from the allowed package index, but doing so cannot supply the missing benchmark or weights. |
| CPU / memory / disk | Checked the sandbox allocation | 2 CPU cores, about 3.8 GiB RAM, and about 20 GiB free disk. This is a constraint, but not the decisive blocker for a carefully streamed inference run. |

The GitHub search/check was a feasibility check, not an exhaustive claim that no third-party mirror exists anywhere. A third-party copy would still require provenance and byte-level validation against the official benchmark before it could count as official CIFAR-10-C.

## Why I stopped instead of substituting

A valid Phase 3C would need both (1) the official corruption arrays or a reproducible, verified path to them and (2) a model bank with accessible checkpoint files, preprocessing, labels, licenses, and checksums. Without these, inference metrics, corruption severity, data provenance, and any comparison against the existing studies cannot be audited. Installing packages alone would not resolve that gap.

This decision preserves the prospective boundary: Phase 3B remains untouched, its failed 6/7 gate remains the last result, and no post-outcome changes were made to its method or interpretation. **Phase 3C is not a result and must not be described as either a pass or a failure.**

## Paper-facing conclusion

A defensible paper should report the mixed evidence, not imply that the next official-benchmark test succeeded:

- On the CIFAR-100 synthetic-corruption protocol, Phase 2F passed its sealed six-coordinate gate; Phase 2G passed strict no-refit transfer to six unseen lightweight architecture families. These are positive but bounded within-dataset and within-transformation-system findings.
- On the six clean-room common-corruption categories, Phase 3A (CIFAR-100) and prospective Phase 3B (CIFAR-10) both improved all six point MAEs, controlled rank, and the aggregate hierarchical error estimate. Both unchanged conjunctive gates **failed 6/7** because top-1 model-selection regret was strictly worse than `g0`.
- Phase 3A regret was **0.1083 → 0.1367 pp**; Phase 3B regret was **0.7125 → 0.7275 pp**. The results agree directionally on 6/6 metric improvements and 7/7 gate decisions, but both fail the same selection criterion.
- The clean-room corruption implementation is shared across Phases 3A/3B. Phase 3B therefore does not establish independent corruption-implementation replication. Official CIFAR-C, natural shifts, and modern public checkpoints remain untested.

### Draft abstract for an evidence-aligned paper

> Predicting classifier behavior under composed image corruptions may reduce the need to evaluate every composition, but the value of composition-aware forecasts depends on the endpoint and calibration regime. We evaluate forecasts built from clean, single-corruption, and directed-pair behavior across a six-coordinate outcome vector. In a sealed CIFAR-100 synthetic-corruption benchmark, full composition forecasting improved normalized error, controlled model ranking, and top-1 selection regret; the frozen method also transferred without refitting to six unseen lightweight architecture families. In two prospective clean-room common-corruption evaluations on CIFAR-100 and CIFAR-10, a symmetric composition forecaster improved all six coordinate MAEs and controlled rank, but both preregistered all-required gates failed because accuracy-selection regret was slightly worse than the metadata/clean baseline. These results support conditional benefits for behavior-error and ranking forecasts under the tested calibration regime, but do not establish reliable model selection, official CIFAR-C transfer, natural-shift generalization, or a universal non-commutative Shift Algebra. An official CIFAR-10-C follow-up was not run because its data and candidate checkpoint bank were inaccessible in the execution environment; this is a missing experiment, not a negative result.

The paper should make clear that the forecaster has access to per-model calibration outcomes on identity, singles, and directed pairs. It is not a no-calibration method. The term “target-free” applies only to withholding behavior on the composed target from fitting/prediction features.

## Requirements before Phase 3C can resume

1. Make a licensed official CIFAR-10-C archive available in ignored storage, together with its source URL, archive checksum, labels, corruption-array checksums, and documented severity ordering.
2. Make a sufficiently broad pretrained CIFAR-10 checkpoint bank available in ignored storage, with architecture/source, checkpoint hashes, preprocessing, class mapping, licenses, and a CPU-load smoke test for each model.
3. Install and pin the Python dependencies, then validate the official data and every checkpoint before writing results.
4. Freeze a new Phase-3C protocol and analysis implementation before viewing any Phase-3C confirmation behavior. Preserve all six metrics and the all-required selection-regret gate; do not retune Phase 3A/3B or optimize against their regret failures.
5. Ensure the single-corruption implementation/arrays match the official benchmark, define deterministic seed pairing for composed corruptions, and keep development and confirmation model/target partitions disjoint.
6. Commit and push the frozen method before opening confirmation, then retain the result regardless of outcome.

Until these inputs are available, the appropriate next step is manuscript consolidation and a transparent statement that the official benchmark was not run—not another clean-room proxy experiment.
