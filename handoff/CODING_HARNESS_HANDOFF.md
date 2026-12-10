# ShiftAlgebra — coding-harness handoff

This folder is for handing the repository to a coding harness. The ZIP includes the current source, reports, compact result tables/JSON, tests, and these handoff utilities. It intentionally excludes `.git`, virtual environments, and any datasets or model-weight binaries.

## Important status

- **Phase 3C was not run.** The official CIFAR-10-C archive and a verified pretrained model bank were not available in the original execution environment. This is an operational stop, not a scientific pass or failure.
- The ZIP does **not** contain CIFAR-10-C, checkpoint weights, or an approved list of models. The CIFAR-10-C downloader is included; model downloads are supported through a SHA-256-verified manifest, but the manifest is intentionally left unfilled because no bank has been selected and verified.
- The dataset URL was unreachable from the original environment. The harness should try it only in an environment with access to Zenodo; if it remains unavailable, record the blocker and stop rather than substituting a proxy and calling it official CIFAR-C.
- A locally computed hash records the bytes received; it is not, by itself, independent proof that a file is authentic. Record and check an authoritative checksum when one is available.

## Suggested first steps for the harness

1. Read the root `README.md`, `v4/CURRENT_SCIENTIFIC_CONCLUSION.md`, and `v4/phase3c/FEASIBILITY_AND_STOP_REPORT.md` before changing code.
2. Preserve the reported outcomes and all six behavior measures, including the selection-regret result. Do not describe Phase 3C as a scientific failure or success.
3. If pursuing Phase 3C, first identify an official CIFAR-10-C source and a **fixed** model list. For each checkpoint, document its source, license, architecture, preprocessing, class mapping, and independently sourced SHA-256 checksum. Fill `model_manifest.json` only after these are checked.
4. Freeze a new Phase-3C protocol and analysis before examining confirmation behavior. Do not retune Phases 3A/3B or optimize against their regret results. If required assets or provenance cannot be verified, stop and report the limitation.
5. Keep execution CPU-only, set PyTorch/BLAS thread counts to 2, and respect the target machine budget: Windows, 2 CPU cores, 3.8 GB RAM, and 20 GB free disk. Check free disk before downloading/extracting the corruption archive.

## Windows setup

From the extracted project folder, run:

```bat
handoff\setup_windows_cpu.bat
```

Then, in a network environment that permits the official dataset host, run:

```bat
handoff\download_assets_windows.bat
```

The dataset archive and extracted arrays are written under `data\external\`. Model files are written under `data\checkpoints\` only when a verified `handoff\model_manifest.json` has been added. Start from `model_manifest.template.json`; do not leave placeholder hashes or unverified weights in the active manifest.

## Existing project code

The archive preserves the repository layout. Phase scripts and tests are under `v4/`; legacy V1–V3 code is under `src/`; research plans, reports, current conclusions, and compact existing outputs remain at the project root and under `v4/`.
