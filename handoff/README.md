# Handoff utilities

- `CODING_HARNESS_HANDOFF.md`: project state, guardrails, and suggested next steps for an AI coding agent.
- `setup_windows_cpu.bat`: creates a local virtual environment and installs CPU-only PyTorch plus project requirements.
- `download_assets_windows.bat`: downloads CIFAR-10-C and, only if a verified model manifest exists, the listed weights.
- `download_phase3c_assets.py`: standard-library downloader with SHA-256 checks for manifest-listed checkpoints and safe CIFAR-10-C tar extraction.
- `model_manifest.template.json`: schema example. It is intentionally empty: no Phase-3C model bank is frozen or verified.

No datasets or model-weight binaries are included in the handoff ZIP.
