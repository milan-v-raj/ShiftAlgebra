"""Source-file integrity pins for the Phase-4 frozen confirmation run."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES = {
    "phase4_init": "v4/phase4/__init__.py",
    "phase4_manifest_generator": "v4/phase4/manifest.py",
    "phase4_training": "v4/phase4/train_bank.py",
    "phase4_evaluation": "v4/phase4/evaluate_bank.py",
    "phase4_method": "v4/phase4/method.py",
    "phase4_method_freezer": "v4/phase4/freeze_methods.py",
    "phase4_forecast": "v4/phase4/forecast.py",
    "phase4_analysis": "v4/phase4/analyze.py",
    "phase4_integrity_guard": "v4/phase4/integrity.py",
    "phase4_preregistration": "v4/phase4/PHASE4_PAIR_BUDGET_PREREGISTRATION.md",
    "phase3a_corruptions": "v4/phase3a/corruptions.py",
    "phase2g_models": "v4/phase2g/models.py",
    "phase2f_data_loader": "v4/phase2f/data.py",
    "phase2f_normalization": "v4/phase2f/train_bank.py",
    "phase2_training_helpers": "v4/phase2/train_bank.py",
    "shared_metrics": "v4/analysis/metrics.py",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes() -> dict[str, str]:
    return {name: sha256(ROOT / relative) for name, relative in SOURCE_FILES.items()}


def verify_source_hashes(expected: dict[str, str]) -> None:
    actual = source_hashes()
    if actual != expected:
        changed = sorted(
            name for name in set(actual) | set(expected)
            if actual.get(name) != expected.get(name)
        )
        raise ValueError("Phase-4 frozen source hash mismatch: " + ", ".join(changed))
