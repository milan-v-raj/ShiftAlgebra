"""Source hashes and pushed-artifact guards for the Phase-5 freeze."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FROZEN_SOURCE_FILES = (
    "v4/phase5/__init__.py",
    "v4/phase5/integrity.py",
    "v4/phase5/models.py",
    "v4/phase5/data.py",
    "v4/phase5/manifest.py",
    "v4/phase5/pair_basis.py",
    "v4/phase5/nested_cv.py",
    "v4/phase5/method.py",
    "v4/phase5/train_bank.py",
    "v4/phase5/evaluate_bank.py",
    "v4/phase5/forecast.py",
    "v4/phase5/analyze.py",
    "v4/phase5/freeze_methods.py",
    "v4/phase5/test_models.py",
    "v4/phase5/test_pair_basis.py",
    "v4/phase5/test_pipeline.py",
    "v4/phase5/requirements-confirmation.txt",
    "v4/phase5/FORECAST_QUALITY_PLAN.md",
    "v4/phase5/CPU_OPTIMIZATION_REPORT.md",
    "v4/phase5/README.md",
    "v4/phase5/results/NESTED_PAIR_BASIS_CV.json",
    "v4/phase5/results/TRAIN_ONLY_CPU_PILOTS.json",
    "v4/phase2/train_bank.py",
    "v4/phase2/models.py",
    "v4/phase2f/data.py",
    "v4/phase2f/DATA_PROVENANCE.json",
    "v4/phase3a/corruptions.py",
    "v4/phase4/__init__.py",
    "v4/phase4/integrity.py",
    "v4/phase4/manifest.py",
    "v4/phase4/method.py",
    "v4/phase4/FROZEN_PHASE4_METHODS.json",
    "v4/phase4/PHASE4_MANIFEST.json",
    "v4/phase4/CONFIRMATION_CHECKPOINT_LEDGER.json",
    "v4/phase4/results/development-behavior.csv",
    "v4/phase4/results/confirmation-behavior.csv",
    "v4/analysis/metrics.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes() -> dict[str, str]:
    hashes = {}
    missing = []
    for relative in FROZEN_SOURCE_FILES:
        path = ROOT / relative
        if not path.is_file():
            missing.append(relative)
        else:
            hashes[relative] = sha256(path)
    if missing:
        raise FileNotFoundError("missing frozen Phase-5 source(s): " + ", ".join(missing))
    return hashes


def require_pushed_files(paths: list[Path] | tuple[Path, ...], label: str) -> None:
    """Require named files to be tracked, clean, and already on origin's branch."""
    current = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    if not current:
        raise RuntimeError(f"{label}: not on a named branch")
    remote_ref = f"origin/{current}"
    if subprocess.run(
        ["git", "rev-parse", "--verify", remote_ref], cwd=ROOT,
        capture_output=True, text=True,
    ).returncode:
        raise RuntimeError(f"{label}: fetch/push the current branch before continuing ({remote_ref})")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{label}: required file missing: {path}")
        relative = path.resolve().relative_to(ROOT).as_posix()
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", relative], cwd=ROOT,
            capture_output=True, text=True,
        )
        if tracked.returncode:
            raise RuntimeError(f"{label}: file not committed: {relative}")
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", relative], cwd=ROOT,
            capture_output=True, text=True,
        )
        if dirty.stdout.strip():
            raise RuntimeError(f"{label}: file has uncommitted changes: {relative}")
        commit = subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", relative], cwd=ROOT, text=True
        ).strip()
        if subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, remote_ref],
            cwd=ROOT, capture_output=True, text=True,
        ).returncode:
            raise RuntimeError(f"{label}: file not yet pushed to {remote_ref}: {relative}")
