#!/usr/bin/env python3
"""Audit and freeze Phase-5 design/methods without full-bank training.

`--audit-only` runs deterministic pre-freeze integrity checks and the
historical-Phase-4-only fit without changing the manifest. Default mode is a
one-shot freeze. Both modes fail if any Phase-5 bank, checkpoint, calibration
behavior, forecast, or target outcome artifact already exists.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from v4.phase2.train_bank import sha256
from v4.phase4 import METRICS
from v4.phase5.data import load_phase5_partition
from v4.phase5.integrity import FROZEN_SOURCE_FILES, source_hashes
from v4.phase5.method import fit_candidate_and_reference
from v4.phase5.models import EPOCHS, FAMILIES, RECIPES

ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "v4/phase5"
RESULTS = P5 / "results"
MANIFEST_PATH = P5 / "PHASE5_MANIFEST.json"
FROZEN_PATH = P5 / "FROZEN_PHASE5_METHODS.json"
CHECKPOINTS = ROOT / "checkpoints_v4/phase5"
FORBIDDEN_ARTIFACTS = (
    P5 / "CONFIRMATION_CHECKPOINT_LEDGER.json",
    P5 / "CONFIRMATION_FORECAST_LEDGER.json",
    RESULTS / "confirmation-training.json",
    RESULTS / "calibration-behavior.csv",
    RESULTS / "calibration-evaluation.json",
    RESULTS / "calibration-clean-centroids.json",
    RESULTS / "confirmation-forecast.csv",
    RESULTS / "target-behavior.csv",
    RESULTS / "target-evaluation.json",
    RESULTS / "PHASE5_ANALYSIS.json",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_manifest(manifest: dict) -> dict:
    if manifest.get("status") != "PHASE5_CONFIRMATION_DESIGN_DRAFT_UNFROZEN":
        raise RuntimeError("only an unmodified draft Phase-5 manifest can be frozen")
    if set(manifest.get("source_files", {})) != set(FROZEN_SOURCE_FILES):
        raise ValueError("manifest source roster differs from the freeze source roster")
    actual_sources = source_hashes()
    if manifest["source_files"] != actual_sources:
        changed = [path for path in FROZEN_SOURCE_FILES if manifest["source_files"].get(path) != actual_sources.get(path)]
        raise ValueError("Phase-5 source files changed after manifest generation: " + ", ".join(changed))

    dataset = manifest["dataset"]
    if (dataset.get("model_training_images"), dataset.get("confirmation_images")) != (48_000, 2_000):
        raise ValueError("frozen split must be exactly 48,000 training / 2,000 reserved")
    training_images = dataset.get("model_training_image_records", [])
    reserved_images = dataset.get("reserved_image_ids", [])
    if len(training_images) != 48_000 or len(reserved_images) != 2_000:
        raise ValueError("manifest must enumerate all training and reserved image records")
    train_ids = {row["image_id"] for row in training_images}
    reserved_ids = {row["image_id"] for row in reserved_images}
    if len(train_ids) != 48_000 or len(reserved_ids) != 2_000 or train_ids & reserved_ids:
        raise ValueError("training/reserved image IDs are duplicated or overlap")
    train_class_counts = np.bincount([int(row["label"]) for row in training_images], minlength=100)
    reserved_class_counts = np.bincount([int(row["label"]) for row in reserved_images], minlength=100)
    if not np.all(train_class_counts == 480) or not np.all(reserved_class_counts == 20):
        raise ValueError("split is not balanced at 480 training / 20 reserved per class")
    for row in training_images + reserved_images:
        if len(row.get("pixel_sha256", "")) != 64 or len(row.get("rank_sha256", "")) != 64:
            raise ValueError("manifest lacks a full pixel/rank SHA256 for each image")

    prior_sources = manifest.get("prior_target_manifest_sources", [])
    if not prior_sources:
        raise ValueError("prior target manifest audit is missing")
    prior_paths = set()
    for record in prior_sources:
        relative = record["path"]
        path = ROOT / relative
        if relative in prior_paths or not path.is_file() or sha256(path) != record["sha256"]:
            raise ValueError(f"prior target manifest changed or is repeated: {relative}")
        prior_paths.add(relative)
    target_records = manifest.get("target_word_records", [])
    target_strings = {row["word_string"] for row in target_records}
    target_groups = {row["reverse_group"] for row in target_records}
    if len(target_records) != 60 or len(target_strings) != 60 or len(target_groups) != 30:
        raise ValueError("target roster must contain 60 words across 30 reversal groups")
    if target_groups & set(manifest.get("prior_target_reversal_groups_excluded", [])):
        raise ValueError("a target reversal group overlaps prior manifests")
    for length in (4, 5, 6):
        selected = [row for row in target_records if int(row["length"]) == length]
        if len(selected) != 20 or len({row["reverse_group"] for row in selected}) != 10:
            raise ValueError(f"target roster must contain 10 reversal groups at length {length}")

    spec = manifest["training"]
    if tuple(spec["architecture_families"]) != FAMILIES or tuple(spec["recipes"]) != RECIPES:
        raise ValueError("Phase-5 family or recipe roster differs from the approved design")
    if spec["epochs"] != EPOCHS or EPOCHS != 20 or spec["lineages"] != 18:
        raise ValueError("Phase-5 epochs/lineages differ from the approved 20-epoch design")
    if spec["threads"] != 2 or spec["batch_size"] != 128 or spec["memory_format"] != "channels_last":
        raise ValueError("Phase-5 resource settings differ from the approved freeze settings")
    if spec["optimizer"] != {"name": "AdamW", "learning_rate": 0.003, "weight_decay": 0.0001}:
        raise ValueError("Phase-5 optimizer settings differ from Phase 4")
    if len(spec["model_roster"]) != 18 or len({row["model_id"] for row in spec["model_roster"]}) != 18:
        raise ValueError("Phase-5 roster does not contain 18 unique epoch-20 models")
    expected_combinations = {(family, recipe) for family in FAMILIES for recipe in RECIPES}
    actual_combinations = {(row["family"], row["recipe"]) for row in spec["model_roster"]}
    if actual_combinations != expected_combinations:
        raise ValueError("Phase-5 roster does not cover every approved family/recipe pair")
    if manifest["metrics"] != list(METRICS):
        raise ValueError("Phase-5 metric roster differs from Phase 4")
    conditions = manifest.get("condition_records", [])
    calibrations = [row for row in conditions if row["role"] == "calibration"]
    targets = [row for row in conditions if row["role"] == "confirmation"]
    if len(calibrations) != 37 or len(targets) != 60 or len(conditions) != 97:
        raise ValueError("condition roster must contain 37 calibration and 60 target conditions")
    if manifest["evaluation"]["behavior_rows_expected"] != 18 * 97:
        raise ValueError("expected behavior row count is inconsistent")
    if manifest["evaluation"]["interval_bootstrap_draws"] != 10_000 or manifest["evaluation"]["interval_bootstrap_seed"] != 72_501:
        raise ValueError("primary interval procedure differs from the declared protocol")

    pilot = read_json(P5 / "results/TRAIN_ONLY_CPU_PILOTS.json")
    if pilot.get("status") != "TRAINING_ONLY_RESOURCE_PILOTS_RECORDED_FROM_PRIOR_PHASE5_RUNS":
        raise ValueError("CPU pilot evidence status/provenance mismatch")
    if len(pilot.get("families", [])) != 6 or len({row["family"] for row in pilot["families"]}) != 6:
        raise ValueError("CPU resource pilot evidence does not cover the six families")
    if any(row.get("reserved_behavior_accessed") is True for row in pilot["families"]):
        raise ValueError("CPU feasibility pilot record reports reserved behavior access")
    return spec


def check_partition_only(manifest: dict) -> dict:
    """Verify cached image identity, labels and split; never run model behavior."""
    torch.set_num_threads(2)
    partition = load_phase5_partition()
    train_idx = partition["training_indices"]
    reserved_idx = partition["confirmation_indices"]
    if len(train_idx) != 48_000 or len(reserved_idx) != 2_000:
        raise ValueError("verified image cache does not reproduce 48k/2k split")
    labels = partition["dataset"]["train_labels"]
    if not torch.equal(torch.bincount(labels[train_idx], minlength=100), torch.full((100,), 480)):
        raise ValueError("verified training split is not 480-per-class")
    if not torch.equal(torch.bincount(labels[reserved_idx], minlength=100), torch.full((100,), 20)):
        raise ValueError("verified reserved split is not 20-per-class")
    return {
        "status": "PIXEL_ID_AND_PARTITION_AUDIT_ONLY_NO_MODEL_BEHAVIOR_EVALUATION",
        "training_images": len(train_idx),
        "reserved_images": len(reserved_idx),
        "training_per_class": 480,
        "reserved_per_class": 20,
        "all_images_split_pixel_hash": manifest["dataset"]["all_train_images_split_and_pixel_hash_sha256"],
    }


def check_fitted_methods(fitted: dict) -> None:
    if fitted.get("status") != "FITTED_ON_ALREADY_OPENED_PHASE4_OUTCOMES_AS_HISTORICAL_DEVELOPMENT":
        raise ValueError("Phase-5 methods are not fitted from historical Phase-4 development data")
    historical = fitted["historical_fit"]
    if historical.get("pooled_models") != 72 or historical.get("fit_rows_per_method") != 4_320:
        raise ValueError("historical Phase-4 fit roster counts differ from the audited files")
    if set(fitted["phase4_reference_methods"]["frozen_models"]) != {"all_pairs", "g0"}:
        raise ValueError("Phase-4 frozen reference forecasters are incomplete")
    for method_name in ("candidate_pair_basis", "reference_aggregate_pair"):
        if set(fitted["models"][method_name]) != set(METRICS):
            raise ValueError(f"fitted model metrics incomplete for {method_name}")
        for metric, model in fitted["models"][method_name].items():
            mean = np.asarray(model["mean"], dtype=float)
            scale = np.asarray(model["scale"], dtype=float)
            coefficients = np.asarray(model["coefficients"], dtype=float)
            if mean.ndim != 1 or scale.shape != mean.shape or coefficients.shape != (len(mean) + 1,):
                raise ValueError(f"fitted model dimensions invalid: {method_name}/{metric}")
            if not np.isfinite(mean).all() or not np.isfinite(scale).all() or not np.isfinite(coefficients).all() or np.any(scale <= 0):
                raise ValueError(f"fitted model parameters invalid: {method_name}/{metric}")


def _run(audit_only: bool) -> dict:
    if FROZEN_PATH.exists():
        raise RuntimeError("Phase-5 frozen-method file already exists; refusing to refit")
    for path in FORBIDDEN_ARTIFACTS:
        if path.exists():
            raise RuntimeError(f"Phase-5 training/behavior artifact exists before freeze: {path.relative_to(ROOT)}")
    if any(CHECKPOINTS.glob("*.pt")):
        raise RuntimeError("Phase-5 checkpoint exists before protocol freeze")
    manifest = read_json(MANIFEST_PATH)
    spec = check_manifest(manifest)
    partition_audit = check_partition_only(manifest)
    fitted = fit_candidate_and_reference()
    check_fitted_methods(fitted)
    if audit_only:
        print(json.dumps({
            "audit_status": "PREFREEZE_CHECKS_PASSED_NO_FILES_FROZEN",
            "partition_audit": partition_audit,
            "historical_fit": fitted["historical_fit"],
            "method_settings": {
                name: {metric: {"q": row["q"], "alpha": row["alpha"]} for metric, row in models.items()}
                for name, models in fitted["models"].items()
            },
        }, indent=2, sort_keys=True))
        return fitted

    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["status"] = "PHASE5_CONFIRMATION_DESIGN_FROZEN"
    manifest["protocol_freeze"] = {
        "frozen_utc": now,
        "freeze_script": "v4/phase5/freeze_methods.py",
        "scope": "protocol freeze/push only; no full-bank training, checkpoint creation, calibration behavior, or target behavior evaluation",
        "full_bank_training_started": False,
        "checkpoint_created": False,
        "calibration_behavior_measured": False,
        "target_behavior_opened": False,
        "partition_audit": partition_audit,
    }
    write_json(MANIFEST_PATH, manifest)
    manifest_hash = sha256(MANIFEST_PATH)

    phase4_inputs = {
        "phase4_frozen_method": "v4/phase4/FROZEN_PHASE4_METHODS.json",
        "phase4_manifest": "v4/phase4/PHASE4_MANIFEST.json",
        "phase4_checkpoint_ledger": "v4/phase4/CONFIRMATION_CHECKPOINT_LEDGER.json",
        "phase4_development_behavior": "v4/phase4/results/development-behavior.csv",
        "phase4_confirmation_behavior_now_historical_development": "v4/phase4/results/confirmation-behavior.csv",
        "nested_phase4_blocked_cv": "v4/phase5/results/NESTED_PAIR_BASIS_CV.json",
    }
    frozen = {
        "status": "PHASE5_METHODS_FROZEN_CONFIRMATION_BEHAVIOR_UNOPENED",
        "protocol": manifest["protocol"],
        "manifest": MANIFEST_PATH.relative_to(ROOT).as_posix(),
        "manifest_sha256": manifest_hash,
        "source_sha256": source_hashes(),
        "historical_input_sha256": {
            key: {"path": relative, "sha256": sha256(ROOT / relative)}
            for key, relative in phase4_inputs.items()
        },
        "scope": manifest["scope"],
        "training_configuration": {
            key: spec[key]
            for key in (
                "device", "threads", "architecture_families", "architecture_specs",
                "initialization", "recipes", "lineages", "epochs", "snapshots_per_lineage",
                "batch_size", "memory_format", "optimizer", "normalization",
                "training_images", "seed_base", "model_roster",
                "training_image_augmentation", "unseen_family_metadata_mapping",
            )
        },
        "resource_projection": {
            "seconds": spec["projected_model_step_seconds"],
            "hours": spec["projected_model_step_hours"],
            "pilot_record": spec["resource_feasibility_pilot_record"],
            "wall_time_guarantee": False,
        },
        "primary_endpoint": manifest["primary_endpoint"],
        "primary_scales": fitted["primary_scales"],
        "candidate": fitted["candidate"],
        "reference": fitted["reference"],
        "selection_rule": fitted["selection_rule"],
        "unseen_family_metadata_mapping": fitted["unseen_family_metadata_mapping"],
        "models": fitted["models"],
        "phase4_reference_methods": fitted["phase4_reference_methods"],
        "prediction_clipping": fitted["prediction_clipping"],
        "analysis_protocol": {
            "script": "v4/phase5/analyze.py",
            "primary_contrast": "pair_basis_ridge minus aggregate_full_pair_ridge",
            "metrics": list(METRICS),
            "scales": fitted["primary_scales"],
            "decision_rule": "paired hierarchical bootstrap interval upper bound below zero",
            "resampling_hierarchy": manifest["evaluation"]["interval_resampling"],
            "draws": manifest["evaluation"]["interval_bootstrap_draws"],
            "seed": manifest["evaluation"]["interval_bootstrap_seed"],
            "fixed_images": True,
            "all_methods_and_negative_results_reported": True,
        },
        "expected_behavior_roster": {
            "lineages": spec["lineages"],
            "calibration_conditions_per_lineage": manifest["evaluation"]["calibration_conditions"],
            "target_words_per_lineage": manifest["evaluation"]["target_words"],
            "all_conditions_per_lineage": manifest["evaluation"]["all_conditions"],
            "total_behavior_rows": manifest["evaluation"]["behavior_rows_expected"],
        },
        "confirmation_boundary": {
            "allowed_forecast_inputs": "Identity, six singles, all 30 directed pairs, and frozen metadata/scales",
            "target_roster": "60 prospective target words in 30 reversal groups; outcomes remain unopened until predictions are pushed",
            "phase5_training_status_at_freeze": "No full-bank training/checkpoint creation occurred; prior resource pilots were training-only on the 48,000-image complement",
            "phase5_behavior_status_at_freeze": "No Phase-5 calibration or reserved target behavior was measured",
            "historical_data": "Opened Phase-4 development and confirmation outcomes used only as historical development material; Phase 4 unchanged",
        },
        "full_bank_training_started": False,
        "checkpoints_created": False,
        "calibration_behavior_measured": False,
        "behavior_opened": False,
        "target_behavior_opened": False,
        "created_utc": now,
    }
    write_json(FROZEN_PATH, frozen)
    print(f"froze Phase-5 manifest: {MANIFEST_PATH.relative_to(ROOT)} SHA256={manifest_hash}")
    print(f"frozen methods: {FROZEN_PATH.relative_to(ROOT)}")
    print("No full-bank training, checkpoint creation, calibration behavior, or reserved-image target behavior was evaluated.")
    return frozen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="run safe checks and historical fit without freezing output files")
    args = parser.parse_args()
    _run(args.audit_only)


if __name__ == "__main__":
    main()
