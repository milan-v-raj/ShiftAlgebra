#!/usr/bin/env python3
"""Freeze Phase-5 target predictions from calibration-only behavior."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from v4.phase2.train_bank import sha256
from v4.phase4 import METRICS
from v4.phase4.manifest import PRIMITIVES, all_groups
from v4.phase4.method import apply as apply_phase4_model
from v4.phase4.method import components, feature_vector
from v4.phase5.evaluate_bank import (
    CALIBRATION_CSV,
    CALIBRATION_META,
    CENTROIDS_PATH,
    FORECAST_CSV,
    FORECAST_LEDGER,
    FROZEN_PATH,
    LEDGER_PATH,
    MANIFEST_PATH,
    RESULTS,
    TARGET_CSV,
    TARGET_META,
    TRAINING_PATH,
    read_json,
)
from v4.phase5.integrity import require_pushed_files
from v4.phase5.method import apply_model
from v4.phase5.pair_basis import pair_basis_matrix

ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "v4/phase5"


def read_calibration(manifest: dict) -> dict[str, dict[str, dict]]:
    roster = {row["model_id"]: row for row in manifest["training"]["model_roster"]}
    conditions = {
        row["word_string"]: row
        for row in manifest["condition_records"]
        if row["role"] == "calibration"
    }
    output: dict[str, dict[str, dict]] = {}
    seen = set()
    with CALIBRATION_CSV.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw["protocol"] != manifest["protocol"] or raw["word_role"] != "calibration":
                raise ValueError("non-calibration or wrong-protocol row in calibration behavior CSV")
            key = (raw["model_id"], raw["word"])
            if key in seen:
                raise ValueError(f"duplicate calibration condition row: {key}")
            seen.add(key)
            if raw["model_id"] not in roster or raw["word"] not in conditions:
                raise ValueError("unknown model/condition in calibration behavior CSV")
            model = roster[raw["model_id"]]
            condition = conditions[raw["word"]]
            row = dict(raw)
            for name in ("seed", "epoch", "parameter_count", "condition_index", "length", "sample_count"):
                row[name] = int(row[name])
            for metric in METRICS:
                row[metric] = float(row[metric])
            for name in ("lineage_id", "family", "recipe", "seed", "epoch", "parameter_count"):
                if str(row[name]) != str(model[name]):
                    raise ValueError(f"calibration model metadata mismatch: {raw['model_id']}/{name}")
            if row["condition_index"] != condition["condition_index"] or row["length"] != condition["length"]:
                raise ValueError(f"calibration condition metadata mismatch: {raw['word']}")
            if row["reverse_group"] != condition["reverse_group"] or row["sample_count"] != 2_000:
                raise ValueError(f"calibration reversal group/sample count mismatch: {raw['word']}")
            if not np.isfinite([row[metric] for metric in METRICS]).all():
                raise ValueError(f"non-finite calibration metric: {key}")
            output.setdefault(row["model_id"], {})[row["word"]] = row
    expected = len(roster) * len(conditions)
    if len(seen) != expected or set(output) != set(roster):
        raise ValueError("calibration behavior roster is incomplete")
    return output


def make_forecast_features(behavior: dict, model_roster: list[dict], targets: list[dict], q_by_metric: dict[str, float]) -> list[dict]:
    groups = all_groups()
    expected_conditions = 1 + len(PRIMITIVES) + 2 * len(groups)
    if len(targets) != 60 or len({row["word_string"] for row in targets}) != 60:
        raise ValueError("target word roster must contain 60 unique words")
    rows = []
    for record in model_roster:
        model_id = record["model_id"]
        model_rows = behavior.get(model_id)
        if model_rows is None or len(model_rows) != expected_conditions:
            raise ValueError(f"calibration condition count mismatch for {model_id}")
        needed = {"Identity", *PRIMITIVES}
        if not needed.issubset(model_rows):
            raise ValueError(f"identity/single calibration conditions missing for {model_id}")
        for left in PRIMITIVES:
            for right in PRIMITIVES:
                if left != right and f"{left}>{right}" not in model_rows:
                    raise ValueError(f"directed pair calibration missing: {model_id}/{left}>{right}")
        for target in targets:
            truth = {
                "model_id": model_id,
                "lineage_id": record["lineage_id"],
                "family": record["family"],
                "recipe": record["recipe"],
                "seed": int(record["seed"]),
                "epoch": int(record["epoch"]),
                "parameter_count": int(record["parameter_count"]),
                "word": target["word_string"],
                "reverse_group": target["reverse_group"],
                "length": int(target["length"]),
            }
            row = {**truth, "components": {}, "features": {"g0": {}, "symmetric": {}}}
            for metric in METRICS:
                component = components(model_rows, truth, metric, groups, q_by_metric[metric])
                row["components"][metric] = component
                row["features"]["g0"][metric] = feature_vector(truth, component, include_composition=False)
                row["features"]["symmetric"][metric] = feature_vector(truth, component, include_composition=True)
            rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("refusing to write empty predictions")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def generate_forecasts() -> dict:
    manifest = read_json(MANIFEST_PATH)
    frozen = read_json(FROZEN_PATH)
    training = read_json(TRAINING_PATH)
    ledger = read_json(LEDGER_PATH)
    calibration_meta = read_json(CALIBRATION_META)
    if manifest.get("status") != "PHASE5_CONFIRMATION_DESIGN_FROZEN":
        raise RuntimeError("Phase-5 design manifest is not frozen")
    if frozen.get("status") != "PHASE5_METHODS_FROZEN_CONFIRMATION_BEHAVIOR_UNOPENED":
        raise RuntimeError("Phase-5 forecasters are not frozen")
    if frozen.get("manifest_sha256") != sha256(MANIFEST_PATH):
        raise ValueError("frozen method is bound to another manifest")
    for relative, expected_hash in frozen["source_sha256"].items():
        source = ROOT / relative
        if not source.is_file() or sha256(source) != expected_hash:
            raise ValueError(f"frozen Phase-5 source hash mismatch: {relative}")
    require_pushed_files(
        [MANIFEST_PATH, FROZEN_PATH, *(ROOT / path for path in frozen["source_sha256"])],
        "Phase-5 forecast method",
    )
    if FORECAST_CSV.exists() or FORECAST_LEDGER.exists():
        raise RuntimeError("forecasts already exist; refusing to overwrite frozen predictions")
    if TARGET_CSV.exists() or TARGET_META.exists():
        raise RuntimeError("target behavior exists before forecast generation")
    if ledger.get("protocol") != manifest["protocol"] or ledger.get("status") != "PHASE5_CONFIRMATION_CHECKPOINTS_HASHED_BEHAVIOR_UNOPENED":
        raise RuntimeError("checkpoint ledger is not in the pre-forecast unopened state")
    if ledger.get("behavior_opened") is not False or ledger.get("behavior_opened_once") is True:
        raise RuntimeError("target behavior has already been opened")
    if training.get("protocol") != manifest["protocol"] or training.get("status") != "PHASE5_CONFIRMATION_BANK_TRAINED_BEHAVIOR_UNOPENED":
        raise RuntimeError("training record is not the expected unopened full-bank record")
    if training.get("reserved_behavior_accessed") is not False:
        raise RuntimeError("training record reports reserved behavior access")
    if (training.get("training_images"), training.get("reserved_images_excluded"), training.get("lineages")) != (48_000, 2_000, 18):
        raise ValueError("training record does not match the frozen split/roster")
    for key in ("epochs", "batch_size", "threads", "memory_format"):
        if training.get(key) != manifest["training"].get(key):
            raise ValueError(f"training record differs from frozen setting: {key}")
    if training.get("manifest_sha256") != sha256(MANIFEST_PATH) or training.get("frozen_method_sha256") != sha256(FROZEN_PATH):
        raise ValueError("training record is not bound to frozen protocol")
    if ledger.get("manifest_sha256") != sha256(MANIFEST_PATH) or ledger.get("frozen_method_sha256") != sha256(FROZEN_PATH):
        raise ValueError("checkpoint ledger is not bound to frozen protocol")
    if ledger.get("training_json_sha256") != sha256(TRAINING_PATH):
        raise ValueError("checkpoint ledger training-record hash mismatch")
    if calibration_meta.get("status") != "PHASE5_CALIBRATION_MEASURED_TARGETS_UNOPENED":
        raise RuntimeError("calibration behavior is not recorded as target-unopened")
    if calibration_meta.get("manifest_sha256") != sha256(MANIFEST_PATH) or calibration_meta.get("frozen_method_sha256") != sha256(FROZEN_PATH):
        raise ValueError("calibration metadata does not match the frozen protocol")
    if calibration_meta.get("checkpoint_ledger_sha256") != sha256(LEDGER_PATH) or calibration_meta.get("training_json_sha256") != sha256(TRAINING_PATH):
        raise ValueError("calibration metadata is not bound to training/checkpoint records")
    if calibration_meta.get("behavior_csv_sha256") != sha256(CALIBRATION_CSV) or calibration_meta.get("clean_centroids_sha256") != sha256(CENTROIDS_PATH):
        raise ValueError("calibration behavior/centroid hash mismatch")
    if calibration_meta.get("target_behavior_accessed") is not False or calibration_meta.get("reserved_behavior_accessed_for_targets") is not False:
        raise RuntimeError("calibration record reports target behavior access")
    if calibration_meta.get("lineages") != 18 or calibration_meta.get("calibration_conditions_per_lineage") != 37 or calibration_meta.get("behavior_rows") != 18 * 37 or calibration_meta.get("sample_count_per_condition") != 2_000:
        raise ValueError("calibration metadata roster counts do not match the frozen design")

    # Recheck checkpoint, training-summary, and calibration ledgers before
    # constructing any target features. The only outcome rows consumed here are
    # identity, single, and directed-pair calibration measurements.
    checkpoint_rows = ledger.get("checkpoints", [])
    summaries = training.get("summaries", [])
    roster = manifest["training"]["model_roster"]
    ledger_by_id = {row["model_id"]: row for row in checkpoint_rows}
    summary_by_id = {row["model_id"]: row for row in summaries}
    expected_ids = {row["model_id"] for row in roster}
    if set(ledger_by_id) != expected_ids or set(summary_by_id) != expected_ids or len(checkpoint_rows) != 18 or len(summaries) != 18:
        raise ValueError("training/checkpoint ledgers do not cover the exact frozen roster")
    for record in roster:
        model_id = record["model_id"]
        ledger_row, summary = ledger_by_id[model_id], summary_by_id[model_id]
        for key in ("lineage_id", "family", "recipe", "seed", "epoch", "parameter_count"):
            if ledger_row.get(key) != record[key] or summary.get(key) != record[key]:
                raise ValueError(f"training/checkpoint metadata mismatch: {model_id}/{key}")
        checkpoint_rel = f"checkpoints_v4/phase5/{model_id}.pt"
        if ledger_row.get("checkpoint") != checkpoint_rel or summary.get("checkpoint") != checkpoint_rel:
            raise ValueError(f"unexpected checkpoint path: {model_id}")
        path = ROOT / checkpoint_rel
        if not path.is_file() or sha256(path) != ledger_row.get("checkpoint_sha256") or ledger_row.get("checkpoint_sha256") != summary.get("checkpoint_sha256"):
            raise ValueError(f"checkpoint missing or hash mismatch: {model_id}")
    require_pushed_files([
        MANIFEST_PATH, FROZEN_PATH, TRAINING_PATH, LEDGER_PATH,
        CALIBRATION_CSV, CALIBRATION_META, CENTROIDS_PATH,
    ], "Phase-5 forecast input boundary")

    behavior = read_calibration(manifest)
    target_records = manifest["target_word_records"]
    methods = frozen["models"]
    candidate_q = {metric: float(methods["candidate_pair_basis"][metric]["q"]) for metric in METRICS}
    reference_q = {metric: float(methods["reference_aggregate_pair"][metric]["q"]) for metric in METRICS}
    p4_q = {metric: float(frozen["phase4_reference_methods"]["q_by_metric"][metric]) for metric in METRICS}
    candidate_rows = make_forecast_features(behavior, roster, target_records, candidate_q)
    reference_rows = make_forecast_features(behavior, roster, target_records, reference_q)
    p4_rows = make_forecast_features(behavior, roster, target_records, p4_q)
    keys = [(row["model_id"], row["word"]) for row in candidate_rows]
    if keys != [(row["model_id"], row["word"]) for row in reference_rows] or keys != [(row["model_id"], row["word"]) for row in p4_rows]:
        raise ValueError("candidate/reference forecast feature rows do not align")

    forecast_rows = []
    for index, (candidate, reference, p4_row) in enumerate(zip(candidate_rows, reference_rows, p4_rows)):
        for metric in METRICS:
            candidate_x = pair_basis_matrix([candidate], behavior, metric, candidate_q[metric])[0]
            reference_x = np.asarray(reference["features"]["symmetric"][metric], dtype=float)
            predictions = {
                "pair_basis_ridge": apply_model(
                    candidate, metric, methods["candidate_pair_basis"][metric], candidate_x
                ),
                "aggregate_full_pair_ridge": apply_model(
                    reference, metric, methods["reference_aggregate_pair"][metric], reference_x
                ),
                "phase4_frozen_full_pair": apply_phase4_model(
                    p4_row, frozen["phase4_reference_methods"]["frozen_models"]["all_pairs"][metric]
                ),
                "phase4_g0": apply_phase4_model(
                    p4_row, frozen["phase4_reference_methods"]["frozen_models"]["g0"][metric]
                ),
            }
            if not np.isfinite(list(predictions.values())).all():
                raise ValueError(f"non-finite target forecast: {candidate['model_id']}/{candidate['word']}/{metric}")
            forecast_rows.append({
                key: candidate[key]
                for key in ("model_id", "lineage_id", "family", "recipe", "seed", "epoch", "parameter_count", "word", "reverse_group", "length")
            } | {"metric": metric} | predictions)
        if (index + 1) % 100 == 0:
            print(f"forecasted {index + 1}/{len(candidate_rows)} model-target rows", flush=True)
    if len(forecast_rows) != 18 * 60 * len(METRICS):
        raise ValueError("forecast row count does not match the 18x60x6 roster")
    _write_csv(FORECAST_CSV, forecast_rows)
    ledger_out = {
        "status": "PHASE5_FORECASTS_FROZEN_TARGETS_UNOPENED",
        "protocol": manifest["protocol"],
        "behavior_opened": False,
        "manifest_sha256": sha256(MANIFEST_PATH),
        "frozen_method_sha256": sha256(FROZEN_PATH),
        "checkpoint_ledger_sha256": sha256(LEDGER_PATH),
        "calibration_behavior_sha256": sha256(CALIBRATION_CSV),
        "forecast_csv": FORECAST_CSV.relative_to(ROOT).as_posix(),
        "forecast_csv_sha256": sha256(FORECAST_CSV),
        "target_words": len(target_records),
        "lineages": len(roster),
        "forecast_rows": len(forecast_rows),
        "methods": ["pair_basis_ridge", "aggregate_full_pair_ridge", "phase4_frozen_full_pair", "phase4_g0"],
        "target_behavior_accessed": False,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    ledger_out_path = FORECAST_LEDGER.with_suffix(".json.tmp")
    ledger_out_path.write_text(json.dumps(ledger_out, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    ledger_out_path.replace(FORECAST_LEDGER)
    print(f"wrote {len(forecast_rows)} forecasts; target outcomes remain unopened")
    return ledger_out


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    generate_forecasts()


if __name__ == "__main__":
    main()
