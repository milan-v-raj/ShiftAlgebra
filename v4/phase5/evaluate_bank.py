#!/usr/bin/env python3
"""Measure Phase-5 calibration, or once-only target behavior after forecasts.

This module is not run during the current freeze-only approval. Calibration
requires a separately authorized trained bank and pushed checkpoint ledger.
The targets stage consumes that ledger before any longer-word forward pass.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from v4.phase2.train_bank import sha256
from v4.phase3a.corruptions import apply_word
from v4.phase4 import METRICS
from v4.phase5.data import load_phase5_partition
from v4.phase5.integrity import require_pushed_files
from v4.phase5.models import make_model, parameter_count
from v4.phase5.train_bank import MEMORY_FORMATS, require_freeze

ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "v4/phase5"
RESULTS = P5 / "results"
MANIFEST_PATH = P5 / "PHASE5_MANIFEST.json"
FROZEN_PATH = P5 / "FROZEN_PHASE5_METHODS.json"
TRAINING_PATH = RESULTS / "confirmation-training.json"
LEDGER_PATH = P5 / "CONFIRMATION_CHECKPOINT_LEDGER.json"
CALIBRATION_CSV = RESULTS / "calibration-behavior.csv"
CALIBRATION_META = RESULTS / "calibration-evaluation.json"
CENTROIDS_PATH = RESULTS / "calibration-clean-centroids.json"
FORECAST_CSV = RESULTS / "confirmation-forecast.csv"
FORECAST_LEDGER = P5 / "CONFIRMATION_FORECAST_LEDGER.json"
TARGET_CSV = RESULTS / "target-behavior.csv"
TARGET_META = RESULTS / "target-evaluation.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint_records(manifest: dict, training: dict, ledger: dict) -> dict[str, dict]:
    if training.get("protocol") != manifest["protocol"] or ledger.get("protocol") != manifest["protocol"]:
        raise ValueError("training/checkpoint artifacts belong to a different protocol")
    if training.get("status") != "PHASE5_CONFIRMATION_BANK_TRAINED_BEHAVIOR_UNOPENED":
        raise RuntimeError("Phase-5 bank is not recorded as trained")
    if training.get("manifest_sha256") != sha256(MANIFEST_PATH):
        raise ValueError("training record manifest hash mismatch")
    if training.get("frozen_method_sha256") != sha256(FROZEN_PATH):
        raise ValueError("training record frozen-method hash mismatch")
    if training.get("reserved_behavior_accessed") is not False:
        raise RuntimeError("training record reports reserved behavior access")
    for key in ("epochs", "batch_size", "memory_format", "threads"):
        if training.get(key) != manifest["training"].get(key):
            raise ValueError(f"training record differs from frozen setting: {key}")
    if training.get("training_images") != 48_000 or training.get("reserved_images_excluded") != 2_000:
        raise ValueError("training record does not bind to the frozen 48k/2k partition")
    if ledger.get("training_json_sha256") != sha256(TRAINING_PATH):
        raise ValueError("checkpoint ledger training-record hash mismatch")
    if ledger.get("manifest_sha256") != sha256(MANIFEST_PATH) or ledger.get("frozen_method_sha256") != sha256(FROZEN_PATH):
        raise ValueError("checkpoint ledger is not bound to the frozen protocol")
    if ledger.get("status") != "PHASE5_CONFIRMATION_CHECKPOINTS_HASHED_BEHAVIOR_UNOPENED":
        raise RuntimeError("checkpoint ledger has unexpected pre-opening status")
    if ledger.get("behavior_opened") is not False or ledger.get("behavior_opened_once") is True:
        raise RuntimeError("target behavior has already been opened")

    roster_rows = manifest["training"]["model_roster"]
    ledger_rows = ledger.get("checkpoints", [])
    summary_rows = training.get("summaries", [])
    roster = {row["model_id"]: row for row in roster_rows}
    ledger_by_id = {row["model_id"]: row for row in ledger_rows}
    summary_by_id = {row["model_id"]: row for row in summary_rows}
    if (
        len(roster) != len(roster_rows)
        or set(ledger_by_id) != set(roster)
        or set(summary_by_id) != set(roster)
        or len(ledger_by_id) != len(ledger_rows)
        or len(summary_by_id) != len(summary_rows)
    ):
        raise ValueError("training/checkpoint roster does not match frozen model roster exactly")
    result = {}
    for model_id, frozen_row in roster.items():
        ledger_row = ledger_by_id[model_id]
        summary = summary_by_id[model_id]
        for key in ("lineage_id", "family", "recipe", "seed", "epoch", "parameter_count"):
            if ledger_row.get(key) != frozen_row.get(key) or summary.get(key) != frozen_row.get(key):
                raise ValueError(f"checkpoint metadata mismatch for {model_id}: {key}")
        expected_path = f"checkpoints_v4/phase5/{model_id}.pt"
        if ledger_row.get("checkpoint") != expected_path or summary.get("checkpoint") != expected_path:
            raise ValueError(f"unexpected checkpoint path for {model_id}")
        if ledger_row.get("checkpoint_sha256") != summary.get("checkpoint_sha256"):
            raise ValueError(f"checkpoint ledger hash differs from training record for {model_id}")
        path = ROOT / expected_path
        if not path.is_file() or sha256(path) != ledger_row["checkpoint_sha256"]:
            raise ValueError(f"checkpoint absent or hash mismatch for {model_id}")
        result[model_id] = {**frozen_row, "checkpoint": path, "checkpoint_sha256": ledger_row["checkpoint_sha256"]}
    return result


def calibration_conditions(manifest: dict) -> list[dict]:
    rows = [row for row in manifest["condition_records"] if row["role"] == "calibration"]
    primitives = manifest["corruptions"]["primitives"]
    expected = ["Identity", *primitives]
    expected.extend(f"{left}>{right}" for left in primitives for right in primitives if left != right)
    if [row["word_string"] for row in rows] != expected:
        raise ValueError("calibration roster must be Identity, six singles, then 30 directed pairs")
    if [row["condition_index"] for row in rows] != list(range(37)):
        raise ValueError("calibration condition indices are not contiguous")
    return rows


def target_conditions(manifest: dict) -> list[dict]:
    rows = manifest["target_word_records"]
    in_conditions = [row for row in manifest["condition_records"] if row["role"] == "confirmation"]
    if len(rows) != 60 or [row["word_string"] for row in rows] != [row["word_string"] for row in in_conditions]:
        raise ValueError("target condition roster differs from the frozen word roster")
    indexed = [{"condition_index": 37 + index, **row} for index, row in enumerate(rows)]
    expected = list(range(37, 97))
    if [row["condition_index"] for row in indexed] != expected:
        raise ValueError("target condition indices are not contiguous")
    if [row["condition_index"] for row in in_conditions] != expected:
        raise ValueError("condition manifest target indices are not contiguous")
    return indexed


def load_reserved_inputs(batch_size: int):
    partition = load_phase5_partition()
    indices = partition["confirmation_indices"]
    bundle = partition["dataset"]
    images = bundle["train_images"].index_select(0, indices)
    labels = bundle["train_labels"].index_select(0, indices)
    if len(images) != 2_000 or len(labels) != 2_000:
        raise ValueError("Phase-5 reserved sample must contain exactly 2,000 images")
    if not torch.equal(torch.bincount(labels, minlength=100), torch.full((100,), 20)):
        raise ValueError("Phase-5 reserved sample must contain 20 images per class")
    return images, labels, indices.clone()


def model_metrics(model, images, labels, sample_ids, word, mean, std, memory_format,
                  batch_size, clean_centroid=None):
    total = len(labels)
    counts = torch.bincount(labels, minlength=100)
    correct_per_class = torch.zeros(100, dtype=torch.long)
    confidence_sum = margin_sum = 0.0
    bin_count = torch.zeros(10, dtype=torch.long)
    bin_confidence = torch.zeros(10, dtype=torch.double)
    bin_correct = torch.zeros(10, dtype=torch.long)
    feature_sum = None

    with torch.inference_mode():
        for start in range(0, total, batch_size):
            stop = min(start + batch_size, total)
            pixels = images[start:stop].float().div(255.0)
            shifted = apply_word(pixels, word, sample_ids[start:stop])
            inputs = ((shifted - mean) / std).contiguous(memory_format=memory_format)
            features = model.forward_features(inputs)
            logits = model.head(features)
            probabilities = logits.softmax(dim=1)
            top_two = probabilities.topk(2, dim=1).values
            confidence, prediction = probabilities.max(dim=1)
            correct = prediction == labels[start:stop]
            correct_per_class += torch.bincount(labels[start:stop][correct], minlength=100)
            confidence_sum += float(confidence.sum())
            margin_sum += float((top_two[:, 0] - top_two[:, 1]).sum())
            feature_sum = features.double().sum(0) if feature_sum is None else feature_sum + features.double().sum(0)
            bins = (confidence * 10).long().clamp(max=9)
            for index in range(10):
                mask = bins == index
                bin_count[index] += int(mask.sum())
                bin_confidence[index] += confidence[mask].double().sum()
                bin_correct[index] += int(correct[mask].sum())

    centroid = feature_sum / total
    ece = 0.0
    for index in range(10):
        if bin_count[index] > 0:
            ece += float(bin_count[index] / total * abs(
                bin_correct[index] / bin_count[index] - bin_confidence[index] / bin_count[index]
            ))
    drift = 0.0 if clean_centroid is None else float(torch.linalg.vector_norm(centroid - clean_centroid))
    n_correct = int(correct_per_class.sum())
    metrics = {
        "margin": margin_sum / total,
        "feature_drift": drift,
        "ece": ece,
        "balanced_accuracy": float((correct_per_class / counts).double().mean()),
        "accuracy": n_correct / total,
        "mean_confidence": confidence_sum / total,
    }
    return metrics, centroid


def evaluate_one_model(record, conditions, images, labels, sample_ids, mean, std,
                       memory_format, batch_size, clean_centroid=None):
    model = make_model(record["family"], classes=100).to(memory_format=memory_format)
    if parameter_count(model) != int(record["parameter_count"]):
        raise ValueError(f"model parameter count mismatch for {record['model_id']}")
    state = torch.load(record["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    centroid = clean_centroid
    rows = []
    for condition in conditions:
        values, observed_centroid = model_metrics(
            model, images, labels, sample_ids, tuple(condition["word"]), mean, std,
            memory_format, batch_size, centroid,
        )
        if condition["word_string"] == "Identity":
            if condition["role"] != "calibration":
                raise ValueError("Identity must be an allowed calibration condition")
            centroid = observed_centroid
        rows.append({
            "protocol": manifest_protocol(),
            "model_id": record["model_id"],
            "lineage_id": record["lineage_id"],
            "family": record["family"],
            "recipe": record["recipe"],
            "seed": record["seed"],
            "epoch": record["epoch"],
            "parameter_count": record["parameter_count"],
            "condition_index": condition["condition_index"],
            "word": condition["word_string"],
            "word_role": condition["role"],
            "reverse_group": condition["reverse_group"],
            "length": condition["length"],
            "sample_count": len(labels),
            **values,
        })
    if centroid is None:
        raise ValueError("clean identity centroid was not measured")
    del model, state
    return rows, centroid


def manifest_protocol() -> str:
    return read_json(MANIFEST_PATH)["protocol"]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("refusing to write an empty behavior CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read_stage_inputs():
    manifest, frozen = require_freeze()
    training = read_json(TRAINING_PATH)
    ledger = read_json(LEDGER_PATH)
    if manifest.get("status") != "PHASE5_CONFIRMATION_DESIGN_FROZEN" or frozen.get("manifest_sha256") != sha256(MANIFEST_PATH):
        raise ValueError("Phase-5 design/method freeze mismatch")
    if ledger.get("manifest_sha256") != sha256(MANIFEST_PATH) or ledger.get("frozen_method_sha256") != sha256(FROZEN_PATH):
        raise ValueError("checkpoint ledger does not match frozen artifacts")
    records = checkpoint_records(manifest, training, ledger)
    return manifest, frozen, training, ledger, records


def measure_calibration() -> dict:
    manifest, _frozen, training, ledger, records = _read_stage_inputs()
    if any(path.exists() for path in (CALIBRATION_CSV, CALIBRATION_META, CENTROIDS_PATH, TARGET_CSV, TARGET_META)):
        raise RuntimeError("Phase-5 calibration/target artifacts already exist; refusing to overwrite")
    require_pushed_files([MANIFEST_PATH, FROZEN_PATH, TRAINING_PATH, LEDGER_PATH], "Phase-5 calibration opening")
    torch.set_num_threads(int(manifest["training"]["threads"]))
    memory_format = MEMORY_FORMATS[manifest["training"]["memory_format"]]
    batch_size = int(manifest["evaluation"]["batch_size"])
    images, labels, sample_ids = load_reserved_inputs(batch_size)
    mean = torch.tensor(training["normalization_mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(training["normalization_std"], dtype=torch.float32).view(1, 3, 1, 1)
    conditions = calibration_conditions(manifest)
    rows, centroids = [], {}
    for index, (model_id, record) in enumerate(records.items(), start=1):
        measured, centroid = evaluate_one_model(
            record, conditions, images, labels, sample_ids, mean, std, memory_format, batch_size
        )
        rows.extend(measured)
        centroids[model_id] = centroid.tolist()
        print(f"[phase5 calibration] {index}/{len(records)} {model_id}", flush=True)
    write_csv(CALIBRATION_CSV, rows)
    write_json(CENTROIDS_PATH, centroids)
    metadata = {
        "status": "PHASE5_CALIBRATION_MEASURED_TARGETS_UNOPENED",
        "protocol": manifest["protocol"],
        "manifest_sha256": sha256(MANIFEST_PATH),
        "frozen_method_sha256": sha256(FROZEN_PATH),
        "checkpoint_ledger_sha256": sha256(LEDGER_PATH),
        "training_json_sha256": sha256(TRAINING_PATH),
        "behavior_csv_sha256": sha256(CALIBRATION_CSV),
        "clean_centroids_sha256": sha256(CENTROIDS_PATH),
        "lineages": len(records),
        "calibration_conditions_per_lineage": len(conditions),
        "behavior_rows": len(rows),
        "sample_count_per_condition": len(labels),
        "reserved_behavior_accessed_for_targets": False,
        "target_behavior_accessed": False,
        "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(CALIBRATION_META, metadata)
    print(f"wrote {len(rows)} calibration rows; target words remain unopened")
    return metadata


def measure_targets() -> dict:
    manifest, frozen, training, ledger, records = _read_stage_inputs()
    if TARGET_CSV.exists() or TARGET_META.exists():
        raise RuntimeError("target behavior already exists; refusing to rerun")
    calibration_meta = read_json(CALIBRATION_META)
    forecast_meta = read_json(FORECAST_LEDGER)
    if calibration_meta.get("status") != "PHASE5_CALIBRATION_MEASURED_TARGETS_UNOPENED":
        raise RuntimeError("calibration stage is not frozen target-unopened")
    if calibration_meta.get("manifest_sha256") != sha256(MANIFEST_PATH) or calibration_meta.get("frozen_method_sha256") != sha256(FROZEN_PATH):
        raise ValueError("calibration metadata does not match frozen protocol")
    if calibration_meta.get("checkpoint_ledger_sha256") != sha256(LEDGER_PATH):
        raise ValueError("calibration metadata checkpoint-ledger hash mismatch")
    if calibration_meta.get("training_json_sha256") != sha256(TRAINING_PATH):
        raise ValueError("calibration metadata training-record hash mismatch")
    if calibration_meta.get("behavior_csv_sha256") != sha256(CALIBRATION_CSV) or calibration_meta.get("clean_centroids_sha256") != sha256(CENTROIDS_PATH):
        raise ValueError("calibration artifacts changed after measurement")
    if calibration_meta.get("reserved_behavior_accessed_for_targets") is not False:
        raise RuntimeError("calibration metadata reports target behavior access")
    if calibration_meta.get("lineages") != len(records) or calibration_meta.get("calibration_conditions_per_lineage") != 37:
        raise ValueError("calibration roster size mismatch")
    if calibration_meta.get("behavior_rows") != len(records) * 37 or calibration_meta.get("sample_count_per_condition") != 2_000:
        raise ValueError("calibration row or image count mismatch")
    if forecast_meta.get("status") != "PHASE5_FORECASTS_FROZEN_TARGETS_UNOPENED" or forecast_meta.get("target_behavior_accessed") is not False:
        raise RuntimeError("frozen forecast ledger is missing or reports target access")
    if forecast_meta.get("manifest_sha256") != sha256(MANIFEST_PATH) or forecast_meta.get("frozen_method_sha256") != sha256(FROZEN_PATH):
        raise ValueError("forecast ledger does not match frozen protocol")
    if forecast_meta.get("checkpoint_ledger_sha256") != sha256(LEDGER_PATH):
        raise ValueError("forecast ledger does not match checkpoint ledger")
    if forecast_meta.get("calibration_behavior_sha256") != sha256(CALIBRATION_CSV):
        raise ValueError("forecast ledger does not match calibration behavior")
    if forecast_meta.get("forecast_csv_sha256") != sha256(FORECAST_CSV):
        raise ValueError("frozen forecast CSV hash mismatch")
    if forecast_meta.get("forecast_rows") != len(records) * 60 * len(METRICS):
        raise ValueError("forecast row count differs from frozen 18x60x6 roster")
    if ledger.get("behavior_opened") is not False or ledger.get("behavior_opened_once") is True:
        raise RuntimeError("one-shot target ledger has already been consumed")

    require_pushed_files([
        MANIFEST_PATH, FROZEN_PATH, TRAINING_PATH, LEDGER_PATH,
        CALIBRATION_CSV, CALIBRATION_META, CENTROIDS_PATH,
        FORECAST_CSV, FORECAST_LEDGER,
    ], "Phase-5 target behavior opening")
    conditions = target_conditions(manifest)
    centroid_payload = read_json(CENTROIDS_PATH)
    if set(centroid_payload) != set(records):
        raise ValueError("clean centroid model roster mismatch")
    clean_centroids = {key: torch.tensor(value, dtype=torch.double) for key, value in centroid_payload.items()}

    # Write the one-shot opening marker before any target forward pass. A crash
    # after this line requires a new user decision; the script refuses a rerun.
    ledger["behavior_opened"] = True
    ledger["status"] = "PHASE5_CONFIRMATION_TARGET_BEHAVIOR_OPENING"
    ledger["target_behavior_opening_started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ledger["forecast_ledger_sha256"] = sha256(FORECAST_LEDGER)
    ledger["forecast_csv_sha256"] = sha256(FORECAST_CSV)
    write_json(LEDGER_PATH, ledger)

    torch.set_num_threads(int(manifest["training"]["threads"]))
    memory_format = MEMORY_FORMATS[manifest["training"]["memory_format"]]
    batch_size = int(manifest["evaluation"]["batch_size"])
    images, labels, sample_ids = load_reserved_inputs(batch_size)
    mean = torch.tensor(training["normalization_mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(training["normalization_std"], dtype=torch.float32).view(1, 3, 1, 1)
    rows = []
    for index, (model_id, record) in enumerate(records.items(), start=1):
        measured, _ = evaluate_one_model(
            record, conditions, images, labels, sample_ids, mean, std,
            memory_format, batch_size, clean_centroids[model_id],
        )
        rows.extend(measured)
        print(f"[phase5 target behavior] {index}/{len(records)} {model_id}", flush=True)
    write_csv(TARGET_CSV, rows)
    metadata = {
        "status": "PHASE5_CONFIRMATION_TARGET_BEHAVIOR_OPENED_ONCE",
        "protocol": manifest["protocol"],
        "manifest_sha256": sha256(MANIFEST_PATH),
        "frozen_method_sha256": sha256(FROZEN_PATH),
        "forecast_ledger_sha256": sha256(FORECAST_LEDGER),
        "forecast_csv_sha256": sha256(FORECAST_CSV),
        "behavior_csv_sha256": sha256(TARGET_CSV),
        "lineages": len(records),
        "target_conditions_per_lineage": len(conditions),
        "behavior_rows": len(rows),
        "sample_count_per_condition": len(labels),
        "opened_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(TARGET_META, metadata)
    ledger["behavior_opened_once"] = True
    ledger["status"] = "PHASE5_CONFIRMATION_TARGET_BEHAVIOR_OPENED_ONCE"
    ledger["target_behavior_csv_sha256"] = metadata["behavior_csv_sha256"]
    ledger["target_behavior_opened_utc"] = metadata["opened_utc"]
    write_json(LEDGER_PATH, ledger)
    metadata["checkpoint_ledger_sha256_after_consumption"] = sha256(LEDGER_PATH)
    write_json(TARGET_META, metadata)
    print(f"wrote {len(rows)} target rows; the one-shot target ledger is consumed")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibration", "targets"), required=True)
    args = parser.parse_args()
    if args.stage == "calibration":
        measure_calibration()
    else:
        measure_targets()


if __name__ == "__main__":
    main()
