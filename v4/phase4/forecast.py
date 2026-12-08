#!/usr/bin/env python3
"""Apply the already-frozen Phase-4 methods to opened confirmation outcomes."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from v4.phase4 import METRICS, PROTOCOL_ID
from v4.phase4.integrity import verify_source_hashes
from v4.phase4.method import apply, apply_aotl, filter_pair_groups, load_behavior, make_rows
from v4.phase4.manifest import all_groups

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "v4/phase4"
RESULTS = BASE / "results"
METHOD_PATH = BASE / "FROZEN_PHASE4_METHODS.json"
LEDGER = BASE / "CONFIRMATION_CHECKPOINT_LEDGER.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run() -> dict:
    frozen = json.loads(METHOD_PATH.read_text(encoding="utf-8"))
    if frozen.get("status") != "PHASE4_METHODS_FROZEN_CONFIRMATION_OUTCOMES_UNOPENED":
        raise ValueError("frozen Phase-4 method has unexpected status")
    verify_source_hashes(frozen["source_sha256"])
    development = ROOT / frozen["development_behavior"]
    manifest = ROOT / frozen["manifest"]
    if sha256(development) != frozen["development_behavior_sha256"]:
        raise ValueError("development behavior changed after freeze")
    if sha256(manifest) != frozen["manifest_sha256"]:
        raise ValueError("Phase-4 manifest changed after freeze")
    if sha256(BASE / "method.py") != frozen["method_source_sha256"]:
        raise ValueError("method source changed after freeze")
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    if ledger.get("behavior_opened") is not True:
        raise ValueError("confirmation behavior has not been opened")
    if ledger.get("frozen_method_sha256") != sha256(METHOD_PATH):
        raise ValueError("confirmation checkpoint ledger is not bound to this frozen method")
    confirmation_path = RESULTS / "confirmation-behavior.csv"
    if sha256(confirmation_path) != ledger.get("behavior_csv_sha256"):
        raise ValueError("confirmation behavior hash mismatch")
    behavior = load_behavior(confirmation_path, {"calibration", "confirmation"})
    q_by_metric = frozen["q_by_metric"]

    designs = [
        ("g0", []),
        ("selected5", frozen["pair_groups"]["selected_five"]),
        ("all_pairs", frozen["pair_groups"]["all_pairs"]),
    ]
    designs.extend(
        (record["design_id"], record["pair_groups"])
        for record in frozen["models"]["random_five"]
    )
    predicted = {}
    for design_id, groups in designs:
        allowed = all_groups() if design_id == "all_pairs" else groups
        filtered = filter_pair_groups(behavior, allowed)
        rows = make_rows(filtered, "confirmation", allowed, q_by_metric)
        if len(rows) != 36 * 60:
            raise ValueError(f"{design_id}: expected 2160 forecast rows, got {len(rows)}")
        models = frozen["models"]["g0"] if design_id == "g0" else (
            frozen["models"]["all_pairs"] if design_id == "all_pairs" else (
                frozen["models"]["selected_five"] if design_id == "selected5" else
                next(item["models"] for item in frozen["models"]["random_five"]
                     if item["design_id"] == design_id)
            )
        )
        predicted[design_id] = {
            (row["model_id"], row["word"]): {
                metric: apply(row, models[metric]) for metric in METRICS
            }
            for row in rows
        }

    full_behavior = load_behavior(confirmation_path, {"calibration", "confirmation"})
    base_rows = make_rows(full_behavior, "confirmation", all_groups(), q_by_metric)
    output_rows = []
    for row in sorted(base_rows, key=lambda item: (item["word"], item["model_id"])):
        result = {
            key: row[key]
            for key in (
                "model_id", "lineage_id", "family", "recipe", "seed", "epoch",
                "parameter_count", "word", "reverse_group", "length",
            )
        }
        result["protocol"] = PROTOCOL_ID
        key = (row["model_id"], row["word"])
        for metric in METRICS:
            result[f"true_{metric}"] = row["target"][metric]
            result[f"g0_{metric}"] = predicted["g0"][key][metric]
            result[f"selected5_{metric}"] = predicted["selected5"][key][metric]
            result[f"all_pairs_{metric}"] = predicted["all_pairs"][key][metric]
            for fit in frozen["models"]["random_five"]:
                design_id = fit["design_id"]
                result[f"{design_id}_{metric}"] = predicted[design_id][key][metric]
        result["aotl_accuracy"] = apply_aotl(
            row["components"]["accuracy"]["clean"], frozen["aotl_source_only"]
        )
        output_rows.append(result)

    output_path = RESULTS / "confirmation-forecast.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)
    metadata = {
        "protocol": PROTOCOL_ID,
        "status": "PHASE4_FROZEN_CONFIRMATION_FORECAST",
        "rows": len(output_rows),
        "metrics": list(METRICS),
        "frozen_method_sha256": sha256(METHOD_PATH),
        "confirmation_behavior_sha256": sha256(confirmation_path),
        "forecast_sha256": sha256(output_path),
        "primary_method_pair_counts": {
            "g0": 0,
            "selected5": 10,
            "all_pairs": 30,
            "random5_each": 10,
        },
    }
    (RESULTS / "forecast.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(output_rows)} forecast rows to {output_path}")
    return metadata


if __name__ == "__main__":
    run()
