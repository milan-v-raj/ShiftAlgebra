#!/usr/bin/env python3
"""Score the frozen Phase-5 predictions once after target behavior is opened."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from v4.analysis.metrics import model_selection_regret, partial_spearman
from v4.phase2.train_bank import sha256
from v4.phase4 import METRICS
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

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = RESULTS / "PHASE5_ANALYSIS.json"
METHODS = (
    "pair_basis_ridge",
    "aggregate_full_pair_ridge",
    "phase4_frozen_full_pair",
    "phase4_g0",
)
PRIMARY_CANDIDATE = "pair_basis_ridge"
PRIMARY_REFERENCE = "aggregate_full_pair_ridge"
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 72_501


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def hierarchical_bootstrap_delta(rows: list[dict], delta_values: list[float]) -> dict:
    if len(rows) != len(delta_values) or not rows:
        raise ValueError("bootstrap rows and paired deltas must be non-empty and aligned")
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row, delta in zip(rows, delta_values):
        grouped[row["family"]][row["reverse_group"]][row["lineage_id"]].append(float(delta))
    families = sorted(grouped)
    groups = sorted({row["reverse_group"] for row in rows})
    lineages = {
        family: sorted({row["lineage_id"] for row in rows if row["family"] == family})
        for family in families
    }
    if len(families) != 6 or len(groups) != 30 or any(not lineages[family] for family in families):
        raise ValueError("hierarchical bootstrap roster differs from six families and 30 reversal groups")
    for family in families:
        for group in groups:
            for lineage in lineages[family]:
                if not grouped[family][group][lineage]:
                    raise ValueError(f"unpaired bootstrap cell: {family}/{group}/{lineage}")

    def estimate(sampled_families, sampled_groups, sampled_lineages):
        cells = [
            float(np.mean(grouped[family][group][lineage]))
            for family_index, family in enumerate(sampled_families)
            for group in sampled_groups
            for lineage in sampled_lineages[family_index]
        ]
        return float(np.mean(cells))

    point = estimate(families, groups, [lineages[family] for family in families])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(BOOTSTRAP_DRAWS, dtype=float)
    for draw in range(BOOTSTRAP_DRAWS):
        sampled_families = [families[i] for i in rng.integers(0, len(families), len(families))]
        sampled_groups = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
        sampled_lineages = [
            [lineages[family][i] for i in rng.integers(0, len(lineages[family]), len(lineages[family]))]
            for family in sampled_families
        ]
        draws[draw] = estimate(sampled_families, sampled_groups, sampled_lineages)
    return {
        "point": point,
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "draws": BOOTSTRAP_DRAWS,
        "seed": BOOTSTRAP_SEED,
        "hierarchy": "paired architecture-family resampling; lineage within sampled family; target reversal group; fixed image sample",
    }


def _load_joined() -> tuple[list[dict], dict, dict]:
    manifest = read_json(MANIFEST_PATH)
    frozen = read_json(FROZEN_PATH)
    training = read_json(TRAINING_PATH)
    checkpoint_ledger = read_json(LEDGER_PATH)
    calibration_meta = read_json(CALIBRATION_META)
    forecast_ledger = read_json(FORECAST_LEDGER)
    target_meta = read_json(TARGET_META)

    if manifest.get("status") != "PHASE5_CONFIRMATION_DESIGN_FROZEN":
        raise RuntimeError("Phase-5 design manifest is not frozen")
    if frozen.get("status") != "PHASE5_METHODS_FROZEN_CONFIRMATION_BEHAVIOR_UNOPENED" or frozen.get("manifest_sha256") != sha256(MANIFEST_PATH):
        raise ValueError("Phase-5 method freeze is invalid or changed")
    for relative, expected in frozen["source_sha256"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"frozen Phase-5 source hash mismatch: {relative}")
    require_pushed_files([
        MANIFEST_PATH, FROZEN_PATH, TRAINING_PATH, LEDGER_PATH,
        CALIBRATION_CSV, CALIBRATION_META, CENTROIDS_PATH,
        FORECAST_CSV, FORECAST_LEDGER, TARGET_CSV, TARGET_META,
        *(ROOT / relative for relative in frozen["source_sha256"]),
    ], "Phase-5 final analysis")

    if training.get("manifest_sha256") != sha256(MANIFEST_PATH) or training.get("frozen_method_sha256") != sha256(FROZEN_PATH):
        raise ValueError("training record does not match frozen protocol")
    if checkpoint_ledger.get("training_json_sha256") != sha256(TRAINING_PATH):
        raise ValueError("checkpoint ledger training record hash mismatch")
    if calibration_meta.get("status") != "PHASE5_CALIBRATION_MEASURED_TARGETS_UNOPENED":
        raise RuntimeError("calibration record has unexpected status")
    if calibration_meta.get("manifest_sha256") != sha256(MANIFEST_PATH) or calibration_meta.get("frozen_method_sha256") != sha256(FROZEN_PATH):
        raise ValueError("calibration metadata does not match frozen artifacts")
    if calibration_meta.get("behavior_csv_sha256") != sha256(CALIBRATION_CSV) or calibration_meta.get("clean_centroids_sha256") != sha256(CENTROIDS_PATH):
        raise ValueError("calibration behavior/centroid hash mismatch")
    if calibration_meta.get("reserved_behavior_accessed_for_targets") is not False:
        raise ValueError("calibration stage reports target behavior access")
    if forecast_ledger.get("status") != "PHASE5_FORECASTS_FROZEN_TARGETS_UNOPENED" or forecast_ledger.get("target_behavior_accessed") is not False:
        raise RuntimeError("forecasts were not frozen before target opening")
    if forecast_ledger.get("manifest_sha256") != sha256(MANIFEST_PATH) or forecast_ledger.get("frozen_method_sha256") != sha256(FROZEN_PATH):
        raise ValueError("forecast ledger does not match frozen protocol")
    if forecast_ledger.get("forecast_csv_sha256") != sha256(FORECAST_CSV) or forecast_ledger.get("calibration_behavior_sha256") != sha256(CALIBRATION_CSV):
        raise ValueError("forecast/calibration hash mismatch")
    if forecast_ledger.get("checkpoint_ledger_sha256") != calibration_meta.get("checkpoint_ledger_sha256"):
        raise ValueError("calibration and forecast checkpoint ledger hashes differ")
    if target_meta.get("status") != "PHASE5_CONFIRMATION_TARGET_BEHAVIOR_OPENED_ONCE":
        raise RuntimeError("target behavior is not marked as opened exactly once")
    for key, path in (
        ("manifest_sha256", MANIFEST_PATH),
        ("frozen_method_sha256", FROZEN_PATH),
        ("forecast_ledger_sha256", FORECAST_LEDGER),
        ("forecast_csv_sha256", FORECAST_CSV),
        ("behavior_csv_sha256", TARGET_CSV),
        ("checkpoint_ledger_sha256_after_consumption", LEDGER_PATH),
    ):
        if target_meta.get(key) != sha256(path):
            raise ValueError(f"target metadata does not match {key}")
    if target_meta.get("opened_utc") != checkpoint_ledger.get("target_behavior_opened_utc"):
        raise ValueError("target-opening timestamps disagree")
    if checkpoint_ledger.get("status") != "PHASE5_CONFIRMATION_TARGET_BEHAVIOR_OPENED_ONCE" or checkpoint_ledger.get("behavior_opened") is not True or checkpoint_ledger.get("behavior_opened_once") is not True:
        raise RuntimeError("one-shot checkpoint ledger is not marked consumed")
    if checkpoint_ledger.get("target_behavior_csv_sha256") != sha256(TARGET_CSV):
        raise ValueError("consumed checkpoint ledger does not bind target outcomes")

    target_words = {row["word_string"]: row for row in manifest["target_word_records"]}
    model_roster = {row["model_id"]: row for row in manifest["training"]["model_roster"]}
    outcomes = {}
    for raw in read_csv(TARGET_CSV):
        if raw["protocol"] != manifest["protocol"] or raw["word_role"] != "confirmation":
            raise ValueError("non-confirmation target row or wrong protocol in target outcomes")
        key = (raw["model_id"], raw["word"])
        if key in outcomes:
            raise ValueError(f"duplicate target outcome row: {key}")
        if raw["model_id"] not in model_roster or raw["word"] not in target_words:
            raise ValueError("unknown target model/word in outcome file")
        model, word = model_roster[raw["model_id"]], target_words[raw["word"]]
        for name in ("lineage_id", "family", "recipe", "seed", "epoch", "parameter_count"):
            if str(raw[name]) != str(model[name]):
                raise ValueError(f"target model metadata mismatch: {key}/{name}")
        if raw["reverse_group"] != word["reverse_group"] or int(raw["length"]) != int(word["length"]):
            raise ValueError(f"target word metadata mismatch: {key}")
        if int(raw["sample_count"]) != 2_000:
            raise ValueError(f"target sample count mismatch: {key}")
        row = dict(raw)
        for metric in METRICS:
            row[metric] = float(raw[metric])
        for name in ("seed", "epoch", "parameter_count", "length", "sample_count"):
            row[name] = int(row[name])
        if not np.isfinite([row[metric] for metric in METRICS]).all():
            raise ValueError(f"non-finite target outcome: {key}")
        outcomes[key] = row

    forecasts = {}
    for raw in read_csv(FORECAST_CSV):
        if raw["metric"] not in METRICS:
            raise ValueError(f"unexpected metric in forecast CSV: {raw['metric']}")
        key = (raw["model_id"], raw["word"], raw["metric"])
        if key in forecasts:
            raise ValueError(f"duplicate forecast: {key}")
        if raw["model_id"] not in model_roster or raw["word"] not in target_words:
            raise ValueError("unknown model/word in forecast CSV")
        model, word = model_roster[raw["model_id"]], target_words[raw["word"]]
        for name in ("lineage_id", "family", "recipe", "seed", "epoch", "parameter_count"):
            if str(raw[name]) != str(model[name]):
                raise ValueError(f"forecast model metadata mismatch: {key}/{name}")
        if raw["reverse_group"] != word["reverse_group"] or int(raw["length"]) != int(word["length"]):
            raise ValueError(f"forecast word metadata mismatch: {key}")
        row = dict(raw)
        for name in ("seed", "epoch", "parameter_count", "length"):
            row[name] = int(raw[name])
        for method in METHODS:
            row[method] = float(raw[method])
        if not np.isfinite([row[name] for name in METHODS]).all():
            raise ValueError(f"non-finite forecast: {key}")
        forecasts[key] = row

    expected_target_keys = {
        (model_id, word)
        for model_id in model_roster for word in target_words
    }
    expected_forecast_keys = {
        (model_id, word, metric)
        for model_id, word in expected_target_keys for metric in METRICS
    }
    if set(outcomes) != expected_target_keys or len(outcomes) != 18 * 60:
        raise ValueError("target outcomes do not cover the frozen 18x60 roster exactly")
    if set(forecasts) != expected_forecast_keys or len(forecasts) != 18 * 60 * 6:
        raise ValueError("forecasts do not cover the frozen 18x60x6 roster exactly")
    scales = {metric: float(frozen["primary_scales"][metric]) for metric in METRICS}

    joined = []
    for model_id, word in sorted(expected_target_keys):
        truth = outcomes[(model_id, word)]
        word_spec = target_words[word]
        row = {
            **truth,
            "reverse_group": word_spec["reverse_group"],
            "predictions": {method: {} for method in METHODS},
        }
        for metric in METRICS:
            forecast = forecasts[(model_id, word, metric)]
            for field in ("lineage_id", "family", "recipe", "seed", "epoch", "parameter_count", "reverse_group", "length"):
                expected = truth[field] if field != "reverse_group" else word_spec["reverse_group"]
                if str(forecast[field]) != str(expected):
                    raise ValueError(f"forecast/outcome metadata mismatch: {model_id}/{word}/{field}")
            for method in METHODS:
                row["predictions"][method][metric] = forecast[method]
        row["normalized_errors"] = {
            method: {
                metric: abs(row["predictions"][method][metric] - row[metric]) / scales[metric]
                for metric in METRICS
            }
            for method in METHODS
        }
        row["macro_normalized_errors"] = {
            method: float(np.mean(list(row["normalized_errors"][method].values())))
            for method in METHODS
        }
        joined.append(row)
    return joined, manifest, frozen


def ranking_and_regret(rows: list[dict], method: str, metric: str) -> tuple[dict, float | None]:
    words = sorted({row["word"] for row in rows})
    model_ids = sorted({row["model_id"] for row in rows})
    lookup = {(row["word"], row["model_id"]): row for row in rows}
    predicted = np.asarray([[lookup[word, model]["predictions"][method][metric] for model in model_ids] for word in words])
    target = np.asarray([[lookup[word, model][metric] for model in model_ids] for word in words])
    models = {model: lookup[words[0], model] for model in model_ids}
    families = sorted({row["family"] for row in models.values()})
    recipes = sorted({row["recipe"] for row in models.values()})
    controls = np.asarray([
        [np.log1p(models[model]["parameter_count"])]
        + [float(models[model]["family"] == family) for family in families]
        + [float(models[model]["recipe"] == recipe) for recipe in recipes]
        for model in model_ids
    ])
    per_word = [partial_spearman(predicted[i], target[i], controls) for i in range(len(words))]
    finite = [float(value) for value in per_word if np.isfinite(value)]
    result = {
        "controlled_model_rank_spearman_macro": float(np.mean(finite)) if finite else None,
        "valid_target_words": len(finite),
        "total_target_words": len(words),
    }
    regret = model_selection_regret(predicted, target, top_k=1) if metric == "accuracy" else None
    return result, regret


def analyze() -> dict:
    if OUTPUT.exists():
        raise RuntimeError("Phase-5 analysis output already exists; refusing to rescore opened targets")
    rows, manifest, frozen = _load_joined()
    scales = {metric: float(frozen["primary_scales"][metric]) for metric in METRICS}
    summary = {}
    per_metric = {}
    ranking = {}
    regrets = {}
    for method in METHODS:
        raw_mae = {
            metric: float(np.mean([abs(row["predictions"][method][metric] - row[metric]) for row in rows]))
            for metric in METRICS
        }
        normalized = {metric: raw_mae[metric] / scales[metric] for metric in METRICS}
        summary[method] = {
            "per_metric_mae": raw_mae,
            "per_metric_normalized_mae": normalized,
            "macro_normalized_mae": float(np.mean(list(normalized.values()))),
        }
        ranking[method] = {}
        for metric in METRICS:
            ranking[method][metric], regret = ranking_and_regret(rows, method, metric)
            if metric == "accuracy":
                regrets[method] = regret

    for metric in METRICS:
        per_metric[metric] = {
            "scale": scales[metric],
            "candidate_mae": summary[PRIMARY_CANDIDATE]["per_metric_mae"][metric],
            "reference_mae": summary[PRIMARY_REFERENCE]["per_metric_mae"][metric],
            "candidate_minus_reference_normalized_mae": (
                summary[PRIMARY_CANDIDATE]["per_metric_mae"][metric]
                - summary[PRIMARY_REFERENCE]["per_metric_mae"][metric]
            ) / scales[metric],
        }
    delta = [
        row["macro_normalized_errors"][PRIMARY_CANDIDATE]
        - row["macro_normalized_errors"][PRIMARY_REFERENCE]
        for row in rows
    ]
    interval = hierarchical_bootstrap_delta(rows, delta)
    primary = {
        "candidate": PRIMARY_CANDIDATE,
        "reference": PRIMARY_REFERENCE,
        "candidate_macro_normalized_mae": summary[PRIMARY_CANDIDATE]["macro_normalized_mae"],
        "reference_macro_normalized_mae": summary[PRIMARY_REFERENCE]["macro_normalized_mae"],
        "candidate_minus_reference": interval["point"],
        "paired_hierarchical_95_interval": interval["ci95"],
        "improvement_gate_passed": bool(interval["ci95"][1] < 0.0),
        "decision_rule": "forecast error is improved only if the paired hierarchical interval lies entirely below zero",
        "bootstrap": {key: value for key, value in interval.items() if key not in {"point", "ci95"}},
    }
    result = {
        "status": "PHASE5_CONFIRMATION_ANALYZED_ONCE",
        "protocol": manifest["protocol"],
        "analysis_status": "FROZEN_METHODS_NO_RETUNING",
        "scope": "within-CIFAR-100 image split and project-written synthetic transformation system; not independent-dataset or official CIFAR-C validation",
        "manifest_sha256": sha256(MANIFEST_PATH),
        "frozen_method_sha256": sha256(FROZEN_PATH),
        "forecast_csv_sha256": sha256(FORECAST_CSV),
        "target_behavior_sha256": sha256(TARGET_CSV),
        "models": len(manifest["training"]["model_roster"]),
        "lineages": len({row["lineage_id"] for row in rows}),
        "families": len({row["family"] for row in rows}),
        "target_words": len({row["word"] for row in rows}),
        "target_reversal_groups": len({row["reverse_group"] for row in rows}),
        "sample_count_per_condition": rows[0]["sample_count"],
        "primary_endpoint": "six-metric macro normalized MAE using Phase-4 development scales frozen before Phase-5 outcomes",
        "primary_comparison": primary,
        "method_summary": summary,
        "per_metric_primary_results": per_metric,
        "controlled_model_ranking_spearman": ranking,
        "accuracy_top1_selection_regret_percentage_points": regrets,
        "negative_results_and_all_methods_reported": True,
        "limitations": [
            "scratch-trained architectures on CIFAR-100 32x32; no pretrained model transfer is tested",
            "reserved images are unseen by the Phase-5 bank but were used in historical Phase-4 training",
            "within-CIFAR-100 split, not independent-dataset replication",
            "project-written clean-room transformations, not official CIFAR-C",
            "pair-basis candidate and settings were selected post hoc using Phase-4 outcomes reused as historical development",
            "primary interval resamples architecture family, lineage within family, and target reversal group; it does not resample fixed images",
        ],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUTPUT.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)
    print(OUTPUT)
    print(json.dumps({"primary_comparison": primary, "methods": summary}, indent=2, sort_keys=True))
    return result


if __name__ == "__main__":
    analyze()
