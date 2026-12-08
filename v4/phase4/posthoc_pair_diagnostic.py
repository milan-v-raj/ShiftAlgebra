#!/usr/bin/env python3
"""Exploratory fixed-coefficient pair-group deletion diagnostic.

This is explicitly post-hoc: it never refits coefficients and is not a new
confirmation test or a replacement for the frozen Phase-4 analysis.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from v4.analysis.metrics import model_selection_regret
from v4.phase4 import METRICS, PROTOCOL_ID
from v4.phase4.integrity import sha256, verify_source_hashes
from v4.phase4.manifest import all_groups
from v4.phase4.method import apply, filter_pair_groups, load_behavior, make_rows

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "v4/phase4"
RESULTS = BASE / "results"
METHOD_PATH = BASE / "FROZEN_PHASE4_METHODS.json"
LEDGER_PATH = BASE / "CONFIRMATION_CHECKPOINT_LEDGER.json"
BEHAVIOR_PATH = RESULTS / "confirmation-behavior.csv"
FORECAST_PATH = RESULTS / "confirmation-forecast.csv"
FORECAST_META_PATH = RESULTS / "forecast.json"
ANALYSIS_PATH = RESULTS / "PHASE4_ANALYSIS.json"
OUTPUT_PATH = RESULTS / "POSTHOC_PAIR_DIAGNOSTIC.json"


def score_rows(rows: list[dict], models: dict, scales: dict[str, float]) -> dict:
    """Score a frozen predictor over one confirmation feature set."""
    words = sorted({row["word"] for row in rows})
    model_ids = sorted({row["model_id"] for row in rows})
    lookup = {(row["word"], row["model_id"]): row for row in rows}
    if len(lookup) != len(words) * len(model_ids):
        raise ValueError("confirmation target matrix is not complete")

    per_metric = {}
    normalized_maes = []
    matrices = {}
    for metric in METRICS:
        predicted = np.asarray([
            [apply(lookup[word, model_id], models[metric]) for model_id in model_ids]
            for word in words
        ], dtype=float)
        target = np.asarray([
            [lookup[word, model_id]["target"][metric] for model_id in model_ids]
            for word in words
        ], dtype=float)
        mae = float(np.mean(np.abs(predicted - target)))
        normalized_mae = mae / scales[metric]
        per_metric[metric] = {
            "mae": mae,
            "normalized_mae": normalized_mae,
        }
        normalized_maes.append(normalized_mae)
        matrices[metric] = (predicted, target)

    accuracy_predicted, accuracy_target = matrices["accuracy"]
    return {
        "macro_normalized_mae": float(np.mean(normalized_maes)),
        "per_metric": per_metric,
        "accuracy_top1_selection_regret_pp": model_selection_regret(
            accuracy_predicted, accuracy_target, top_k=1
        ),
    }


def main() -> dict:
    frozen = json.loads(METHOD_PATH.read_text(encoding="utf-8"))
    if frozen.get("status") != "PHASE4_METHODS_FROZEN_CONFIRMATION_OUTCOMES_UNOPENED":
        raise ValueError("unexpected frozen-method status")
    verify_source_hashes(frozen["source_sha256"])
    if sha256(BASE / "PHASE4_MANIFEST.json") != frozen["manifest_sha256"]:
        raise ValueError("Phase-4 manifest hash mismatch")

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    if ledger.get("behavior_opened") is not True or ledger.get("behavior_opened_once") is not True:
        raise ValueError("confirmation behavior has not been opened exactly once")
    if ledger.get("frozen_method_sha256") != sha256(METHOD_PATH):
        raise ValueError("checkpoint ledger is not bound to this frozen method")
    if ledger.get("behavior_csv_sha256") != sha256(BEHAVIOR_PATH):
        raise ValueError("confirmation behavior hash mismatch")

    forecast_meta = json.loads(FORECAST_META_PATH.read_text(encoding="utf-8"))
    if forecast_meta.get("frozen_method_sha256") != sha256(METHOD_PATH):
        raise ValueError("forecast metadata does not match the frozen method")
    if forecast_meta.get("forecast_sha256") != sha256(FORECAST_PATH):
        raise ValueError("confirmation forecast hash mismatch")
    frozen_analysis = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))
    if frozen_analysis.get("status") != "PHASE4_PAIR_BUDGET_CONFIRMATION_ANALYZED":
        raise ValueError("frozen confirmation analysis is missing")

    behavior = load_behavior(BEHAVIOR_PATH, {"calibration", "confirmation"})
    groups = list(all_groups())
    selected = list(frozen["pair_groups"]["selected_five"])
    scales = frozen["target_scales"]

    full_rows = make_rows(
        filter_pair_groups(behavior, groups), "confirmation", groups, frozen["q_by_metric"]
    )
    full_score = score_rows(full_rows, frozen["models"]["all_pairs"], scales)
    expected_full = frozen_analysis["methods"]["all_pairs"]
    if not np.isclose(
        full_score["macro_normalized_mae"], expected_full["macro_normalized_mae"], atol=1e-12
    ):
        raise ValueError("recomputed full-pair score does not match the frozen analysis")

    target_words = sorted({row["word"] for row in full_rows})
    pair_exposures = {
        group: sum(set(group.split("|")) <= set(word.split(">")) for word in target_words)
        for group in groups
    }

    all_pair_deletions = []
    for omitted in groups:
        allowed = [group for group in groups if group != omitted]
        rows = make_rows(
            filter_pair_groups(behavior, allowed), "confirmation", allowed, frozen["q_by_metric"]
        )
        score = score_rows(rows, frozen["models"]["all_pairs"], scales)
        all_pair_deletions.append({
            "omitted_group": omitted,
            "selected_five_member": omitted in selected,
            "target_word_exposure_count": pair_exposures[omitted],
            "score": score,
            "delta_vs_full_all_pairs": {
                "macro_normalized_mae": score["macro_normalized_mae"] - full_score["macro_normalized_mae"],
                "accuracy_top1_selection_regret_pp": (
                    score["accuracy_top1_selection_regret_pp"]
                    - full_score["accuracy_top1_selection_regret_pp"]
                ),
                "per_metric_normalized_mae": {
                    metric: score["per_metric"][metric]["normalized_mae"]
                    - full_score["per_metric"][metric]["normalized_mae"]
                    for metric in METRICS
                },
            },
        })

    selected_deletions = []
    selected_rows = make_rows(
        filter_pair_groups(behavior, selected), "confirmation", selected, frozen["q_by_metric"]
    )
    selected_score = score_rows(selected_rows, frozen["models"]["selected_five"], scales)
    expected_selected = frozen_analysis["methods"]["selected5"]
    if not np.isclose(
        selected_score["macro_normalized_mae"],
        expected_selected["macro_normalized_mae"],
        atol=1e-12,
    ):
        raise ValueError("recomputed selected-five score does not match the frozen analysis")
    for omitted in selected:
        allowed = [group for group in selected if group != omitted]
        rows = make_rows(
            filter_pair_groups(behavior, allowed), "confirmation", allowed, frozen["q_by_metric"]
        )
        score = score_rows(rows, frozen["models"]["selected_five"], scales)
        selected_deletions.append({
            "omitted_group": omitted,
            "target_word_exposure_count": pair_exposures[omitted],
            "score": score,
            "delta_vs_full_selected_five": {
                "macro_normalized_mae": score["macro_normalized_mae"] - selected_score["macro_normalized_mae"],
                "accuracy_top1_selection_regret_pp": (
                    score["accuracy_top1_selection_regret_pp"]
                    - selected_score["accuracy_top1_selection_regret_pp"]
                ),
                "per_metric_normalized_mae": {
                    metric: score["per_metric"][metric]["normalized_mae"]
                    - selected_score["per_metric"][metric]["normalized_mae"]
                    for metric in METRICS
                },
            },
        })

    result = {
        "protocol": PROTOCOL_ID,
        "status": "POSTHOC_EXPLORATORY_FIXED_COEFFICIENT_ABLATION_NOT_CONFIRMATORY",
        "confirmation_behavior_sha256": sha256(BEHAVIOR_PATH),
        "frozen_method_sha256": sha256(METHOD_PATH),
        "frozen_analysis_sha256": sha256(ANALYSIS_PATH),
        "forecast_sha256": sha256(FORECAST_PATH),
        "diagnostic_script_sha256": sha256(Path(__file__)),
        "frozen_primary_gate_passed": frozen_analysis["selected_five_utility_gate"]["passed"],
        "target_words": len(target_words),
        "models": len({row["model_id"] for row in full_rows}),
        "interpretation": (
            "One unordered pair group at a time was removed from confirmation inputs while "
            "keeping the development-fitted coefficients fixed. Positive delta means the "
            "deletion increased error. This is a post-hoc sensitivity analysis, not a causal "
            "attribution, newly trained subset forecaster, inferential test, or retuning step."
        ),
        "full_all_pairs_reference": full_score,
        "full_selected_five_reference": selected_score,
        "all_pairs_leave_one_group_out": all_pair_deletions,
        "selected_five_leave_one_group_out": selected_deletions,
        "limitations": [
            "all group deletions are evaluated with coefficients fit using the complete corresponding pair design; inputs are therefore out of the fitted training distribution",
            "pair groups co-occur in target words, so group deletion deltas are not independent or causal effects",
            "no confidence intervals or multiple-comparison tests are supplied",
            "the primary frozen Phase-4 result and its failed utility gate are unchanged",
        ],
    }
    OUTPUT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote exploratory pair diagnostic to {OUTPUT_PATH}")
    print("All-pairs deletions, ranked by macro normalized MAE change:")
    for item in sorted(
        all_pair_deletions,
        key=lambda record: record["delta_vs_full_all_pairs"]["macro_normalized_mae"],
        reverse=True,
    ):
        delta = item["delta_vs_full_all_pairs"]["macro_normalized_mae"]
        print(f"  {item['omitted_group']}: {delta:+.6f}; exposure={item['target_word_exposure_count']}")
    return result


if __name__ == "__main__":
    main()
