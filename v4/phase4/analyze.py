#!/usr/bin/env python3
"""Analyze the frozen Phase-4 pair-budget confirmation once."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from v4.analysis.metrics import model_selection_regret, partial_spearman, rank_models_per_environment
from v4.phase4 import METRICS, PROTOCOL_ID
from v4.phase4.integrity import sha256, verify_source_hashes

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "v4/phase4"
RESULTS = BASE / "results"
METHOD_PATH = BASE / "FROZEN_PHASE4_METHODS.json"
DRAWS = 10_000
BOOTSTRAP_SEED = 24_803
METHODS = ("g0", "selected5", "all_pairs")


def load_rows() -> list[dict]:
    path = RESULTS / "confirmation-forecast.csv"
    output = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row = dict(raw)
            for name in ("seed", "epoch", "parameter_count", "length"):
                row[name] = int(row[name])
            for name in row:
                if name.startswith("true_") or name == "aotl_accuracy" or name.endswith(tuple(f"_{m}" for m in METRICS)):
                    try:
                        row[name] = float(row[name])
                    except (TypeError, ValueError):
                        pass
            output.append(row)
    if len(output) != 2160:
        raise ValueError(f"expected 2160 rows, got {len(output)}")
    return output


def matrices(rows: list[dict], method: str, metric: str):
    words = sorted({row["word"] for row in rows})
    models = sorted({row["model_id"] for row in rows})
    lookup = {(row["word"], row["model_id"]): row for row in rows}
    predicted = np.asarray([
        [lookup[word, model][f"{method}_{metric}"] for model in models]
        for word in words
    ], dtype=float)
    target = np.asarray([
        [lookup[word, model][f"true_{metric}"] for model in models]
        for word in words
    ], dtype=float)
    return words, models, predicted, target, lookup


def controls(rows: list[dict], models: list[str]) -> np.ndarray:
    lookup = {row["model_id"]: row for row in rows}
    families = sorted({row["family"] for row in rows})
    recipes = sorted({row["recipe"] for row in rows})
    return np.asarray([
        [
            np.log1p(lookup[model]["parameter_count"]),
            lookup[model]["epoch"],
            *[float(lookup[model]["family"] == family) for family in families],
            *[float(lookup[model]["recipe"] == recipe) for recipe in recipes],
        ]
        for model in models
    ], dtype=float)


def method_summary(rows: list[dict], method: str, scales: dict[str, float]) -> dict:
    per_metric = {}
    rank_values = []
    for metric in METRICS:
        words, models, predicted, target, _ = matrices(rows, method, metric)
        model_controls = controls(rows, models)
        partial_values = [
            partial_spearman(predicted[index], target[index], model_controls)
            for index in range(len(words))
        ]
        finite = [value for value in partial_values if np.isfinite(value)]
        rank_value = float(np.mean(finite)) if finite else None
        if rank_value is not None:
            rank_values.append(rank_value)
        per_metric[metric] = {
            "mae": float(np.mean(np.abs(predicted - target))),
            "raw_model_rank_spearman": float(
                rank_models_per_environment(predicted, target)["macro_mean"]
            ),
            "controlled_model_rank_spearman": rank_value,
        }
        if metric == "accuracy":
            per_metric[metric]["top1_selection_regret_pp"] = model_selection_regret(
                predicted, target, top_k=1
            )
    return {
        "per_metric": per_metric,
        "macro_normalized_mae": float(np.mean([
            per_metric[metric]["mae"] / scales[metric] for metric in METRICS
        ])),
        "macro_controlled_rank": float(np.mean(rank_values)),
        "accuracy_top1_regret_pp": per_metric["accuracy"]["top1_selection_regret_pp"],
    }


def row_errors(rows: list[dict], method: str, scales: dict[str, float]) -> list[float]:
    return [
        float(np.mean([
            abs(row[f"{method}_{metric}"] - row[f"true_{metric}"]) / scales[metric]
            for metric in METRICS
        ]))
        for row in rows
    ]


def hierarchical_bootstrap_delta(rows: list[dict], delta_values: list[float],
                                 seed: int = BOOTSTRAP_SEED) -> dict:
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row, delta in zip(rows, delta_values):
        grouped[row["family"]][row["reverse_group"]][row["lineage_id"]].append(float(delta))
    families = sorted(grouped)
    groups = sorted({row["reverse_group"] for row in rows})
    lineages = {
        family: sorted({row["lineage_id"] for row in rows if row["family"] == family})
        for family in families
    }

    def estimate(sampled_families, sampled_groups, sampled_lineages):
        cells = [
            np.mean(grouped[family][group][lineage])
            for family_index, family in enumerate(sampled_families)
            for group in sampled_groups
            for lineage in sampled_lineages[family_index]
        ]
        return float(np.mean(cells))

    point = estimate(families, groups, [lineages[family] for family in families])
    rng = np.random.default_rng(seed)
    draws = np.empty(DRAWS, dtype=float)
    for draw in range(DRAWS):
        sampled_families = [families[index] for index in rng.integers(0, len(families), len(families))]
        sampled_groups = [groups[index] for index in rng.integers(0, len(groups), len(groups))]
        sampled_lineages = [
            [lineages[family][index] for index in rng.integers(0, len(lineages[family]), len(lineages[family]))]
            for family in sampled_families
        ]
        draws[draw] = estimate(sampled_families, sampled_groups, sampled_lineages)
    return {
        "point": point,
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "draws": DRAWS,
        "seed": seed,
        "hierarchy": "architecture family -> lineage within family; crossed with reversal group",
    }


def random_design_summary(rows: list[dict], scales: dict[str, float], design_ids: list[str]) -> dict:
    per_design = {}
    error_vectors = []
    for design_id in design_ids:
        errors = row_errors(rows, design_id, scales)
        per_design[design_id] = float(np.mean(errors))
        error_vectors.append(np.asarray(errors, dtype=float))
    values = list(per_design.values())
    mean_random_error = np.mean(np.stack(error_vectors), axis=0)
    selected_errors = row_errors(rows, "selected5", scales)
    return {
        "design_macro_normalized_mae": per_design,
        "mean_macro_normalized_mae": float(np.mean(values)),
        "median_macro_normalized_mae": float(np.median(values)),
        "minimum_macro_normalized_mae": float(np.min(values)),
        "maximum_macro_normalized_mae": float(np.max(values)),
        "selected5_minus_random_mean_hierarchical_ci": hierarchical_bootstrap_delta(
            rows, [selected - random for selected, random in zip(selected_errors, mean_random_error)],
            seed=BOOTSTRAP_SEED + 1,
        ),
    }


def aotl_summary(rows: list[dict]) -> dict:
    prediction = np.asarray([[row["aotl_accuracy"] for row in rows if row["word"] == word]
                             for word in sorted({row["word"] for row in rows})])
    target = np.asarray([[row["true_accuracy"] for row in rows if row["word"] == word]
                         for word in sorted({row["word"] for row in rows})])
    regret = model_selection_regret(prediction, target, top_k=1)
    return {
        "accuracy_mae_pp": float(100.0 * np.mean(np.abs(prediction - target))),
        "accuracy_model_rank_spearman": float(rank_models_per_environment(prediction, target)["macro_mean"]),
        "accuracy_top1_selection_regret_pp": regret,
        "information_regime": "source-only probit line; no target-composition behavior inputs",
    }


def analyze() -> dict:
    frozen = json.loads(METHOD_PATH.read_text(encoding="utf-8"))
    verify_source_hashes(frozen["source_sha256"])
    forecast_metadata = json.loads((RESULTS / "forecast.json").read_text(encoding="utf-8"))
    forecast_path = RESULTS / "confirmation-forecast.csv"
    if forecast_metadata.get("frozen_method_sha256") != sha256(METHOD_PATH):
        raise ValueError("forecast metadata does not match the frozen method")
    if forecast_metadata.get("forecast_sha256") != sha256(forecast_path):
        raise ValueError("confirmation forecast hash mismatch")
    ledger = json.loads((BASE / "CONFIRMATION_CHECKPOINT_LEDGER.json").read_text(encoding="utf-8"))
    behavior_path = RESULTS / "confirmation-behavior.csv"
    if ledger.get("behavior_csv_sha256") != sha256(behavior_path):
        raise ValueError("confirmation behavior hash mismatch")
    if forecast_metadata.get("confirmation_behavior_sha256") != sha256(behavior_path):
        raise ValueError("forecast does not match the opened confirmation behavior")
    rows = load_rows()
    scales = frozen["target_scales"]
    random_ids = [item["design_id"] for item in frozen["models"]["random_five"]]
    summaries = {
        method: method_summary(rows, method, scales)
        for method in METHODS
    }
    for index, design_id in enumerate(random_ids):
        summaries[design_id] = method_summary(rows, design_id, scales)
    # AOTL is accuracy-only and uses a different source-only comparator.
    aotl = aotl_summary(rows)

    e_selected = row_errors(rows, "selected5", scales)
    contrasts = {}
    for index, comparator in enumerate(("g0", "all_pairs")):
        e_comparator = row_errors(rows, comparator, scales)
        contrasts[f"selected5_minus_{comparator}"] = hierarchical_bootstrap_delta(
            rows, [a - b for a, b in zip(e_selected, e_comparator)],
            seed=BOOTSTRAP_SEED + 10 + index,
        )
    random_summary = random_design_summary(rows, scales, random_ids)
    selected_g0 = contrasts["selected5_minus_g0"]
    selected_random = random_summary["selected5_minus_random_mean_hierarchical_ci"]
    utility_gate = (
        selected_g0["ci95"][1] < 0.0
        and selected_random["ci95"][1] < 0.0
    )

    family_differences = {}
    e_g0 = row_errors(rows, "g0", scales)
    for family in sorted({row["family"] for row in rows}):
        indices = [index for index, row in enumerate(rows) if row["family"] == family]
        family_differences[family] = float(np.mean([
            e_g0[index] - e_selected[index] for index in indices
        ]))

    result = {
        "protocol": PROTOCOL_ID,
        "status": "PHASE4_PAIR_BUDGET_CONFIRMATION_ANALYZED",
        "analysis_status": "FROZEN_CONFIRMATION_NO_RETUNING",
        "rows": len(rows),
        "models": 36,
        "lineages": 18,
        "target_words": 60,
        "metrics": list(METRICS),
        "calibration_cost": {
            "g0_directed_pairs": 0,
            "selected5_directed_pairs": 10,
            "all_pairs_directed_pairs": 30,
            "random5_directed_pairs_each": 10,
        },
        "frozen_selected_pair_groups": frozen["pair_groups"]["selected_five"],
        "methods": {method: summaries[method] for method in METHODS},
        "random_five": random_summary,
        "aotl_source_only": aotl,
        "primary_contrasts": contrasts,
        "selected_five_utility_gate": {
            "rule": "selected-five improves over g0 and mean random-five; both paired hierarchical 95% CI upper bounds < 0",
            "selected5_better_than_g0": selected_g0["ci95"][1] < 0.0,
            "selected5_better_than_random_mean": selected_random["ci95"][1] < 0.0,
            "passed": bool(utility_gate),
        },
        "family_macro_error_improvement_over_g0": family_differences,
        "limitations": [
            "clean-room common-corruption operators shared with Phases 3A/3B; not official CIFAR-C/ImageNet-C",
            "five-pair selection is development-set-selected and evaluated once on this held-out confirmation slice",
            "ATC/AC/DoC target-unlabeled baselines were not run; aggregate behavior tables do not contain the required per-example confidence outputs",
            "source-only AOTL is the only additional literature baseline in the frozen R2 comparison",
        ],
        "bootstrap": {
            "draws": DRAWS,
            "seed": BOOTSTRAP_SEED,
            "hierarchy": "architecture family -> lineage within family; crossed with reversal group",
        },
    }
    out = RESULTS / "PHASE4_ANALYSIS.json"
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(out)
    print(json.dumps({
        "selected_five": summaries["selected5"],
        "all_pairs": summaries["all_pairs"],
        "g0": summaries["g0"],
        "random_five": random_summary,
        "aotl": aotl,
        "contrasts": contrasts,
        "gate": result["selected_five_utility_gate"],
    }, indent=2, sort_keys=True))
    return result


if __name__ == "__main__":
    analyze()
