#!/usr/bin/env python3
"""Retrospective, descriptive analysis of Phase-3A/3B top-1 selection regret.

This script only reads the already-opened frozen confirmation forecast tables.
It does not fit, tune, or change any method or gate. The outputs are exploratory
and must not be presented as a new confirmatory result.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
PHASES = {
    "phase3a": {
        "path": ROOT / "v4/phase3a/results/confirmation-forecast.csv",
        "report": ROOT / "v4/phase3a/results/PHASE3A_ANALYSIS.json",
    },
    "phase3b": {
        "path": ROOT / "v4/phase3b/results/confirmation-forecast.csv",
        "report": ROOT / "v4/phase3b/results/PHASE3B_ANALYSIS.json",
    },
}
OUTPUT = ROOT / "v4/analysis/results/SELECTION_REGRET_DIAGNOSTIC.json"
METHODS = ("g0", "symmetric")


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    fraction = position - lo
    return ordered[lo] * (1 - fraction) + ordered[hi] * fraction


def describe(values: list[float]) -> dict:
    return {
        "mean_pp": mean(values),
        "median_pp": median(values),
        "p90_pp": quantile(values, 0.90),
        "max_pp": max(values),
        "zero_regret_rate": mean(value <= 1e-10 for value in values),
        "within_0_1pp_rate": mean(value <= 0.1 for value in values),
        "within_0_5pp_rate": mean(value <= 0.5 for value in values),
        "within_1pp_rate": mean(value <= 1.0 for value in values),
    }


def analyze_phase(name: str, paths: dict) -> dict:
    with paths["path"].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No forecast rows: {paths['path']}")
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        row["length"] = int(row["length"])
        for field in ("true_accuracy", "g0_accuracy", "symmetric_accuracy"):
            row[field] = float(row[field])
        grouped[row["word"]].append(row)

    official = json.loads(paths["report"].read_text(encoding="utf-8"))
    expected = {
        method: official["methods"][method]["accuracy_top1_regret_pp"]
        for method in METHODS
    }
    by_method = {method: [] for method in METHODS}
    word_rows = []
    top_gap_by_length: dict[int, list[float]] = defaultdict(list)
    regret_by_length: dict[int, dict[str, list[float]]] = {
        length: {method: [] for method in METHODS} for length in (4, 5, 6)
    }
    tie_counts = {method: 0 for method in METHODS}
    switches = 0

    for word in sorted(grouped):
        entries = grouped[word]
        models = {row["model_id"]: row for row in entries}
        if len(models) != len(entries):
            raise ValueError(f"Duplicate model row for {name}/{word}")
        true_best = max(row["true_accuracy"] for row in entries)
        actual_order = sorted(
            entries, key=lambda row: (-row["true_accuracy"], row["model_id"])
        )
        true_second = actual_order[1]["true_accuracy"] if len(actual_order) > 1 else true_best
        top_gap_pp = 100.0 * (true_best - true_second)
        top_gap_by_length[int(entries[0]["length"])].append(top_gap_pp)

        selected = {}
        regret = {}
        for method in METHODS:
            best_prediction = max(row[f"{method}_accuracy"] for row in entries)
            tied = [
                row for row in entries
                if abs(row[f"{method}_accuracy"] - best_prediction) <= 1e-12
            ]
            tie_counts[method] += int(len(tied) > 1)
            # Deterministic lexical tie-break. Any such ties are explicitly counted.
            winner = min(tied, key=lambda row: row["model_id"])
            selected[method] = winner["model_id"]
            regret[method] = 100.0 * (true_best - winner["true_accuracy"])
            by_method[method].append(regret[method])
            regret_by_length[int(winner["length"])][method].append(regret[method])
        switches += int(selected["g0"] != selected["symmetric"])
        word_rows.append({
            "word": word,
            "length": int(entries[0]["length"]),
            "true_best_accuracy": true_best,
            "true_second_best_accuracy": true_second,
            "oracle_top2_gap_pp": top_gap_pp,
            "g0_selected_model": selected["g0"],
            "symmetric_selected_model": selected["symmetric"],
            "g0_regret_pp": regret["g0"],
            "symmetric_regret_pp": regret["symmetric"],
            "symmetric_minus_g0_regret_pp": regret["symmetric"] - regret["g0"],
        })

    # Reconcile the descriptive top-1 calculation with the repository metric.
    # Ties are reported because NumPy argpartition's tie choice is not specified
    # by the public metric; predictions are normally non-tied.
    reproduced = {method: mean(by_method[method]) for method in METHODS}
    output = {
        "phase": name,
        "status": "POST_HOC_EXPLORATORY_NO_RETUNING",
        "rows": len(rows),
        "target_words": len(grouped),
        "model_snapshots_per_word": len(grouped[next(iter(grouped))]),
        "methods": {
            method: {
                **describe(by_method[method]),
                "reproduced_mean_pp": reproduced[method],
                "reported_mean_pp": expected[method],
                "difference_from_reported_pp": reproduced[method] - expected[method],
                "words_with_tied_max_prediction": tie_counts[method],
            }
            for method in METHODS
        },
        "paired_regret_comparison": {
            "symmetric_worse_words": sum(
                row["symmetric_minus_g0_regret_pp"] > 1e-10 for row in word_rows
            ),
            "symmetric_better_words": sum(
                row["symmetric_minus_g0_regret_pp"] < -1e-10 for row in word_rows
            ),
            "equal_words": sum(
                abs(row["symmetric_minus_g0_regret_pp"]) <= 1e-10 for row in word_rows
            ),
            "mean_paired_difference_pp": mean(
                row["symmetric_minus_g0_regret_pp"] for row in word_rows
            ),
            "median_paired_difference_pp": median(
                row["symmetric_minus_g0_regret_pp"] for row in word_rows
            ),
            "selected_model_changed_words": switches,
            "selected_model_changed_rate": switches / len(word_rows),
        },
        "oracle_top_two_accuracy_gap": {
            str(length): {
                "mean_pp": mean(values),
                "median_pp": median(values),
                "p90_pp": quantile(values, 0.90),
                "within_0_1pp_rate": mean(value <= 0.1 for value in values),
                "within_0_5pp_rate": mean(value <= 0.5 for value in values),
            }
            for length, values in sorted(top_gap_by_length.items())
        },
        "regret_by_target_length": {
            str(length): {
                method: describe(values)
                for method, values in methods.items()
            }
            for length, methods in sorted(regret_by_length.items())
        },
        "words": word_rows,
        "interpretation_guardrail": (
            "This uses confirmation outcomes already opened in the original studies. "
            "It is descriptive only: no model/method/gate was changed, and these summaries "
            "are not a new confirmatory test or a causal explanation."
        ),
    }
    return output


def main() -> None:
    result = {
        "title": "Phase 3A/3B post-hoc top-1 selection-regret diagnostic",
        "status": "POST_HOC_EXPLORATORY_NO_RETUNING",
        "methods_fitted_or_changed": False,
        "gates_changed": False,
        "phases": {name: analyze_phase(name, paths) for name, paths in PHASES.items()},
        "question": (
            "Describe how often the frozen symmetric forecaster's top-1 model differs "
            "from the clean/metadata baseline and from the true best, and whether oracle "
            "top-two accuracy gaps are small."
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(OUTPUT)
    for phase, values in result["phases"].items():
        print(f"\n{phase} (descriptive; reported estimates are authoritative)")
        for method, summary in values["methods"].items():
            print(
                f"  {method}: descriptive regret={summary['reproduced_mean_pp']:.6f} pp; "
                f"reported={summary['reported_mean_pp']:.6f} pp; "
                f"median={summary['median_pp']:.6f} pp; p90={summary['p90_pp']:.6f} pp; "
                f"within 0.5 pp={summary['within_0_5pp_rate']:.1%}"
            )
        paired = values["paired_regret_comparison"]
        print(
            f"  words sym worse/better/equal={paired['symmetric_worse_words']}/"
            f"{paired['symmetric_better_words']}/{paired['equal_words']}; "
            f"selected model changed={paired['selected_model_changed_words']}/"
            f"{values['target_words']}"
        )
        print("  oracle top-two gap:", json.dumps(values["oracle_top_two_accuracy_gap"], sort_keys=True))


if __name__ == "__main__":
    main()
