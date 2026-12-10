"""Phase-4 pair-budget forecasting method, isolated from Phases 3A/3B."""
from __future__ import annotations

import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from v4.phase4 import METRICS
from v4.phase4.manifest import FAMILIES, PAIR_GROUPS, PRIMITIVES, RECIPES

ALPHA = 1.0
Q_GRID = tuple(round(0.1 * index, 1) for index in range(21))
CHANCE = 0.01
PERFORMANCE_METRICS = {"margin", "balanced_accuracy", "accuracy", "mean_confidence"}


def pair_group(left: str, right: str) -> str:
    return "|".join(sorted((left, right)))


def all_groups() -> tuple[str, ...]:
    return tuple("|".join(pair) for pair in PAIR_GROUPS)


def load_behavior(path: Path, roles: set[str] | None = None) -> dict[str, dict[str, dict]]:
    output = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if roles is not None and raw["word_role"] not in roles:
                continue
            row = dict(raw)
            for name in ("seed", "epoch", "parameter_count", "condition_index", "length", "sample_count"):
                row[name] = int(row[name])
            for name in METRICS:
                row[name] = float(row[name])
            output[row["model_id"]][row["word"]] = row
    return dict(output)


def filter_pair_groups(behavior: dict, allowed_groups: tuple[str, ...] | list[str]) -> dict:
    """Return only identity, singles, target rows, and the allowed pair conditions."""
    allowed = set(allowed_groups)
    filtered = {}
    for model_id, model_rows in behavior.items():
        kept = {}
        for word, row in model_rows.items():
            tokens = word.split(">")
            if row.get("word_role") == "calibration" and len(tokens) == 2:
                if pair_group(tokens[0], tokens[1]) not in allowed:
                    continue
            kept[word] = row
        filtered[model_id] = kept
    return filtered


def clip(metric: str, value: float) -> float:
    return max(0.0, value) if metric == "feature_drift" else min(1.0, max(0.0, value))


def components(model_rows: dict, truth: dict, metric: str,
               groups: tuple[str, ...] | list[str], q: float) -> dict:
    selected = set(groups)
    clean = model_rows["Identity"][metric]
    singles = {primitive: model_rows[primitive][metric] for primitive in PRIMITIVES}
    word = tuple(sorted(truth["word"].split(">")))
    pair_terms = []
    for left, right in itertools.combinations(word, 2):
        if pair_group(left, right) not in selected:
            continue
        forward = model_rows[f"{left}>{right}"][metric]
        reverse = model_rows[f"{right}>{left}"][metric]
        residual_forward = forward - singles[left] - singles[right] + clean
        residual_reverse = reverse - singles[right] - singles[left] + clean
        pair_terms.append(0.5 * (residual_forward + residual_reverse))
    # Unobserved groups are explicitly absent, not read and then masked.
    total_word_pairs = len(word) * (len(word) - 1) / 2
    scale = total_word_pairs ** (q - 1)
    base = clean + sum(singles[primitive] - clean for primitive in word)
    symmetric = clip(metric, base + scale * sum(pair_terms))

    if metric in PERFORMANCE_METRICS:
        floor = CHANCE if metric in ("accuracy", "balanced_accuracy") else 0.0
        denominator = max(clean - floor, 1e-8)
        retentions = [
            min(2.0, max(0.02, (singles[primitive] - floor) / denominator))
            for primitive in word
        ]
        independent = clip(metric, floor + (clean - floor) * float(np.prod(retentions)))
        envelope = min(singles[primitive] for primitive in word)
    else:
        independent = clip(metric, base)
        envelope = max(singles[primitive] for primitive in word)
    return {
        "clean": clean,
        "symmetric_formula": symmetric,
        "independent": independent,
        "envelope": envelope,
    }


def feature_vector(truth: dict, component: dict, include_composition: bool) -> list[float]:
    word = truth["word"].split(">")
    features = [
        component["clean"],
        math.log1p(truth["parameter_count"]),
        truth["epoch"],
        len(word),
        *[word.count(primitive) for primitive in PRIMITIVES],
        *[float(truth["family"] == family) for family in FAMILIES],
        *[float(truth["recipe"] == recipe) for recipe in RECIPES],
    ]
    if include_composition:
        features.extend([
            component["symmetric_formula"],
            component["independent"],
            component["envelope"],
        ])
    return features


def make_rows(behavior: dict, role: str, groups: tuple[str, ...] | list[str],
              q_by_metric: dict[str, float]) -> list[dict]:
    output = []
    for model_rows in behavior.values():
        for truth in model_rows.values():
            if truth["word_role"] != role:
                continue
            row = {
                key: truth[key]
                for key in (
                    "model_id", "lineage_id", "family", "recipe", "seed", "epoch",
                    "parameter_count", "word", "reverse_group", "length",
                )
            }
            row["target"] = {}
            row["components"] = {}
            row["features"] = {"g0": {}, "symmetric": {}}
            for metric in METRICS:
                component = components(model_rows, truth, metric, groups, q_by_metric[metric])
                row["target"][metric] = truth[metric]
                row["components"][metric] = component
                row["features"]["g0"][metric] = feature_vector(truth, component, False)
                row["features"]["symmetric"][metric] = feature_vector(truth, component, True)
            output.append(row)
    return output


def fit(rows: list[dict], metric: str, mode: str) -> dict:
    inputs = np.asarray([row["features"][mode][metric] for row in rows], dtype=float)
    center = inputs.mean(axis=0)
    scale = inputs.std(axis=0)
    scale[scale < 1e-10] = 1.0
    design = np.column_stack((np.ones(len(inputs)), (inputs - center) / scale))
    targets = np.asarray([row["target"][metric] for row in rows], dtype=float)
    penalty = np.eye(design.shape[1]) * ALPHA
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
    return {
        "metric": metric,
        "mode": mode,
        "mean": center.tolist(),
        "scale": scale.tolist(),
        "coefficients": coefficients.tolist(),
        "alpha": ALPHA,
    }


def apply(row: dict, model: dict) -> float:
    metric = model["metric"]
    values = np.asarray(row["features"][model["mode"]][metric], dtype=float)
    design = np.r_[1.0, (values - np.asarray(model["mean"])) / np.asarray(model["scale"])]
    return clip(metric, float(design @ np.asarray(model["coefficients"])))


def select_q(behavior: dict) -> tuple[dict[str, float], dict[str, list[dict]]]:
    selected = {}
    search = {}
    groups = all_groups()
    for metric in METRICS:
        scores = []
        for q in Q_GRID:
            q_values = {name: (q if name == metric else 1.0) for name in METRICS}
            rows = make_rows(behavior, "development", groups, q_values)
            mae = float(np.mean([
                abs(row["components"][metric]["symmetric_formula"] - row["target"][metric])
                for row in rows
            ]))
            scores.append({"q": q, "symmetric_formula_mae": mae})
        winner = min(scores, key=lambda value: (value["symmetric_formula_mae"], value["q"]))
        selected[metric] = winner["q"]
        search[metric] = scores
    return selected, search


def fit_models(behavior: dict, groups: tuple[str, ...] | list[str],
               q_by_metric: dict[str, float]) -> dict:
    rows = make_rows(behavior, "development", groups, q_by_metric)
    models = {
        mode: {metric: fit(rows, metric, mode) for metric in METRICS}
        for mode in ("g0", "symmetric")
    }
    scales = {
        metric: max(float(np.std([row["target"][metric] for row in rows])), 1e-6)
        for metric in METRICS
    }
    scores = {}
    for mode in ("g0", "symmetric"):
        raw = {
            metric: float(np.mean([
                abs(apply(row, models[mode][metric]) - row["target"][metric])
                for row in rows
            ]))
            for metric in METRICS
        }
        scores[mode] = {
            "per_metric_mae": raw,
            "macro_normalized_mae": float(np.mean([
                raw[metric] / scales[metric] for metric in METRICS
            ])),
        }
    return {"models": models, "development_scores": scores, "rows": rows}


def select_five_greedy(behavior: dict, q_by_metric: dict[str, float]) -> tuple[list[str], list[dict]]:
    selected: list[str] = []
    remaining = list(all_groups())
    trace = []
    for step in range(1, 6):
        candidates = []
        for group in sorted(remaining):
            groups = tuple(sorted((*selected, group)))
            fitted = fit_models(behavior, groups, q_by_metric)
            candidates.append({
                "group": group,
                "score": fitted["development_scores"]["symmetric"]["macro_normalized_mae"],
            })
        winner = min(candidates, key=lambda item: (item["score"], item["group"]))
        selected.append(winner["group"])
        remaining.remove(winner["group"])
        trace.append({
            "step": step,
            "selected_group": winner["group"],
            "selected_development_macro_normalized_mae": winner["score"],
            "candidate_scores": candidates,
        })
    return sorted(selected), trace


def fit_aotl_source_baseline(behavior: dict) -> dict:
    """Global probit accuracy-on-the-line fit using development data only."""
    from scipy.special import ndtri

    eps = 1e-5
    clean = []
    target = []
    for model_rows in behavior.values():
        source_accuracy = model_rows["Identity"]["accuracy"]
        for row in model_rows.values():
            if row["word_role"] != "development":
                continue
            clean.append(float(np.clip(source_accuracy, eps, 1.0 - eps)))
            target.append(float(np.clip(row["accuracy"], eps, 1.0 - eps)))
    x = ndtri(np.asarray(clean))
    y = ndtri(np.asarray(target))
    design = np.column_stack((np.ones(len(x)), x))
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    return {
        "kind": "global_probit_accuracy_on_the_line_source_only",
        "intercept": float(coefficients[0]),
        "slope": float(coefficients[1]),
        "epsilon": eps,
        "fit_rows": len(x),
        "fit_information": "development identity accuracy and development target accuracy only",
    }


def apply_aotl(source_accuracy: float, model: dict) -> float:
    from scipy.special import ndtr, ndtri

    probability = float(np.clip(source_accuracy, model["epsilon"], 1.0 - model["epsilon"]))
    z = model["intercept"] + model["slope"] * float(ndtri(probability))
    return float(np.clip(ndtr(z), 0.0, 1.0))
