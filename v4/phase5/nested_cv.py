#!/usr/bin/env python3
"""Post-hoc nested blocked CV on opened Phase-4 behavior, for Phase-5 design only.

This script does not evaluate Phase-5 models or use any Phase-5 reserved-image
behavior. Phase-4 development and already-opened confirmation outcomes are both
historical development data here. Every result is exploratory because the
pair-typed feature family was proposed after earlier inspection of these data.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from v4.phase2.train_bank import sha256
from v4.phase4 import METRICS
from v4.phase4.integrity import verify_source_hashes
from v4.phase4.manifest import all_groups
from v4.phase4.method import filter_pair_groups, load_behavior, make_rows
from v4.phase5.integrity import ROOT
from v4.phase5.pair_basis import pair_basis_matrix, reference_matrix, target_metrics

P5 = ROOT / "v4/phase5"
P4 = ROOT / "v4/phase4"
RESULTS = P5 / "results"
OUTPUT = RESULTS / "NESTED_PAIR_BASIS_CV.json"
DEV_PATH = P4 / "results/development-behavior.csv"
CONF_PATH = P4 / "results/confirmation-behavior.csv"
METHOD_PATH = P4 / "FROZEN_PHASE4_METHODS.json"
LEDGER_PATH = P4 / "CONFIRMATION_CHECKPOINT_LEDGER.json"
N_FOLDS = 4
INNER_FOLDS = 3
Q_GRID = (0.0, 0.5, 1.0, 1.5, 2.0)
ALPHA_GRID = (0.1, 1.0, 10.0, 100.0)


def _rank(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_historical() -> tuple[dict, dict]:
    frozen = json.loads(METHOD_PATH.read_text(encoding="utf-8"))
    verify_source_hashes(frozen["source_sha256"])
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    if ledger.get("behavior_opened") is not True or ledger.get("behavior_opened_once") is not True:
        raise ValueError("Phase-4 confirmation outcomes are not recorded as opened once")
    if ledger.get("frozen_method_sha256") != sha256(METHOD_PATH):
        raise ValueError("Phase-4 checkpoint ledger is not bound to its frozen method")
    if ledger.get("behavior_csv_sha256") != sha256(CONF_PATH):
        raise ValueError("Phase-4 confirmation outcome hash mismatch")
    if sha256(DEV_PATH) != frozen["development_behavior_sha256"]:
        raise ValueError("Phase-4 development behavior hash mismatch")
    if sha256(P4 / "PHASE4_MANIFEST.json") != frozen["manifest_sha256"]:
        raise ValueError("Phase-4 manifest hash mismatch")
    dev = load_behavior(DEV_PATH, {"calibration", "development"})
    conf = load_behavior(CONF_PATH, {"calibration", "confirmation"})
    if set(dev) & set(conf):
        raise ValueError("Phase-4 development and confirmation model IDs overlap")
    return {**dev, **conf}, frozen


def make_all_rows(behavior: dict) -> list[dict]:
    groups = all_groups()
    filtered = filter_pair_groups(behavior, groups)
    q_one = {metric: 1.0 for metric in METRICS}
    rows = []
    for role in ("development", "confirmation"):
        rows.extend(make_rows(filtered, role, groups, q_one))
    return rows


def assign_folds(rows: list[dict], n_folds: int) -> tuple[np.ndarray, np.ndarray]:
    lineage_family: dict[str, str] = {}
    group_length: dict[str, int] = {}
    for row in rows:
        lineage_family[row["lineage_id"]] = row["family"]
        group_length[row["reverse_group"]] = int(row["length"])

    lineage_fold = {}
    by_family = defaultdict(list)
    for lineage, family in lineage_family.items():
        by_family[family].append(lineage)
    for family in sorted(by_family):
        for index, lineage in enumerate(sorted(by_family[family], key=_rank)):
            lineage_fold[lineage] = index % n_folds

    group_fold = {}
    by_length = defaultdict(list)
    for group, length in group_length.items():
        by_length[length].append(group)
    for length in sorted(by_length):
        for index, group in enumerate(sorted(by_length[length], key=_rank)):
            group_fold[group] = index % n_folds

    return (
        np.asarray([lineage_fold[row["lineage_id"]] for row in rows], dtype=int),
        np.asarray([group_fold[row["reverse_group"]] for row in rows], dtype=int),
    )


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    coefficient = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return {"center": center, "scale": scale, "coefficient": coefficient}


def predict(x: np.ndarray, model: dict, metric: str) -> np.ndarray:
    design = np.column_stack((np.ones(len(x)), (x - model["center"]) / model["scale"]))
    prediction = design @ model["coefficient"]
    if metric == "feature_drift":
        return np.maximum(prediction, 0.0)
    return np.clip(prediction, 0.0, 1.0)


def choose_hyperparameters(x_by_q: dict[float, np.ndarray], y: np.ndarray,
                           rows: list[dict], lineage_folds: np.ndarray,
                           group_folds: np.ndarray, metric: str) -> dict:
    best = None
    for q in Q_GRID:
        x = x_by_q[q]
        for alpha in ALPHA_GRID:
            errors = []
            scales = []
            for lineage_fold in range(INNER_FOLDS):
                for group_fold in range(INNER_FOLDS):
                    test = (lineage_folds == lineage_fold) & (group_folds == group_fold)
                    train = (lineage_folds != lineage_fold) & (group_folds != group_fold)
                    if not test.any() or train.sum() < x.shape[1] + 2:
                        raise ValueError("nested inner fold is empty or undersized")
                    scale = max(float(np.std(y[train])), 1e-6)
                    model = fit_ridge(x[train], y[train], alpha)
                    pred = predict(x[test], model, metric)
                    errors.extend((np.abs(pred - y[test]) / scale).tolist())
                    scales.append(scale)
            score = float(np.mean(errors))
            item = {"q": q, "alpha": alpha, "inner_normalized_mae": score,
                    "inner_train_target_scale_mean": float(np.mean(scales))}
            if best is None or (score, q, alpha) < (
                best["inner_normalized_mae"], best["q"], best["alpha"]
            ):
                best = item
    return best


def nested_method(rows: list[dict], x_by_q: dict[float, np.ndarray], metric: str,
                  method_name: str) -> dict:
    y = target_metrics(rows, metric)
    outer_lineage, outer_group = assign_folds(rows, N_FOLDS)
    predictions = np.full(len(rows), np.nan)
    fold_scales = np.full(len(rows), np.nan)
    choices = []
    for outer_l in range(N_FOLDS):
        for outer_g in range(N_FOLDS):
            outer_test = (outer_lineage == outer_l) & (outer_group == outer_g)
            outer_train = (outer_lineage != outer_l) & (outer_group != outer_g)
            if not outer_test.any() or outer_train.sum() < x_by_q[Q_GRID[0]].shape[1] + 2:
                raise ValueError("nested outer fold is empty or undersized")
            train_rows = [row for row, keep in zip(rows, outer_train) if keep]
            inner_l, inner_g = assign_folds(train_rows, INNER_FOLDS)
            selected = choose_hyperparameters(
                {q: x[outer_train] for q, x in x_by_q.items()}, y[outer_train],
                train_rows, inner_l, inner_g, metric,
            )
            q = float(selected["q"])
            alpha = float(selected["alpha"])
            scale = max(float(np.std(y[outer_train])), 1e-6)
            model = fit_ridge(x_by_q[q][outer_train], y[outer_train], alpha)
            predictions[outer_test] = predict(x_by_q[q][outer_test], model, metric)
            fold_scales[outer_test] = scale
            choices.append({
                "outer_lineage_fold": outer_l,
                "outer_reversal_group_fold": outer_g,
                "q": q,
                "alpha": alpha,
                "inner_normalized_mae": selected["inner_normalized_mae"],
                "outer_test_rows": int(outer_test.sum()),
                "outer_train_rows": int(outer_train.sum()),
                "outer_train_target_scale": scale,
            })
    if not np.isfinite(predictions).all() or not np.isfinite(fold_scales).all():
        raise ValueError(f"nested CV did not produce complete predictions for {method_name}/{metric}")
    return {
        "outer_choices": choices,
        "predictions": predictions.tolist(),
        "outer_normalized_mae": float(np.mean(np.abs(predictions - y) / fold_scales)),
        "raw_mae": float(np.mean(np.abs(predictions - y))),
        "fixed_phase4_scale_normalized_mae": None,
        "valid_rows": len(y),
    }


def run() -> dict:
    if OUTPUT.exists():
        raise RuntimeError("nested-CV output already exists; refusing to overwrite")
    behavior, p4_frozen = load_historical()
    rows = make_all_rows(behavior)
    if len(rows) != 4_320 or len({row["model_id"] for row in rows}) != 72:
        raise ValueError("Phase-4 historical development roster differs from the expected 72-model set")

    # For each q, construct Phase-4 aggregate-pair features and the pair-typed
    # basis from exactly the same calibration observations and target rows.
    candidate_x = {q: {} for q in Q_GRID}
    reference_x = {q: {} for q in Q_GRID}
    for q in Q_GRID:
        q_by_metric = {metric: q for metric in METRICS}
        q_rows = []
        filtered = filter_pair_groups(behavior, all_groups())
        for role in ("development", "confirmation"):
            q_rows.extend(make_rows(filtered, role, all_groups(), q_by_metric))
        if [(row["model_id"], row["word"]) for row in q_rows] != [
            (row["model_id"], row["word"]) for row in rows
        ]:
            raise ValueError("nested-CV feature rows do not align across q settings")
        for metric in METRICS:
            candidate_x[q][metric] = pair_basis_matrix(q_rows, behavior, metric, q)
            reference_x[q][metric] = reference_matrix(q_rows, metric)

    per_metric = {}
    frozen_scales = {metric: float(p4_frozen["target_scales"][metric]) for metric in METRICS}
    for metric in METRICS:
        candidate = nested_method(rows, {q: candidate_x[q][metric] for q in Q_GRID}, metric, "candidate")
        reference = nested_method(rows, {q: reference_x[q][metric] for q in Q_GRID}, metric, "reference")
        y = target_metrics(rows, metric)
        candidate["fixed_phase4_scale_normalized_mae"] = float(
            np.mean(np.abs(np.asarray(candidate["predictions"]) - y)) / frozen_scales[metric]
        )
        reference["fixed_phase4_scale_normalized_mae"] = float(
            np.mean(np.abs(np.asarray(reference["predictions"]) - y)) / frozen_scales[metric]
        )
        per_metric[metric] = {"candidate_pair_basis": candidate, "aggregate_pair_ridge": reference}

    macro_candidate = float(np.mean([per_metric[m]["candidate_pair_basis"]["outer_normalized_mae"] for m in METRICS]))
    macro_reference = float(np.mean([per_metric[m]["aggregate_pair_ridge"]["outer_normalized_mae"] for m in METRICS]))
    fixed_candidate = float(np.mean([per_metric[m]["candidate_pair_basis"]["fixed_phase4_scale_normalized_mae"] for m in METRICS]))
    fixed_reference = float(np.mean([per_metric[m]["aggregate_pair_ridge"]["fixed_phase4_scale_normalized_mae"] for m in METRICS]))
    result = {
        "protocol": "V4-P5-FORECAST-QUALITY-DEVELOPMENT-001",
        "status": "EXPLORATORY_NESTED_BLOCKED_CV_ON_ALREADY_OPENED_PHASE4_OUTCOMES",
        "objective": "six-metric macro normalized MAE; forecast error is primary",
        "historical_data": {
            "phase4_development_behavior_sha256": sha256(DEV_PATH),
            "phase4_confirmation_behavior_sha256_now_historical_development": sha256(CONF_PATH),
            "phase4_frozen_method_sha256": sha256(METHOD_PATH),
            "phase4_checkpoint_ledger_sha256": sha256(LEDGER_PATH),
            "models": len({row["model_id"] for row in rows}),
            "lineages": len({row["lineage_id"] for row in rows}),
            "target_words": len({row["word"] for row in rows}),
            "target_reversal_groups": len({row["reverse_group"] for row in rows}),
            "forecast_rows_per_method_metric": len(rows),
        },
        "cv": {
            "outer_folds": N_FOLDS,
            "outer_cells": N_FOLDS * N_FOLDS,
            "inner_folds": INNER_FOLDS,
            "inner_cells_per_outer_training_set": INNER_FOLDS * INNER_FOLDS,
            "held_out_axes": ["whole model lineage", "whole target reversal group"],
            "fold_assignment": "deterministic SHA256 hash rank, stratified by architecture family for lineages and word length for reversal groups",
            "inner_score": "mean cell-pooled absolute error normalized by the standard deviation of each inner training target vector",
            "settings_selection": "separate q/alpha selection per metric and model family within each outer training set; minimum inner score, then smallest q, then smallest alpha",
            "q_grid": list(Q_GRID),
            "ridge_alpha_grid": list(ALPHA_GRID),
            "confidence_intervals": "none; development-only method selection diagnostic",
        },
        "features": {
            "reference": "Phase-4 aggregate symmetric full-pair ridge features",
            "candidate": "Phase-4 g0 covariates and independent/envelope components plus 15 masked symmetric pair residuals and 15 order-aligned directional residuals",
            "pair_residual": "directed pair outcome - left single - right single + identity",
            "calibration_information": "same identity, six singles, and all 30 directed pair conditions for both methods",
        },
        "scales": {"source": "Phase-4 frozen development target scales", "values": frozen_scales},
        "per_metric": per_metric,
        "macro_outer_fold_normalized_mae": {
            "candidate_pair_basis": macro_candidate,
            "aggregate_pair_ridge": macro_reference,
            "candidate_minus_reference": macro_candidate - macro_reference,
        },
        "macro_fixed_phase4_scale_mae": {
            "candidate_pair_basis": fixed_candidate,
            "aggregate_pair_ridge": fixed_reference,
            "candidate_minus_reference": fixed_candidate - fixed_reference,
        },
        "source_hashes": {
            "script_sha256": sha256(Path(__file__)),
            "pair_basis_sha256": sha256(P5 / "pair_basis.py"),
            "phase4_method_sha256": sha256(P4 / "method.py"),
            "phase4_manifest_sha256": sha256(P4 / "PHASE4_MANIFEST.json"),
        },
        "limitations": [
            "Phase-4 confirmation outcomes are reused as historical development data",
            "pair-basis feature family was proposed after earlier pooled Phase-4 exploratory analysis",
            "nested-CV selected scores are development-only and not Phase-5 confirmation evidence",
            "same CIFAR-100 source, transformation system, and Phase-4 model families are used",
        ],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)
    print("nested macro (pair basis, aggregate):", macro_candidate, macro_reference)
    print("fixed Phase-4-scale macro:", fixed_candidate, fixed_reference)
    return result


if __name__ == "__main__":
    run()
