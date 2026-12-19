"""Historical Phase-4-only fit for the frozen Phase-5 forecasters."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from v4.phase2.train_bank import sha256
from v4.phase4 import METRICS
from v4.phase4.integrity import verify_source_hashes
from v4.phase4.manifest import all_groups
from v4.phase4.method import filter_pair_groups, load_behavior, make_rows
from v4.phase5.nested_cv import CONF_PATH, DEV_PATH, LEDGER_PATH, METHOD_PATH
from v4.phase5.pair_basis import pair_basis_matrix, reference_matrix, target_metrics

ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "v4/phase5"
NESTED_CV_PATH = P5 / "results/NESTED_PAIR_BASIS_CV.json"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_historical() -> dict:
    frozen = _read_json(METHOD_PATH)
    verify_source_hashes(frozen["source_sha256"])
    ledger = _read_json(LEDGER_PATH)
    if ledger.get("behavior_opened") is not True or ledger.get("behavior_opened_once") is not True:
        raise ValueError("Phase-4 confirmation outcomes are not recorded as opened once")
    if ledger.get("behavior_csv_sha256") != sha256(CONF_PATH):
        raise ValueError("Phase-4 confirmation behavior hash mismatch")
    if ledger.get("frozen_method_sha256") != sha256(METHOD_PATH):
        raise ValueError("Phase-4 checkpoint ledger method hash mismatch")
    if sha256(DEV_PATH) != frozen["development_behavior_sha256"]:
        raise ValueError("Phase-4 development behavior hash mismatch")
    return frozen


def _selected_settings(nested: dict, method_key: str) -> tuple[dict, dict]:
    settings, frequencies = {}, {}
    if method_key not in {"candidate_pair_basis", "aggregate_pair_ridge"}:
        raise ValueError(f"unknown nested-CV selection key: {method_key}")
    for metric in METRICS:
        choices = nested["per_metric"][metric][method_key]["outer_choices"]
        if len(choices) != 16:
            raise ValueError(f"expected 16 nested-CV outer selections for {metric}")
        counter = Counter((float(row["q"]), float(row["alpha"])) for row in choices)
        winner = min(counter, key=lambda pair: (-counter[pair], pair[0], pair[1]))
        settings[metric] = {"q": winner[0], "alpha": winner[1]}
        frequencies[metric] = {
            f"q={q:g};alpha={alpha:g}": count
            for (q, alpha), count in sorted(counter.items())
        }
    return settings, frequencies


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    coefficient = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return {"mean": center, "scale": scale, "coefficient": coefficient}


def _all_historical_rows(behavior: dict, q_by_metric: dict[str, float]) -> list[dict]:
    filtered = filter_pair_groups(behavior, all_groups())
    rows = []
    for role in ("development", "confirmation"):
        rows.extend(make_rows(filtered, role, all_groups(), q_by_metric))
    return rows


def fit_candidate_and_reference() -> dict:
    """Fit final frozen models on both opened Phase-4 banks as historical data."""
    p4_frozen = _validate_historical()
    nested = _read_json(NESTED_CV_PATH)
    if nested.get("status") != "EXPLORATORY_NESTED_BLOCKED_CV_ON_ALREADY_OPENED_PHASE4_OUTCOMES":
        raise ValueError("nested-CV result has an unexpected status")
    candidate_settings, candidate_frequency = _selected_settings(nested, "candidate_pair_basis")
    reference_settings, reference_frequency = _selected_settings(nested, "aggregate_pair_ridge")

    development = load_behavior(DEV_PATH, {"calibration", "development"})
    confirmation = load_behavior(CONF_PATH, {"calibration", "confirmation"})
    if set(development) & set(confirmation):
        raise ValueError("Phase-4 development and confirmation model IDs overlap")
    behavior = {**development, **confirmation}
    candidate_rows = _all_historical_rows(behavior, {m: candidate_settings[m]["q"] for m in METRICS})
    reference_rows = _all_historical_rows(behavior, {m: reference_settings[m]["q"] for m in METRICS})
    keys = [(row["model_id"], row["word"]) for row in candidate_rows]
    if keys != [(row["model_id"], row["word"]) for row in reference_rows]:
        raise ValueError("candidate and reference fit rows do not align")
    if len(candidate_rows) != 4_320 or len(behavior) != 72:
        raise ValueError("Phase-4 historical data do not match the frozen 72-model/60-target roster")

    models = {"candidate_pair_basis": {}, "reference_aggregate_pair": {}}
    for metric in METRICS:
        y = target_metrics(candidate_rows, metric)
        candidate_x = pair_basis_matrix(
            candidate_rows, behavior, metric, candidate_settings[metric]["q"]
        )
        reference_x = reference_matrix(reference_rows, metric)
        if candidate_x.shape[0] != len(y) or reference_x.shape[0] != len(y):
            raise ValueError(f"historical feature/target rows do not align: {metric}")
        candidate_model = _fit_ridge(candidate_x, y, candidate_settings[metric]["alpha"])
        reference_model = _fit_ridge(reference_x, y, reference_settings[metric]["alpha"])
        models["candidate_pair_basis"][metric] = {
            "q": candidate_settings[metric]["q"],
            "alpha": candidate_settings[metric]["alpha"],
            "modal_outer_choice_counts": candidate_frequency[metric],
            "feature_spec": "19 g0 covariates + independent and envelope components + 15 masked symmetric and 15 target-order-aligned directional pair residuals",
            "mean": candidate_model["mean"].tolist(),
            "scale": candidate_model["scale"].tolist(),
            "coefficients": candidate_model["coefficient"].tolist(),
            "training_rows": len(candidate_rows),
        }
        models["reference_aggregate_pair"][metric] = {
            "q": reference_settings[metric]["q"],
            "alpha": reference_settings[metric]["alpha"],
            "modal_outer_choice_counts": reference_frequency[metric],
            "feature_spec": "Phase-4 aggregate symmetric full-pair ridge feature vector",
            "mean": reference_model["mean"].tolist(),
            "scale": reference_model["scale"].tolist(),
            "coefficients": reference_model["coefficient"].tolist(),
            "training_rows": len(reference_rows),
        }

    return {
        "status": "FITTED_ON_ALREADY_OPENED_PHASE4_OUTCOMES_AS_HISTORICAL_DEVELOPMENT",
        "candidate": "pair-typed ridge with masked symmetric and target-order-aligned directional pair residuals",
        "reference": "aggregate full-pair ridge with the same per-model identity/single/directed-pair calibration inputs",
        "selection_rule": "modal q/alpha per metric among 16 nested-CV outer-fold choices; ties resolved by smallest q, then alpha",
        "historical_fit": {
            "phase4_development_path": str(DEV_PATH.relative_to(ROOT)),
            "phase4_confirmation_path_now_historical_development": str(CONF_PATH.relative_to(ROOT)),
            "development_behavior_sha256": sha256(DEV_PATH),
            "confirmation_behavior_sha256": sha256(CONF_PATH),
            "nested_cv_sha256": sha256(NESTED_CV_PATH),
            "phase4_method_sha256": sha256(METHOD_PATH),
            "phase4_development_models": len(development),
            "phase4_confirmation_models": len(confirmation),
            "pooled_models": len(behavior),
            "fit_rows_per_method": len(candidate_rows),
        },
        "primary_scales": p4_frozen["target_scales"],
        "unseen_family_metadata_mapping": {
            "phase4_family_indicators": "all six Phase-4 family indicator columns are zero for each Phase-5 model family; every Phase-5 family name is unseen by the historical Phase-4 fit",
            "other_metadata": "log parameter count, epoch, word-length/operator counts, and shared three-recipe indicators remain populated",
        },
        "models": models,
        "phase4_reference_methods": {
            "frozen_method_sha256": sha256(METHOD_PATH),
            "q_by_metric": p4_frozen["q_by_metric"],
            "target_scales": p4_frozen["target_scales"],
            "frozen_models": {
                key: p4_frozen["models"][key]
                for key in ("all_pairs", "g0")
            },
        },
        "prediction_clipping": "feature_drift lower-clipped at zero; all other metrics clipped to [0,1]",
        "confirmation_boundary": "No Phase-5 image behavior, checkpoint, or target outcome is read or used in the historical fit.",
    }


def apply_model(row: dict, metric: str, model: dict, features: np.ndarray) -> float:
    x = np.asarray(features, dtype=float)
    center = np.asarray(model["mean"], dtype=float)
    scale = np.asarray(model["scale"], dtype=float)
    coefficient = np.asarray(model["coefficients"], dtype=float)
    if x.shape != center.shape or scale.shape != center.shape or coefficient.shape != (len(center) + 1,):
        raise ValueError(f"frozen ridge parameter dimensions do not match {metric}")
    prediction = float(np.r_[1.0, (x - center) / scale] @ coefficient)
    return max(0.0, prediction) if metric == "feature_drift" else float(np.clip(prediction, 0.0, 1.0))
