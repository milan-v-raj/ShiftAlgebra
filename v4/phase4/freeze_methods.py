#!/usr/bin/env python3
"""Fit and freeze Phase-4 methods using development behavior only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from v4.phase4 import METRICS, PROTOCOL_ID
from v4.phase4.integrity import source_hashes
from v4.phase4.manifest import all_groups, random_pair_designs
from v4.phase4.method import (
    filter_pair_groups,
    fit_aotl_source_baseline,
    fit_models,
    load_behavior,
    select_five_greedy,
    select_q,
)

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "v4/phase4"
RESULTS = BASE / "results"
METHOD_PATH = BASE / "FROZEN_PHASE4_METHODS.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze() -> dict:
    source = RESULTS / "development-behavior.csv"
    manifest_path = BASE / "PHASE4_MANIFEST.json"
    if not source.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Generate the manifest and evaluate development behavior first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PROSPECTIVE_PAIR_BUDGET_PROTOCOL_FROZEN_CONFIRMATION_OUTCOMES_UNOPENED":
        raise ValueError("Phase-4 protocol manifest has an unexpected status")
    behavior = load_behavior(source, {"calibration", "development"})

    q_by_metric, q_search = select_q(behavior)
    selected_groups, selection_trace = select_five_greedy(behavior, q_by_metric)
    all_pair_groups = list(all_groups())
    random_designs = random_pair_designs()

    g0 = fit_models(filter_pair_groups(behavior, []), [], q_by_metric)
    full = fit_models(filter_pair_groups(behavior, all_pair_groups), all_pair_groups, q_by_metric)
    selected = fit_models(
        filter_pair_groups(behavior, selected_groups), selected_groups, q_by_metric
    )
    random_fits = []
    for index, groups in enumerate(random_designs):
        group_names = list(groups)
        fitted = fit_models(filter_pair_groups(behavior, group_names), group_names, q_by_metric)
        random_fits.append({
            "design_id": f"random5_{index:02d}",
            "pair_groups": group_names,
            "models": fitted["models"]["symmetric"],
            "development_score": fitted["development_scores"]["symmetric"],
        })

    payload = {
        "protocol": PROTOCOL_ID,
        "status": "PHASE4_METHODS_FROZEN_CONFIRMATION_OUTCOMES_UNOPENED",
        "development_behavior": "v4/phase4/results/development-behavior.csv",
        "development_behavior_sha256": sha256(source),
        "manifest": "v4/phase4/PHASE4_MANIFEST.json",
        "manifest_sha256": sha256(manifest_path),
        "protocol_document_sha256": sha256(BASE / "PHASE4_PAIR_BUDGET_PREREGISTRATION.md"),
        "method_source_sha256": sha256(BASE / "method.py"),
        "source_sha256": source_hashes(),
        "phase3a_corruption_source_sha256": sha256(ROOT / "v4/phase3a/corruptions.py"),
        "metrics": list(METRICS),
        "target_scales": full["development_scores"]["symmetric"].get("target_scales"),
        "q_by_metric": q_by_metric,
        "q_search": q_search,
        "ridge_alpha": 1.0,
        "pair_groups": {
            "all_pairs": all_pair_groups,
            "selected_five": selected_groups,
            "selected_five_trace": selection_trace,
            "random_five": random_designs,
        },
        "models": {
            "g0": g0["models"]["g0"],
            "all_pairs": full["models"]["symmetric"],
            "selected_five": selected["models"]["symmetric"],
            "random_five": random_fits,
        },
        "development_scores": {
            "g0": g0["development_scores"]["g0"],
            "all_pairs": full["development_scores"]["symmetric"],
            "selected_five": selected["development_scores"]["symmetric"],
            "random_five": [fit["development_score"] for fit in random_fits],
        },
        "aotl_source_only": fit_aotl_source_baseline(behavior),
        "confirmation_boundary": (
            "Confirmation behavior/outcomes were not read by this script. This JSON and the "
            "method source must be committed and pushed before the confirmation bank is evaluated."
        ),
    }
    # The scales are computed from development targets and recorded explicitly.
    target_rows = [
        row for model_rows in behavior.values() for row in model_rows.values()
        if row["word_role"] == "development"
    ]
    import numpy as np
    payload["target_scales"] = {
        metric: max(float(np.std([row[metric] for row in target_rows])), 1e-6)
        for metric in METRICS
    }
    METHOD_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(METHOD_PATH)
    print("selected five pair groups:", ", ".join(selected_groups))
    print(json.dumps(payload["development_scores"], indent=2, sort_keys=True))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    freeze()


if __name__ == "__main__":
    main()
