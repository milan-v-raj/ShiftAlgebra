#!/usr/bin/env python3
"""Generate the frozen Phase-4 pair-budget roster and target-word manifest.

This module uses only the Python standard library so the prospective split,
seed, pair-design randomization, and target-word audit can be generated before
installing the model runtime or opening any Phase-4 confirmation behavior.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from pathlib import Path

from v4.phase4 import METRICS, PROTOCOL_ID

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "v4/phase4/PHASE4_MANIFEST.json"
PRIMITIVES = (
    "Brightness",
    "GaussianNoise",
    "JPEGCompression",
    "MotionBlur",
    "Pixelate",
    "ShotNoise",
)
PARAMETERS = {
    "Brightness": {"offset": 0.12},
    "GaussianNoise": {"sigma": 0.06, "seed": 31_001},
    "JPEGCompression": {"quantization_scale": 0.55},
    "MotionBlur": {"kernel_size": 5},
    "Pixelate": {"downsample_size": 16},
    "ShotNoise": {"count_scale": 80.0, "seed": 31_101},
}
FAMILIES = (
    "residual_holdout",
    "depthwise_holdout",
    "convnext_holdout",
    "shuffle_holdout",
    "dilated_holdout",
    "gated_holdout",
)
RECIPES = ("erm_flip", "label_smooth", "noise_aug")
EPOCHS = (1, 2)
WORD_SEED = 24_801
RANDOM_PAIR_SEED = 24_802
SPLIT_SEEDS = {"development": 81_100, "confirmation": 82_100}
PAIR_GROUPS = tuple(
    tuple(sorted((left, right)))
    for left, right in itertools.combinations(PRIMITIVES, 2)
)


def all_groups() -> tuple[str, ...]:
    return tuple("|".join(pair) for pair in PAIR_GROUPS)


def reverse_group(word: tuple[str, ...]) -> str:
    forward = ">".join(word)
    reverse = ">".join(reversed(word))
    return min(forward, reverse)


def _collect_prior_words(value, output: set[str]) -> None:
    """Collect prior exact words that use only this phase's primitive set."""
    if isinstance(value, dict):
        word = value.get("word")
        if isinstance(word, list) and all(isinstance(item, str) for item in word):
            if len(word) >= 4 and set(word).issubset(PRIMITIVES):
                output.add(reverse_group(tuple(word)))
        elif isinstance(word, str):
            parts = tuple(word.split(">"))
            if len(parts) >= 4 and set(parts).issubset(PRIMITIVES):
                output.add(reverse_group(parts))
        for child in value.values():
            _collect_prior_words(child, output)
    elif isinstance(value, list):
        for child in value:
            _collect_prior_words(child, output)


def prior_target_groups() -> set[str]:
    """Exact target words from prior manifests in the same six-operator system."""
    output: set[str] = set()
    for relative in (
        "v4/phase2f/PHASE2F_MANIFEST.json",
        "v4/phase2g/PHASE2G_MANIFEST.json",
        "v4/phase3a/PHASE3A_MANIFEST.json",
        "v4/phase3b/PHASE3B_MANIFEST.json",
    ):
        path = ROOT / relative
        if path.exists():
            _collect_prior_words(json.loads(path.read_text(encoding="utf-8")), output)
    return output


def target_words() -> dict[str, list[tuple[str, ...]]]:
    prior = prior_target_groups()
    output: dict[str, list[tuple[str, ...]]] = {"development": [], "confirmation": []}
    used = set(prior)
    chosen_groups_by_split: dict[str, list[str]] = {"development": [], "confirmation": []}
    for length in (4, 5, 6):
        candidates: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
        for word in itertools.permutations(PRIMITIVES, length):
            candidates[reverse_group(word)] = (word, tuple(reversed(word)))
        rank = lambda group: hashlib.sha256(
            f"{WORD_SEED}|{length}|{group}".encode("utf-8")
        ).hexdigest()
        chosen = [group for group in sorted(candidates, key=rank) if group not in used][:20]
        if len(chosen) != 20:
            raise RuntimeError(f"not enough unseen reversal groups for length {length}")
        used.update(chosen)
        dev_groups, conf_groups = chosen[:10], chosen[10:]
        chosen_groups_by_split["development"].extend(dev_groups)
        chosen_groups_by_split["confirmation"].extend(conf_groups)
        for split, groups in (("development", dev_groups), ("confirmation", conf_groups)):
            for group in groups:
                output[split].extend(sorted(candidates[group]))
    if any(len(output[split]) != 60 for split in output):
        raise RuntimeError("expected 60 target words in each split")
    if set(output["development"]) & set(output["confirmation"]):
        raise RuntimeError("development/confirmation target overlap")
    return output


def model_records() -> list[dict]:
    phase3a = json.loads((ROOT / "v4/phase3a/PHASE3A_MANIFEST.json").read_text())
    parameter_count = {}
    for row in phase3a["models"]:
        parameter_count.setdefault(row["family"], row["parameter_count"])
    if set(parameter_count) != set(FAMILIES):
        raise RuntimeError("Phase-4 architecture roster does not match Phase-3A model definitions")

    output = []
    for split in ("development", "confirmation"):
        for family_index, family in enumerate(FAMILIES):
            for recipe_index, recipe in enumerate(RECIPES):
                seed = SPLIT_SEEDS[split] + 100 * family_index + recipe_index
                lineage = f"p4-{split}-{family}-{recipe}-s{seed}"
                for epoch in EPOCHS:
                    output.append({
                        "model_id": f"{lineage}-e{epoch}",
                        "lineage_id": lineage,
                        "bank_split": split,
                        "family": family,
                        "recipe": recipe,
                        "seed": seed,
                        "epoch": epoch,
                        "parameter_count": parameter_count[family],
                    })
    return output


def calibration_words() -> list[tuple[str, ...]]:
    return [("Identity",)] + [(name,) for name in PRIMITIVES] + [
        (left, right) for left in PRIMITIVES for right in PRIMITIVES if left != right
    ]


def word_records(split: str) -> list[dict]:
    calibrations = set(calibration_words())
    result = []
    for index, word in enumerate(calibration_words() + target_words()[split]):
        result.append({
            "condition_index": index,
            "word": list(word),
            "word_string": ">".join(word),
            "length": 0 if word == ("Identity",) else len(word),
            "role": "calibration" if word in calibrations else split,
            "reverse_group": reverse_group(word) if word != ("Identity",) else "Identity",
        })
    return result


def random_pair_designs() -> list[list[str]]:
    groups = ["|".join(pair) for pair in PAIR_GROUPS]
    rng = random.Random(RANDOM_PAIR_SEED)
    designs: set[tuple[str, ...]] = set()
    while len(designs) < 20:
        designs.add(tuple(sorted(rng.sample(groups, 5))))
    return [list(design) for design in sorted(designs)]


def payload() -> dict:
    provenance_path = ROOT / "v4/phase2f/DATA_PROVENANCE.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    prior_groups = sorted(prior_target_groups())
    words = target_words()
    return {
        "protocol": PROTOCOL_ID,
        "status": "PROSPECTIVE_PAIR_BUDGET_PROTOCOL_FROZEN_CONFIRMATION_OUTCOMES_UNOPENED",
        "research_question": (
            "How much pair-calibration can be removed while preserving the usefulness of "
            "composition forecasts on held-out target words and fresh model lineages?"
        ),
        "scope": (
            "CIFAR-100 fine labels with the same six clean-room ImageNet-C-style operators "
            "used in Phases 3A/3B; not official CIFAR-C/ImageNet-C and not independent "
            "corruption-implementation replication. Phase 3A/3B are unchanged."
        ),
        "dataset": "CIFAR-100 fine labels",
        "chance": 0.01,
        "metrics": list(METRICS),
        "corruptions": {"primitives": list(PRIMITIVES), "parameters": PARAMETERS},
        "models": model_records(),
        "image_partitions": {
            "development": {"per_class": 10, "offset": 60},
            "confirmation": {"per_class": 10, "offset": 70},
            "audit": (
                "The two 1,000-image slices are disjoint from Phase-2F CIFAR-100 offsets "
                "0-19 and 20-39, Phase-2G offset 40-59, and Phase-3A offsets 80-89 and "
                "90-99 as recorded in their manifests. They are fresh to those V4 test "
                "partitions, not a new dataset or independent corruption benchmark."
            ),
        },
        "counts": {
            "families": 6,
            "recipes": 3,
            "lineages_per_split": 18,
            "snapshots_per_split": 36,
            "calibration_conditions": 37,
            "target_words_per_split": 60,
            "reversal_groups_per_split": 30,
            "samples_per_condition": 1000,
            "all_pair_groups": 15,
            "all_directed_pair_measurements": 30,
            "five_group_directed_pair_measurements": 10,
            "random_five_group_designs": 20,
        },
        "seeds": {
            "development_lineage_base": SPLIT_SEEDS["development"],
            "confirmation_lineage_base": SPLIT_SEEDS["confirmation"],
            "target_word_seed": WORD_SEED,
            "random_pair_design_seed": RANDOM_PAIR_SEED,
        },
        "target_words": {
            split: [list(word) for word in words[split]]
            for split in ("development", "confirmation")
        },
        "prior_target_reversal_groups_excluded": prior_groups,
        "pair_budget_designs": {
            "g0": {"pair_groups": [], "directed_pair_measurements": 0},
            "selected_five": {
                "pair_groups": "chosen by deterministic greedy forward selection on development targets only",
                "directed_pair_measurements": 10,
            },
            "random_five": {
                "designs": random_pair_designs(),
                "directed_pair_measurements_each": 10,
            },
            "all_pairs": {
                "pair_groups": ["|".join(pair) for pair in PAIR_GROUPS],
                "directed_pair_measurements": 30,
            },
            "selection_algorithm": {
                "objective": "development-only macro normalized six-coordinate MAE",
                "procedure": (
                    "Forward selection starts from no pair groups; at each of five steps, "
                    "evaluate every remaining group added to the current set, refit the "
                    "six metric-specific ridge forecasters on development rows, and choose "
                    "the group with the smallest development macro normalized MAE. Ties are "
                    "broken by lexical pair-group name. No confirmation target outcome is used."
                ),
                "ridge_alpha": 1.0,
                "q_selection": (
                    "For each metric, q is selected on development outcomes using the full-pair "
                    "symmetric formula, then held fixed for g0, selected-five, random-five, and "
                    "all-pairs forecasters. This isolates pair-budget effects from q selection."
                ),
            },
        },
        "primary_analysis": {
            "primary_contrast": "selected-five minus all-pairs macro normalized MAE on confirmation",
            "interval": "hierarchical paired bootstrap: family, lineage within family, and reversal group",
            "secondary_contrasts": [
                "selected-five versus g0 macro normalized MAE",
                "selected-five versus mean of 20 random-five designs",
                "controlled model-rank Spearman",
                "accuracy top-1 selection regret",
                "all six native-coordinate MAEs",
                "number of directed pair measurements per new model",
            ],
            "decision_rule": (
                "Report every point estimate and 95% interval regardless of direction. A "
                "positive selected-pair utility statement requires selected-five to improve "
                "on g0 and to beat the pre-generated random-five mean under the frozen interval "
                "analysis. The all-pairs contrast is reported as a calibration-cost curve; no "
                "equivalence/non-inferiority claim is allowed because no justified margin is "
                "pre-registered. Selection regret is mandatory reporting, not a post-outcome tuning target."
            ),
        },
        "literature_baselines": {
            "source_only": (
                "Fit one global probit-space linear regression from identity/source accuracy to "
                "composition accuracy across all development model-by-target rows; clip probabilities "
                "to [1e-5, 1-1e-5], then apply using confirmation identity accuracy only. This is "
                "a source-only R2 baseline with no target-composition behavior inputs."
            ),
            "target_unlabeled": (
                "ATC is an information-advantaged R3 reference because it uses unlabeled images "
                "from the actual target; it is not an apples-to-apples baseline for the target-free "
                "composition forecaster. Include only if verified official implementation and the "
                "required per-example confidence outputs are available; report separately."
            ),
            "excluded_from_primary_gate": ["ATC", "test-time adaptation"],
        },
        "data_provenance": provenance,
        "information_boundary": {
            "development": "May use identity, single, all directed-pair, and development-target behavior.",
            "confirmation_method_fit": "Forbidden. The selected pair design, q, scales, and all coefficients must be frozen and pushed first.",
            "confirmation_forecaster_input": "Identity, singles, and only the method's frozen pair design; no target-composition outcomes or target images for the primary R2 forecaster.",
            "confirmation_target_opening": "Once, after hashes and fitted methods are committed; retain unfavorable results without tuning.",
        },
        "compute": {
            "device": "CPU only",
            "threads": 2,
            "model": "existing lightweight CIFAR-100 model families, two epochs, 18 fresh lineages per split",
            "resource_budget": {"cores": 2, "ram_gb": 3.8, "disk_gb": 20},
        },
    }


def main() -> None:
    OUTPUT.write_text(json.dumps(payload(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
