#!/usr/bin/env python3
"""Generate the complete, still-unfrozen Phase-5 design manifest."""
from __future__ import annotations

import hashlib
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from v4.phase2f.data import EXPECTED_TEST_MD5, IMAGE_ROOT, PICKLE_ROOT
from v4.phase4 import METRICS
from v4.phase4.integrity import verify_source_hashes
from v4.phase4.manifest import PARAMETERS, PRIMITIVES
from v4.phase5 import PROTOCOL
from v4.phase5.integrity import FROZEN_SOURCE_FILES, sha256, source_hashes
from v4.phase5.models import EPOCHS, FAMILIES, MODEL_SPECS, RECIPES, make_model, parameter_count

ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "v4/phase5"
OUTPUT = P5 / "PHASE5_MANIFEST.json"
TRAIN_SPLIT_SEED = 93_401
TARGET_WORD_SEED = 93_402
MODEL_SEED_BASE = 91_000
RESERVED_PER_CLASS = 20
BATCH_SIZE = 128
THREADS = 2
MEMORY_FORMAT = "channels_last"
EVAL_BATCH_SIZE = 128


def file_sha256(path: Path) -> str:
    return sha256(path)


def rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()


def reverse_group(word: tuple[str, ...]) -> str:
    forward = ">".join(word)
    backward = ">".join(reversed(word))
    return min(forward, backward)


def _collect_word_sequences(value, output: set[str]) -> None:
    if isinstance(value, dict):
        for child in value.values():
            _collect_word_sequences(child, output)
    elif isinstance(value, list):
        if all(isinstance(part, str) for part in value):
            parts = tuple(value)
            if len(parts) >= 4 and set(parts).issubset(PRIMITIVES):
                output.add(reverse_group(parts))
                return
        for child in value:
            _collect_word_sequences(child, output)


def _collect_prior_words(value, output: set[str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "word":
                if isinstance(child, list) and all(isinstance(part, str) for part in child):
                    parts = tuple(child)
                    if len(parts) >= 4 and set(parts).issubset(PRIMITIVES):
                        output.add(reverse_group(parts))
                elif isinstance(child, str):
                    parts = tuple(child.split(">"))
                    if len(parts) >= 4 and set(parts).issubset(PRIMITIVES):
                        output.add(reverse_group(parts))
            elif key in {"words", "target_words"}:
                _collect_word_sequences(child, output)
            else:
                _collect_prior_words(child, output)
    elif isinstance(value, list):
        for child in value:
            _collect_prior_words(child, output)


def prior_target_sources() -> tuple[set[str], list[dict]]:
    groups: set[str] = set()
    sources = []
    for path in sorted((ROOT / "v4").glob("phase*/**/*MANIFEST.json")):
        if "phase5" in path.parts:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        _collect_prior_words(payload, groups)
        sources.append({"path": path.relative_to(ROOT).as_posix(), "sha256": file_sha256(path)})
    return groups, sources


def choose_target_words() -> tuple[list[dict], list[dict], list[str]]:
    prior_groups, sources = prior_target_sources()
    used = set(prior_groups)
    target_rows = []
    for length in (4, 5, 6):
        candidates = {}
        for word in itertools.permutations(PRIMITIVES, length):
            candidates[reverse_group(word)] = (word, tuple(reversed(word)))
        ranked = sorted(
            (group for group in candidates if group not in used),
            key=lambda group: rank(TARGET_WORD_SEED + length, group),
        )
        selected = ranked[:10]
        if len(selected) != 10:
            raise RuntimeError(f"insufficient unused reversal groups at target length {length}")
        for group in selected:
            used.add(group)
            for word in sorted(set(candidates[group])):
                target_rows.append({
                    "word": list(word),
                    "word_string": ">".join(word),
                    "role": "confirmation",
                    "length": length,
                    "reverse_group": group,
                })
    if len(target_rows) != 60 or len({row["word_string"] for row in target_rows}) != 60:
        raise ValueError("target roster must contain 60 unique directed words")
    if {row["reverse_group"] for row in target_rows} & prior_groups:
        raise ValueError("Phase-5 target reversal group occurs in a prior manifest")
    return target_rows, sources, sorted(prior_groups)


def audit_train_images(class_names: list[str]) -> tuple[list[dict], list[dict], str]:
    held_rows, train_rows = [], []
    split_digest = hashlib.sha256()
    for label, class_name in enumerate(class_names):
        paths = sorted((IMAGE_ROOT / "train" / class_name).glob("*.png"))
        if len(paths) != 500:
            raise ValueError(f"expected 500 images for {class_name}; got {len(paths)}")
        audited = []
        for path in paths:
            image_id = path.relative_to(IMAGE_ROOT).as_posix()
            pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
            audited.append({
                "label": label,
                "class_name": class_name,
                "image_id": image_id,
                "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
                "rank_sha256": rank(TRAIN_SPLIT_SEED, image_id),
            })
        held_ids = {
            row["image_id"] for row in sorted(
                audited, key=lambda row: (row["rank_sha256"], row["image_id"])
            )[:RESERVED_PER_CLASS]
        }
        for row in audited:
            role = "confirmation" if row["image_id"] in held_ids else "model_training"
            split_digest.update(
                f"{label}|{row['image_id']}|{row['pixel_sha256']}|{role}\n".encode()
            )
            (held_rows if role == "confirmation" else train_rows).append(row)
    held_rows.sort(key=lambda row: (row["label"], row["image_id"]))
    train_rows.sort(key=lambda row: (row["label"], row["image_id"]))
    if len(held_rows) != 2_000 or len(train_rows) != 48_000:
        raise RuntimeError("CIFAR-100 deterministic image partition has incorrect size")
    return held_rows, train_rows, split_digest.hexdigest()


def model_roster() -> list[dict]:
    records = []
    for family_index, family in enumerate(FAMILIES):
        for recipe_index, recipe in enumerate(RECIPES):
            seed = MODEL_SEED_BASE + family_index * 100 + recipe_index
            lineage_id = f"p5-{family}-{recipe}-s{seed}"
            model = make_model(family, classes=100)
            count = parameter_count(model)
            del model
            records.append({
                "model_id": f"{lineage_id}-e{EPOCHS}",
                "lineage_id": lineage_id,
                "family": family,
                "display_name": MODEL_SPECS[family]["display_name"],
                "recipe": recipe,
                "seed": seed,
                "epoch": EPOCHS,
                "parameter_count": count,
                "architecture_spec": MODEL_SPECS[family],
            })
    return records


def calibration_words() -> list[dict]:
    words = [("Identity",)] + [(primitive,) for primitive in PRIMITIVES]
    words.extend(
        (left, right)
        for left in PRIMITIVES for right in PRIMITIVES if left != right
    )
    return [
        {
            "condition_index": index,
            "word": list(word),
            "word_string": ">".join(word),
            "role": "calibration",
            "length": 0 if word == ("Identity",) else len(word),
            "reverse_group": "Identity" if word == ("Identity",) else reverse_group(word),
        }
        for index, word in enumerate(words)
    ]


def payload() -> dict:
    provenance_path = ROOT / "v4/phase2f/DATA_PROVENANCE.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    frozen_p4_path = ROOT / "v4/phase4/FROZEN_PHASE4_METHODS.json"
    frozen_p4 = json.loads(frozen_p4_path.read_text(encoding="utf-8"))
    verify_source_hashes(frozen_p4["source_sha256"])
    image_commit = subprocess.check_output(["git", "-C", str(IMAGE_ROOT), "rev-parse", "HEAD"], text=True).strip()
    pickle_commit = subprocess.check_output(["git", "-C", str(PICKLE_ROOT.parent), "rev-parse", "HEAD"], text=True).strip()
    if image_commit != provenance["image_transport_commit"]:
        raise ValueError("pinned image transport commit differs from prior data provenance")
    if pickle_commit != provenance["test_pickle_transport_commit"]:
        raise ValueError("pinned test-pickle commit differs from prior data provenance")
    observed_md5 = hashlib.md5((PICKLE_ROOT / "test").read_bytes()).hexdigest()
    if observed_md5 != EXPECTED_TEST_MD5 or provenance["canonical_test_md5"] != EXPECTED_TEST_MD5:
        raise ValueError("canonical CIFAR-100 test-pickle MD5 mismatch")

    reserved, training_images, split_hash = audit_train_images(provenance["class_names"])
    targets, prior_sources, prior_groups = choose_target_words()
    calibrations = calibration_words()
    roster = model_roster()
    conditions = calibrations + [
        {"condition_index": len(calibrations) + i, **row} for i, row in enumerate(targets)
    ]
    pilot_path = P5 / "results/TRAIN_ONLY_CPU_PILOTS.json"
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    if pilot.get("status") != "TRAINING_ONLY_RESOURCE_PILOTS_RECORDED_FROM_PRIOR_PHASE5_RUNS":
        raise ValueError("CPU pilot record has unexpected provenance/status")
    projection_seconds = int(round(float(pilot["projection_seconds_recorded_at_full_precision"])))

    return {
        "protocol": PROTOCOL,
        "status": "PHASE5_CONFIRMATION_DESIGN_DRAFT_UNFROZEN",
        "research_objective": "improve six-metric macro normalized MAE on unseen corruption compositions",
        "scope": "within-CIFAR-100 model-unseen image split and project-written transformation system; not independent-dataset or official CIFAR-C validation",
        "dataset": {
            "name": "CIFAR-100 fine labels",
            "source_role": "Pinned GitHub transport repositories; not an official archive endpoint",
            "image_transport": provenance["image_transport"],
            "image_transport_commit": image_commit,
            "test_pickle_transport": provenance["test_pickle_transport"],
            "test_pickle_transport_commit": pickle_commit,
            "canonical_test_pickle_md5": observed_md5,
            "canonical_test_pixel_matches": provenance["canonical_test_pixel_matches"],
            "class_names": provenance["class_names"],
            "train_images_total": 50_000,
            "confirmation_images": len(reserved),
            "model_training_images": len(training_images),
            "confirmation_per_class": RESERVED_PER_CLASS,
            "training_per_class": 480,
            "training_split_seed": TRAIN_SPLIT_SEED,
            "reserved_image_ids": reserved,
            "reserved_image_ids_sha256": hashlib.sha256("\n".join(row["image_id"] for row in reserved).encode()).hexdigest(),
            "model_training_image_records": training_images,
            "training_image_ids_sha256": hashlib.sha256("\n".join(row["image_id"] for row in training_images).encode()).hexdigest(),
            "all_train_images_split_and_pixel_hash_sha256": split_hash,
            "provenance_note": "The image transport commit is pinned. The Phase-4 audit verified all canonical test pixels against a CIFAR-100 test pickle; an independent canonical training-archive checksum is not available. These reserved images were part of the historical Phase-4 training set, but are excluded from all new Phase-5 model training.",
        },
        "corruptions": {"primitives": list(PRIMITIVES), "parameters": PARAMETERS},
        "metrics": list(METRICS),
        "user_approved_design": {
            "image_split": "48,000 training / 2,000 reserved (20 per class)",
            "model_families": [MODEL_SPECS[name]["display_name"] for name in FAMILIES],
            "initialization": "scratch only; no pretrained weights",
            "recipes": list(RECIPES),
            "epochs_per_lineage": EPOCHS,
            "resource_settings": {
                "device": "CPU",
                "threads": THREADS,
                "batch_size": BATCH_SIZE,
                "memory_format": MEMORY_FORMAT,
                "densenet_adaptation": MODEL_SPECS["densenet121_cifar"]["cifar_adaptation"],
            },
        },
        "primary_endpoint": {
            "name": "six-metric macro normalized MAE",
            "scale_source": "frozen Phase-4 development target scales",
            "scale_values": frozen_p4["target_scales"],
            "primary_contrast": "pair_basis_ridge minus aggregate_full_pair_ridge",
            "decision_rule": "paired hierarchical 95% interval upper bound below zero",
        },
        "training": {
            "device": "CPU",
            "threads": THREADS,
            "architecture_families": list(FAMILIES),
            "architecture_specs": MODEL_SPECS,
            "initialization": "random from scratch; no pretrained weights",
            "recipes": list(RECIPES),
            "lineages": len(roster),
            "epochs": EPOCHS,
            "snapshots_per_lineage": 1,
            "batch_size": BATCH_SIZE,
            "memory_format": MEMORY_FORMAT,
            "optimizer": {"name": "AdamW", "learning_rate": 0.003, "weight_decay": 0.0001},
            "normalization": "channel moments computed from the 48,000 model-training images only",
            "training_images": "all 48,000 complement images; reserved image IDs excluded",
            "seed_base": MODEL_SEED_BASE,
            "model_roster": roster,
            "training_image_augmentation": "Phase-4 recipe behavior: per-example 0.5 horizontal flip for all recipes; noise_aug adds iid Gaussian noise with sigma 0.05 and clips to [0,1]; label_smooth uses cross-entropy label_smoothing=0.1; all other recipes use label_smoothing=0",
            "projected_model_step_seconds": projection_seconds,
            "projected_model_step_hours": round(projection_seconds / 3600, 3),
            "projected_model_step_note": "The estimate is carried forward from six isolated five-step CPU pilots run on the 48,000-image complement at batch 128, channels_last, and two threads. It excludes full-epoch loader, checkpoint, and evaluation overhead and is not a wall-time guarantee.",
            "resource_feasibility_pilot_record": {
                "path": str(pilot_path.relative_to(ROOT)),
                "sha256": file_sha256(pilot_path),
                "status": pilot["status"],
                "measurement_count": len(pilot["families"]),
                "reserved_behavior_accessed": False,
            },
            "estimated_wall_time_seconds": None,
            "unseen_family_metadata_mapping": "All Phase-4 family-indicator features are zero for each Phase-5 architecture family; parameter count, epoch, word descriptors, and shared recipe indicators remain populated.",
        },
        "evaluation": {
            "batch_size": EVAL_BATCH_SIZE,
            "threads": THREADS,
            "memory_format": MEMORY_FORMAT,
            "confirmation_images_per_condition": len(reserved),
            "calibration_conditions": len(calibrations),
            "target_words": len(targets),
            "target_reversal_groups": len({row["reverse_group"] for row in targets}),
            "target_word_lengths": {str(length): 20 for length in (4, 5, 6)},
            "all_conditions": len(conditions),
            "behavior_rows_expected": len(roster) * len(conditions),
            "information_boundary": "forecasters receive identity, six singles, and all 30 directed-pair calibrations; longer target-composition outcomes are evaluation-only",
            "interval_resampling": "paired hierarchical bootstrap over architecture family, lineage within family, and target reversal group",
            "interval_bootstrap_draws": 10_000,
            "interval_bootstrap_seed": 72_501,
            "image_resampling": "not included in primary interval; fixed balanced image sample",
        },
        "target_word_records": targets,
        "condition_records": conditions,
        "prior_target_manifest_sources": prior_sources,
        "prior_target_reversal_groups_excluded": prior_groups,
        "method_selection": {
            "candidate": "pair-typed ridge with masked symmetric and target-order-aligned pair residual basis",
            "reference": "aggregate full-pair ridge",
            "settings_rule": "modal q/alpha per metric among the 16 nested Phase-4 blocked-CV outer-fold selections; ties resolved by smallest q, then alpha",
            "historical_fit_data": "all pooled already-opened Phase-4 development and confirmation outcomes, both treated as historical development data",
            "candidate_set_note": "post-hoc candidate selection on previously opened Phase-4 outcomes; all Phase-5 results remain the prospective check",
            "nested_cv_result_sha256": file_sha256(P5 / "results/NESTED_PAIR_BASIS_CV.json"),
        },
        "source_files": source_hashes(),
        "prior_source_hashes": {
            "phase4_method": file_sha256(frozen_p4_path),
            "phase4_manifest": file_sha256(ROOT / "v4/phase4/PHASE4_MANIFEST.json"),
            "phase4_checkpoint_ledger": file_sha256(ROOT / "v4/phase4/CONFIRMATION_CHECKPOINT_LEDGER.json"),
            "phase4_development_behavior": file_sha256(ROOT / "v4/phase4/results/development-behavior.csv"),
            "phase4_confirmation_behavior": file_sha256(ROOT / "v4/phase4/results/confirmation-behavior.csv"),
            "phase4_data_provenance": file_sha256(provenance_path),
        },
        "limitations": [
            "within-dataset CIFAR-100 image split, not independent-dataset validation",
            "historical Phase-4 models saw the 2,000 image pixels before the split; the new Phase-5 models will not",
            "pinned GitHub transport does not supply an independent canonical training-archive checksum",
            "six families are scratch-trained on CIFAR-100 32x32; this is not pretrained-checkpoint transfer",
            "all six Phase-5 family indicators are unseen by historical Phase-4 fits and are mapped to zero by the prespecified rule",
            "project-written transformations; not official CIFAR-C evaluation",
            "nested Phase-4 CV is post-hoc development evidence, not independent confirmation",
        ],
    }


def main() -> None:
    manifest_payload = payload()
    OUTPUT.write_text(json.dumps(manifest_payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)
    print("reserved/training images:", manifest_payload["dataset"]["confirmation_images"], "/", manifest_payload["dataset"]["model_training_images"])
    print("lineages/epochs/conditions:", manifest_payload["training"]["lineages"], "/", manifest_payload["training"]["epochs"], "/", manifest_payload["evaluation"]["all_conditions"])
    print("target words/prior groups/source files:", len(manifest_payload["target_word_records"]), "/", len(manifest_payload["prior_target_reversal_groups_excluded"]), "/", len(manifest_payload["prior_target_manifest_sources"]))
    print("manifest SHA256:", file_sha256(OUTPUT))


if __name__ == "__main__":
    main()
