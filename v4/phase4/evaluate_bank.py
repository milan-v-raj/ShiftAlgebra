#!/usr/bin/env python3
"""Measure full Phase-4 behavior for development or sealed confirmation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch

from v4.phase2.train_bank import sha256
from v4.phase2f.data import balanced_indices, load
from v4.phase2g.models import logits_and_features, make_model
from v4.phase4 import METRICS, PROTOCOL_ID
from v4.phase4.integrity import SOURCE_FILES, verify_source_hashes
from v4.phase4.manifest import model_records, word_records
from v4.phase3a.corruptions import apply_word

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "v4/phase4"
RESULTS = BASE / "results"
CHECKPOINTS = ROOT / "checkpoints_v4/phase4"
METHOD = BASE / "FROZEN_PHASE4_METHODS.json"
LEDGER = BASE / "CONFIRMATION_CHECKPOINT_LEDGER.json"
BRANCH = "arena/22c20abb-shiftalgebra"


def ensure_method_pushed() -> None:
    if not METHOD.is_file():
        raise RuntimeError("frozen Phase-4 method is missing; do not open confirmation")
    paths = sorted({str(METHOD.relative_to(ROOT)), *SOURCE_FILES.values()})
    for relative in paths:
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", relative],
            cwd=ROOT, capture_output=True, text=True,
        )
        if tracked.returncode:
            raise RuntimeError(f"frozen Phase-4 source is not committed: {relative}")
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", relative],
            cwd=ROOT, capture_output=True, text=True,
        )
        if dirty.stdout.strip():
            raise RuntimeError(f"frozen Phase-4 source has uncommitted changes: {relative}")
    freeze_commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(METHOD.relative_to(ROOT))],
        cwd=ROOT, text=True,
    ).strip()
    remote_ref = f"origin/{BRANCH}"
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", freeze_commit, remote_ref], cwd=ROOT
    )
    if ancestor.returncode:
        raise RuntimeError(
            f"Phase-4 method commit {freeze_commit} is not on {remote_ref}; push the frozen method before confirmation"
        )


def load_models(split: str):
    records = [record for record in model_records() if record["bank_split"] == split]
    training_path = RESULTS / f"{split}-training.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    expected = {
        history["model_id"]: history["sha256"]
        for summary in training["summaries"] for history in summary["history"]
    }
    if set(expected) != {record["model_id"] for record in records}:
        raise ValueError("training ledger and frozen model roster differ")
    if split == "confirmation":
        if not LEDGER.is_file():
            raise RuntimeError("sealed confirmation checkpoint ledger is missing")
        ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        if ledger.get("behavior_opened") is not False:
            raise RuntimeError("confirmation has already been opened; refusing to rerun")
        frozen = json.loads(METHOD.read_text(encoding="utf-8"))
        if frozen.get("status") != "PHASE4_METHODS_FROZEN_CONFIRMATION_OUTCOMES_UNOPENED":
            raise RuntimeError("frozen Phase-4 methods have an unexpected status")
        verify_source_hashes(frozen["source_sha256"])
        if sha256(BASE / "PHASE4_MANIFEST.json") != frozen["manifest_sha256"]:
            raise ValueError("Phase-4 manifest changed after method freeze")
        if ledger.get("frozen_method_sha256") != sha256(METHOD):
            raise ValueError("confirmation checkpoint ledger is not bound to the frozen method")
        if ledger.get("training_json_sha256") != sha256(training_path):
            raise ValueError("confirmation checkpoint ledger is not bound to this training record")
        ledger_hashes = {row["model_id"]: row["sha256"] for row in ledger.get("checkpoints", [])}
        if ledger_hashes != expected:
            raise ValueError("checkpoint ledger does not match training outputs")
        ensure_method_pushed()

    models = []
    for record in records:
        path = CHECKPOINTS / f"{record['model_id']}.pt"
        if sha256(path) != expected[record["model_id"]]:
            raise ValueError(f"checkpoint hash mismatch: {record['model_id']}")
        model = make_model(record["family"], classes=100)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        models.append(model)
    mean = torch.tensor(training["normalization_mean"]).view(1, 3, 1, 1)
    std = torch.tensor(training["normalization_std"]).view(1, 3, 1, 1)
    return records, models, mean, std, sha256(training_path)


@torch.inference_mode()
def evaluate(models, records, images, labels, sample_ids, word, mean, std,
             clean_centroids=None, batch=256):
    count = len(labels)
    correct = [torch.zeros(100, dtype=torch.long) for _ in models]
    class_counts = torch.bincount(labels, minlength=100)
    confidence = [0.0] * len(models)
    margins = [0.0] * len(models)
    bin_count = [torch.zeros(10) for _ in models]
    bin_confidence = [torch.zeros(10) for _ in models]
    bin_correct = [torch.zeros(10) for _ in models]
    feature_sum = [None] * len(models)
    for start in range(0, count, batch):
        stop = min(start + batch, count)
        pixels = images[start:stop].float().div(255)
        shifted = apply_word(pixels, word, sample_ids[start:stop])
        inputs = (shifted - mean) / std
        targets = labels[start:stop]
        for index, (model, record) in enumerate(zip(models, records)):
            logits, features = logits_and_features(model, record["family"], inputs)
            probabilities = logits.softmax(1)
            top = probabilities.topk(2, dim=1).values
            maximum, predictions = probabilities.max(1)
            good = predictions == targets
            correct[index] += torch.bincount(targets[good], minlength=100)
            confidence[index] += float(maximum.sum())
            margins[index] += float((top[:, 0] - top[:, 1]).sum())
            feature_sum[index] = (
                features.double().sum(0) if feature_sum[index] is None
                else feature_sum[index] + features.double().sum(0)
            )
            bins = torch.clamp((maximum * 10).long(), max=9)
            for bin_index in range(10):
                mask = bins == bin_index
                bin_count[index][bin_index] += int(mask.sum())
                bin_confidence[index][bin_index] += float(maximum[mask].sum())
                bin_correct[index][bin_index] += int(good[mask].sum())

    output, centroids = [], []
    for index in range(len(models)):
        centroid = feature_sum[index] / count
        centroids.append(centroid)
        ece = 0.0
        for bin_index in range(10):
            if bin_count[index][bin_index] > 0:
                ece += float(
                    bin_count[index][bin_index] / count
                    * abs(
                        bin_correct[index][bin_index] / bin_count[index][bin_index]
                        - bin_confidence[index][bin_index] / bin_count[index][bin_index]
                    )
                )
        total_correct = int(correct[index].sum())
        drift = 0.0 if clean_centroids is None else float(
            torch.linalg.vector_norm(centroid - clean_centroids[index])
        )
        output.append({
            "margin": margins[index] / count,
            "feature_drift": drift,
            "ece": ece,
            "balanced_accuracy": float((correct[index] / class_counts).double().mean()),
            "accuracy": total_correct / count,
            "mean_confidence": confidence[index] / count,
        })
    return output, centroids


def run(split: str) -> dict:
    if split not in ("development", "confirmation"):
        raise ValueError(split)
    # Keep CPU execution within the preregistered two-thread resource ceiling.
    torch.set_num_threads(2)
    started = time.time()
    data = load()
    partition = {"development": (10, 60), "confirmation": (10, 70)}[split]
    per_class, offset = partition
    indices = balanced_indices(data["test_labels"], per_class, offset)
    images = data["test_images"][indices]
    labels = data["test_labels"][indices]
    records, models, mean, std, training_hash = load_models(split)
    if split == "confirmation":
        # Fail closed: mark the sealed bank consumed before the first target forward pass.
        ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        ledger["behavior_opened"] = True
        ledger["status"] = "PHASE4_CONFIRMATION_BEHAVIOR_OPENING"
        ledger["behavior_opening_started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        LEDGER.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    roles = {record["word_string"]: record for record in word_records(split)}
    words = [tuple(record["word"]) for record in word_records(split)]
    rows = []
    clean_centroids = None
    for condition_index, word in enumerate(words):
        values, centroids = evaluate(
            models, records, images, labels, indices, word, mean, std, clean_centroids
        )
        if condition_index == 0:
            clean_centroids = centroids
        word_string = ">".join(word)
        role = roles[word_string]
        for record, value in zip(records, values):
            rows.append({
                "protocol": PROTOCOL_ID,
                "bank_split": split,
                "model_id": record["model_id"],
                "lineage_id": record["lineage_id"],
                "family": record["family"],
                "recipe": record["recipe"],
                "seed": record["seed"],
                "epoch": record["epoch"],
                "parameter_count": record["parameter_count"],
                "condition_index": condition_index,
                "word": word_string,
                "word_role": role["role"],
                "reverse_group": role["reverse_group"],
                "length": role["length"],
                "sample_count": len(labels),
                **value,
            })
        if condition_index % 10 == 0 or condition_index + 1 == len(words):
            print(f"[phase4 {split}] {condition_index + 1}/{len(words)} {word_string}", flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{split}-behavior.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "protocol": PROTOCOL_ID,
        "status": (
            "PHASE4_DEVELOPMENT_BEHAVIOR_EVALUATED"
            if split == "development"
            else "PHASE4_CONFIRMATION_BEHAVIOR_OPENED_ONCE"
        ),
        "split": split,
        "models": len(records),
        "lineages": len({record["lineage_id"] for record in records}),
        "conditions": len(words),
        "samples_per_condition": len(labels),
        "partition": {"per_class": per_class, "offset": offset},
        "metrics": list(METRICS),
        "training_json_sha256": training_hash,
        "behavior_csv": str(path.relative_to(ROOT)),
        "sha256": sha256(path),
        "elapsed_seconds": time.time() - started,
    }
    metadata_path = RESULTS / f"{split}-evaluation.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    if split == "confirmation":
        ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        ledger["behavior_opened"] = True
        ledger["behavior_opened_once"] = True
        ledger["status"] = "PHASE4_CONFIRMATION_BEHAVIOR_OPENED_ONCE"
        ledger["behavior_csv_sha256"] = metadata["sha256"]
        ledger["opened_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        LEDGER.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(rows)} rows to {path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "confirmation"), required=True)
    run(parser.parse_args().split)


if __name__ == "__main__":
    main()
