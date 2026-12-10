#!/usr/bin/env python3
"""Train fresh, CPU-only Phase-4 CIFAR-100 model lineages."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from v4.phase2.train_bank import augment, seed_everything, sha256
from v4.phase2f.data import load
from v4.phase2f.train_bank import moments
from v4.phase2g.models import make_model
from v4.phase4 import PROTOCOL_ID
from v4.phase4.integrity import verify_source_hashes
from v4.phase4.manifest import model_records

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints_v4/phase4"
RESULTS = ROOT / "v4/phase4/results"
LEDGER = ROOT / "v4/phase4/CONFIRMATION_CHECKPOINT_LEDGER.json"
METHOD_PATH = ROOT / "v4/phase4/FROZEN_PHASE4_METHODS.json"
MANIFEST_PATH = ROOT / "v4/phase4/PHASE4_MANIFEST.json"


def train(split: str) -> dict:
    if split not in ("development", "confirmation"):
        raise ValueError(split)
    frozen = None
    if split == "confirmation":
        if not METHOD_PATH.is_file():
            raise RuntimeError("freeze development methods before training the confirmation bank")
        frozen = json.loads(METHOD_PATH.read_text(encoding="utf-8"))
        if frozen.get("status") != "PHASE4_METHODS_FROZEN_CONFIRMATION_OUTCOMES_UNOPENED":
            raise RuntimeError("frozen Phase-4 methods have an unexpected status")
        verify_source_hashes(frozen["source_sha256"])
        if sha256(MANIFEST_PATH) != frozen["manifest_sha256"]:
            raise RuntimeError("Phase-4 manifest changed after method freeze")
    # The preregistered resource ceiling is two CPU threads; some builds default to one.
    torch.set_num_threads(2)
    data = load()
    mean, std = moments(data["train_images"])
    records = [record for record in model_records() if record["bank_split"] == split]
    templates = {}
    for record in records:
        templates.setdefault(record["lineage_id"], record)
    summaries = []
    started_all = time.time()
    for index, template in enumerate(templates.values(), 1):
        generator = seed_everything(template["seed"])
        model = make_model(template["family"], classes=100)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        loader = DataLoader(
            TensorDataset(data["train_images"], data["train_labels"]),
            batch_size=512,
            shuffle=True,
            generator=generator,
            num_workers=0,
        )
        history = []
        started = time.time()
        for epoch in (1, 2):
            model.train()
            correct = count = 0
            loss_sum = 0.0
            for raw, labels in loader:
                images = (augment(raw, template["recipe"], generator) - mean) / std
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = F.cross_entropy(
                    logits,
                    labels,
                    label_smoothing=0.1 if template["recipe"] == "label_smooth" else 0.0,
                )
                loss.backward()
                optimizer.step()
                correct += int((logits.argmax(1) == labels).sum())
                count += len(labels)
                loss_sum += float(loss.detach()) * len(labels)

            record = next(
                item for item in records
                if item["lineage_id"] == template["lineage_id"] and item["epoch"] == epoch
            )
            checkpoint = CHECKPOINTS / f"{record['model_id']}.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint)
            history.append({
                "epoch": epoch,
                "model_id": record["model_id"],
                "train_accuracy": correct / count,
                "train_loss": loss_sum / count,
                "checkpoint": str(checkpoint.relative_to(ROOT)),
                "sha256": sha256(checkpoint),
            })
            print(
                f"[phase4 {split} {index}/18] {template['lineage_id']} "
                f"epoch={epoch} train_acc={correct / count:.4f}",
                flush=True,
            )
        summaries.append({
            "lineage_id": template["lineage_id"],
            "family": template["family"],
            "recipe": template["recipe"],
            "seed": template["seed"],
            "parameter_count": template["parameter_count"],
            "elapsed_seconds": time.time() - started,
            "history": history,
        })

    output = {
        "protocol": PROTOCOL_ID,
        "status": (
            "PHASE4_DEVELOPMENT_BANK_TRAINED"
            if split == "development"
            else "PHASE4_CONFIRMATION_BANK_TRAINED_BEHAVIOR_UNOPENED"
        ),
        "split": split,
        "lineages": len(templates),
        "models": len(records),
        "dataset_training_images": len(data["train_labels"]),
        "normalization_mean": mean.flatten().tolist(),
        "normalization_std": std.flatten().tolist(),
        "elapsed_seconds": time.time() - started_all,
        "summaries": summaries,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    training_path = RESULTS / f"{split}-training.json"
    training_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")

    if split == "confirmation":
        by_model = {record["model_id"]: record for record in records}
        ledger = {
            "protocol": PROTOCOL_ID,
            "status": "PHASE4_CONFIRMATION_CHECKPOINTS_HASHED_BEHAVIOR_UNOPENED",
            "models": len(records),
            "lineages": len(templates),
            "behavior_opened": False,
            "frozen_method_sha256": sha256(METHOD_PATH),
            "training_json_sha256": sha256(training_path),
            "checkpoints": [
                {
                    "model_id": item["model_id"],
                    "lineage_id": by_model[item["model_id"]]["lineage_id"],
                    "family": by_model[item["model_id"]]["family"],
                    "recipe": by_model[item["model_id"]]["recipe"],
                    "seed": by_model[item["model_id"]]["seed"],
                    "epoch": by_model[item["model_id"]]["epoch"],
                    "parameter_count": by_model[item["model_id"]]["parameter_count"],
                    "path": item["checkpoint"],
                    "sha256": item["sha256"],
                }
                for summary in summaries for item in summary["history"]
            ],
        }
        LEDGER.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "confirmation"), required=True)
    train(parser.parse_args().split)


if __name__ == "__main__":
    main()
