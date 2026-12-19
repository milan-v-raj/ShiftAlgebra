#!/usr/bin/env python3
"""Train the frozen 18-lineage bank on the 48,000-image complement only.

Full training requires an explicit `--run-bank` flag and a pushed protocol
freeze. This command is deliberately not run as part of the protocol-freeze
approval.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from v4.phase2.train_bank import augment, seed_everything, sha256
from v4.phase5.data import load_phase5_partition, moments
from v4.phase5.integrity import require_pushed_files
from v4.phase5.models import make_model, parameter_count

ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "v4/phase5"
RESULTS = P5 / "results"
MANIFEST_PATH = P5 / "PHASE5_MANIFEST.json"
FROZEN_PATH = P5 / "FROZEN_PHASE5_METHODS.json"
LEDGER_PATH = P5 / "CONFIRMATION_CHECKPOINT_LEDGER.json"
TRAINING_PATH = RESULTS / "confirmation-training.json"
CHECKPOINTS = ROOT / "checkpoints_v4/phase5"
MEMORY_FORMATS = {"nchw": torch.contiguous_format, "channels_last": torch.channels_last}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def require_freeze() -> tuple[dict, dict]:
    manifest = _read_json(MANIFEST_PATH)
    frozen = _read_json(FROZEN_PATH)
    if manifest.get("status") != "PHASE5_CONFIRMATION_DESIGN_FROZEN":
        raise RuntimeError("Phase-5 design is not frozen")
    if frozen.get("status") != "PHASE5_METHODS_FROZEN_CONFIRMATION_BEHAVIOR_UNOPENED":
        raise RuntimeError("Phase-5 methods are not frozen for confirmation")
    if frozen.get("manifest_sha256") != sha256(MANIFEST_PATH):
        raise ValueError("Phase-5 manifest changed after method freeze")
    if frozen.get("behavior_opened") is not False or frozen.get("target_behavior_opened") is not False:
        raise RuntimeError("Phase-5 target behavior is already marked opened")
    if frozen.get("checkpoints_created") is not False:
        raise RuntimeError("frozen method unexpectedly records prior checkpoints")
    for relative, expected in frozen["source_sha256"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"frozen Phase-5 source changed: {relative}")
    require_pushed_files(
        [MANIFEST_PATH, FROZEN_PATH, *(ROOT / name for name in frozen["source_sha256"])],
        "Phase-5 full-bank training",
    )
    return manifest, frozen


def _training_data() -> tuple[dict, torch.Tensor, torch.Tensor]:
    partition = load_phase5_partition()
    train_indices = partition["training_indices"]
    reserved_indices = partition["confirmation_indices"]
    if set(train_indices.tolist()) & set(reserved_indices.tolist()):
        raise ValueError("reserved pixels leaked into the training index list")
    bundle = partition["dataset"]
    images = bundle["train_images"].index_select(0, train_indices)
    labels = bundle["train_labels"].index_select(0, train_indices)
    if len(images) != 48_000 or len(reserved_indices) != 2_000:
        raise ValueError("training data must be exactly the frozen 48k/2k partition")
    if not torch.equal(torch.bincount(labels, minlength=100), torch.full((100,), 480)):
        raise ValueError("training complement must contain 480 images per class")
    return partition, images, labels


def train_bank() -> dict:
    manifest, frozen = require_freeze()
    if TRAINING_PATH.exists() or LEDGER_PATH.exists():
        raise RuntimeError("Phase-5 training record/ledger already exists; refusing to overwrite")
    records = manifest["training"]["model_roster"]
    existing = [CHECKPOINTS / f"{row['model_id']}.pt" for row in records if (CHECKPOINTS / f"{row['model_id']}.pt").exists()]
    if existing:
        raise RuntimeError("Phase-5 checkpoints already exist; refusing to overwrite")
    spec = manifest["training"]
    torch.set_num_threads(int(spec["threads"]))
    memory_format = MEMORY_FORMATS[spec["memory_format"]]
    partition, images, labels = _training_data()
    mean, std = moments(images)
    summaries = []
    start_all = time.perf_counter()

    for lineage_index, record in enumerate(records, start=1):
        seed_everything(int(record["seed"]))
        model = make_model(record["family"], classes=100).to(memory_format=memory_format)
        if parameter_count(model) != int(record["parameter_count"]):
            raise ValueError(f"parameter count mismatch for {record['model_id']}")
        loader = DataLoader(
            TensorDataset(images, labels),
            batch_size=int(spec["batch_size"]),
            shuffle=True,
            generator=torch.Generator().manual_seed(int(record["seed"])),
            num_workers=0,
        )
        augmentation_generator = torch.Generator().manual_seed(int(record["seed"]) + 1)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(spec["optimizer"]["learning_rate"]),
            weight_decay=float(spec["optimizer"]["weight_decay"]),
        )
        history = []
        start_model = time.perf_counter()
        for epoch in range(1, int(spec["epochs"]) + 1):
            model.train()
            correct = count = 0
            loss_sum = 0.0
            for raw, target in loader:
                pixels = augment(raw.clone(), record["recipe"], augmentation_generator)
                inputs = ((pixels - mean) / std).contiguous(memory_format=memory_format)
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = F.cross_entropy(
                    logits, target,
                    label_smoothing=(0.1 if record["recipe"] == "label_smooth" else 0.0),
                )
                loss.backward()
                optimizer.step()
                correct += int((logits.argmax(1) == target).sum())
                count += int(target.numel())
                loss_sum += float(loss.detach()) * int(target.numel())
                del inputs, pixels, logits, loss
            history.append({
                "epoch": epoch,
                "augmented_train_accuracy": correct / count,
                "augmented_train_loss": loss_sum / count,
            })
            print(
                f"[phase5 {lineage_index}/{len(records)}] {record['lineage_id']} "
                f"epoch={epoch}/{spec['epochs']} augmented_train_acc={correct / count:.4f}",
                flush=True,
            )

        checkpoint = CHECKPOINTS / f"{record['model_id']}.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint)
        summary = {
            **record,
            "elapsed_seconds": time.perf_counter() - start_model,
            "history": history,
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": sha256(checkpoint),
        }
        summaries.append(summary)
        del model, loader, optimizer, augmentation_generator
        gc.collect()

    training = {
        "status": "PHASE5_CONFIRMATION_BANK_TRAINED_BEHAVIOR_UNOPENED",
        "protocol": manifest["protocol"],
        "manifest_sha256": sha256(MANIFEST_PATH),
        "frozen_method_sha256": sha256(FROZEN_PATH),
        "training_images": len(images),
        "reserved_images_excluded": len(partition["confirmation_indices"]),
        "reserved_behavior_accessed": False,
        "lineages": len(records),
        "epochs": int(spec["epochs"]),
        "batch_size": int(spec["batch_size"]),
        "memory_format": spec["memory_format"],
        "threads": int(spec["threads"]),
        "normalization_mean": mean.flatten().tolist(),
        "normalization_std": std.flatten().tolist(),
        "elapsed_seconds": time.perf_counter() - start_all,
        "summaries": summaries,
    }
    _write_json(TRAINING_PATH, training)
    ledger = {
        "status": "PHASE5_CONFIRMATION_CHECKPOINTS_HASHED_BEHAVIOR_UNOPENED",
        "protocol": manifest["protocol"],
        "behavior_opened": False,
        "manifest_sha256": sha256(MANIFEST_PATH),
        "frozen_method_sha256": sha256(FROZEN_PATH),
        "training_json_sha256": sha256(TRAINING_PATH),
        "checkpoints": [
            {
                key: summary[key]
                for key in (
                    "model_id", "lineage_id", "family", "recipe", "seed",
                    "epoch", "parameter_count", "checkpoint", "checkpoint_sha256",
                )
            }
            for summary in summaries
        ],
    }
    _write_json(LEDGER_PATH, ledger)
    print("wrote the training record and unopened checkpoint ledger; no reserved behavior was evaluated")
    return training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-bank", action="store_true", help="explicitly train all 18 frozen Phase-5 lineages")
    args = parser.parse_args()
    if not args.run_bank:
        parser.error("full-bank training requires explicit --run-bank and a separate user authorization")
    train_bank()


if __name__ == "__main__":
    main()
