"""Deterministic, pixel-hash-verified Phase-5 48k/2k CIFAR-100 partition."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import torch

from v4.phase2f.data import IMAGE_ROOT, PICKLE_ROOT, load

ROOT = Path(__file__).resolve().parents[2]
P5 = ROOT / "v4/phase5"
MANIFEST_PATH = P5 / "PHASE5_MANIFEST.json"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _git_commit(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def _require_clean(path: Path) -> None:
    status = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True)
    if status.strip():
        raise ValueError(f"pinned dataset transport has local modifications: {path}")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_phase5_partition() -> dict:
    manifest = _load_json(MANIFEST_PATH)
    dataset_spec = manifest["dataset"]
    if _git_commit(IMAGE_ROOT) != dataset_spec["image_transport_commit"]:
        raise ValueError("CIFAR-100 image transport commit changed after manifest generation")
    if _git_commit(PICKLE_ROOT.parent) != dataset_spec["test_pickle_transport_commit"]:
        raise ValueError("CIFAR-100 test-pickle transport commit changed after manifest generation")
    _require_clean(IMAGE_ROOT)
    _require_clean(PICKLE_ROOT.parent)

    bundle = load()
    images = bundle["train_images"]
    labels = bundle["train_labels"]
    class_names = dataset_spec["class_names"]
    reserved_rows = dataset_spec["reserved_image_ids"]
    training_rows = dataset_spec["model_training_image_records"]
    reserved = {row["image_id"]: row for row in reserved_rows}
    training = {row["image_id"]: row for row in training_rows}
    if len(reserved) != len(reserved_rows) or len(training) != len(training_rows):
        raise ValueError("manifest contains duplicate CIFAR-100 image IDs")
    if len(reserved) != 2_000 or len(training) != 48_000 or set(reserved) & set(training):
        raise ValueError("manifest image records do not partition the 50,000 training images")

    seed = int(dataset_spec["training_split_seed"])
    held_ids = set(reserved)
    ranked_holdout = set()
    by_class_paths = []
    for label, class_name in enumerate(class_names):
        paths = sorted((IMAGE_ROOT / "train" / class_name).glob("*.png"))
        if len(paths) != 500:
            raise ValueError(f"expected 500 images for class {class_name}, found {len(paths)}")
        by_class_paths.append(paths)
        ordered = sorted(
            paths,
            key=lambda path: hashlib.sha256(
                f"{seed}|{path.relative_to(IMAGE_ROOT).as_posix()}".encode("utf-8")
            ).hexdigest(),
        )
        ranked_holdout.update(path.relative_to(IMAGE_ROOT).as_posix() for path in ordered[:20])
    if held_ids != ranked_holdout:
        raise ValueError("reserved IDs differ from the deterministic 20-per-class hash ranking")

    ids_hasher = hashlib.sha256
    if ids_hasher("\n".join(row["image_id"] for row in reserved_rows).encode()).hexdigest() != dataset_spec["reserved_image_ids_sha256"]:
        raise ValueError("reserved image ID list hash mismatch")
    if ids_hasher("\n".join(row["image_id"] for row in training_rows).encode()).hexdigest() != dataset_spec["training_image_ids_sha256"]:
        raise ValueError("training image ID list hash mismatch")

    split_hasher = hashlib.sha256()
    image_index = {}
    offset = 0
    for label, class_name in enumerate(class_names):
        for path in by_class_paths[label]:
            relative = path.relative_to(IMAGE_ROOT).as_posix()
            if int(labels[offset]) != label:
                raise ValueError(f"cached CIFAR image order/label mismatch: {relative}")
            pixels = images[offset].permute(1, 2, 0).contiguous().numpy()
            pixel_sha = _sha256_bytes(pixels.tobytes())
            role = "confirmation" if relative in held_ids else "model_training"
            record = reserved.get(relative) if role == "confirmation" else training.get(relative)
            if record is None:
                raise ValueError(f"image missing from frozen partition records: {relative}")
            if record["pixel_sha256"] != pixel_sha:
                raise ValueError(f"cached pixel hash differs from frozen manifest: {relative}")
            if int(record["label"]) != label or record["class_name"] != class_name:
                raise ValueError(f"image class metadata mismatch: {relative}")
            expected_rank = hashlib.sha256(f"{seed}|{relative}".encode()).hexdigest()
            if record["rank_sha256"] != expected_rank:
                raise ValueError(f"image split-ranking hash mismatch: {relative}")
            split_hasher.update(f"{label}|{relative}|{pixel_sha}|{role}\n".encode())
            image_index[relative] = offset
            offset += 1

    if offset != 50_000 or len(images) != 50_000 or len(labels) != 50_000:
        raise ValueError("CIFAR-100 cached training split size mismatch")
    if split_hasher.hexdigest() != dataset_spec["all_train_images_split_and_pixel_hash_sha256"]:
        raise ValueError("all-image split/pixel aggregate hash mismatch")

    confirmation_indices = [image_index[row["image_id"]] for row in reserved_rows]
    confirmation_set = set(confirmation_indices)
    training_indices = [index for index in range(50_000) if index not in confirmation_set]
    train_tensor = torch.tensor(training_indices, dtype=torch.long)
    confirmation_tensor = torch.tensor(confirmation_indices, dtype=torch.long)
    if len(train_tensor) != 48_000 or len(confirmation_tensor) != 2_000:
        raise ValueError("verified Phase-5 split has unexpected image counts")
    if not torch.equal(torch.bincount(labels[train_tensor], minlength=100), torch.full((100,), 480)):
        raise ValueError("Phase-5 training complement is not 480 images per class")
    if not torch.equal(torch.bincount(labels[confirmation_tensor], minlength=100), torch.full((100,), 20)):
        raise ValueError("Phase-5 reserved subset is not 20 images per class")
    return {
        "dataset": bundle,
        "manifest": manifest,
        "training_indices": train_tensor,
        "confirmation_indices": confirmation_tensor,
        "training_image_ids": [row["image_id"] for row in training_rows],
        "confirmation_image_ids": [row["image_id"] for row in reserved_rows],
    }


def moments(images: torch.Tensor, chunk_size: int = 2_000) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel population moments over training-complement images only."""
    total = torch.zeros(3, dtype=torch.float64)
    total_sq = torch.zeros(3, dtype=torch.float64)
    count = 0
    for batch in images.split(chunk_size):
        pixels = batch.double().div(255.0)
        total += pixels.sum((0, 2, 3))
        total_sq += (pixels * pixels).sum((0, 2, 3))
        count += batch.shape[0] * batch.shape[2] * batch.shape[3]
    mean = total / count
    std = (total_sq / count - mean.square()).clamp_min(0).sqrt()
    return mean.float().view(1, 3, 1, 1), std.float().view(1, 3, 1, 1)
