#!/usr/bin/env python3
"""Acquire Phase-3C inputs from explicit sources, with provenance records.

The CIFAR-10-C endpoint is the official Zenodo URL used in the feasibility
report. Model weights are downloaded only from a user-reviewed manifest whose
every entry has a SHA-256 digest. No model bank is preselected in this package.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

CIFAR10C_URL = "https://zenodo.org/record/2535967/files/CIFAR-10-C.tar"
CHUNK_SIZE = 1024 * 1024
USER_AGENT = "ShiftAlgebra-asset-fetcher/1.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_https(url: str, destination: Path, expected_sha256: str | None = None) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Only explicit HTTPS URLs are accepted: {url!r}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        existing_hash = sha256_file(destination)
        if expected_sha256 and existing_hash.lower() != expected_sha256.lower():
            raise ValueError(f"Existing file hash mismatch: {destination}")
        if expected_sha256:
            print(f"Verified existing file: {destination}")
        else:
            print(f"Using existing file (computed SHA-256 only): {destination}")
        return existing_hash

    partial = destination.with_name(destination.name + ".part")
    request = Request(url, headers={"User-Agent": USER_AGENT})
    print(f"Downloading {url}\n       -> {destination}")
    try:
        with urlopen(request, timeout=90) as response, partial.open("wb") as out:
            total_header = response.headers.get("Content-Length")
            total = int(total_header) if total_header and total_header.isdigit() else None
            received = 0
            next_report = 0
            digest = hashlib.sha256()
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                now = time.monotonic()
                if now >= next_report:
                    if total:
                        print(f"  {received / (1024**2):.0f} / {total / (1024**2):.0f} MiB")
                    else:
                        print(f"  {received / (1024**2):.0f} MiB received")
                    next_report = now + 10
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Download failed: {exc}. Check network access to the official host; "
            "do not silently substitute an unverified mirror."
        ) from exc

    actual = digest.hexdigest()
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        partial.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {destination.name}: expected {expected_sha256}, got {actual}"
        )
    partial.replace(destination)
    print(f"Downloaded {destination.name}; SHA-256 {actual}")
    return actual


def safe_extract_tar(archive: Path, destination: Path) -> Path:
    """Extract without accepting traversal paths, links, or special files."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive, mode="r:*") as tar:
        members = tar.getmembers()
        for member in members:
            name = PurePosixPath(member.name.replace("\\", "/"))
            if name.is_absolute() or ".." in name.parts or (name.parts and ":" in name.parts[0]):
                raise ValueError(f"Unsafe archive path: {member.name!r}")
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported archive entry: {member.name!r}")
            output = (root / Path(*name.parts)).resolve()
            try:
                output.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Archive path escapes extraction folder: {member.name!r}") from exc
        tar.extractall(destination, members=members)

    labels = list(destination.rglob("labels.npy"))
    if len(labels) != 1:
        raise RuntimeError(
            "Extraction completed, but expected exactly one labels.npy in CIFAR-10-C; "
            f"found {len(labels)}. Inspect the archive before using it."
        )
    data_root = labels[0].parent
    corruption_arrays = [p for p in data_root.glob("*.npy") if p.name != "labels.npy"]
    if not corruption_arrays:
        raise RuntimeError("No corruption .npy arrays found next to labels.npy")
    return data_root


def download_dataset(data_dir: Path, expected_sha256: str | None) -> None:
    archive = data_dir / "CIFAR-10-C.tar"
    extracted_parent = data_dir / "CIFAR-10-C-extracted"
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_hash = download_https(CIFAR10C_URL, archive, expected_sha256)

    existing_labels = list(data_dir.rglob("labels.npy"))
    if existing_labels:
        print(f"Found extracted labels at {existing_labels[0]}; validating layout.")
        data_root = existing_labels[0].parent
        if not any(p for p in data_root.glob("*.npy") if p.name != "labels.npy"):
            raise RuntimeError("Existing CIFAR-10-C folder has labels but no corruption arrays")
    else:
        extracted_parent.mkdir(parents=True, exist_ok=True)
        data_root = safe_extract_tar(archive, extracted_parent)

    record = {
        "dataset": "CIFAR-10-C",
        "source_url": CIFAR10C_URL,
        "archive": str(archive.as_posix()),
        "archive_sha256": archive_hash,
        "sha256_status": (
            "matched caller-supplied expected SHA-256"
            if expected_sha256
            else "computed locally; no independent expected digest was supplied"
        ),
        "extracted_data_dir": str(data_root.as_posix()),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = data_dir / "cifar10c_download_manifest.json"
    manifest_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"CIFAR-10-C layout found at {data_root}")
    print(f"Provenance record: {manifest_path}")
    if not expected_sha256:
        print("NOTE: the recorded SHA-256 is not an independent authenticity check.")


def validate_model_record(record: dict, index: int) -> tuple[str, Path, str]:
    required = ("model_id", "url", "filename", "sha256", "source", "license", "architecture", "preprocessing", "class_mapping")
    missing = [key for key in required if not record.get(key)]
    if missing:
        raise ValueError(f"Model manifest entry {index} is missing required fields: {', '.join(missing)}")
    checksum = str(record["sha256"]).lower()
    if len(checksum) != 64 or any(ch not in "0123456789abcdef" for ch in checksum):
        raise ValueError(f"Model manifest entry {index} needs a 64-character SHA-256")
    relative = PurePosixPath(str(record["filename"]).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts or (relative.parts and ":" in relative.parts[0]):
        raise ValueError(f"Unsafe model filename in manifest entry {index}: {record['filename']!r}")
    return str(record["url"]), Path(*relative.parts), checksum


def download_models(manifest_path: Path, model_dir: Path) -> None:
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Model manifest not found: {manifest_path}. Copy model_manifest.template.json, "
            "then add only a fixed, source- and checksum-verified model bank."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("models")
    if not isinstance(records, list) or not records:
        raise ValueError(
            f"No models configured in {manifest_path}; no pretrained bank has been approved. "
            "Do not treat the template as a downloadable model bank."
        )

    downloaded = []
    for index, record in enumerate(records, start=1):
        url, relative_path, expected = validate_model_record(record, index)
        destination = model_dir / relative_path
        actual = download_https(url, destination, expected)
        downloaded.append({
            "model_id": record["model_id"],
            "source": record["source"],
            "license": record["license"],
            "architecture": record["architecture"],
            "preprocessing": record["preprocessing"],
            "class_mapping": record["class_mapping"],
            "path": str(destination.as_posix()),
            "sha256": actual,
        })
    record_path = model_dir / "download_manifest.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps({"models": downloaded}, indent=2) + "\n", encoding="utf-8")
    print(f"Downloaded and verified {len(downloaded)} checkpoint(s); record: {record_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="store_true", help="download/extract official CIFAR-10-C")
    parser.add_argument("--models", action="store_true", help="download model files listed in a verified manifest")
    parser.add_argument("--data-dir", type=Path, default=Path("data/external"))
    parser.add_argument("--model-dir", type=Path, default=Path("data/checkpoints"))
    parser.add_argument("--models-manifest", type=Path, default=Path("handoff/model_manifest.json"))
    parser.add_argument("--expected-cifar10c-sha256", help="optional authoritative archive SHA-256 to enforce")
    args = parser.parse_args()
    if not args.dataset and not args.models:
        parser.error("select at least one of --dataset or --models")

    try:
        if args.dataset:
            download_dataset(args.data_dir, args.expected_cifar10c_sha256)
        if args.models:
            download_models(args.models_manifest, args.model_dir)
    except (OSError, ValueError, RuntimeError, tarfile.TarError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
