from __future__ import annotations

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from v4.phase4 import METRICS
from v4.phase4.manifest import PRIMITIVES
from v4.phase5.analyze import hierarchical_bootstrap_delta
from v4.phase5.evaluate_bank import calibration_conditions, target_conditions
from v4.phase5.forecast import make_forecast_features
from v4.phase5.integrity import source_hashes
from v4.phase5.pair_basis import pair_basis_matrix

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "v4/phase5/PHASE5_MANIFEST.json"


def read_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


class Phase5PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_manifest_records_complete_balanced_image_partition(self):
        manifest = read_manifest()
        dataset = manifest["dataset"]
        reserved = dataset["reserved_image_ids"]
        training = dataset["model_training_image_records"]
        reserved_ids = {row["image_id"] for row in reserved}
        training_ids = {row["image_id"] for row in training}
        self.assertEqual(len(reserved_ids), 2_000)
        self.assertEqual(len(training_ids), 48_000)
        self.assertFalse(reserved_ids & training_ids)
        self.assertEqual(Counter(row["label"] for row in reserved), {label: 20 for label in range(100)})
        self.assertEqual(Counter(row["label"] for row in training), {label: 480 for label in range(100)})
        self.assertTrue(all(len(row["pixel_sha256"]) == 64 for row in (*reserved, *training)))
        self.assertEqual(
            hashlib.sha256("\n".join(row["image_id"] for row in reserved).encode()).hexdigest(),
            dataset["reserved_image_ids_sha256"],
        )
        self.assertEqual(
            hashlib.sha256("\n".join(row["image_id"] for row in training).encode()).hexdigest(),
            dataset["training_image_ids_sha256"],
        )

    def test_frozen_source_roster_and_cpu_evidence_are_hash_bound(self):
        manifest = read_manifest()
        self.assertEqual(manifest["source_files"], source_hashes())
        pilot = json.loads((ROOT / "v4/phase5/results/TRAIN_ONLY_CPU_PILOTS.json").read_text())
        self.assertEqual(pilot["status"], "TRAINING_ONLY_RESOURCE_PILOTS_RECORDED_FROM_PRIOR_PHASE5_RUNS")
        self.assertEqual(len(pilot["families"]), 6)
        self.assertFalse(any(row.get("reserved_behavior_accessed", False) for row in pilot["families"]))
        self.assertEqual(manifest["training"]["projected_model_step_seconds"], 234_496)

    def test_condition_rosters_and_target_exclusion(self):
        manifest = read_manifest()
        calibration = calibration_conditions(manifest)
        targets = target_conditions(manifest)
        self.assertEqual(len(calibration), 37)
        self.assertEqual(len(targets), 60)
        self.assertEqual(calibration[0]["word_string"], "Identity")
        self.assertEqual(targets[0]["condition_index"], 37)
        target_groups = {row["reverse_group"] for row in targets}
        self.assertEqual(len(target_groups), 30)
        self.assertFalse(target_groups & set(manifest["prior_target_reversal_groups_excluded"]))
        for length in (4, 5, 6):
            words = [row for row in targets if row["length"] == length]
            self.assertEqual(len(words), 20)
            self.assertEqual(len({row["reverse_group"] for row in words}), 10)

    def test_synthetic_calibration_to_all_target_features(self):
        manifest = read_manifest()
        roster = manifest["training"]["model_roster"][:1]
        record = roster[0]
        values = {"Identity": {metric: 0.25 for metric in METRICS}}
        for index, primitive in enumerate(PRIMITIVES):
            values[primitive] = {metric: 0.2 + index * 0.01 for metric in METRICS}
        for i, left in enumerate(PRIMITIVES):
            for j, right in enumerate(PRIMITIVES):
                if left != right:
                    values[f"{left}>{right}"] = {
                        metric: 0.15 + i * 0.001 + j * 0.002 for metric in METRICS
                    }
        behavior = {record["model_id"]: values}
        targets = manifest["target_word_records"]
        q = {metric: 0.5 for metric in METRICS}
        rows = make_forecast_features(behavior, roster, targets, q)
        self.assertEqual(len(rows), 60)
        for metric in METRICS:
            matrix = pair_basis_matrix(rows, behavior, metric, q[metric])
            self.assertEqual(matrix.shape, (60, 51))
            self.assertTrue(np.isfinite(matrix).all())

    def test_hierarchical_interval_is_paired_and_deterministic_for_constant_delta(self):
        rows, deltas = [], []
        for family_index in range(6):
            family = f"family-{family_index}"
            for lineage_index in range(2):
                for group_index in range(30):
                    rows.append({
                        "family": family,
                        "lineage_id": f"{family}-{lineage_index}",
                        "reverse_group": f"group-{group_index}",
                    })
                    deltas.append(-0.125)
        result = hierarchical_bootstrap_delta(rows, deltas)
        self.assertAlmostEqual(result["point"], -0.125)
        self.assertEqual(result["ci95"], [-0.125, -0.125])
        self.assertEqual(result["draws"], 10_000)
        self.assertIn("paired architecture-family", result["hierarchy"])


if __name__ == "__main__":
    unittest.main()
