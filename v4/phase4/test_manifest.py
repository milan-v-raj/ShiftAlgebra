"""Standard-library invariants for the prospective Phase-4 manifest."""
import unittest

from v4.phase4.manifest import (
    PAIR_GROUPS,
    PRIMITIVES,
    calibration_words,
    model_records,
    payload,
    prior_target_groups,
    random_pair_designs,
    reverse_group,
    target_words,
)


class Phase4ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = payload()

    def test_roster_counts_and_fresh_seeds(self):
        records = model_records()
        self.assertEqual(len(records), 72)
        for split in ("development", "confirmation"):
            subset = [record for record in records if record["bank_split"] == split]
            self.assertEqual(len(subset), 36)
            self.assertEqual(len({record["lineage_id"] for record in subset}), 18)
            self.assertEqual(len({record["seed"] for record in subset}), 18)
        self.assertTrue(
            {record["seed"] for record in records if record["bank_split"] == "development"}.isdisjoint(
                record["seed"] for record in records if record["bank_split"] == "confirmation"
            )
        )

    def test_calibration_budget_is_exact(self):
        self.assertEqual(len(PRIMITIVES), 6)
        self.assertEqual(len(PAIR_GROUPS), 15)
        self.assertEqual(len(calibration_words()), 37)
        self.assertEqual(self.manifest["counts"]["all_directed_pair_measurements"], 30)
        self.assertEqual(self.manifest["counts"]["five_group_directed_pair_measurements"], 10)

    def test_fresh_target_words_are_disjoint_and_reversal_complete(self):
        targets = target_words()
        self.assertEqual(len(targets["development"]), 60)
        self.assertEqual(len(targets["confirmation"]), 60)
        self.assertTrue(set(targets["development"]).isdisjoint(targets["confirmation"]))
        prior = prior_target_groups()
        for split, words in targets.items():
            groups = [reverse_group(word) for word in words]
            self.assertEqual(len(set(groups)), 30)
            self.assertTrue(set(groups).isdisjoint(prior))
            self.assertEqual({len(word) for word in words}, {4, 5, 6})
            self.assertTrue(all(set(word).issubset(PRIMITIVES) for word in words))
            for group in set(groups):
                pair = [word for word in words if reverse_group(word) == group]
                self.assertEqual(len(pair), 2)
                self.assertEqual(pair[0], tuple(reversed(pair[1])))

    def test_image_slices_are_disjoint_and_outside_recorded_prior_slices(self):
        partitions = self.manifest["image_partitions"]
        self.assertEqual(partitions["development"], {"per_class": 10, "offset": 60})
        self.assertEqual(partitions["confirmation"], {"per_class": 10, "offset": 70})
        dev = set(range(60, 70))
        confirm = set(range(70, 80))
        prior = set(range(0, 60)) | set(range(80, 100))
        self.assertTrue(dev.isdisjoint(confirm))
        self.assertTrue(dev.isdisjoint(prior))
        self.assertTrue(confirm.isdisjoint(prior))

    def test_random_pair_designs_are_frozen_unique_sets(self):
        designs = random_pair_designs()
        self.assertEqual(len(designs), 20)
        self.assertEqual(len({tuple(x) for x in designs}), 20)
        all_groups = {"|".join(pair) for pair in PAIR_GROUPS}
        for design in designs:
            self.assertEqual(len(design), 5)
            self.assertEqual(len(set(design)), 5)
            self.assertTrue(set(design).issubset(all_groups))

    def test_method_and_phase3_scope_are_explicit(self):
        self.assertEqual(
            self.manifest["status"],
            "PROSPECTIVE_PAIR_BUDGET_PROTOCOL_FROZEN_CONFIRMATION_OUTCOMES_UNOPENED",
        )
        self.assertIn("not official", self.manifest["scope"])
        self.assertIn("forbidden", self.manifest["information_boundary"]["confirmation_method_fit"].lower())
        self.assertIn("not an apples-to-apples", self.manifest["literature_baselines"]["target_unlabeled"])


if __name__ == "__main__":
    unittest.main()
