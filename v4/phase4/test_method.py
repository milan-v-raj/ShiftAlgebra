"""Unit tests for pair-budget input filtering and source-only baseline plumbing."""
import unittest

import numpy as np

from v4.phase4.method import (
    apply,
    components,
    filter_pair_groups,
    fit,
    pair_group,
)


class Phase4MethodTests(unittest.TestCase):
    def _model_rows(self):
        primitives = (
            "Brightness", "GaussianNoise", "JPEGCompression", "MotionBlur", "Pixelate", "ShotNoise"
        )
        rows = {"Identity": {"accuracy": 0.5, "margin": 0.2, "feature_drift": 0.0,
                              "ece": 0.2, "balanced_accuracy": 0.5, "mean_confidence": 0.6}}
        for index, primitive in enumerate(primitives):
            rows[primitive] = {
                "accuracy": 0.5 - 0.01 * (index + 1),
                "margin": 0.2 - 0.01 * (index + 1),
                "feature_drift": 0.1 * (index + 1),
                "ece": 0.2 + 0.01 * (index + 1),
                "balanced_accuracy": 0.5 - 0.01 * (index + 1),
                "mean_confidence": 0.6 - 0.01 * (index + 1),
                "word_role": "calibration",
            }
        for left, right in (("Brightness", "GaussianNoise"), ("GaussianNoise", "Brightness")):
            rows[f"{left}>{right}"] = {
                "accuracy": 0.4, "margin": 0.1, "feature_drift": 0.3,
                "ece": 0.25, "balanced_accuracy": 0.4, "mean_confidence": 0.5,
                "word_role": "calibration",
            }
        rows["Brightness>GaussianNoise>JPEGCompression>MotionBlur"] = {
            "word": "Brightness>GaussianNoise>JPEGCompression>MotionBlur",
            "word_role": "development",
            "parameter_count": 1000,
            "epoch": 1,
            "family": "residual_holdout",
            "recipe": "erm_flip",
            "accuracy": 0.2,
            "margin": 0.1,
            "feature_drift": 0.4,
            "ece": 0.3,
            "balanced_accuracy": 0.2,
            "mean_confidence": 0.3,
        }
        return rows

    def test_filter_excludes_unselected_pair_inputs(self):
        behavior = {"model-a": self._model_rows()}
        filtered = filter_pair_groups(behavior, [pair_group("Brightness", "GaussianNoise")])
        pairs = {
            word for word, row in filtered["model-a"].items()
            if row.get("word_role") == "calibration" and len(word.split(">")) == 2
        }
        self.assertEqual(pairs, {"Brightness>GaussianNoise", "GaussianNoise>Brightness"})

    def test_components_need_only_selected_pair_directions(self):
        rows = self._model_rows()
        truth = rows["Brightness>GaussianNoise>JPEGCompression>MotionBlur"]
        # All non-selected pair rows are absent; the selected group is enough.
        component = components(
            rows, truth, "accuracy", [pair_group("Brightness", "GaussianNoise")], q=1.0
        )
        self.assertIn("symmetric_formula", component)
        self.assertTrue(np.isfinite(component["symmetric_formula"]))

    def test_component_fails_closed_if_selected_direction_missing(self):
        rows = self._model_rows()
        truth = rows["Brightness>GaussianNoise>JPEGCompression>MotionBlur"]
        del rows["GaussianNoise>Brightness"]
        with self.assertRaises(KeyError):
            components(rows, truth, "accuracy", [pair_group("Brightness", "GaussianNoise")], q=1.0)

    def test_ridge_fit_and_apply(self):
        rows = []
        for index in range(20):
            value = index / 20
            rows.append({
                "features": {
                    "g0": {"accuracy": [value, 1.0]},
                    "symmetric": {"accuracy": [value, value, 1.0]},
                },
                "target": {"accuracy": 0.1 + 0.7 * value},
            })
        model = fit(rows, "accuracy", "symmetric")
        probe = {"features": {"symmetric": {"accuracy": [0.5, 0.5, 1.0]}}}
        self.assertAlmostEqual(apply(probe, model), 0.45, delta=0.08)


if __name__ == "__main__":
    unittest.main()
