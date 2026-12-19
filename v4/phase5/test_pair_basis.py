from __future__ import annotations

import unittest

import numpy as np

from v4.phase4 import METRICS
from v4.phase4.manifest import PRIMITIVES, all_groups
from v4.phase4.method import components
from v4.phase5.pair_basis import pair_basis_vector


class PairBasisTests(unittest.TestCase):
    def setUp(self):
        self.model_id = "synthetic-model"
        behavior = {"Identity": {metric: 0.50 for metric in METRICS}}
        for i, primitive in enumerate(PRIMITIVES):
            behavior[primitive] = {metric: 0.30 + i * 0.02 for metric in METRICS}
        for i, left in enumerate(PRIMITIVES):
            for j, right in enumerate(PRIMITIVES):
                if left != right:
                    # Make directionality nonzero and deterministic.
                    value = 0.20 + 0.01 * i + 0.003 * j
                    behavior[f"{left}>{right}"] = {metric: value for metric in METRICS}
        self.behavior = {self.model_id: behavior}

    def _row(self, word: tuple[str, ...], metric: str = "accuracy"):
        truth = {
            "model_id": self.model_id,
            "word": ">".join(word),
            "family": "new_phase5_family",
            "recipe": "erm_flip",
            "parameter_count": 2_000_000,
            "epoch": 20,
        }
        component = components(self.behavior[self.model_id], truth, metric, all_groups(), 0.5)
        return {
            **truth,
            "components": {metric: component},
        }

    def test_reversal_flips_order_aligned_residuals_not_symmetric_terms(self):
        forward = self._row(PRIMITIVES[:4])
        backward = self._row(tuple(reversed(PRIMITIVES[:4])))
        x_forward = np.asarray(pair_basis_vector(forward, self.behavior, "accuracy", 0.5))
        x_backward = np.asarray(pair_basis_vector(backward, self.behavior, "accuracy", 0.5))
        self.assertEqual(x_forward.shape, (51,))
        self.assertEqual(x_backward.shape, (51,))
        # The 19 g0 covariates and two component features are order-invariant.
        np.testing.assert_allclose(x_forward[:21], x_backward[:21])
        # Next are 15 symmetric pair residuals, followed by 15 directed terms.
        np.testing.assert_allclose(x_forward[21:36], x_backward[21:36])
        np.testing.assert_allclose(x_forward[36:51], -x_backward[36:51])

    def test_absent_pair_groups_are_zero(self):
        word = (PRIMITIVES[0], PRIMITIVES[1], PRIMITIVES[2], PRIMITIVES[3])
        row = self._row(word)
        vector = np.asarray(pair_basis_vector(row, self.behavior, "accuracy", 1.0))
        present = {"|".join(sorted((a, b))) for i, a in enumerate(word) for b in word[i + 1:]}
        absent_indices = [i for i, group in enumerate(all_groups()) if group not in present]
        self.assertEqual(len(absent_indices), 9)
        for index in absent_indices:
            self.assertEqual(vector[21 + index], 0.0)
            self.assertEqual(vector[36 + index], 0.0)


if __name__ == "__main__":
    unittest.main()
