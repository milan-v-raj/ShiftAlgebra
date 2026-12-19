from __future__ import annotations

import gc
import unittest

import torch

from v4.phase5.models import FAMILIES, make_model, parameter_count


class Phase5ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_models_emit_finite_100_class_logits_and_channels_last_equivalence(self):
        generator = torch.Generator().manual_seed(5_300)
        x = torch.randn(2, 3, 32, 32, generator=generator)
        for family in FAMILIES:
            with self.subTest(family=family):
                model = make_model(family, classes=100).eval()
                with torch.inference_mode():
                    logits = model(x)
                    features = model.forward_features(x)
                self.assertEqual(tuple(logits.shape), (2, 100))
                self.assertEqual(features.ndim, 2)
                self.assertEqual(features.shape[1], model.head.in_features)
                self.assertTrue(torch.isfinite(logits).all())
                self.assertTrue(torch.isfinite(features).all())
                self.assertGreater(parameter_count(model), 1_000_000)
                model.to(memory_format=torch.channels_last)
                x_cl = x.contiguous(memory_format=torch.channels_last)
                with torch.inference_mode():
                    logits_cl = model(x_cl)
                    features_cl = model.forward_features(x_cl)
                torch.testing.assert_close(logits_cl, logits, rtol=1e-3, atol=1e-4)
                torch.testing.assert_close(features_cl, features, rtol=1e-3, atol=1e-4)
                del model, logits, features, logits_cl, features_cl
                gc.collect()

    def test_unknown_family_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "unknown Phase-5 architecture"):
            make_model("unregistered_family")


if __name__ == "__main__":
    unittest.main()
