import copy
import unittest

from src.utils.config import apply_overrides


class ConfigOverrideTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "experiment": {"seed": 0, "save_root": "results", "run_name": None},
            "training": {"n_train": 25, "alpha": None},
        }

    def test_alpha_replaces_configured_sample_count(self):
        original = copy.deepcopy(self.config)
        updated = apply_overrides(self.config, alpha=2.0)
        self.assertIsNone(updated["training"]["n_train"])
        self.assertEqual(updated["training"]["alpha"], 2.0)
        self.assertEqual(self.config, original)

    def test_explicit_sample_count_takes_precedence(self):
        updated = apply_overrides(self.config, alpha=2.0, n_train=50)
        self.assertEqual(updated["training"]["n_train"], 50)

    def test_other_overrides_preserve_sample_count(self):
        updated = apply_overrides(self.config, seed=42, save_root="other", run_name="test")
        self.assertEqual(updated["training"]["n_train"], 25)
        self.assertEqual(updated["experiment"], {"seed": 42, "save_root": "other", "run_name": "test"})
