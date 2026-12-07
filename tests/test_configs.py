import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

from scripts.generate_teacher_attention_config_grid import build_config_name


ROOT = Path(__file__).resolve().parents[1]


class ConfigCatalogTests(unittest.TestCase):
    def test_configs_are_unique_and_readable(self):
        paths = [*ROOT.joinpath("configs").rglob("*.yaml"), *ROOT.joinpath("archive/fixed_covariance/configs").glob("*.yaml")]
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
        self.assertEqual(len(hashes), len(set(hashes)))
        for path in paths:
            with self.subTest(path=path):
                self.assertLessEqual(len(path.name), 100)
                self.assertIsInstance(yaml.safe_load(path.read_text()), dict)

    def test_teacher_filenames_match_generator_convention(self):
        for path in ROOT.joinpath("configs/teacher_attention").rglob("*.yaml"):
            if path.name == "default.yaml":
                continue
            config = yaml.safe_load(path.read_text())
            self.assertEqual(path.parent.name, config["data"]["masking_strategy"])
            data, teacher, model, training = [config[key] for key in ("data", "teacher", "model", "training")]
            name = build_config_name(
                masking_strategy=data["masking_strategy"], masks_per_sample=data.get("masks_per_sample", 1),
                teacher_init=teacher["init"], sigma_star=teacher["sigma_star"], r_star=teacher["r_star"],
                r=model["r"], beta_star=teacher["beta_star"], beta=model["beta"], d=data["d"], T=data["T"],
                lambda_reg=training["lambda_reg"], learning_rate=training["learning_rate"], n_steps=training["n_steps"],
                pca_n_components=config["evaluation"].get("pca_n_components"),
            )
            self.assertEqual(path.stem, name)

    def test_generator_import_has_no_filesystem_side_effects(self):
        with tempfile.TemporaryDirectory() as temp:
            script = ROOT / "scripts/generate_teacher_attention_config_grid.py"
            subprocess.run(
                [sys.executable, "-c", "import runpy, sys; runpy.run_path(sys.argv[1])", str(script)],
                cwd=temp, check=True, capture_output=True, text=True,
            )
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_generated_grid_matches_preserved_config_contents(self):
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/generate_teacher_attention_config_grid.py"), "--output-dir", temp],
                cwd=temp, check=True, capture_output=True, text=True,
            )
            paths = list(Path(temp).rglob("*.yaml"))
            self.assertEqual(len(paths), 10)
            for path in paths:
                preserved = ROOT / "configs/teacher_attention" / path.relative_to(temp)
                self.assertEqual(yaml.safe_load(path.read_text()), yaml.safe_load(preserved.read_text()))
