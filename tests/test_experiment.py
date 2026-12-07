import contextlib
import copy
import csv
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from scripts.run_teacher_attention_experiment import run_experiment
from src.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "configs/examples/cpu_smoke.yaml"


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def config(self):
        config = load_config(EXAMPLE)
        config["training"]["n_steps"] = 2
        return config

    def run_small(self, config):
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            return run_experiment(copy.deepcopy(config))

    def test_all_masking_schemes_count_distinct_samples_and_loss_terms(self):
        for strategy, k, multiplier in (
            ("random", 1, 1), ("last", 1, 1), ("all", 1, 3),
            ("k_random", 2, 2), ("multi_random", 2, 2),
        ):
            with self.subTest(strategy=strategy):
                config = self.config()
                config["data"].update(masking_strategy=strategy, masks_per_sample=k)
                result = self.run_small(config)
                metrics = result["metrics"]
                self.assertEqual(metrics["n_train"], 16)
                self.assertEqual(metrics["n_train_loss_terms"], 16 * multiplier)
                self.assertEqual(metrics["n_population_loss_terms"], 24 * multiplier)
                for name in ("train_loss", "population_risk", "cosine_S_S_star"):
                    self.assertTrue(math.isfinite(metrics[name]), (strategy, name))

    def test_master_seed_reproduces_teacher_and_learned_weights(self):
        config = self.config()
        first = self.run_small(config)
        second = self.run_small(config)
        for name in ("W", "S", "W_star", "S_star"):
            np.testing.assert_array_equal(first[name], second[name])
        config["experiment"]["master_seed"] += 1
        third = self.run_small(config)
        self.assertFalse(np.array_equal(first["W_star"], third["W_star"]))

    def test_pca_metric_records_fitted_rank(self):
        config = self.config()
        config["training"]["n_train"] = 4
        config["evaluation"]["pca_n_components"] = 100
        result = self.run_small(config)
        self.assertEqual(result["metrics"]["pca_n_components"], 3)

    def test_cli_saves_artifacts_and_aggregates_from_outside_repository(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sweep = root / "sweep"
            env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(root / "mpl"),
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            commands = [
                [sys.executable, str(ROOT / "scripts/run_teacher_attention_experiment.py"),
                 "--config", str(EXAMPLE), "--alpha", "0.5", "--seed", "13",
                 "--save-root", str(sweep), "--run-name", "smoke"],
                [sys.executable, str(ROOT / "scripts/aggregate_teacher_attention_sweep.py"),
                 "--sweep-dir", str(sweep)],
            ]
            for command in commands:
                completed = subprocess.run(command, cwd=root, env=env, capture_output=True,
                                           text=True, timeout=180)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

            run = sweep / "smoke"
            metrics = json.loads(next(run.glob("metrics__*.json")).read_text())
            history = json.loads(next(run.glob("history__*.json")).read_text())
            config = json.loads(next(run.glob("config__*.json")).read_text())
            self.assertEqual(metrics["n_train"], 32)
            self.assertEqual(config["experiment"]["teacher_seed"], 13)
            self.assertEqual(len(history["train_loss"]), 10)
            self.assertEqual(history["steps"], [1, 5, 10])
            self.assertAlmostEqual(history["train_loss"][-1], metrics["train_loss"])
            W = np.load(next(run.glob("W__*.npy")), allow_pickle=False)
            S = np.load(next(run.glob("S__*.npy")), allow_pickle=False)
            np.testing.assert_allclose(S, W @ W.T / math.sqrt(8 * 4))
            self.assertTrue(list(run.glob("model_state__*.pt")))
            images = list(run.glob("*.png"))
            self.assertGreaterEqual(len(images), 10)
            for path in images:
                self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            with (sweep / "summary.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(int(rows[0]["n_train"]), 32)
            self.assertTrue((sweep / "sweep_config.json").is_file())


if __name__ == "__main__":
    unittest.main()
