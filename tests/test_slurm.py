import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SlurmScriptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.project = self.base / "project with spaces"
        shutil.copytree(ROOT / "slurm", self.project / "slurm")
        shutil.copytree(ROOT / "scripts", self.project / "scripts")
        self.config_dir = self.project / "configs with spaces"
        self.config_dir.mkdir()
        self.config = self.config_dir / "experiment's config.yaml"
        self.config.write_text("training:\n  n_steps: 2\ndata:\n  d: 5\n  masking_strategy: random\nteacher:\n  init: standard_gaussian\n  r_star: 2\n  beta_star: 1.0\n")
        self.capture = self.base / "calls.jsonl"
        self.fake = self.base / "python"
        self.fake.write_text(
            f"#!{sys.executable}\n"
            "import json, os, subprocess, sys\n"
            "if sys.argv[1:2] == ['-']:\n"
            "    raise SystemExit(subprocess.call([sys.executable, *sys.argv[1:]]))\n"
            "with open(os.environ['CAPTURE_PATH'], 'a') as out:\n"
            "    out.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        )
        self.fake.chmod(0o755)
        self.env = {key: value for key, value in os.environ.items() if not key.startswith("SLURM_")}
        self.env.update(
            PROJECT_DIR=str(self.project), PYTHON=str(self.fake), VENV_DIR=str(self.base / "unused"),
            CLUSTER_MODULES="", CAPTURE_PATH=str(self.capture), SEED="17", NTRAIN_CSV="12,24",
            SAVE_ROOT="results/custom", SLURM_ARRAY_TASK_ID="1",
        )

    def calls(self):
        return [json.loads(line) for line in self.capture.read_text().splitlines()]

    def run_script(self, name, *args):
        return subprocess.run(
            ["bash", str(self.project / "slurm" / name), *map(str, args)],
            cwd=self.base, env=self.env, capture_output=True, text=True,
        )

    def test_worker_scripts_resolve_paths_and_array_values(self):
        for name in ("sweep_linear_samples.sh", "sweep_quadratic_samples.sh", "sweep_regularization.sh"):
            with self.subTest(name=name):
                result = self.run_script(name, self.config)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = self.calls()[-1]
                self.assertEqual(args[:2], ["-u", "scripts/run_teacher_attention_experiment.py"])
                for option, value in (("--config", str(self.config)), ("--n-train", "24"), ("--seed", "17"), ("--save-root", "results/custom")):
                    self.assertEqual(args[args.index(option) + 1], value)

    def test_default_output_path_uses_configured_teacher_rank(self):
        del self.env["SAVE_ROOT"]
        for name, marker in (("sweep_quadratic_samples.sh", "kappa_star_0p4"), ("sweep_regularization.sh", "lambda-scaling-test-kappa0p4")):
            with self.subTest(name=name):
                result = self.run_script(name, self.config)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = self.calls()[-1]
                self.assertIn(marker, args[args.index("--save-root") + 1])

    def test_worker_rejects_negative_array_index(self):
        self.env["SLURM_ARRAY_TASK_ID"] = "-1"
        result = self.run_script("sweep_quadratic_samples.sh", self.config)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.capture.exists())

    def test_schedulers_submit_existing_workers(self):
        binary_dir = self.base / "bin"
        binary_dir.mkdir()
        shutil.copy(self.fake, binary_dir / "sbatch")
        self.env["PATH"] = str(binary_dir) + os.pathsep + self.env["PATH"]
        for name, worker in (("submit_sample_size_sweeps.sh", "sweep_quadratic_samples.sh"), ("submit_regularization_sweeps.sh", "sweep_regularization.sh")):
            with self.subTest(name=name):
                result = self.run_script(name, self.config_dir)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = self.calls()[-1]
                self.assertEqual(args, [f"--chdir={self.project}", f"slurm/{worker}", str(self.config)])
                self.assertTrue((self.project / args[1]).is_file())

    def test_scheduler_searches_one_folder_and_filters_basenames(self):
        child = self.config_dir / "child folder"
        child.mkdir()
        shutil.copy(self.config, child / "experiment child.yaml")
        shutil.copy(self.config, child / "ignored.yaml")
        deep = child / "too deep"
        deep.mkdir()
        shutil.copy(self.config, deep / "experiment deep.yaml")
        binary_dir = self.base / "bin"
        binary_dir.mkdir()
        shutil.copy(self.fake, binary_dir / "sbatch")
        self.env["PATH"] = str(binary_dir) + os.pathsep + self.env["PATH"]
        result = self.run_script("submit_sample_size_sweeps.sh", self.config_dir, "experiment*.yaml")
        self.assertEqual(result.returncode, 0, result.stderr)
        selected = {Path(args[-1]).name for args in self.calls()}
        self.assertEqual(selected, {self.config.name, "experiment child.yaml"})

    def test_default_scheduler_selections_preserve_original_grids(self):
        shutil.copytree(ROOT / "configs/teacher_attention", self.project / "configs/teacher_attention")
        binary_dir = self.base / "bin"
        binary_dir.mkdir()
        shutil.copy(self.fake, binary_dir / "sbatch")
        self.env["PATH"] = str(binary_dir) + os.pathsep + self.env["PATH"]
        for name, expected_count in (("submit_sample_size_sweeps.sh", 10), ("submit_regularization_sweeps.sh", 4)):
            with self.subTest(name=name):
                before = len(self.calls()) if self.capture.exists() else 0
                result = self.run_script(name)
                self.assertEqual(result.returncode, 0, result.stderr)
                calls = self.calls()[before:]
                self.assertEqual(len(calls), expected_count)
                self.assertTrue(all((self.project / args[-1]).is_file() for args in calls))

    def test_analysis_uses_existing_analysis_entrypoints(self):
        result = self.run_script("analyze_sweeps.sh", self.base / "sweeps with spaces")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 5)
        for args in calls:
            self.assertIn(str(self.base / "sweeps with spaces"), args)
            script = args[1] if args[0] == "-u" else args[0]
            self.assertTrue((self.project / script).is_file(), script)

    def test_analysis_accepts_an_empty_arbitrary_root(self):
        sweeps = self.base / "empty arbitrary root"
        sweeps.mkdir()
        self.env["PYTHON"] = sys.executable
        result = subprocess.run(
            ["bash", str(ROOT / "slurm/analyze_sweeps.sh"), str(sweeps), str(self.base / "analysis")],
            cwd=self.base, env={**self.env, "PROJECT_DIR": str(ROOT)}, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("No sweep directories found.", result.stdout)
