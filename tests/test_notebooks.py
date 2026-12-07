"""Checks for notebook run identity and learned-spectrum selection."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd


NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def cell_source(notebook, starts_with):
    cells = json.loads((NOTEBOOKS / notebook).read_text())["cells"]
    return next(
        "".join(cell["source"])
        for cell in cells
        if "".join(cell["source"]).startswith(starts_with)
    )


class SpectraNotebookTests(unittest.TestCase):
    def setUp(self):
        import re

        self.namespace = {"Path": Path, "np": np, "re": re, "EIGEN_PATTERN": "eigenvalues*.npy"}
        exec(cell_source("plots_presentation.ipynb", "def extract_ntrain"), self.namespace)

    def test_teacher_spectrum_cannot_replace_missing_student_spectrum(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "ntrain_10_seed_1"
            run.mkdir()
            np.save(run / "eigenvalues_star__teacher.npy", [9.0, 1.0])
            spectra, _, missing = self.namespace["load_eigvals_by_ntrain"](Path(directory))
            self.assertEqual(spectra, {})
            self.assertEqual(missing, [run])
            np.save(run / "eigenvalues__student.npy", [2.0, 1.0])
            spectra, _, missing = self.namespace["load_eigvals_by_ntrain"](Path(directory))
            np.testing.assert_array_equal(spectra[10], [2.0, 1.0])
            self.assertEqual(missing, [])

    def test_repeated_sample_sizes_raise_instead_of_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            for seed in (1, 2):
                run = Path(directory) / f"ntrain_10_seed_{seed}"
                run.mkdir()
                np.save(run / "eigenvalues__student.npy", [seed, 1.0])
            with self.assertRaisesRegex(ValueError, "Repeated n_train=10"):
                self.namespace["load_eigvals_by_ntrain"](Path(directory))


class LambdaNotebookTests(unittest.TestCase):
    def merge(self, summary, configs):
        namespace = {"summary_df": pd.DataFrame(summary), "config_df": pd.DataFrame(configs)}
        exec(cell_source("best_lambda.ipynb", "config_merge ="), namespace)
        return namespace["aggregated"]

    def test_missing_teacher_rank_means_full_rank(self):
        namespace = {
            "pd": pd,
            "np": np,
            "config_df": pd.DataFrame({"data.d": [50], "teacher.r_star": [None]}),
        }
        exec(cell_source("best_lambda.ipynb", "standard_cols ="), namespace)
        self.assertEqual(namespace["config_df"]["r_star"].tolist(), [50])

    def test_mixed_masking_schemes_cannot_share_a_lambda_ranking(self):
        source = cell_source("best_lambda.ipynb", "fixed_columns =")
        checks = source.split("lambda_summary =", 1)[0]
        namespace = {"aggregated": pd.DataFrame({"masking_strategy": ["random", "all"]})}
        with self.assertRaisesRegex(ValueError, "Multiple values of masking_strategy"):
            exec(checks, namespace)

    def test_repeated_jobs_join_by_run_directory(self):
        summary = [
            {"summary_parent": f"/sweep/job_{job}", "run_name": "ntrain_10_seed_42", "n_train": 10, "seed": 42}
            for job in (1, 2)
        ]
        configs = [dict(row, lambda_reg=0.1, job_marker=index) for index, row in enumerate(summary)]
        merged = self.merge(summary, configs)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged["job_marker"].tolist(), [0, 1])

    def test_duplicate_run_export_is_rejected(self):
        row = {"summary_parent": "/sweep/job_1", "run_name": "ntrain_10_seed_42"}
        with self.assertRaisesRegex(ValueError, "Repeated run identity"):
            self.merge([row], [row, row])

    def test_missing_run_configuration_is_rejected(self):
        summary = [{"summary_parent": "/sweep/job_1", "run_name": "run_a"}]
        configs = [{"summary_parent": "/sweep/job_2", "run_name": "run_a"}]
        with self.assertRaisesRegex(ValueError, "no matching configuration"):
            self.merge(summary, configs)


if __name__ == "__main__":
    unittest.main()
