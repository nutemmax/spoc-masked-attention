import csv
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt

from scripts import correlate_recovery_and_risk as correlations
from scripts import analysis_utils
from scripts import plot_teacher_recovery as analysis
from scripts import plot_recovery_thresholds as loss_crossings
from scripts import plot_generalization as risk


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_sweep(self, name, lambda_reg=0.05, r_star=4, data_model="teacher_attention"):
        sweep_dir = self.root / name / "sweep"
        sweep_dir.mkdir(parents=True)
        config = {
            "data": {"data_model": data_model, "d": 4, "T": 3,
                     "masking_strategy": "maskrandom", "mask_value": 1.0},
            "model": {"r": 4, "beta": 1.0, "normalize_sqrt_d": True, "dtype": "float32"},
            "training": {"lambda_reg": lambda_reg, "learning_rate": 0.001, "n_steps": 5},
        }
        if data_model == "teacher_attention":
            config["teacher"] = {"r_star": r_star, "init": "scaled_gaussian",
                                 "sigma_star": 1.0, "beta_star": 1.0}
        (sweep_dir / "sweep_config.json").write_text(json.dumps({"base_config": config}))
        rows = [
            {"n_train": n, "n_train_loss_terms": n, "cosine_S_S_star": cosine,
             "random_baseline_cosine_S_S_star_mean": 0.5,
             "train_loss": 0.3, "population_risk": 0.4}
            for n, cosine in [(4, 0.3 + lambda_reg), (16, 0.7 + lambda_reg)]
        ]
        summary_path = sweep_dir / "summary.csv"
        with summary_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return summary_path

    def two_families(self):
        for name, strength in [("first", 0.05), ("second", 0.1)]:
            self.write_sweep(f"kappa_star_1/{name}", strength)
        return analysis.collect_rows(self.root, analysis.RISK_KEYS)

    def test_long_signature_filenames_preserve_identity(self):
        prefix = "same_experiment_" * 15
        first = analysis_utils.sanitize_filename(prefix + "lambda=0.05")
        second = analysis_utils.sanitize_filename(prefix + "lambda=0.1")
        self.assertNotEqual(first, second)
        self.assertLessEqual(len(first), 120)
        self.assertTrue(first.startswith("same_experiment_"))
        self.assertEqual(first, analysis_utils.sanitize_filename(prefix + "lambda=0.05"))

    def test_teacher_rank_default_matches_runner(self):
        for name, rank in [("null", None), ("symbolic", "d")]:
            path = self.write_sweep(name, r_star=rank)
            metadata = analysis_utils.infer_metadata(path, analysis_utils.read_csv_rows(path))
            self.assertEqual(metadata["r_star"], 4)
            self.assertEqual(metadata["kappa_star"], 1.0)

    def test_collectors_accept_metadata_without_rank_folder(self):
        self.write_sweep("arbitrary_name")
        collected = [analysis.collect_rows(self.root, analysis.RISK_KEYS),
                     risk.collect_rows(self.root), correlations.collect_rows(self.root)]
        self.assertEqual([len(rows) for rows in collected], [2, 2, 2])

    def test_fixed_covariance_is_not_treated_as_a_teacher(self):
        path = self.write_sweep("fixed_covariance", data_model="fixed_sigma")
        self.assertIsNone(analysis_utils.infer_metadata(path, analysis_utils.read_csv_rows(path)))

    def test_cosine_plot_destinations_are_distinct(self):
        rows = self.two_families()
        with patch.object(analysis, "plot_cosine_by_d_for_mask") as plot:
            analysis.run_cosine_by_d(rows, self.root / "plots", True)
        paths = [call.kwargs["output_dir"] for call in plot.call_args_list]
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(set(paths)), 2)

    def test_cosine_means_do_not_mix_configuration_families(self):
        rows = self.two_families()
        with patch.object(analysis, "plot_cosine_mean_for_mask") as plot:
            analysis.run_cosine_mean_by_kappa(rows, self.root / "plots", True)
        self.assertEqual(plot.call_count, 2)
        paths = []
        first_means = []
        for call in plot.call_args_list:
            group = call.args[0]
            self.assertEqual(len({analysis.base_config_signature(r["config_signature"]) for r in group}), 1)
            first_means.append(analysis._aggregate_cosine_mean_over_d(group, "d2")[1.0][0][1])
            paths.append(call.args[3])
        self.assertEqual(len(set(paths)), 2)
        self.assertAlmostEqual(min(first_means), 0.35)
        self.assertAlmostEqual(max(first_means), 0.4)

    def test_student_rank_variants_do_not_overwrite_within_a_family(self):
        self.write_sweep("kappa_star_1/single")
        rows = analysis.collect_rows(self.root, analysis.RISK_KEYS)
        variants = [dict(row, r=2, kappa=0.5,
                         config_signature=row["config_signature"].replace("__kappa=1.0", "__kappa=0.5"))
                    for row in rows]
        with patch.object(analysis, "plot_cosine_by_d_for_mask") as plot:
            analysis.run_cosine_by_d(rows + variants, self.root / "plots", True)
        paths = [call.kwargs["output_dir"] for call in plot.call_args_list]
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(set(paths)), 2)

    def test_loss_plot_destinations_are_distinct(self):
        rows = self.two_families()
        with patch.object(analysis, "LOSS_ZOOM_RANGES", [(None, None)]), \
             patch.object(analysis, "save_fig", side_effect=lambda fig, path: plt.close(fig)) as save:
            analysis.run_losses(rows, self.root / "plots", True)
        paths = [call.args[1] for call in save.call_args_list]
        self.assertGreater(len(paths), 0)
        self.assertEqual(len(paths), len(set(paths)))

    def test_crossing_plot_destinations_are_distinct(self):
        rows = self.two_families()
        with patch.object(analysis, "_crossing_plots_for_signature") as plot:
            analysis.run_crossings(rows, self.root / "plots", True)
        paths = [call.args[1] for call in plot.call_args_list]
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(set(paths)), 2)

    def test_risk_plot_destinations_are_distinct(self):
        self.two_families()
        names = ["plot_stacked", "plot_scatter_by_d", "plot_cosine_and_risk_vs_x_by_d",
                 "plot_risk_by_d", "plot_gen_gap_by_d", "plot_scatter_by_kappa"]
        with ExitStack() as stack:
            mocks = {name: stack.enter_context(patch.object(risk, name)) for name in names}
            risk.run(self.root, self.root / "plots", True)
        for name, plot in mocks.items():
            paths = [call.kwargs["output_dir"] for call in plot.call_args_list]
            self.assertGreater(len(paths), 0, name)
            self.assertEqual(len(paths), len(set(paths)), name)

    def test_loss_crossings_accept_metadata_and_partition_destinations(self):
        self.write_sweep("first", lambda_reg=0.05)
        self.write_sweep("second", lambda_reg=0.1)
        with patch.object(sys, "argv", ["loss-crossings", "--root", str(self.root)]), \
             patch.object(loss_crossings, "make_plots") as plot:
            loss_crossings.main()
        paths = [call.args[1] for call in plot.call_args_list]
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(set(paths)), 2)

    def test_single_family_keeps_existing_cosine_and_mean_paths(self):
        self.write_sweep("kappa_star_1/single")
        rows = analysis.collect_rows(self.root, analysis.RISK_KEYS)
        out = self.root / "plots"
        with patch.object(analysis, "plot_cosine_by_d_for_mask") as cosine, \
             patch.object(analysis, "plot_cosine_mean_for_mask") as mean:
            analysis.run_cosine_by_d(rows, out, True)
            analysis.run_cosine_mean_by_kappa(rows, out, True)
        self.assertEqual(cosine.call_args.kwargs["output_dir"], out / "cosine_by_d_curves/kappa_star_1p0")
        self.assertEqual(mean.call_args.args[3], out / "cosine_mean_by_kappa")


if __name__ == "__main__":
    unittest.main()
