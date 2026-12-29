import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from matplotlib.colors import to_rgb
import pandas as pd

try:
    from pyblossom_v2 import PerfectMatching
except ImportError:
    pyblossom_shim = types.ModuleType("pyblossom_v2")
    pyblossom_shim.PerfectMatching = type("PerfectMatching", (), {})
    sys.modules["pyblossom_v2"] = pyblossom_shim

from scripts.with_due_dates import Backpropagation_alphas


class BackpropagationAlphaRetryTests(unittest.TestCase):
    def test_alpha_influence_analysis_uses_paired_friedman_tests(self):
        rows = []
        for instance, replication in (
            (0, 1),
            (0, 2),
            (1, 1),
            (1, 2),
            (2, 1),
            (2, 2),
        ):
            rows.append(
                {
                    "Instance": instance,
                    "Replication": replication,
                    "Method": "FCFS",
                    "Energy savings": 0.0,
                    "Carton completion time difference (1)": 0.0,
                }
            )
            for alpha_index, alpha in enumerate((0.1, 0.2, 0.3)):
                rows.append(
                    {
                        "Instance": instance,
                        "Replication": replication,
                        "Method": f"Back with alpha = {alpha}",
                        "Energy savings": 10 * alpha_index + replication,
                        "Carton completion time difference (1)": (
                            5 * alpha_index - replication
                        ),
                        "Late totes (%) (1)": (
                            30 - 5 * alpha_index + replication
                        ),
                        "Late totes (%) (2)": (
                            40 - 6 * alpha_index + replication
                        ),
                        "Late totes (%) (3)": (
                            50 - 7 * alpha_index + replication
                        ),
                    }
                )

        with tempfile.TemporaryDirectory() as output_dir:
            all_replications_csv = os.path.join(
                output_dir,
                "all_replications.csv",
            )
            pd.DataFrame(rows).to_csv(all_replications_csv, index=False)

            statistics = (
                Backpropagation_alphas.analyze_alpha_influence(
                    all_replications_csv
                )
            )
            tex_path = Path(
                Backpropagation_alphas.write_alpha_influence_latex(
                    os.path.join(
                        output_dir,
                        "Back_vs_FCFS_alpha_influence_statistics.csv",
                    )
                )
            )

            self.assertEqual(len(statistics), 5)
            self.assertEqual(
                statistics["Complete instance-replications"].tolist(),
                [6, 6, 6, 6, 6],
            )
            self.assertTrue(
                (statistics["Kendall W"].round(6) == 1.0).all()
            )
            self.assertTrue(
                statistics["Significant (Holm-adjusted, 0.05)"].all()
            )
            self.assertTrue(
                (
                    statistics["Holm-adjusted p-value"]
                    >= statistics["p-value"]
                ).all()
            )
            self.assertTrue(
                os.path.isfile(
                    os.path.join(
                        output_dir,
                        "Back_vs_FCFS_alpha_influence_statistics.csv",
                    )
                )
            )
            self.assertEqual(
                tex_path.name,
                "Back_vs_FCFS_alpha_influence_statistics.tex",
            )
            latex = tex_path.read_text(encoding="utf-8")
            self.assertIn(
                "Measure & Friedman statistic & p-value",
                latex,
            )
            self.assertNotIn("Kendall W", latex)
            self.assertNotIn("Test &", latex)
            self.assertIn("Friedman statistic", latex)
            self.assertIn("Late totes", latex)
            self.assertIn("High makespan", latex)

    def test_completion_metrics_keep_due_date_counts_and_signed_deltas(self):
        totes = [
            types.SimpleNamespace(due_date=20.0, temp={"drop_SP3": 90.0}),
            types.SimpleNamespace(due_date=30.0, temp={"drop_SP3": 110.0}),
        ]
        due_date_sets = [
            [80.0, 100.0],
            [100.0, 100.0],
            [120.0, 120.0],
        ]
        targets = Backpropagation_alphas._fcfs_completion_targets(100.0)

        metrics = Backpropagation_alphas._compute_lateness_metrics(
            totes,
            due_date_sets,
            carton_completion_time=110.0,
            fcfs_completion_targets=targets,
        )

        self.assertEqual(
            [metrics[column] for column in Backpropagation_alphas.LATE_TOTE_COLUMNS],
            [100.0, 50.0, 0.0],
        )
        self.assertEqual(
            [
                metrics[column]
                for column in Backpropagation_alphas.CARTON_LATENESS_COLUMNS
            ],
            [10.0, 10.0, 0.0],
        )
        self.assertEqual(
            [
                metrics[column]
                for column in Backpropagation_alphas.COMPLETION_TIME_DIFFERENCE_COLUMNS
            ],
            [10.0, 110.0 - 100.0 / 0.75, -90.0],
        )
        self.assertEqual([tote.due_date for tote in totes], [20.0, 30.0])

    def test_completion_time_uses_requested_due_dates_and_restores_them(self):
        totes = [
            types.SimpleNamespace(due_date=10.0, temp={}),
            types.SimpleNamespace(due_date=20.0, temp={}),
        ]

        def completion_time_with_due_dates(current_totes):
            self.assertEqual(
                [tote.due_date for tote in current_totes],
                [30.0, 40.0],
            )
            return 50.0

        with patch.object(
            Backpropagation_alphas,
            "total_completion_time_cartons",
            side_effect=completion_time_with_due_dates,
        ):
            result = Backpropagation_alphas._completion_time_for_due_dates(
                totes,
                [30.0, 40.0],
            )

        self.assertEqual(result, 50.0)
        self.assertEqual([tote.due_date for tote in totes], [10.0, 20.0])

    def test_completion_difference_plot_shows_only_fcfs_baseline_in_grayscale(self):
        pyplot = Backpropagation_alphas.plt
        original_subplots = pyplot.subplots
        captured_axes = []

        def capture_subplots(*args, **kwargs):
            figure, axes = original_subplots(*args, **kwargs)
            captured_axes.append(axes)
            return figure, axes

        with patch.object(pyplot, "show"), patch.object(
            pyplot,
            "subplots",
            side_effect=capture_subplots,
        ):
            Backpropagation_alphas.completion_time_vs_alpha(
                [-10.0, -20.0],
                [0.1, 0.2],
            )

        lines = captured_axes[0].get_lines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(list(lines[0].get_ydata()), [-10.0, -20.0])
        self.assertEqual(list(lines[1].get_ydata()), [0.0, 0.0])
        self.assertEqual(lines[0].get_label(), "Lift-priority approach")
        self.assertEqual(lines[1].get_label(), "FCFS baseline (0.00 s)")
        for line in lines:
            red, green, blue = to_rgb(line.get_color())
            self.assertEqual(red, green)
            self.assertEqual(green, blue)

    def test_late_tote_legend_shows_high_mean_low_fcfs_completion_targets(self):
        replications = Backpropagation_alphas.pd.DataFrame(
            [
                {
                    "Instance": 0,
                    "Method": "FCFS",
                    "Carton completion time": 120.0,
                },
                {
                    "Instance": 0,
                    "Method": "Back with alpha = 0.1",
                    "Late totes (%) (1)": 1.0,
                    "Late totes (%) (2)": 2.0,
                    "Late totes (%) (3)": 3.0,
                },
                {
                    "Instance": 0,
                    "Method": "Back with alpha = 0.2",
                    "Late totes (%) (1)": 4.0,
                    "Late totes (%) (2)": 5.0,
                    "Late totes (%) (3)": 6.0,
                },
            ]
        )
        pyplot = Backpropagation_alphas.plt
        original_subplots = pyplot.subplots
        captured_axes = []

        def capture_subplots(*args, **kwargs):
            figure, axes = original_subplots(*args, **kwargs)
            captured_axes.append(axes)
            return figure, axes

        with tempfile.TemporaryDirectory() as output_dir, patch.object(
            pyplot,
            "subplots",
            side_effect=capture_subplots,
        ):
            Backpropagation_alphas._plot_metrics_by_instance(
                replications,
                output_dir,
                [
                    (
                        list(Backpropagation_alphas.LATE_TOTE_COLUMNS),
                        "late_totes_vs_alpha",
                        "late_totes",
                        Backpropagation_alphas.late_totes_vs_alpha,
                    )
                ],
            )

        self.assertEqual(
            [line.get_label() for line in captured_axes[0].get_lines()],
            [
                "High makespan (120.00 s)",
                "Mean makespan (160.00 s)",
                "Low makespan (240.00 s)",
            ],
        )

    def test_carton_lateness_plot_keeps_all_three_grayscale_series(self):
        replications = Backpropagation_alphas.pd.DataFrame(
            [
                {
                    "Instance": 0,
                    "Method": "Back with alpha = 0.1",
                    "Carton lateness SP3 (1)": 1.0,
                    "Carton lateness SP3 (2)": 3.0,
                    "Carton lateness SP3 (3)": 5.0,
                },
                {
                    "Instance": 0,
                    "Method": "Back with alpha = 0.2",
                    "Carton lateness SP3 (1)": 2.0,
                    "Carton lateness SP3 (2)": 4.0,
                    "Carton lateness SP3 (3)": 6.0,
                },
            ]
        )
        pyplot = Backpropagation_alphas.plt
        original_subplots = pyplot.subplots
        captured_axes = []

        def capture_subplots(*args, **kwargs):
            figure, axes = original_subplots(*args, **kwargs)
            captured_axes.append(axes)
            return figure, axes

        with tempfile.TemporaryDirectory() as output_dir, patch.object(
            pyplot,
            "subplots",
            side_effect=capture_subplots,
        ):
            Backpropagation_alphas._plot_metrics_by_instance(
                replications,
                output_dir,
                [
                    (
                        list(Backpropagation_alphas.CARTON_LATENESS_COLUMNS),
                        "carton_lateness_vs_alpha",
                        "carton_lateness",
                        Backpropagation_alphas.carton_lateness_vs_alpha,
                    )
                ],
            )

        lines = captured_axes[0].get_lines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(
            [list(line.get_ydata()) for line in lines],
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        )
        for line in lines:
            red, green, blue = to_rgb(line.get_color())
            self.assertEqual(red, green)
            self.assertEqual(green, blue)

    def test_completion_difference_plot_uses_only_fcfs_delta(self):
        replications = Backpropagation_alphas.pd.DataFrame(
            [
                {
                    "Instance": 0,
                    "Method": "FCFS",
                    "Carton completion time difference (1)": 0.0,
                },
                {
                    "Instance": 0,
                    "Method": "Back with alpha = 0.1",
                    "Carton completion time difference (1)": -20.0,
                },
                {
                    "Instance": 0,
                    "Method": "Back with alpha = 0.2",
                    "Carton completion time difference (1)": -30.0,
                },
            ]
        )
        pyplot = Backpropagation_alphas.plt
        original_subplots = pyplot.subplots
        captured_axes = []

        def capture_subplots(*args, **kwargs):
            figure, axes = original_subplots(*args, **kwargs)
            captured_axes.append(axes)
            return figure, axes

        with tempfile.TemporaryDirectory() as output_dir, patch.object(
            pyplot,
            "subplots",
            side_effect=capture_subplots,
        ):
            Backpropagation_alphas._plot_metrics_by_instance(
                replications,
                output_dir,
                [
                    (
                        [Backpropagation_alphas.COMPLETION_TIME_DIFFERENCE_COLUMNS[0]],
                        "completion",
                        "completion_time",
                        Backpropagation_alphas.completion_time_vs_alpha,
                    )
                ],
            )

        lines = captured_axes[0].get_lines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(list(lines[0].get_ydata()), [-20.0, -30.0])
        self.assertEqual(list(lines[1].get_ydata()), [0.0, 0.0])

    def test_infeasible_schedule_retries_with_a_new_seed(self):
        expected_rows = [{"Replication": 0}]
        with patch.object(
            Backpropagation_alphas,
            "_run_replication",
            side_effect=[
                ValueError(Backpropagation_alphas.SP2_INFEASIBLE_ERROR),
                expected_rows,
            ],
        ) as run_replication, patch("builtins.print"):
            rows = Backpropagation_alphas._run_replication_with_retries(
                instance_index=0,
                replication=0,
                size=(27, 128),
                nb_totes_hour=[800, 600, 400],
                alphas=[0.1],
                seed_stride=10,
            )

        self.assertEqual(rows, expected_rows)
        self.assertEqual(
            [entry.args[5] for entry in run_replication.call_args_list],
            [42, 52],
        )

    def test_unrelated_value_error_is_not_retried(self):
        with patch.object(
            Backpropagation_alphas,
            "_run_replication",
            side_effect=ValueError("Invalid input"),
        ) as run_replication:
            with self.assertRaisesRegex(ValueError, "Invalid input"):
                Backpropagation_alphas._run_replication_with_retries(
                    instance_index=0,
                    replication=0,
                    size=(27, 128),
                    nb_totes_hour=[800, 600, 400],
                    alphas=[0.1],
                    seed_stride=10,
                )

        run_replication.assert_called_once()

    def test_stops_after_maximum_attempts(self):
        with patch.object(
            Backpropagation_alphas,
            "_run_replication",
            side_effect=ValueError(Backpropagation_alphas.SP2_INFEASIBLE_ERROR),
        ) as run_replication, patch("builtins.print"):
            with self.assertRaisesRegex(
                RuntimeError,
                f"after {Backpropagation_alphas.MAX_REPLICATION_ATTEMPTS} attempts",
            ):
                Backpropagation_alphas._run_replication_with_retries(
                    instance_index=0,
                    replication=0,
                    size=(27, 128),
                    nb_totes_hour=[800, 600, 400],
                    alphas=[0.1],
                    seed_stride=10,
                )

        self.assertEqual(
            run_replication.call_count,
            Backpropagation_alphas.MAX_REPLICATION_ATTEMPTS,
        )

    def test_only_plots_loads_csvs_without_running_replications(self):
        all_results = Backpropagation_alphas.pd.DataFrame(
            [
                {
                    "Instance": 0,
                    "Replication": 0,
                    "Method": "FCFS",
                    "Carton completion time": 100.0,
                }
            ],
            columns=Backpropagation_alphas.RESULT_COLUMNS,
        )
        mean_results = all_results.copy()

        with tempfile.TemporaryDirectory() as output_dir:
            all_csv = os.path.join(
                output_dir,
                "Back_vs_FCFS_alpha_throughput_all.csv",
            )
            mean_csv = os.path.join(
                output_dir,
                "Back_vs_FCFS_alpha_throughput_mean.csv",
            )
            statistics_csv = os.path.join(
                output_dir,
                "Back_vs_FCFS_alpha_influence_statistics.csv",
            )
            all_results.to_csv(all_csv, index=False)
            mean_results.to_csv(mean_csv, index=False)
            pd.DataFrame(
                [
                    {
                        "Measure": "Energy savings vs FCFS (%)",
                        "Test": "Friedman repeated-measures test",
                        "Friedman statistic": 1.0,
                        "p-value": 0.3,
                        "Kendall W": 0.5,
                        "Complete instance-replications": 4,
                        "Dropped incomplete instance-replications": 0,
                        "Alpha levels": "0.1, 0.2, 0.3",
                        "Holm-adjusted p-value": 0.6,
                        "Significant (Holm-adjusted, 0.05)": False,
                    }
                ]
            ).to_csv(statistics_csv, index=False)
            expected_all = Backpropagation_alphas.pd.read_csv(all_csv)
            expected_mean = Backpropagation_alphas.pd.read_csv(mean_csv)

            with patch.object(
                Backpropagation_alphas,
                "_run_replication_with_retries",
            ) as run_replication, patch.object(
                Backpropagation_alphas,
                "_plot_metrics_by_instance",
            ) as plot_metrics, patch.object(
                Backpropagation_alphas,
                "analyze_alpha_influence",
            ) as analyze:
                loaded_all, loaded_mean = (
                    Backpropagation_alphas.run_experiment(
                        output_dir=output_dir,
                        only_plots=True,
                    )
                )
            latex_path = Path(statistics_csv).with_suffix(".tex")
            self.assertTrue(latex_path.is_file())
            self.assertIn(
                "Energy savings vs FCFS",
                latex_path.read_text(encoding="utf-8"),
            )

        run_replication.assert_not_called()
        analyze.assert_not_called()
        self.assertTrue(loaded_all.equals(expected_all))
        self.assertTrue(loaded_mean.equals(expected_mean))
        plot_metrics.assert_called_once()
        self.assertTrue(
            plot_metrics.call_args.args[0].equals(expected_all)
        )

    def test_only_plots_requires_existing_csv_files(self):
        with tempfile.TemporaryDirectory() as output_dir, patch.object(
            Backpropagation_alphas,
            "_run_replication_with_retries",
        ) as run_replication:
            with self.assertRaisesRegex(
                FileNotFoundError,
                "Back_vs_FCFS_alpha_throughput_mean.csv",
            ):
                Backpropagation_alphas.run_experiment(
                    output_dir=output_dir,
                    only_plots=True,
                )

        run_replication.assert_not_called()

    def test_default_mode_runs_replications_and_writes_csv_files(self):
        with tempfile.TemporaryDirectory() as output_dir, patch.object(
            Backpropagation_alphas,
            "_run_replication_with_retries",
            return_value=[
                {"Instance": 0, "Replication": 0, "Method": "FCFS"}
            ],
        ) as run_replication, patch.object(
            Backpropagation_alphas,
            "_plot_metrics_by_instance",
        ) as plot_metrics, patch.object(
            Backpropagation_alphas,
            "analyze_alpha_influence",
        ) as analyze, patch.object(
            Backpropagation_alphas,
            "write_alpha_influence_latex",
        ) as write_latex:
            all_results, mean_results = (
                Backpropagation_alphas.run_experiment(
                    output_dir=output_dir,
                )
            )
            self.assertGreater(run_replication.call_count, 0)
            plot_metrics.assert_called_once()
            analyze.assert_called_once_with(
                os.path.join(
                    output_dir,
                    "Back_vs_FCFS_alpha_throughput_all.csv",
                ),
                os.path.join(
                    output_dir,
                    "Back_vs_FCFS_alpha_influence_statistics.csv",
                ),
            )
            write_latex.assert_called_once_with(
                os.path.join(
                    output_dir,
                    "Back_vs_FCFS_alpha_influence_statistics.csv",
                )
            )
            self.assertEqual(len(all_results), run_replication.call_count)
            self.assertEqual(len(mean_results), 1)
            self.assertTrue(
                os.path.isfile(
                    os.path.join(
                        output_dir,
                        "Back_vs_FCFS_alpha_throughput_all.csv",
                    )
                )
            )
            self.assertTrue(
                os.path.isfile(
                    os.path.join(
                        output_dir,
                        "Back_vs_FCFS_alpha_throughput_mean.csv",
                    )
                )
            )


if __name__ == "__main__":
    unittest.main()
