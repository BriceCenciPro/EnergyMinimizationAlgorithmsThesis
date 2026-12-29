import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib.pyplot as plt
import pandas as pd

from scripts.with_due_dates import SP2_solution


class SP2SolutionResultSchemaTests(unittest.TestCase):
    def _comparison_results(self):
        rows = [
            {
                "Method": "FCFS",
                "SP2 choice": "FCFS",
                "Energy savings SP2": 0.0,
                "Carton completion time": 120.0,
            }
        ]
        for index, choice in enumerate(SP2_solution.SP2_PARETO_CHOICES, 1):
            rows.append(
                {
                    "Method": "Backpropagation",
                    "SP2 choice": choice,
                    "Energy savings SP2": float(index),
                    "Carton completion time": float(110 - index),
                }
            )
        for index, target in enumerate((120.0, 160.0, 240.0), 1):
            rows.append(
                {
                    "Method": "Backpropagation",
                    "SP2 choice": "completion_time",
                    "Energy savings SP2": float(index + 3),
                    "Carton completion time": (
                        target if index == 1 else float(100 - index)
                    ),
                    "Completion time target": target,
                    "Completion time target index": index,
                }
            )
        return pd.DataFrame.from_records(
            rows,
            columns=SP2_solution.RESULT_COLUMNS,
        )

    def test_replication_runs_fcfs_pareto_once_and_completion_targets_thrice(self):
        instance = SimpleNamespace(R_totes=[])
        fcfs_energy = {"SP1": 1.0, "SP2": 2.0, "SP3": 3.0}
        fcfs_result = {
            "Total Energy": 6.0,
            "Finish time": 100.0,
            "Carton completion time": 120.0,
            "Execution time": 1.0,
        }
        backpropagation_metrics = {
            "Total Energy": 5.0,
            "Finish time": 90.0,
            "Carton completion time": 110.0,
            "Execution time": 1.0,
            "Energy savings": 10.0,
            "Energy savings SP1": 10.0,
            "Energy savings SP2": 10.0,
            "Energy savings SP3": 10.0,
        }

        with (
            patch.object(SP2_solution, "Instance", return_value=instance),
            patch.object(
                SP2_solution,
                "_run_fcfs",
                return_value=(fcfs_energy, fcfs_result),
            ) as run_fcfs,
            patch.object(
                SP2_solution,
                "_run_backpropagation",
                return_value=backpropagation_metrics,
            ) as run_backpropagation,
        ):
            rows = SP2_solution._run_replication(
                instance_index=0,
                replication=0,
                size=(27, 128),
                seed=42,
            )

        run_fcfs.assert_called_once_with(instance)
        self.assertEqual(run_backpropagation.call_count, 6)
        self.assertEqual(len(rows), 7)
        self.assertEqual(
            [call.args[2] for call in run_backpropagation.call_args_list],
            [
                *SP2_solution.SP2_PARETO_CHOICES,
                "completion_time",
                "completion_time",
                "completion_time",
            ],
        )
        self.assertEqual(
            [
                call.kwargs["completion_time_target"]
                for call in run_backpropagation.call_args_list[3:]
            ],
            [120.0, 160.0, 240.0],
        )

    def test_plot_has_grayscale_pareto_bars_and_one_completion_time_group(self):
        results = self._comparison_results()
        shown_charts = []
        bar_label_paddings = []
        original_bar_label = plt.Axes.bar_label

        def capture_bar_label(axis, container, *args, **kwargs):
            bar_label_paddings.append(kwargs.get("padding", 0))
            return original_bar_label(axis, container, *args, **kwargs)

        def capture_chart():
            axis = plt.gcf().axes[0]
            shown_charts.append(
                {
                    "patches": list(axis.patches),
                    "lines": [line.get_ydata()[0] for line in axis.lines],
                    "line_widths": [
                        line.get_linewidth() for line in axis.lines
                    ],
                    "labels": [label.get_text() for label in axis.get_xticklabels()],
                    "legend": [
                        label.get_text()
                        for label in axis.get_legend().get_texts()
                    ],
                    "title": axis.get_title(),
                    "ylabel": axis.get_ylabel(),
                }
            )

        with (
            patch.object(plt, "show", side_effect=capture_chart),
            patch.object(plt.Axes, "bar_label", new=capture_bar_label),
        ):
            saved_files = SP2_solution.plot_sp2_choice_comparison(results)

        self.assertEqual(saved_files, [])
        self.assertEqual(len(shown_charts), 2)
        for chart in shown_charts:
            self.assertEqual(len(chart["patches"]), 6)
            self.assertEqual(
                SP2_solution.SP2_CHOICE_LABELS["knee_point"],
                "Elbow point",
            )
            self.assertEqual(
                chart["labels"],
                [
                    SP2_solution.SP2_CHOICE_LABELS[choice]
                    for choice in SP2_solution.SP2_PARETO_CHOICES
                ]
                + ["GHPC"],
            )
            self.assertEqual(
                chart["legend"],
                [
                    "Low makespan (120.00 s)",
                    "Medium makespan (160.00 s)",
                    "Max makespan (240.00 s)",
                ],
            )
            if chart["ylabel"] == "Makespan (s)":
                self.assertEqual(chart["line_widths"], [2.0, 2.0, 2.0])
            self.assertEqual(chart["title"], "")
            self.assertFalse(
                any(
                    "Completion-time solution: FCFS" in label
                    for label in chart["legend"]
                )
            )
            for bar in chart["patches"]:
                red, green, blue, _ = bar.get_facecolor()
                self.assertAlmostEqual(red, green)
                self.assertAlmostEqual(green, blue)

            target_bars = chart["patches"][3:]
            shades = [bar.get_facecolor()[0] for bar in target_bars]
            self.assertLess(shades[0], shades[1])
            self.assertLess(shades[1], shades[2])
            self.assertAlmostEqual(
                target_bars[0].get_x(),
                3.0 - 0.8 / 2,
            )
            self.assertAlmostEqual(
                target_bars[-1].get_x() + target_bars[-1].get_width(),
                3.0 + 0.8 / 2,
            )
            self.assertAlmostEqual(
                sum(bar.get_width() for bar in target_bars),
                0.8,
            )
            self.assertAlmostEqual(
                target_bars[0].get_x() + target_bars[0].get_width(),
                target_bars[1].get_x(),
            )
            self.assertAlmostEqual(
                target_bars[1].get_x() + target_bars[1].get_width(),
                target_bars[2].get_x(),
            )

        self.assertEqual(shown_charts[0]["lines"], [])
        self.assertEqual(
            shown_charts[1]["lines"],
            [120.0, 160.0, 240.0],
        )
        self.assertEqual(
            shown_charts[0]["ylabel"],
            "SP2 energy savings relative to FCFS (%)",
        )
        self.assertEqual(shown_charts[1]["ylabel"], "Makespan (s)")
        self.assertEqual(bar_label_paddings, [0, 3, 3, 3, 0, 10, 3, 3])

    def test_only_plots_reads_csvs_without_running_simulations(self):
        expected_results = self._comparison_results()
        expected_means = expected_results.copy()
        with tempfile.TemporaryDirectory() as output_dir:
            expected_results.to_csv(
                os.path.join(output_dir, "SP2_solution_choices_all.csv"),
                index=False,
            )
            expected_means.to_csv(
                os.path.join(output_dir, "SP2_solution_choices_mean.csv"),
                index=False,
            )

            with (
                patch.object(
                    SP2_solution,
                    "_run_replication_with_retries",
                ) as run_replication,
                patch.object(
                    SP2_solution,
                    "plot_sp2_choice_comparison",
                ) as plot_comparison,
            ):
                all_results, mean_results = SP2_solution.run_experiment(
                    output_dir=output_dir,
                    only_plots=True,
                )

        run_replication.assert_not_called()
        self.assertTrue(all_results.equals(expected_results))
        self.assertTrue(mean_results.equals(expected_means))
        plot_comparison.assert_called_once()
        self.assertTrue(plot_comparison.call_args.args[0].equals(all_results))

    def test_only_plots_requires_existing_csv_files(self):
        with tempfile.TemporaryDirectory() as output_dir, patch.object(
            SP2_solution,
            "_run_replication_with_retries",
        ) as run_replication:
            with self.assertRaisesRegex(
                FileNotFoundError,
                "SP2_solution_choices_all.csv",
            ):
                SP2_solution.run_experiment(
                    output_dir=output_dir,
                    only_plots=True,
                )

        run_replication.assert_not_called()


if __name__ == "__main__":
    unittest.main()
