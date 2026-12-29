import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd


try:
    from pyblossom_v2 import PerfectMatching
except ImportError:
    pyblossom_shim = types.ModuleType("pyblossom_v2")
    pyblossom_shim.PerfectMatching = type("PerfectMatching", (), {})
    sys.modules["pyblossom_v2"] = pyblossom_shim

from scripts.with_due_dates import main as experiment


class MainCompletionTargetTests(unittest.TestCase):
    def test_replication_retries_only_the_known_sp2_infeasibility(self):
        expected_rows = [{"Seed": 51}]
        with (
            patch.object(experiment, "NB_REPLICATIONS", 4),
            patch.object(experiment, "MAX_REPLICATION_ATTEMPTS", 3),
            patch.object(
                experiment,
                "_run_replication",
                side_effect=[
                    ValueError(experiment.SP2_INFEASIBLE_ERROR),
                    expected_rows,
                ],
            ) as run_replication,
        ):
            rows = experiment._run_replication_with_retries(
                instance_index=2,
                replication=3,
                size=(10, 10),
            )

        self.assertIs(rows, expected_rows)
        self.assertEqual(
            [call.args[3] for call in run_replication.call_args_list],
            [47, 51],
        )

    def test_replication_does_not_retry_other_value_errors(self):
        with patch.object(
            experiment,
            "_run_replication",
            side_effect=ValueError("Invalid input"),
        ) as run_replication:
            with self.assertRaisesRegex(ValueError, "Invalid input"):
                experiment._run_replication_with_retries(
                    instance_index=0,
                    replication=0,
                    size=(10, 10),
                )

        run_replication.assert_called_once()

    def test_only_results_regenerates_summaries_without_simulations(self):
        raw_rows = [
            {
                "Instance": "20x20",
                "Replication": 1,
                "Seed": 42,
                "Throughput level": "Maximum",
                "Totes per hour": 800,
                "Method": "FCFS",
                "Total Energy": 10.0,
                "Execution time": 1.0,
                "Carton completion time": 100.0,
                "Completion time target": 100.0,
            },
            {
                "Instance": "20x20",
                "Replication": 1,
                "Seed": 42,
                "Throughput level": "Maximum",
                "Totes per hour": 800,
                "Method": "Backpropagation",
                "Total Energy": 8.0,
                "Execution time": 3.0,
                "Carton completion time": 90.0,
                "Completion time target": 100.0,
            },
        ]
        with tempfile.TemporaryDirectory() as output_dir:
            pd.DataFrame(raw_rows).to_csv(
                Path(output_dir) / "FCFS_vs_backpropagation_all.csv",
                index=False,
            )
            pd.DataFrame([{"Instance": "20x20"}]).to_csv(
                Path(output_dir) / "FCFS_vs_backpropagation_mean.csv",
                index=False,
            )

            with patch.object(experiment, "_run_replication_with_retries") as run:
                all_results, mean_results = experiment.run_experiment(
                    output_dir,
                    only_results=True,
                )

            run.assert_not_called()
            self.assertEqual(len(all_results), 2)
            self.assertEqual(len(mean_results), 1)
            self.assertTrue(
                (Path(output_dir) / "FCFS_vs_backpropagation_summary.csv").is_file()
            )
            self.assertTrue(
                (Path(output_dir) / "FCFS_vs_backpropagation_summary.tex").is_file()
            )

    def test_only_results_requires_existing_source_csvs(self):
        with tempfile.TemporaryDirectory() as output_dir:
            with self.assertRaisesRegex(FileNotFoundError, "only_results=True"):
                experiment.run_experiment(output_dir, only_results=True)

    def test_summary_csv_and_latex_use_paired_replication_differences(self):
        rows = [
            {
                "Instance": "20x20",
                "Replication": 1,
                "Seed": 42,
                "Throughput level": "Maximum",
                "Totes per hour": 800,
                "Method": "FCFS",
                "Total Energy": 10.0,
                "Execution time": 1.0,
                "Carton completion time": 100.0,
                "Completion time target": 100.0,
            },
            {
                "Instance": "20x20",
                "Replication": 1,
                "Seed": 42,
                "Throughput level": "Maximum",
                "Totes per hour": 800,
                "Method": "Backpropagation",
                "Total Energy": 8.0,
                "Execution time": 3.0,
                "Carton completion time": 90.0,
                "Completion time target": 100.0,
            },
            {
                "Instance": "20x20",
                "Replication": 2,
                "Seed": 43,
                "Throughput level": "Maximum",
                "Totes per hour": 800,
                "Method": "FCFS",
                "Total Energy": 20.0,
                "Execution time": 2.0,
                "Carton completion time": 120.0,
                "Completion time target": 120.0,
            },
            {
                "Instance": "20x20",
                "Replication": 2,
                "Seed": 43,
                "Throughput level": "Maximum",
                "Totes per hour": 800,
                "Method": "Backpropagation",
                "Total Energy": 30.0,
                "Execution time": 4.0,
                "Carton completion time": 130.0,
                "Completion time target": 120.0,
            },
        ]

        with tempfile.TemporaryDirectory() as output_dir:
            all_results_csv = Path(output_dir) / "all.csv"
            pd.DataFrame(rows).to_csv(all_results_csv, index=False)

            summary = experiment.generate_comparison_summary(all_results_csv)
            summary_csv = Path(output_dir) / (
                "FCFS_vs_backpropagation_summary.csv"
            )
            latex_path = Path(experiment.generate_latex_table(summary_csv))

            self.assertEqual(len(summary), 1)
            self.assertEqual(summary.loc[0, "Replication count"], 2)
            self.assertEqual(
                summary.loc[0, "Comparison makespan achieved count"],
                1,
            )
            self.assertEqual(summary.loc[0, "Makespan comparison count"], 2)
            self.assertAlmostEqual(summary.loc[0, "FCFS energy mean"], 15.0)
            self.assertAlmostEqual(
                summary.loc[0, "Comparison energy mean"],
                19.0,
            )
            self.assertAlmostEqual(
                summary.loc[0, "Energy savings (%) mean"],
                -15.0,
            )
            self.assertAlmostEqual(
                summary.loc[0, "Energy savings (%) max"],
                20.0,
            )
            self.assertAlmostEqual(
                summary.loc[0, "Energy savings (%) min"],
                -50.0,
            )
            self.assertAlmostEqual(
                summary.loc[
                    0,
                    "Carton completion time difference (s) mean",
                ],
                0.0,
            )
            self.assertAlmostEqual(
                summary.loc[
                    0,
                    "Carton completion time difference (s) max",
                ],
                10.0,
            )
            self.assertTrue(summary_csv.is_file())
            self.assertEqual(latex_path.parent, Path(output_dir))
            latex = latex_path.read_text(encoding="utf-8")
            self.assertIn(
                r"\multirow{2}{*}{Instance} & \multirow{2}{*}{Method}",
                latex,
            )
            self.assertIn(
                r"\multicolumn{3}{c}{CPU time (s)}",
                latex,
            )
            self.assertIn(
                "& min & mean & max & min & mean & max & min & mean & max",
                latex,
            )
            self.assertIn("Energy consumption (Wh)", latex)
            self.assertIn(r"$\Delta E$ (\%)", latex)
            self.assertIn("Makespan", latex)
            self.assertIn("1/2", latex)
            self.assertIn(
                "FCFS & 1.00 & 1.50 & 2.00 "
                "& 10000.00 & 15000.00 & 20000.00 "
                "& -- & -- & -- & --",
                latex,
            )
            self.assertIn("& -- & --", latex)
            self.assertIn("LPH (backpropagation)", latex)
            self.assertNotIn("Throughput", latex)
            self.assertNotIn("Totes/h", latex)

    def test_latex_averages_three_throughput_cases_and_counts_makespan(self):
        rows = []
        targets = {
            "Maximum": (100.0, 90.0),
            "Mean": (120.0, 120.0),
            "Minimum": (140.0, 130.0),
        }
        energy_by_level = {
            "Maximum": (10.0, 8.0),
            "Mean": (20.0, 18.0),
            "Minimum": (30.0, 28.0),
        }
        for index, (level, (target, solution_completion)) in enumerate(
            targets.items(),
            start=1,
        ):
            fcfs_energy, solution_energy = energy_by_level[level]
            for method, energy, completion, execution_time in (
                ("FCFS", fcfs_energy, target, 1.0),
                (
                    "Backpropagation",
                    solution_energy,
                    solution_completion,
                    2.0,
                ),
            ):
                rows.append(
                    {
                        "Instance": "20x20",
                        "Replication": 1,
                        "Seed": 41 + index,
                        "Throughput level": level,
                        "Totes per hour": 800 // index,
                        "Method": method,
                        "Total Energy": energy,
                        "Execution time": execution_time,
                        "Carton completion time": completion,
                        "Completion time target": target,
                    }
                )

        with tempfile.TemporaryDirectory() as output_dir:
            all_results_csv = Path(output_dir) / "all.csv"
            pd.DataFrame(rows).to_csv(all_results_csv, index=False)
            summary = experiment.generate_comparison_summary(all_results_csv)
            summary_csv = Path(output_dir) / "summary.csv"
            summary.to_csv(summary_csv, index=False)
            latex_path = Path(experiment.generate_latex_table(summary_csv))
            latex = latex_path.read_text(encoding="utf-8")

        self.assertEqual(len(summary), 3)
        self.assertEqual(latex.count("20x20"), 1)
        self.assertIn(
            "FCFS & 1.00 & 1.00 & 1.00 "
            "& 10000.00 & 20000.00 & 30000.00 "
            "& -- & -- & -- & --",
            latex,
        )
        self.assertIn(
            "LPH (backpropagation) & 2.00 & 2.00 & 2.00 "
            "& 8000.00 & 18000.00 & 28000.00 "
            "& 6.67 & 12.22 & 20.00 & 2/3",
            latex,
        )
        self.assertNotIn("Throughput", latex)
        self.assertNotIn("Totes/h", latex)

    def test_run_experiment_passes_three_fcfs_scaled_targets(self):
        instance = SimpleNamespace(R_totes=[], totes=[], distances=None)
        fcfs_energy = {"SP1": 1.0, "SP2": 2.0, "SP3": 3.0}
        fcfs_metrics = {
            "Total Energy": 6.0,
            "Finish time": 100.0,
            "Carton completion time": 120.0,
            "Execution time": 1.0,
        }

        def fake_backpropagation(*args, **kwargs):
            return {
                "Total Energy": 5.0,
                "Finish time": 90.0,
                "Carton completion time": 95.0,
                "Completion time target": kwargs["completion_time_target"],
                "Energy savings": 10.0,
                "Execution time": 1.0,
                "Late totes (%)": 0.0,
                "Carton lateness": 0.0,
                "Energy savings SP1": 10.0,
                "Energy savings SP2": 10.0,
                "Energy savings SP3": 10.0,
            }

        with tempfile.TemporaryDirectory() as output_dir:
            with (
                patch.object(experiment, "SIZES", [(10, 10)]),
                patch.object(experiment, "NB_REPLICATIONS", 1),
                patch.object(experiment, "MAX_THROUGHPUT", [800]),
                patch.object(experiment, "Instance", return_value=instance),
                patch.object(experiment, "InstanceConfig"),
                patch.object(
                    experiment,
                    "_run_fcfs",
                    return_value=(fcfs_energy, fcfs_metrics),
                ),
                patch.object(
                    experiment,
                    "_due_dates_for_throughput",
                    return_value=[],
                ),
                patch.object(
                    experiment,
                    "_lateness_metrics",
                    return_value={
                        "Late totes (%)": 0.0,
                        "Carton lateness": 0.0,
                    },
                ),
                patch.object(
                    experiment,
                    "_run_backpropagation",
                    side_effect=fake_backpropagation,
                ) as run_backpropagation,
            ):
                all_results, _ = experiment.run_experiment(output_dir)

        self.assertEqual(run_backpropagation.call_count, 3)
        self.assertEqual(
            [
                call.kwargs["completion_time_target"]
                for call in run_backpropagation.call_args_list
            ],
            [120.0, 160.0, 240.0],
        )
        self.assertEqual(len(all_results), 6)
        self.assertEqual(
            list(
                all_results.loc[
                    all_results["Method"] == "FCFS",
                    "Completion time target",
                ]
            ),
            [120.0, 160.0, 240.0],
        )
        backpropagation_rows = all_results.loc[
            all_results["Method"] != "FCFS"
        ]
        self.assertEqual(
            backpropagation_rows["SP2 choice"].unique().tolist(),
            ["solve_with_completion_time"],
        )
        self.assertEqual(
            [
                call.kwargs["pareto_choice"]
                for call in run_backpropagation.call_args_list
            ],
            ["energy_min"] * 3,
        )

    def test_backpropagation_uses_completion_time_solver(self):
        tote = SimpleNamespace(due_date=0.0)
        instance = SimpleNamespace(
            R_totes=[tote],
            totes=[tote],
            distances=None,
        )
        sp1_solution = SimpleNamespace(exec_time=1.0)
        sp2_solution = SimpleNamespace(exec_time=2.0)
        sp3_solution = SimpleNamespace(
            exec_time=3.0,
            subsets=[],
            _update_availability_times=Mock(),
        )

        class FakeSimul:
            def __init__(self, solution, distances):
                self.solution = solution

            @staticmethod
            def reset_pickup_drop_times(totes):
                return None

            @staticmethod
            def are_pickup_drop_times_coherent(totes):
                return True

            def process(self):
                if self.solution is sp1_solution:
                    return 1.0, 1.0
                if self.solution is sp2_solution:
                    return 2.0, 2.0, 2.0
                return 3.0, 3.0

        sp1 = Mock()
        sp1.return_value.solve.return_value = sp1_solution
        sp2 = Mock()
        sp2.return_value.solve.return_value = sp2_solution
        sp3 = Mock()
        sp3.return_value.solve.return_value = sp3_solution
        completion_solver = Mock(return_value=sp2_solution)

        with (
            patch.object(experiment, "SP1", sp1),
            patch.object(experiment, "SP2", sp2),
            patch.object(experiment, "SP3", sp3),
            patch.object(experiment, "Simul", FakeSimul),
            patch.object(experiment, "_equilivrate_S_totes", return_value=[]),
            patch.object(
                experiment,
                "solve_SP2_with_completion_time",
                completion_solver,
            ),
            patch.object(experiment, "compute_finish_time", return_value=90.0),
            patch.object(
                experiment,
                "total_completion_time_cartons",
                return_value=95.0,
            ),
            patch.object(
                experiment,
                "_lateness_metrics",
                return_value={"Late totes (%)": 0.0, "Carton lateness": 0.0},
            ),
        ):
            metrics = experiment._run_backpropagation(
                instance,
                alpha=1.0,
                pareto_choice="energy_min",
                fcfs_energy={"SP1": 1.0, "SP2": 2.0, "SP3": 3.0},
                due_dates=[50.0],
                completion_time_target=120.0,
            )

        completion_solver.assert_called_once_with(
            instance,
            sp2_solution,
            sp3_solution,
            completion_time=120.0,
        )
        self.assertEqual(metrics["Completion time target"], 120.0)


if __name__ == "__main__":
    unittest.main()
