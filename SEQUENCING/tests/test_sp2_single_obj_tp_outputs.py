import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "without_due_dates"))

import SP2_SingleObjTP_vs_FCFS as experiment


class SP2SingleObjTPOutputTests(unittest.TestCase):
    def test_energy_savings_plot_starts_at_first_b_with_requested_y_label(self):
        data = pd.DataFrame(
            [
                {
                    "Replication": replication,
                    "Instance": 1,
                    "b": b_value,
                    "Method": method,
                    "Energy savings": saving,
                }
                for replication, b_value, dc_saving, tp_saving in (
                    (1, 0.04, -10.0, -5.0),
                    (2, 0.04, -12.0, -6.0),
                    (1, 0.05, -10.0, -5.0),
                    (2, 0.05, -12.0, -6.0),
                    (1, 0.5, -10.0, -5.0),
                    (2, 0.5, -12.0, -6.0),
                )
                for method, saving in (
                    ("FCFS DC", dc_saving),
                    ("TP", tp_saving),
                )
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "replications.csv"
            data.to_csv(csv_path, index=False)
            captured_axes = {}
            original_subplots = experiment.plt.subplots

            def capture_subplots(*args, **kwargs):
                figure, axes = original_subplots(*args, **kwargs)
                captured_axes["axes"] = axes
                return figure, axes

            with (
                patch.object(
                    experiment.plt,
                    "subplots",
                    side_effect=capture_subplots,
                ),
                patch.object(experiment.plt, "show"),
            ):
                stats = experiment.plot_energy_savings_diff(csv_path=csv_path)

            axes = captured_axes["axes"]
            self.assertEqual(axes.get_xlim()[0], 0.05)
            self.assertEqual(stats["b"].min(), 0.05)
            self.assertEqual(
                axes.get_ylabel(),
                "Relative energy saving difference (%)",
            )
            experiment.plt.close(axes.figure)

    def test_instance_specs_respect_the_default_b_range(self):
        self.assertEqual(experiment.B_MIN, 0)
        self.assertEqual(experiment.B_MAX, 1)
        self.assertTrue(experiment.INSTANCE_SPECS)
        self.assertTrue(
            all(
                experiment.B_MIN <= spec.b <= experiment.B_MAX
                for spec in experiment.INSTANCE_SPECS
            )
        )
        self.assertEqual(
            max(spec.b for spec in experiment.INSTANCE_SPECS),
            experiment.B_MAX,
        )

    def test_equilibration_times_cover_a_partial_four_tote_batch(self):
        for storage_count, expected in (
            (3, [0.0, 0.0, 0.0]),
            (5, [0.0, 0.0, 0.0, 0.0, 145.0]),
        ):
            with self.subTest(storage_count=storage_count):
                instance = SimpleNamespace(
                    S_totes=[object() for _ in range(storage_count)],
                    totes=[],
                    distances={},
                )
                sp2 = type("FakeSP2", (), {})()
                sp2.solve = lambda **kwargs: object()
                with (
                    patch.object(experiment, "SP2", return_value=sp2),
                    patch.object(
                        experiment.Simul,
                        "process",
                        return_value=(0.0, 0.0, 100.0),
                    ),
                    patch.object(experiment.Simul, "reset_pickup_drop_times"),
                ):
                    times = experiment._equilivrate_S_totes(instance)

                self.assertEqual(len(times), storage_count)
                self.assertEqual(times.tolist(), expected)

    def test_replication_retries_known_pdpwtw_infeasibility_with_new_seed(self):
        spec = SimpleNamespace(instance_id="small_01", seed=40)
        expected_metrics = {"FCFS SC": (1.0, 2.0, 3.0)}
        with (
            patch.object(experiment, "NB_REPLICATIONS", 4),
            patch.object(experiment, "MAX_REPLICATION_ATTEMPTS", 3),
            patch.object(
                experiment,
                "_run_replication",
                side_effect=[
                    ValueError(experiment.SP2_INFEASIBLE_ERROR),
                    expected_metrics,
                ],
            ) as run_replication,
        ):
            result = experiment._run_replication_with_retries(
                spec,
                replication=2,
            )

        self.assertIs(result, expected_metrics)
        self.assertEqual(
            [call.args[1] for call in run_replication.call_args_list],
            [42, 46],
        )

    def test_replication_does_not_retry_unrelated_value_errors(self):
        spec = SimpleNamespace(instance_id="small_01", seed=40)
        with patch.object(
            experiment,
            "_run_replication",
            side_effect=ValueError("Invalid input"),
        ) as run_replication:
            with self.assertRaisesRegex(ValueError, "Invalid input"):
                experiment._run_replication_with_retries(spec, replication=0)

        run_replication.assert_called_once()

    def test_exports_pdpwtw_fcfs_and_energy_min_variants(self):
        sp2_calls = []
        sp1_calls = []
        metrics = {
            ("TP", "FCFS", "SC"): (10.0, 60.0),
            ("TP", "FCFS", "DC"): (9.0, 50.0),
            ("TP", "MILP", "DC"): (7.0, 40.0),
            ("PDPWTW", "FCFS", "DC"): (8.0, 45.0),
            ("PDPWTW", "DP", "energy_min"): (6.0, 35.0),
        }

        class FakeSP1:
            def __init__(self, _instance, equilibrate=None):
                pass

            def solve(self, method):
                sp1_calls.append(method)
                return SimpleNamespace(
                    algorithm="SP1",
                    energy=1.0,
                    total_time=1.0,
                    exec_time=0.25,
                )

        class FakeSP2:
            def __init__(self, instance, method):
                self.method = method
                self.instance = instance

            def solve(
                self,
                method,
                cycle="DC",
                pareto_choice=None,
                able_S_lateness=False,
            ):
                sp2_calls.append((self.method, method, cycle, pareto_choice))
                metric_key = (
                    (self.method, method, pareto_choice)
                    if pareto_choice is not None
                    else (self.method, method, cycle)
                )
                energy, total_time = metrics[metric_key]
                return SimpleNamespace(
                    algorithm=self.method,
                    energy=energy,
                    total_time=total_time,
                    exec_time=0.05,
                )

        class FakeSimul:
            def __init__(self, solution, _distances):
                self.solution = solution

            def process(self):
                return (
                    self.solution.energy,
                    self.solution.total_time,
                    self.solution.total_time,
                )

            @staticmethod
            def reset_pickup_drop_times(_totes):
                pass

        fake_instance = SimpleNamespace(distances={}, totes=[])
        with tempfile.TemporaryDirectory() as output_dir:
            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(experiment, "NB_REPLICATIONS", 2)
                )
                stack.enter_context(
                    patch.object(
                        experiment,
                        "INSTANCE_SPECS",
                        (
                            SimpleNamespace(
                                instance_id="small_01",
                                size_class="small",
                                b=1,
                                rack_shape=(20, 20),
                                nb_positions=400,
                                nb_storages=5,
                                nb_retrievals=5,
                                seed=42,
                            ),
                        ),
                    )
                )
                stack.enter_context(
                    patch.object(
                        experiment,
                        "InstanceConfig",
                        side_effect=lambda **kwargs: kwargs,
                    )
                )
                stack.enter_context(
                    patch.object(
                        experiment, "Instance", return_value=fake_instance
                    )
                )
                stack.enter_context(patch.object(experiment, "SP1", FakeSP1))
                stack.enter_context(patch.object(experiment, "SP2", FakeSP2))
                stack.enter_context(patch.object(experiment, "Simul", FakeSimul))
                stack.enter_context(
                    patch.object(experiment, "_equilivrate_S_totes", return_value=[])
                )
                experiment.run_experiment(output_dir)

            mean_csv = Path(output_dir) / "SP2_SingleObjTP_vs_FCFS.csv"
            replication_csv = (
                Path(output_dir)
                / "SP2_SingleObjTP_vs_FCFS_all_replications.csv"
            )
            mean_results = pd.read_csv(mean_csv)
            replication_results = pd.read_csv(replication_csv)
            self.assertEqual(len(mean_results), 5)
            self.assertEqual(len(replication_results), 10)
            self.assertEqual(
                set(replication_results["Method"]),
                {
                    "FCFS SC",
                    "FCFS DC",
                    "FCFS PDPWTW",
                    "E_min PDPWTW",
                    "TP",
                },
            )
            pdpwtw_rows = replication_results[
                replication_results["Method"] == "FCFS PDPWTW"
            ]
            self.assertTrue((pdpwtw_rows["Energy savings"] == -20.0).all())
            energy_min_rows = replication_results[
                replication_results["Method"] == "E_min PDPWTW"
            ]
            self.assertTrue((energy_min_rows["Total energy"] == 6.0).all())
            self.assertTrue((energy_min_rows["Energy savings"] == -40.0).all())
            self.assertIn(("PDPWTW", "FCFS", "DC", None), sp2_calls)
            self.assertIn(
                ("PDPWTW", "DP", "DC", "energy_min"),
                sp2_calls,
            )
            self.assertEqual(sp1_calls, ["FCFS"] * 4)

            mean_table = Path(output_dir) / "SP2_SingleObjTP_vs_FCFS.tex"
            replication_table = (
                Path(output_dir)
                / "SP2_SingleObjTP_vs_FCFS_all_replications.tex"
            )
            experiment._write_latex_table(
                mean_csv,
                mean_table,
            )
            experiment._write_latex_table(
                replication_csv,
                replication_table,
                include_replication=True,
            )
            self.assertTrue(mean_table.is_file())
            self.assertTrue(replication_table.is_file())
            self.assertIn(
                "FCFS PDPWTW",
                replication_table.read_text(encoding="utf-8"),
            )
            self.assertIn(
                r"\#Retr.",
                mean_table.read_text(encoding="utf-8"),
            )
            mean_latex = mean_table.read_text(encoding="utf-8")
            self.assertIn(r"\multirow{4}{*}{1}", mean_latex)
            self.assertIn(r"\textbf{Energy (Wh)}", mean_latex)
            self.assertIn("FCFS PDPWTW", mean_latex)
            self.assertIn("State-based", mean_latex)
            self.assertNotIn("E_min PDPWTW", mean_latex)
            self.assertIn(r"\resizebox{\textwidth}{!}{%", mean_latex)
            self.assertIn(r"\label{tab: PART E SP2_vs_FCFS}", mean_latex)
            self.assertRegex(mean_latex, r"\b\d+\.\d\b")
            self.assertNotIn("& FCFS SC &", mean_latex)
            for latex in (
                mean_latex,
                replication_table.read_text(encoding="utf-8"),
            ):
                header = next(
                    line
                    for line in latex.splitlines()
                    if r"\textbf{Inst.}" in line
                )
                self.assertIn("CPU time", header.split("&")[2])
                self.assertIn(r"$< 0.1$", latex)
                self.assertNotIn("& -", latex)


if __name__ == "__main__":
    unittest.main()
