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

import SP3_vs_FCFS_backpropagation as experiment


class SP3FCFSBackpropagationOutputTests(unittest.TestCase):
    def test_instance_specs_respect_the_default_b_range(self):
        self.assertEqual(experiment.B_MIN, 0.05)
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

    def test_only_plots_filters_existing_csvs_before_writing_tables(self):
        instance_data = (
            ("below", 0.04, (2.0, 1.8)),
            ("minimum", 0.05, (0.05, 0.04)),
            ("maximum", 1.0, (1.0, 0.9)),
            ("above", 1.01, (3.0, 2.5)),
        )
        rows = []
        for instance_index, (instance_id, factor, energies) in enumerate(
            instance_data,
            start=1,
        ):
            for method, energy in zip(("FCFS", "DMH"), energies):
                rows.append(
                    {
                        "Instance type": instance_id,
                        "Size class": "small",
                        "b": factor,
                        "Rack shape": (20, 20),
                        "Positions": 400,
                        "Retrievals": 5,
                        "Storages": 5,
                        "Method": method,
                        "Total Energy (kWh)": energy,
                        "Total time (min)": 1.0,
                        "Energy savings": 0.0,
                        "Time savings": 0.0,
                        "Execution time": 0.1,
                        "Instance": instance_index,
                        "Replication": 1,
                    }
                )

        with tempfile.TemporaryDirectory() as output_dir:
            mean_csv = (
                Path(output_dir) / "SP3_vs_FCFS_backpropagation.csv"
            )
            replication_csv = (
                Path(output_dir)
                / "SP3_vs_FCFS_backpropagation_all_replications.csv"
            )
            pd.DataFrame(rows).drop(
                columns=["Instance", "Replication"]
            ).to_csv(mean_csv, index=False)
            pd.DataFrame(rows).to_csv(replication_csv, index=False)

            with patch.object(
                experiment,
                "Instance",
                side_effect=AssertionError("only_plots must skip simulation"),
            ):
                experiment.run_experiment(output_dir, only_plots=True)

            for filename in (
                "SP3_vs_FCFS_backpropagation.tex",
                "SP3_vs_FCFS_backpropagation_all_replications.tex",
            ):
                latex = (Path(output_dir) / filename).read_text(
                    encoding="utf-8"
                )
                self.assertIn("50", latex)
                self.assertIn("1000", latex)
                self.assertNotIn("2000", latex)
                self.assertNotIn("3000", latex)

    def test_exports_replications_latex_and_requested_dmh_parameters(self):
        dmh_options = []

        class FakeSP3:
            def __init__(self, _instance, routes=None):
                self.routes = routes

            def solve(self, method, **kwargs):
                if method == "SPPS":
                    dmh_options.append((self.routes, kwargs))
                    return SimpleNamespace(
                        energy=8.0,
                        total_time=40.0,
                        exec_time=0.5,
                    )
                return SimpleNamespace(
                    energy=10.0,
                    total_time=50.0,
                    exec_time=0.25,
                )

        class FakeSimul:
            def __init__(self, solution, _distances):
                self.solution = solution

            def process(self):
                return self.solution.energy, self.solution.total_time

            @staticmethod
            def reset_pickup_drop_times(totes):
                for tote in totes:
                    tote.temp.clear()

        fake_instance = SimpleNamespace(
            R_totes=[SimpleNamespace(temp={})],
            distances={},
        )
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
                stack.enter_context(patch.object(experiment, "SP3", FakeSP3))
                stack.enter_context(patch.object(experiment, "Simul", FakeSimul))
                experiment.run_experiment(output_dir)

            mean_csv = (
                Path(output_dir) / "SP3_vs_FCFS_backpropagation.csv"
            )
            replication_csv = (
                Path(output_dir)
                / "SP3_vs_FCFS_backpropagation_all_replications.csv"
            )
            mean_results = pd.read_csv(mean_csv)
            replication_results = pd.read_csv(replication_csv)
            self.assertEqual(len(mean_results), 2)
            self.assertEqual(len(replication_results), 4)
            dmh_rows = replication_results[
                replication_results["Method"] == "DMH"
            ]
            self.assertTrue((dmh_rows["Energy savings"] == -20.0).all())
            self.assertTrue((dmh_rows["Time savings"] == -20.0).all())
            self.assertEqual(len(dmh_options), 2)
            for routes, options in dmh_options:
                self.assertEqual(routes, "2")
                self.assertEqual(options["alpha"], 100)
                self.assertEqual(options["nb_totes_tier"], 2)
                self.assertEqual(options["perc_diff"], 100)

            mean_table = (
                Path(output_dir) / "SP3_vs_FCFS_backpropagation.tex"
            )
            replication_table = (
                Path(output_dir)
                / "SP3_vs_FCFS_backpropagation_all_replications.tex"
            )
            self.assertTrue(mean_table.is_file())
            self.assertTrue(replication_table.is_file())
            self.assertIn(
                "DMH",
                replication_table.read_text(encoding="utf-8"),
            )
            self.assertIn(
                "Replication",
                replication_table.read_text(encoding="utf-8"),
            )
            mean_latex = mean_table.read_text(encoding="utf-8")
            self.assertIn(r"\multirow{2}{*}{1}", mean_latex)
            self.assertIn(r"\textbf{Total Energy (Wh)}", mean_latex)
            self.assertIn(r"DMH & 8000 & 20", mean_latex)


if __name__ == "__main__":
    unittest.main()
