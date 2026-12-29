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

import SP1_vs_FCFS as experiment


class SP1VsFCFSOutputTests(unittest.TestCase):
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
        rows = [
            {
                "Instance": label,
                "b": factor,
                "Storages": 5,
                "Method": "SP1",
                "Total energy": 0.1,
                "Energy savings": 10.0,
                "Execution time": 0.2,
            }
            for label, factor in (
                ("below", 0.04),
                ("minimum", 0.05),
                ("maximum", 1.0),
                ("above", 1.01),
            )
        ]

        with tempfile.TemporaryDirectory() as output_dir:
            mean_csv = Path(output_dir) / "SP1_vs_FCFS.csv"
            replication_csv = (
                Path(output_dir) / "SP1_vs_FCFS_all_replications.csv"
            )
            pd.DataFrame(rows).to_csv(mean_csv, index=False)
            pd.DataFrame(
                [{**row, "Replication": 1} for row in rows]
            ).to_csv(replication_csv, index=False)

            with patch.object(
                experiment,
                "Instance",
                side_effect=AssertionError("only_plots must skip simulation"),
            ):
                experiment.run_experiment(output_dir, only_plots=True)

            for filename in (
                "SP1_vs_FCFS.tex",
                "SP1_vs_FCFS_all_replications.tex",
            ):
                latex = (Path(output_dir) / filename).read_text(
                    encoding="utf-8"
                )
                self.assertNotIn("below", latex)
                self.assertNotIn("above", latex)
                self.assertIn("minimum", latex)
                self.assertIn("maximum", latex)

    def test_run_writes_mean_and_per_replication_csv_and_tables(self):
        class FakeSP1:
            def __init__(self, _instance):
                pass

            def solve(self, method):
                if method == "Optimal":
                    return SimpleNamespace(
                        energy=80.0,
                        total_time=40.0,
                        exec_time=1.0,
                    )
                return SimpleNamespace(
                    energy=100.0,
                    total_time=60.0,
                    exec_time=2.0,
                )

        class FakeSimul:
            def __init__(self, solution, _distances):
                self.solution = solution

            def process(self):
                return self.solution.energy, self.solution.total_time

            @staticmethod
            def reset_pickup_drop_times(_totes):
                pass

        fake_instance = SimpleNamespace(distances={}, S_totes=[])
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
                stack.enter_context(patch.object(experiment, "Simul", FakeSimul))
                experiment.run_experiment(output_dir)

            mean_csv = Path(output_dir) / "SP1_vs_FCFS.csv"
            replication_csv = (
                Path(output_dir) / "SP1_vs_FCFS_all_replications.csv"
            )
            mean_results = pd.read_csv(mean_csv)
            replication_results = pd.read_csv(replication_csv)

            self.assertEqual(len(mean_results), 2)
            self.assertEqual(len(replication_results), 4)
            sp1_replications = replication_results[
                replication_results["Method"] == "SP1"
            ]
            self.assertEqual(len(sp1_replications), 2)
            self.assertTrue(
                (sp1_replications["Energy savings"] == 20.0).all()
            )
            self.assertTrue(
                (sp1_replications["Total time savings"] == 100 / 3).all()
            )

            mean_table = Path(output_dir) / "SP1_vs_FCFS.tex"
            replication_table = (
                Path(output_dir) / "SP1_vs_FCFS_all_replications.tex"
            )
            self.assertTrue(mean_table.is_file())
            self.assertTrue(replication_table.is_file())
            self.assertNotIn("Replication", mean_table.read_text(encoding="utf-8"))
            self.assertIn(r"\textbf{Energy (Wh)}", mean_table.read_text(encoding="utf-8"))
            self.assertIn(r"\textbf{$\Delta$E (\%)}", mean_table.read_text(encoding="utf-8"))
            self.assertIn(r"\textbf{CPU time (s)}", mean_table.read_text(encoding="utf-8"))
            self.assertIn(
                "Replication",
                replication_table.read_text(encoding="utf-8"),
            )


if __name__ == "__main__":
    unittest.main()
