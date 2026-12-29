import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "without_due_dates"))

import SPP_vs_opt as experiment


class SPPVsOptExportTests(unittest.TestCase):
    def test_exports_means_replications_and_positive_energy_savings(self):
        routes_used = []
        simulated_distances = []
        solution_metrics = {
            (None, "Cplex"): (10.0, 10.0),
            ("4", "Cplex"): (12.0, 12.0),
            ("2", "DMH"): (8.0, 8.0),
        }

        class FakeSP3:
            def __init__(self, _instance, routes=None):
                self.routes = routes
                routes_used.append(routes)

            def solve(self, method, SPPS_method, **_kwargs):
                energy, total_time = solution_metrics[
                    (self.routes, SPPS_method)
                ]
                return SimpleNamespace(
                    exec_time=0.5,
                    energy=energy,
                    total_time=total_time,
                )

        class FakeSimul:
            def __init__(self, solution, distances):
                self.solution = solution
                simulated_distances.append(distances)

            def process(self):
                return self.solution.energy, self.solution.total_time * 60

        fake_instance = SimpleNamespace(
            R_totes=[SimpleNamespace(temp={})],
            distances=object(),
        )
        with tempfile.TemporaryDirectory() as output_dir:
            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(
                        experiment,
                        "InstanceConfig",
                        side_effect=lambda **kwargs: kwargs,
                    )
                )
                instance_factory = stack.enter_context(
                    patch.object(
                        experiment, "Instance", return_value=fake_instance
                    )
                )
                stack.enter_context(patch.object(experiment, "SP3", FakeSP3))
                stack.enter_context(patch.object(experiment, "Simul", FakeSimul))
                mean_results, details = experiment.run_experiment(output_dir)

            self.assertIn("4", routes_used)
            self.assertIn("2", routes_used)
            self.assertEqual(len(simulated_distances), 150)
            self.assertTrue(
                all(distance is fake_instance.distances for distance in simulated_distances)
            )
            self.assertEqual(len(mean_results), 15)
            self.assertEqual(len(details), 150)
            self.assertEqual(
                set(mean_results["Number of totes"]),
                {8, 12, 16, 20, 24},
            )
            self.assertEqual(instance_factory.call_count, 50)
            self.assertEqual(
                Counter(
                    call.kwargs["nb_retrievals"]
                    for call in instance_factory.call_args_list
                ),
                {8: 10, 12: 10, 16: 10, 20: 10, 24: 10},
            )
            for call in instance_factory.call_args_list:
                self.assertEqual(call.kwargs["rack_shape"], (20, 20))
                self.assertEqual(call.kwargs["nb_storages"], 0)
            self.assertEqual(set(details["Replication"]), set(range(1, 11)))
            dmh_details = details[details["Method"] == "DMH"]
            self.assertTrue(
                (dmh_details["Energy gap with optimal"] == 20.0).all()
            )
            spp4_details = details[details["Method"] == "SPP-4"]
            self.assertTrue(
                (spp4_details["Energy gap with optimal"] == -20.0).all()
            )

            mean_csv = Path(output_dir) / "SPP_vs_SPP-4_vs_DMH.csv"
            details_csv = (
                Path(output_dir)
                / "SPP_vs_SPP-4_vs_DMH_all_replications.csv"
            )
            self.assertEqual(len(pd.read_csv(mean_csv)), 15)
            self.assertEqual(len(pd.read_csv(details_csv)), 150)
            for table_name in (
                "SPP_vs_SPP-4_vs_DMH.tex",
                "SPP_vs_SPP-4_vs_DMH_all_replications.tex",
            ):
                self.assertTrue((Path(output_dir) / table_name).is_file())
            mean_latex = (
                Path(output_dir) / "SPP_vs_SPP-4_vs_DMH.tex"
            ).read_text(encoding="utf-8")
            self.assertIn(r"\multirow{3}{*}{1}", mean_latex)
            self.assertIn(r"\textbf{Energy (Wh)}", mean_latex)
            self.assertIn("DMH & 8000 & 20", mean_latex)


if __name__ == "__main__":
    unittest.main()
