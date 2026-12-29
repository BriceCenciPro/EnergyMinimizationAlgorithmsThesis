import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "without_due_dates"))

try:
    from pyblossom_v2 import PerfectMatching
except ImportError:
    pyblossom_shim = types.ModuleType("pyblossom_v2")
    pyblossom_shim.PerfectMatching = type("PerfectMatching", (), {})
    sys.modules["pyblossom_v2"] = pyblossom_shim

import main as experiment


class WithoutDueDatesMainTests(unittest.TestCase):
    def test_instance_specs_use_inclusive_b_bounds(self):
        self.assertTrue(experiment.INSTANCE_SPECS)
        self.assertTrue(
            all(
                experiment.B_MIN <= spec.b <= experiment.B_MAX
                for spec in experiment.INSTANCE_SPECS
            )
        )

    def test_lph_uses_energy_min_pareto_choice_in_backprop_order(self):
        tote = SimpleNamespace(temp={})
        instance = SimpleNamespace(
            totes=[tote],
            R_totes=[tote],
            distances={},
        )
        sp1_solution = SimpleNamespace(exec_time=0.1)
        sp2_solution = SimpleNamespace(exec_time=0.2)
        sp3_solution = SimpleNamespace(
            exec_time=0.3,
            _update_availability_times=Mock(),
        )
        sp1_solver = Mock()
        sp1_solver.return_value.solve.return_value = sp1_solution
        sp2_solver = Mock()
        sp2_solver.return_value.solve.return_value = sp2_solution
        sp3_solver = Mock()
        sp3_solver.return_value.solve.return_value = sp3_solution
        simulated_solutions = []

        class FakeSimul:
            def __init__(self, solution, _distances):
                self.solution = solution

            @staticmethod
            def reset_pickup_drop_times(_totes):
                return None

            def process(self):
                simulated_solutions.append(self.solution)
                energies = {
                    id(sp1_solution): 1.0,
                    id(sp2_solution): 2.0,
                    id(sp3_solution): 3.0,
                }
                if self.solution is sp2_solution:
                    return energies[id(self.solution)], 0.0, 0.0
                return energies[id(self.solution)], 0.0

        with (
            patch.object(experiment, "SP1", sp1_solver),
            patch.object(experiment, "SP2", sp2_solver),
            patch.object(experiment, "SP3", sp3_solver),
            patch.object(experiment, "Simul", FakeSimul),
        ):
            metrics = experiment._run_lph(instance, seed=41)

        sp1_solver.assert_called_once_with(
            instance,
            conveyor=experiment.SP1_CONVEYOR,
        )
        sp1_solver.return_value.solve.assert_called_once_with(method="Optimal")
        sp3_solver.assert_called_once_with(instance, routes="2")
        sp3_solver.return_value.solve.assert_called_once_with(
            method="SPPS",
            SPPS_method="DMH",
            buffer_limit=False,
            batch_cost="Optimal",
            double_load=False,
            alpha=experiment.DMH_ALPHA,
            nb_totes_tier=experiment.DMH_NB_TOTES_TIER,
            perc_diff=experiment.DMH_PERC_DIFF,
        )
        sp2_solver.assert_called_once_with(instance, method="PDPWTW")
        sp2_solver.return_value.solve.assert_called_once_with(
            method="DP",
            pareto_choice="energy_min",
            able_S_lateness=True,
        )
        self.assertEqual(
            simulated_solutions,
            [sp1_solution, sp3_solution, sp2_solution, sp3_solution],
        )
        self.assertAlmostEqual(metrics["Total Energy (kWh)"], 6.0)
        self.assertAlmostEqual(metrics["Execution time (s)"], 0.6)
        self.assertIn("drop_SP2", tote.temp)

    def test_latex_table_shows_category_means_to_one_decimal(self):
        samples = (
            (1, 0.1, 1.0, 0.2, 0.8),
            (2, 0.3, 2.0, 0.4, 1.0),
        )
        rows = []
        for size_class in ("small", "medium", "large"):
            for instance_index in (1, 2):
                for (
                    replication,
                    fcfs_cpu,
                    fcfs_energy,
                    lph_cpu,
                    lph_energy,
                ) in samples:
                    for method, cpu_time, energy in (
                        ("FCFS", fcfs_cpu, fcfs_energy),
                        ("LPH", lph_cpu, lph_energy),
                    ):
                        rows.append(
                            {
                                "Instance type": (
                                    f"{size_class}_{instance_index:02d}"
                                ),
                                "Size class": size_class,
                                "b": 0.05,
                                "Rack shape": "(4, 100)",
                                "Positions": 400,
                                "Retrievals": 5,
                                "Storages": 5,
                                "Replication": replication,
                                "Seed": 40 + replication,
                                "Method": method,
                                "Total Energy (kWh)": energy,
                                "Execution time (s)": cpu_time,
                                "Energy savings (%)": 0.0,
                            }
                        )

        with tempfile.TemporaryDirectory() as output_dir:
            results_csv = Path(output_dir) / "results.csv"
            output_tex = Path(output_dir) / "table.tex"
            pd.DataFrame(rows).to_csv(results_csv, index=False)
            latex = experiment.generate_latex_table(results_csv, output_tex)

            self.assertTrue(output_tex.is_file())
            self.assertEqual(latex.count(r"\multirow{2}{*}"), 5)
            self.assertIn(r"\multirow{2}{*}{Small}", latex)
            self.assertIn(r"\multirow{2}{*}{Medium}", latex)
            self.assertIn(r"\multirow{2}{*}{Large}", latex)
            self.assertNotIn("small_01", latex)
            self.assertIn(
                "Instance} & \\multirow{2}{*}{Method} "
                "& CPU time (s) & Energy consumption (Wh) "
                "& $\\Delta E$ (\\%)",
                latex,
            )
            self.assertIn(r"\resizebox{8.4cm}{!}{%", latex)
            self.assertTrue(
                latex.index(r"\end{tabular}")
                < latex.index("\n}\n")
                < latex.index(r"\caption")
            )
            self.assertIn(
                r"\multirow{2}{*}{Small} & FCFS & 0.2 & 1500.0 & -- \\",
                latex,
            )
            self.assertIn(
                r" & LPH & 0.3 & 900.0 & 35.0 \\",
                latex,
            )
            self.assertNotIn("min & mean & max", latex)
            self.assertNotIn("Makespan", latex)

    def test_run_experiment_writes_paired_results_and_mean_csv(self):
        specs = tuple(
            SimpleNamespace(
                instance_id=f"{size_class}_01",
                size_class=size_class,
                b=0.25,
                rack_shape=(20, 20),
                nb_positions=400,
                nb_retrievals=5,
                nb_storages=5,
                seed=42 + index * 100,
            )
            for index, size_class in enumerate(
                ("small", "medium", "large")
            )
        )
        fcfs_values = iter(
            {"Total Energy (kWh)": energy, "Execution time (s)": runtime}
            for energy, runtime in ((10.0, 1.0), (20.0, 2.0)) * 3
        )
        lph_values = iter(
            {"Total Energy (kWh)": energy, "Execution time (s)": runtime}
            for energy, runtime in ((8.0, 3.0), (10.0, 4.0)) * 3
        )
        with tempfile.TemporaryDirectory() as output_dir:
            with (
                patch.object(experiment, "INSTANCE_SPECS", specs),
                patch.object(experiment, "NB_REPLICATIONS", 2),
                patch.object(experiment, "Instance", return_value=object()),
                patch.object(experiment, "_run_fcfs", side_effect=lambda _: next(fcfs_values)),
                patch.object(experiment, "_run_lph", side_effect=lambda *_: next(lph_values)),
            ):
                all_results, mean_results = experiment.run_experiment(output_dir)

            self.assertEqual(len(all_results), 12)
            self.assertEqual(len(mean_results), 6)
            self.assertAlmostEqual(
                mean_results.loc[
                    (mean_results["Size class"] == "small")
                    & (mean_results["Method"] == "FCFS"),
                    "Total Energy (kWh)",
                ].iloc[0],
                15.0,
            )
            self.assertAlmostEqual(
                mean_results.loc[
                    (mean_results["Size class"] == "large")
                    & (mean_results["Method"] == "LPH"),
                    "Energy savings (%)",
                ].iloc[0],
                35.0,
            )
            self.assertTrue(
                (Path(output_dir) / "FCFS_vs_LPH_all_replications.csv").is_file()
            )
            self.assertTrue(
                (Path(output_dir) / "FCFS_vs_LPH_mean.csv").is_file()
            )
            self.assertTrue((Path(output_dir) / "FCFS_vs_LPH.tex").is_file())


if __name__ == "__main__":
    unittest.main()
