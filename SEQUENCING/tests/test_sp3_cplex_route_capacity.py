import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mypackage.SP.SP3 import CplexSP3, SPPS
from mypackage.utils.create_instances import Instance, InstanceConfig


class SP3CplexRouteCapacityTests(unittest.TestCase):
    def test_spps_passes_tier_capacity_to_cplex(self):
        model = SPPS([], {}, routes="4")

        with patch.object(CplexSP3, "solve", return_value={"Subsets": []}) as solve:
            model.solve(
                SPP_method="Cplex",
                buffer_limit=False,
                batch_cost="FCFS",
                alpha=100,
                nb_totes_tier=4,
                perc_diff=100,
            )

        solve.assert_called_once_with(False, "FCFS", 4)

    def test_cplex_uses_configured_capacity_for_route_generation(self):
        instance = Instance(
            rack_shape=(20, 20),
            nb_retrievals=8,
            config=InstanceConfig(
                nb_aisles=1,
                seed=42,
                due_date_scale=10**5,
            ),
        )
        totes = instance.R_totes
        self.assertEqual(
            max(
                sum(tote.destination_loc.position == position for tote in totes)
                for position in {
                    tote.destination_loc.position for tote in totes
                }
            ),
            3,
        )

        fake_model = Mock()
        fake_model.binary_var.side_effect = lambda name: name
        fake_model.solve.return_value = SimpleNamespace(
            get_value=lambda _variable: 1
        )

        with patch("mypackage.SP.SP3.Model", return_value=fake_model), patch.object(
            CplexSP3, "_cost", return_value=(0, 0)
        ):
            solution = CplexSP3(
                totes,
                instance.distances,
                routes="4",
            ).solve(
                buffer_limit=False,
                batch_cost="FCFS",
                nb_totes_tier=4,
            )

        self.assertEqual(len(solution["Subsets"]), 70)

    def test_cplex_returns_selected_totes_in_the_costed_order(self):
        instance = Instance(
            rack_shape=(20, 20),
            nb_retrievals=4,
            config=InstanceConfig(nb_aisles=1, seed=42),
        )
        totes = instance.R_totes
        for index, tote in enumerate(totes):
            tote.temp["drop_SP2"] = float(len(totes) - index)

        fake_model = Mock()
        fake_model.binary_var.side_effect = lambda name: name
        fake_model.solve.return_value = SimpleNamespace(
            get_value=lambda _variable: 1
        )

        with patch("mypackage.SP.SP3.Model", return_value=fake_model), patch.object(
            CplexSP3, "_cost", return_value=(1.0, 2.0)
        ):
            solution = CplexSP3(
                totes,
                instance.distances,
                routes="4",
            ).solve(
                buffer_limit=False,
                batch_cost="FCFS",
                nb_totes_tier=4,
            )

        self.assertEqual(
            solution["Subsets"][0],
            sorted(totes, key=lambda tote: tote.temp["drop_SP2"]),
        )


if __name__ == "__main__":
    unittest.main()
