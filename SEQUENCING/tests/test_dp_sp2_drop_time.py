import numpy as np
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mypackage.SP import DP_SP2
from mypackage.utils.objects import Location, Tote


class DPSP2DropTimeTests(unittest.TestCase):
    def test_drop_time_minimizes_sum_of_retrieval_drop_times(self):
        storage = SimpleNamespace(
            id="S",
            destination_loc=SimpleNamespace(position=1),
        )
        retrieval = SimpleNamespace(
            id="R",
            destination_loc=SimpleNamespace(position=2),
        )

        def fake_compute_costs(distances, position, tote):
            if tote is storage:
                return 0.0, 0.0, 10.0
            return (10.0 if position == 0 else 0.0), 1.0, 0.0

        with patch.object(DP_SP2, "compute_costs", fake_compute_costs):
            plan, _ = DP_SP2.solve_on_the_fly(
                [(0.0, float("inf"))],
                {},
                [storage],
                [retrieval],
                tier=0,
                pareto_choice="drop_time_min",
            )

        self.assertEqual([tote.id for tote, _ in plan], ["R", "S"])
        self.assertEqual(plan[0][1][1], 1.0)

    def test_storage_pickup_is_not_before_interval_start(self):
        storage = SimpleNamespace(
            id="S",
            destination_loc=SimpleNamespace(position=1),
        )

        with patch.object(
            DP_SP2,
            "compute_costs",
            return_value=(0.0, 0.0, 10.0),
        ):
            plan, _ = DP_SP2.solve_on_the_fly(
                [(5.0, 10.0)],
                {},
                [storage],
                [],
                tier=0,
            )

        self.assertEqual(plan[0][1][0], 5.0)

    def test_storage_pickup_after_interval_end_has_no_valid_dp_state(self):
        storage = SimpleNamespace(
            id="S",
            destination_loc=SimpleNamespace(position=1),
        )

        with patch.object(
            DP_SP2,
            "compute_costs",
            return_value=(0.0, 6.0, 10.0),
        ):
            with self.assertRaisesRegex(
                ValueError, "No feasible SP2 schedule"
            ):
                DP_SP2.solve_on_the_fly(
                    [(0.0, 5.0)],
                    {},
                    [storage],
                    [],
                    tier=0,
                )

    def test_able_storage_lateness_extends_pickup_deadline(self):
        storage = SimpleNamespace(
            id="S",
            destination_loc=SimpleNamespace(position=1),
        )

        with patch.object(
            DP_SP2,
            "compute_costs",
            return_value=(0.0, 6.0, 10.0),
        ):
            plan, _ = DP_SP2.solve_on_the_fly(
                [(0.0, 5.0)],
                {},
                [storage],
                [],
                tier=0,
                able_S_lateness=True,
            )

        self.assertEqual(plan[0][1][0], 6.0)

    def test_compute_costs_returns_each_command_duration_not_finish_times(self):
        tote = Tote(
            id="T",
            product="P",
            weight=12.0,
            initial_location=Location(0, "left", 0, 2),
            destination_location=Location(0, "left", 0, 3),
        )
        simulation = Mock()
        simulation.compute_energy_segments.return_value = SimpleNamespace(
            E_total_kWh=0.25,
            T_tr_seg=np.array([2.0, 3.0]),
            T_pr_seg=np.array([0.5, 0.25]),
            wait_times=np.array([100.0, 0.0]),
            initial_wait=500.0,
        )

        distances = np.array(
            [
                [0.0, 1.0, 3.0],
                [1.0, 0.0, 2.0],
                [3.0, 2.0, 0.0],
            ]
        )
        with patch.object(
            DP_SP2,
            "navette",
            return_value=simulation,
        ) as navette_factory:
            costs = DP_SP2.compute_costs(distances, 1, tote)

        self.assertEqual(costs, (0.25, 2.5, 3.25))
        travels, masses = navette_factory.call_args.args[:2]
        self.assertEqual(travels[1][0], 1.0)
        self.assertEqual(travels[2][0], 3.0)
        self.assertEqual(masses, [0, tote.weight])


if __name__ == "__main__":
    unittest.main()
