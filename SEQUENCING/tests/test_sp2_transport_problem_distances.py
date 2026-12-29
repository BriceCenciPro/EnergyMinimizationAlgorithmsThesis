import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mypackage.SP.SP2 import SAFE_MAX, SingleObjTP, TransportProblem
from mypackage.utils.objects import Location, Shuttle, Tote


class TransportProblemDistanceTests(unittest.TestCase):
    def test_tp_route_does_not_return_to_tier_after_final_storage(self):
        tote = Tote(
            id="S_1",
            product="P_1",
            weight=10,
            initial_location=Location(1, "right", 1, 1),
            destination_location=Location(1, "right", 1, 5),
        )
        transport_problem = SingleObjTP.__new__(SingleObjTP)
        transport_problem.tier = 1
        transport_problem.S_totes = [tote]
        transport_problem.R_totes = []
        shuttle = Shuttle(aisle_id=1, tier=1, position=1)

        transport_problem._construct_route(
            [("VS", "bt"), ("S_1", "VE")],
            shuttle,
        )

        self.assertEqual(len(shuttle.moves), 1)
        self.assertEqual(shuttle.moves[0][:2], (1, 5))

    def test_distance_costs_use_numpy_location_matrix(self):
        transport_problem = TransportProblem.__new__(TransportProblem)
        transport_problem.S_totes = [
            SimpleNamespace(
                id="S",
                destination_loc=SimpleNamespace(position=3),
            )
        ]
        transport_problem.R_totes = [
            SimpleNamespace(
                id="R1",
                initial_loc=SimpleNamespace(position=2),
            ),
            SimpleNamespace(
                id="R2",
                initial_loc=SimpleNamespace(position=4),
            ),
        ]
        transport_problem.tier = 1
        transport_problem.distances = np.array(
            [
                [0.0, 1.0, 2.0, 3.0],
                [1.0, 0.0, 1.0, 2.0],
                [2.0, 1.0, 0.0, 1.0],
                [3.0, 2.0, 1.0, 0.0],
            ]
        )

        transport_problem._define_TP_distances()

        np.testing.assert_array_equal(
            transport_problem.D,
            np.array(
                [
                    [1.0, 3.0, 0.0, SAFE_MAX],
                    [1.0, 1.0, 2.0, 0.0],
                    [1.0, 3.0, 0.0, SAFE_MAX],
                    [SAFE_MAX, SAFE_MAX, 0.0, 0.0],
                ]
            ),
        )


if __name__ == "__main__":
    unittest.main()
