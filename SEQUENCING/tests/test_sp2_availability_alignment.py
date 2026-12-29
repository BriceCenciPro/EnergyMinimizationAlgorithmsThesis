import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mypackage.SP.SP2 import ConstrainedPDPWTW, SP2
from mypackage.utils.create_instances import Instance, InstanceConfig
from mypackage.utils.objects import Location, Tote
from mypackage.utils.simulation import Simul


class SP2AvailabilityAlignmentTests(unittest.TestCase):
    def test_constructed_dp_plans_keep_independent_aligned_availability(self):
        storage = Tote(
            id="S1",
            product="P",
            weight=12.0,
            initial_location=Location(1, "right", 1, 1),
            destination_location=Location(1, "right", 1, 2),
        )
        storage.temp["drop_SP1"] = 10.0
        retrieval = Tote(
            id="R1",
            product="P",
            weight=12.0,
            initial_location=Location(1, "right", 1, 3),
            destination_location=Location(1, "right", 1, 1),
        )
        distances = np.array(
            [
                [0.0, 1.0, 2.0],
                [1.0, 0.0, 1.0],
                [2.0, 1.0, 0.0],
            ]
        )
        model = ConstrainedPDPWTW(
            locs=[1, 2, 3],
            aisle=1,
            tier=1,
            coordinates={},
            S_totes=[storage],
            R_totes=[retrieval],
            distances=distances,
        )
        plan = [(storage, None), (retrieval, None)]

        constructed_plans = [model._construct(plan) for _ in range(2)]

        self.assertIsNot(constructed_plans[0][0], constructed_plans[1][0])
        for shuttle, availability_times, _ in constructed_plans:
            self.assertEqual(len(shuttle.moves), len(availability_times))
            Simul(None, distances)._shuttle(
                shuttle,
                availability_times=availability_times,
            )

    def test_fcfs_availability_times_match_commands_and_simulate(self):
        for request_count in (1, 8):
            for cycle in ("SC", "DC"):
                with self.subTest(request_count=request_count, cycle=cycle):
                    instance = Instance(
                        rack_shape=(10, 10),
                        nb_storages=request_count,
                        nb_retrievals=request_count,
                        config=InstanceConfig(
                            nb_aisles=1,
                            seed=42,
                            due_date_scale=10**5,
                        ),
                    )
                    solution = SP2(
                        instance=instance,
                        method="TP",
                    ).solve(method="FCFS", cycle=cycle)

                    for aisle in solution.aisles:
                        for tier in solution.tiers:
                            moves = solution.shuttles[aisle][tier].moves
                            availability = solution.availability_times[aisle][tier]
                            self.assertEqual(
                                len(availability or []),
                                len(moves),
                                f"Availability count mismatch on aisle {aisle}, "
                                f"tier {tier}.",
                            )

                    energy, elapsed, _ = Simul(
                        solution, instance.distances
                    ).process()
                    self.assertGreaterEqual(energy, 0)
                    self.assertGreaterEqual(elapsed, 0)


if __name__ == "__main__":
    unittest.main()
