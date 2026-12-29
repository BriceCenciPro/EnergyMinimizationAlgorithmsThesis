import math
import unittest
from types import SimpleNamespace

from mypackage.SP.SP1 import SP1
from mypackage.utils.objects import Conveyor, Location, Tote


def _make_storage_totes(count):
    return [
        Tote(
            id=f"S{index}",
            product="product",
            weight=10,
            destination_location=Location(
                aisle=1,
                side="right",
                tier=index + 1,
                position=index + 1,
            ),
        )
        for index in range(count)
    ]


class ConveyorTests(unittest.TestCase):
    def test_arrival_times_are_assigned_in_groups_of_four(self):
        totes = _make_storage_totes(9)

        arrivals = Conveyor().solve(totes)

        self.assertEqual(
            arrivals,
            [125.0] * 4 + [135.0] * 4 + [145.0],
        )

    def test_conveyor_rejects_non_positive_speed(self):
        with self.assertRaises(ValueError):
            Conveyor(speed=0)

    def test_sp1_waits_for_each_batch_to_reach_the_elevator(self):
        totes = _make_storage_totes(5)
        instance = SimpleNamespace(
            S_totes=totes,
            S_waves=[totes],
            nb_aisles=1,
            distances=None,
        )

        solution = SP1(
            instance,
            conveyor=Conveyor(speed=0.8, length=8, tprep=10),
        ).solve(method="FCFS")

        self.assertEqual(solution.start_time[1], 10.0)
        self.assertEqual(solution.availability_times[1][4], 20.0)
        self.assertTrue(
            all(
                math.isnan(availability_time)
                for index, availability_time in enumerate(
                    solution.availability_times[1]
                )
                if index != 4
            )
        )


if __name__ == "__main__":
    unittest.main()
