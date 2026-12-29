import unittest
from unittest.mock import patch

import numpy as np

from pySlap.F.create_instances import InstanceMatrix
from pySlap.F.global_functions import all_distances, compute_coordinates


class TimeMatrixTests(unittest.TestCase):
    def test_compute_time_matrix_combines_equipment_times_in_rack_order(self):
        instance = InstanceMatrix.__new__(InstanceMatrix)
        instance.nb_rows = 2
        instance.nb_cols = 3
        instance.distances = object()

        def elevator_time(moves, distances, get_time):
            self.assertIs(distances, instance.distances)
            self.assertTrue(get_time)
            return 0.0, moves[0][1] * 10.0

        def shuttle_time(moves, distances, get_time):
            self.assertIs(distances, instance.distances)
            self.assertTrue(get_time)
            return 0.0, float(moves[0][1])

        with (
            patch(
                "pySlap.F.create_instances.compute_energy_elevator_numba",
                side_effect=elevator_time,
            ) as elevator,
            patch(
                "pySlap.F.create_instances.compute_energy_shuttle",
                side_effect=shuttle_time,
            ) as shuttle,
        ):
            result = instance.compute_time_matrix()

        np.testing.assert_array_equal(
            result,
            np.array([[11.0, 33.0, 55.0], [22.0, 44.0, 66.0]]),
        )
        self.assertEqual(elevator.call_count, 6)
        self.assertEqual(shuttle.call_count, 6)

    def test_compute_time_matrix_runs_with_shared_energy_models(self):
        instance = InstanceMatrix.__new__(InstanceMatrix)
        instance.nb_rows = 2
        instance.nb_cols = 2
        coordinates = compute_coordinates(2, 2) | {-1: (-1, 1)}
        instance.distances = all_distances(coordinates)

        result = instance.compute_time_matrix()

        self.assertEqual(result.shape, (2, 2))
        self.assertTrue(np.all(np.isfinite(result)))
        self.assertTrue(np.all(result >= 0))


if __name__ == "__main__":
    unittest.main()
