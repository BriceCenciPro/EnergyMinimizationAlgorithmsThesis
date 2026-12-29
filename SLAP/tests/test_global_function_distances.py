import unittest

import numpy as np

from pySlap.F.global_functions import (
    all_distances,
    compute_coordinates,
    convert_moves,
    distance_positions,
)


class DistanceConversionTests(unittest.TestCase):
    def setUp(self):
        self.coordinates = compute_coordinates(3, 3) | {-1: (-1, 1)}
        self.distances = all_distances(self.coordinates)

    def test_distance_matrix_keeps_total_distances_and_axis_components(self):
        source = self.coordinates[3]
        destination = self.coordinates[4]
        horizontal, vertical = distance_positions((source, destination))

        self.assertAlmostEqual(self.distances[2, 3], abs(horizontal) + abs(vertical))
        self.assertAlmostEqual(
            abs(self.distances.horizontal_deltas[2, 3]),
            horizontal,
        )
        self.assertAlmostEqual(
            abs(self.distances.vertical_deltas[2, 3]),
            vertical,
        )

    def test_move_commands_use_axis_specific_signed_deltas(self):
        elevator_commands, _ = convert_moves(
            [(3, 4)],
            self.distances,
            "elevator",
        )
        shuttle_commands, _ = convert_moves(
            [(3, 4)],
            self.distances,
            "shuttle",
        )

        self.assertAlmostEqual(elevator_commands[-1], -1.64)
        self.assertAlmostEqual(shuttle_commands[-1, 0], 1.02)

    def test_reverse_move_reverses_both_axis_directions(self):
        elevator_commands, _ = convert_moves(
            [(4, 3)],
            self.distances,
            "elevator",
        )
        shuttle_commands, _ = convert_moves(
            [(4, 3)],
            self.distances,
            "shuttle",
        )

        self.assertAlmostEqual(elevator_commands[-1], 1.64)
        self.assertAlmostEqual(shuttle_commands[-1, 0], -1.02)

    def test_special_start_location_has_correct_vertical_direction(self):
        elevator_commands, _ = convert_moves(
            [(-1, 1)],
            self.distances,
            "elevator",
        )
        reverse_commands, _ = convert_moves(
            [(1, -1)],
            self.distances,
            "elevator",
        )

        self.assertAlmostEqual(elevator_commands[-1], 0.05)
        self.assertAlmostEqual(reverse_commands[-1], -0.05)


if __name__ == "__main__":
    unittest.main()
