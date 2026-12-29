import unittest

import numpy as np

from pySlap.F.create_instances import Position
from pySlap.F.objects import Tote
from pySlap.SL.affinity_criteria import weight_criterion


class WeightCriterionTests(unittest.TestCase):
    def setUp(self):
        self.totes = [
            Tote("t1", "p1", 10),
            Tote("t2", "p2", 30),
        ]
        self.positions = [
            Position(1, "left", 1, 1),
            Position(1, "left", 1, 3),
            Position(1, "right", 2, 4),
        ]

    def test_energy_matrix_is_min_max_normalized(self):
        matrix = weight_criterion(self.totes, self.positions)

        self.assertEqual(matrix.shape, (2, 3))
        self.assertTrue(np.all(matrix >= 0))
        self.assertTrue(np.all(matrix <= 1))
        self.assertAlmostEqual(float(np.min(matrix)), 0.0)
        self.assertAlmostEqual(float(np.max(matrix)), 1.0)

    def test_constant_matrix_normalizes_to_zeros(self):
        matrix = weight_criterion(
            [Tote("t1", "p1", 10)],
            [Position(1, "left", 1, 1)],
        )

        np.testing.assert_array_equal(matrix, [[0.0]])

    def test_empty_inputs_preserve_two_dimensional_shape(self):
        self.assertEqual(weight_criterion([], self.positions).shape, (0, 3))
        self.assertEqual(weight_criterion(self.totes, []).shape, (2, 0))


if __name__ == "__main__":
    unittest.main()
