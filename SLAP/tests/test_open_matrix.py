import unittest
from types import SimpleNamespace

import numpy as np

from pySlap.F.create_instances import InstanceMatrix
from pySlap.F.objects import Position


class OpenMatrixTests(unittest.TestCase):
    def test_returns_left_then_right_matrices(self):
        open_positions = [
            Position(1, "left", 1, 3),
            Position(1, "left", 2, 2),
            Position(1, "right", 1, 1),
            Position(1, "right", 2, 4),
        ]
        instance = InstanceMatrix.__new__(InstanceMatrix)
        instance.instance = SimpleNamespace(
            nb_rows=2,
            nb_cols=2,
            etat=SimpleNamespace(
                open_positions_in_aisle=lambda aisle: open_positions
            ),
        )

        left_matrix, right_matrix = instance.open_matrix(1)

        np.testing.assert_array_equal(
            left_matrix,
            np.array([[-1, 0], [0, -1]], dtype=np.int8),
        )
        np.testing.assert_array_equal(
            right_matrix,
            np.array([[0, -1], [-1, 0]], dtype=np.int8),
        )
        self.assertEqual(left_matrix.shape, (2, 2))
        self.assertEqual(right_matrix.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
