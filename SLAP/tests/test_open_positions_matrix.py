import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pySlap.F.objects import Position
from pySlap.SL.SLP import SLP1_2


class OpenPositionsMatrixTests(unittest.TestCase):
    def test_open_mask_repeats_rows_and_uses_ordered_position_columns(self):
        open_position = Position(1, "right", 1, 1)
        closed_position = Position(1, "left", 1, 2)
        totes = [
            SimpleNamespace(product="p1"),
            SimpleNamespace(product="p2"),
        ]
        solver = SLP1_2.__new__(SLP1_2)
        solver.instance = SimpleNamespace(
            aisles=[1],
            positions=[closed_position, open_position],
            classes_to_products={"p1": "A", "p2": "B"},
            etat=SimpleNamespace(
                open_positions_in_aisle=lambda aisle: [open_position]
            ),
            savoye_rank=lambda: {},
        )

        with (
            patch("pySlap.SL.SLP.class_criterion", return_value=np.zeros((2, 2))),
            patch("pySlap.SL.SLP.weight_criterion", return_value=np.zeros((2, 2))),
        ):
            result = solver._aff_measure(
                totes,
                probs=None,
                method="Savoye",
                weights=np.ones(2),
                grad=0,
                ordered_positions=[closed_position, open_position],
            )

        expected = np.array([[-(10**4), 0], [-(10**4), 0]])
        np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()
