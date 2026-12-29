import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from pySlap.F.create_instances import Position
from pySlap.F.objects import Tote
from pySlap.SL.SLP import SLP1_2


class AmesTests(unittest.TestCase):
    def setUp(self):
        self.solver = SLP1_2.__new__(SLP1_2)
        positions = [
            Position(1, "right", 1, 2),
            Position(1, "left", 1, 4),
            Position(1, "left", 1, 2),
            Position(2, "left", 1, 1),
        ]
        self.solver.instance = SimpleNamespace(
            aisles=[1, 2],
            positions=positions,
            etat=SimpleNamespace(
                open_positions_in_aisle=lambda aisle: [
                    position for position in positions if position.aisle == aisle
                ]
            ),
        )
        initial_position = Position(1, "left", 1, 1)
        self.totes = [
            Tote(
                "t1", "p1", 10,
                initial_location=initial_position,
                destination_location=initial_position,
            ),
            Tote(
                "t2", "p2", 20,
                initial_location=initial_position,
                destination_location=initial_position,
            ),
        ]
        self.cost_matrix = np.array([
            [8.0, 1.0, 9.0],
            [1.0, 7.0, 9.0],
        ])
        self.solver._aff_measure = Mock(return_value=self.cost_matrix)

    def test_ames_passes_method_and_weights_to_affinity_measure(self):
        weights = np.array([0.2, 0.3, 0.5])

        self.solver._AMES(
            self.totes,
            np.array([0.4, 0.6]),
            aisle=1,
            method="Time",
            weights=weights,
        )

        self.solver._aff_measure.assert_called_once()
        args = self.solver._aff_measure.call_args.args
        self.assertIs(args[0], self.totes)
        self.assertEqual([position.aisle for position in args[1]], [1, 1, 1])
        np.testing.assert_array_equal(args[2], [0.4, 0.6])
        self.assertEqual(args[3], "Time")
        np.testing.assert_array_equal(args[4], weights)

    def test_ames_defaults_to_savoye_with_equal_weights(self):
        self.solver._AMES(self.totes, probs=None, aisle=1)

        args = self.solver._aff_measure.call_args.args
        self.assertEqual(args[3], "Savoye")
        np.testing.assert_array_equal(args[4], [1.0, 1.0])

    def test_ames_rejects_unknown_method(self):
        with self.assertRaisesRegex(ValueError, "method must be"):
            self.solver._AMES(
                self.totes,
                probs=None,
                aisle=1,
                method="unknown",
                weights=np.ones(2),
            )

        self.solver._aff_measure.assert_not_called()

    def test_aff_measure_rejects_wrong_number_of_weights(self):
        with self.assertRaisesRegex(ValueError, "weights must contain"):
            SLP1_2._aff_measure(
                self.solver,
                self.totes,
                self.solver.instance.positions[:3],
                probs=None,
                method="Savoye",
                weights=np.ones(3),
            )

    def test_ames_returns_assignments_for_selected_positions(self):
        chosen_locs = self.solver._AMES(
            self.totes,
            probs=None,
            aisle=1,
            method="Savoye",
            weights=np.ones(2),
        )

        self.assertEqual(
            chosen_locs,
            {
                self.totes[0]: (1, "left", 1, 4),
                self.totes[1]: (1, "left", 1, 2),
            },
        )
        
    def test_ames_returns_assignment_without_occupied_positions(self):
        positions = [
            Position(1, "right", 1, 2),
            Position(1, "left", 1, 4),
            Position(2, "left", 1, 1),
        ]
        self.solver.instance.positions = positions
        self.solver.instance.etat.open_positions_in_aisle = lambda aisle: (
            positions[:2] if aisle == 1 else positions[2:]
        )
        self.solver._aff_measure = Mock(
            return_value=np.array([[1.0, 9.0], [9.0, 1.0]])
        )
        chosen_locs = self.solver._AMES(
            self.totes,
            probs=None,
            aisle=1,
            method="Savoye",
            weights=np.ones(2),
        )

        self.assertEqual(
            chosen_locs,
            {
                self.totes[0]: (1, "left", 1, 4),
                self.totes[1]: (1, "right", 1, 2),
            },
        )

    def test_ames_uses_only_open_positions_in_requested_aisle(self):
        open_positions = self.solver.instance.etat.open_positions_in_aisle(1)
        open_positions.pop()
        self.solver.instance.etat.open_positions_in_aisle = lambda aisle: (
            open_positions if aisle == 1 else []
        )
        self.solver._aff_measure = Mock(
            return_value=np.array([[0.0, 1.0], [1.0, 0.0]])
        )

        chosen_locs = self.solver._AMES(self.totes, probs=None, aisle=1)

        self.assertEqual(len(chosen_locs), len(self.totes))
        self.assertEqual(
            {aisle for aisle, _, _, _ in chosen_locs.values()},
            {1},
        )
        self.assertTrue(
            set(chosen_locs.values()).issubset(
                {
                    (position.aisle, position.rack, position.tier, position.loc)
                    for position in open_positions
                }
            )
        )

    def test_ames_rejects_too_few_open_positions_in_aisle(self):
        open_positions = self.solver.instance.etat.open_positions_in_aisle(1)[:1]
        self.solver.instance.etat.open_positions_in_aisle = lambda aisle: open_positions

        with self.assertRaisesRegex(ValueError, "open positions in aisle 1"):
            self.solver._AMES(self.totes, probs=None, aisle=1)

        self.solver._aff_measure.assert_not_called()

    def test_solve_forwards_ames_parameters(self):
        probs = np.array([0.4, 0.6])
        weights = np.array([0.2, 0.3, 0.5])
        self.solver.heuristic = "AMES"
        self.solver.aisles = [1]
        self.solver.dispatch_among_aisles = Mock(return_value={1: []})
        self.solver._AMES = Mock(return_value={})

        self.solver.solve(probs, method="Time", weights=weights)

        self.solver._AMES.assert_called_once_with(
            [],
            probs,
            aisle=1,
            method="Time",
            weights=weights,
            grad=0,
        )

    def test_solve_uses_ames_parameter_defaults(self):
        self.solver.heuristic = "AMES"
        self.solver.aisles = [1]
        self.solver.dispatch_among_aisles = Mock(return_value={1: []})
        self.solver._AMES = Mock(return_value={})

        self.solver.solve()

        self.solver._AMES.assert_called_once_with(
            [],
            None,
            aisle=1,
            method="Savoye",
            weights=None,
            grad=0,
        )


if __name__ == "__main__":
    unittest.main()
