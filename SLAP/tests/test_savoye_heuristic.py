import unittest
from unittest.mock import Mock

from pySlap.SL.SLP import SLP1_2


class ToteStub:
    def __init__(self, product):
        self.product = product


class SavoyeHeuristicTests(unittest.TestCase):
    def setUp(self):
        self.solver = SLP1_2.__new__(SLP1_2)
        self.first_position = (1, "left", 1, 2)
        self.second_position = (1, "right", 1, 2)
        self.reserved = set()
        self.totes = [ToteStub("p1"), ToteStub("p2")]

        def candidate_positions(totes):
            position = next(
                position
                for position in (self.first_position, self.second_position)
                if position not in self.reserved
            )
            return {totes[0]: [position]}

        def reserve(aisle, rack, tier, loc):
            position = (aisle, rack, tier, loc)
            self.assertNotIn(position, self.reserved)
            self.reserved.add(position)

        self.solver._compute_k_first_possible_positions = Mock(
            side_effect=candidate_positions
        )
        self.solver._reserve_position = Mock(side_effect=reserve)
        self.solver._update_possible_tiers_after_assignment = Mock()

    def test_selects_and_reserves_best_candidate_for_each_tote_in_order(self):
        chosen_locs = self.solver._Savoye(self.totes)

        self.assertEqual(
            chosen_locs,
            {
                self.totes[0]: self.first_position,
                self.totes[1]: self.second_position,
            },
        )
        self.assertEqual(
            [call.args[0] for call in self.solver._compute_k_first_possible_positions.call_args_list],
            [[self.totes[0]], [self.totes[1]]],
        )
        self.assertEqual(self.solver._reserve_position.call_count, 2)
        self.assertEqual(
            [
                call.args
                for call in self.solver._update_possible_tiers_after_assignment.call_args_list
            ],
            [(1, self.totes[0]), (1, self.totes[1])],
        )

    def test_raises_if_no_candidate_position_is_available(self):
        self.solver._compute_k_first_possible_positions.side_effect = (
            lambda totes: {totes[0]: []}
        )

        with self.assertRaisesRegex(ValueError, "No available Savoye position"):
            self.solver._Savoye(self.totes[:1])

        self.solver._reserve_position.assert_not_called()
        self.solver._update_possible_tiers_after_assignment.assert_not_called()


if __name__ == "__main__":
    unittest.main()
