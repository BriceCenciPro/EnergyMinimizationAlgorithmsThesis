import unittest
from types import SimpleNamespace

from pySlap.SQ.SP1 import SP1


class PositionFirstTests(unittest.TestCase):
    def setUp(self):
        self.solver = SP1.__new__(SP1)
        self.solver.configs = {
            1: ["up", "up", "down", "down"],
            2: ["up", "down", "up", "down"],
            3: ["down", "up", "up", "down"],
        }
        self.solver.possible_routes = {
            1: [[0, 2, 1, 3], [0, 1, 2, 3], [2, 0, 1, 3],
                [2, 3, 0, 1], [0, 2, 3, 1], [2, 0, 3, 1]],
            2: [[0, 1, 3, 2], [1, 0, 2, 3], [1, 0, 3, 2],
                [1, 3, 0, 2]],
            3: [[0, 3, 1, 2], [1, 2, 0, 3]],
        }

    @staticmethod
    def _totes_at_tiers(tiers):
        return [
            SimpleNamespace(destination_loc=SimpleNamespace(tier=tier))
            for tier in tiers
        ]

    def test_selects_best_available_tier_order(self):
        totes = self._totes_at_tiers([4, 1, 3, 2])

        config, route = self.solver._P_first(totes)

        actual_order = tuple(totes[index].destination_loc.tier for index in route)
        available_orders = [
            tuple(totes[index].destination_loc.tier for index in candidate_route)
            for config_id in self.solver.configs
            for candidate_route in self.solver.possible_routes[config_id]
        ]
        self.assertEqual(actual_order, min(available_orders))
        self.assertIn(config, self.solver.configs.values())
        self.assertIn(route, self.solver.possible_routes[
            next(key for key, value in self.solver.configs.items() if value == config)
        ])

    def test_partial_batch_ignores_route_indexes_without_totes(self):
        totes = self._totes_at_tiers([3, 1])

        config, route = self.solver._P_first(totes)

        actual_order = tuple(
            totes[index].destination_loc.tier
            for index in route
            if index < len(totes)
        )
        available_orders = [
            tuple(
                totes[index].destination_loc.tier
                for index in candidate_route
                if index < len(totes)
            )
            for config_id in self.solver.configs
            for candidate_route in self.solver.possible_routes[config_id]
        ]
        self.assertEqual(actual_order, min(available_orders))
        self.assertEqual(len(actual_order), len(totes))

    def test_rejects_empty_or_oversized_batches(self):
        with self.assertRaises(ValueError):
            self.solver._P_first([])
        with self.assertRaises(ValueError):
            self.solver._P_first(self._totes_at_tiers([1, 2, 3, 4, 5]))


if __name__ == "__main__":
    unittest.main()
