import unittest
from types import SimpleNamespace

from pySlap.F.global_functions import _tote_dispersion


def make_instance(tiers, tote_tiers):
    totes = [
        SimpleNamespace(
            id=f"tote_{index}",
            current_loc=SimpleNamespace(tier=tier),
        )
        for index, tier in enumerate(tote_tiers)
    ]
    return SimpleNamespace(tiers=tiers, totes=totes)


class ToteDispersionTests(unittest.TestCase):
    def test_returns_zero_when_all_totes_are_on_one_tier(self):
        instance = make_instance([1, 2, 3], [2, 2, 2, 2])

        self.assertEqual(_tote_dispersion(instance), 0.0)

    def test_returns_one_when_totes_are_evenly_distributed(self):
        instance = make_instance([1, 2, 3], [1, 2, 3, 1, 2, 3])

        self.assertEqual(_tote_dispersion(instance), 1.0)

    def test_unattainable_even_distribution_stays_below_one(self):
        instance = make_instance([1, 2, 3], [1, 1, 2, 3])

        self.assertAlmostEqual(_tote_dispersion(instance), 0.9375)

    def test_returns_zero_when_there_are_no_totes_or_only_one_tier(self):
        self.assertEqual(_tote_dispersion(make_instance([1, 2], [])), 0.0)
        self.assertEqual(_tote_dispersion(make_instance([1], [1, 1])), 0.0)

    def test_rejects_totes_assigned_to_an_unknown_tier(self):
        instance = make_instance([1, 2], [3])

        with self.assertRaises(ValueError):
            _tote_dispersion(instance)


if __name__ == "__main__":
    unittest.main()
