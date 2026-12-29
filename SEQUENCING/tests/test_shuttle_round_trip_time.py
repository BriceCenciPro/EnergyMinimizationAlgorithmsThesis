import unittest

from mypackage.utils.global_functions import compute_shuttle_round_trip_time


class ShuttleRoundTripTimeTests(unittest.TestCase):
    def test_round_trip_uses_outbound_and_return_travel(self):
        travel_time = compute_shuttle_round_trip_time(5.0)

        self.assertIs(type(travel_time), float)
        self.assertAlmostEqual(travel_time, 10.08)

    def test_zero_length_tier_has_zero_travel_time(self):
        self.assertEqual(compute_shuttle_round_trip_time(0.0), 0.0)

    def test_negative_or_non_finite_length_is_rejected(self):
        for aisle_length in (-1.0, float("inf"), float("nan")):
            with self.subTest(aisle_length=aisle_length):
                with self.assertRaisesRegex(ValueError, "aisle_length"):
                    compute_shuttle_round_trip_time(aisle_length)


if __name__ == "__main__":
    unittest.main()
