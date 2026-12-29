import unittest

from pySlap.F.global_functions import _mean_cycle_time
from pySlap.F.objects import Position, Tote


class MeanCycleTimeTests(unittest.TestCase):
    @staticmethod
    def _tote(drop_sp1, drop_sp3):
        position = Position(1, "left", 1, 1)
        tote = Tote(
            "test",
            "product",
            1.0,
            initial_location=position,
            destination_location=position,
        )
        tote.temp["drop_SP1"] = drop_sp1
        tote.temp["drop_SP3"] = drop_sp3
        return tote

    def test_returns_mean_storage_and_retrieval_times_and_planning_rate(self):
        command_durations = {
            "S_1": 10.0,
            "S_2": 20.0,
            "R_1": 5.0,
            "R_2": 15.0,
        }
        totes = [
            self._tote(drop_sp1=3600.0, drop_sp3=1500.0),
            self._tote(drop_sp1=1800.0, drop_sp3=3000.0),
        ]

        result = _mean_cycle_time(command_durations, totes)

        self.assertEqual(result, (15.0, 10.0, 4.0))

    def test_returns_none_for_missing_request_type_or_planning_time(self):
        result = _mean_cycle_time(
            {"S_1": 10.0},
            [self._tote(drop_sp1=float("nan"), drop_sp3=float("nan"))],
        )

        self.assertEqual(result, (10.0, None, None))


if __name__ == "__main__":
    unittest.main()
