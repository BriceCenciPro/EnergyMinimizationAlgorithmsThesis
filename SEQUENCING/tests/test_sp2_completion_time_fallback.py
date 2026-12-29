import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import mypackage.SP.SP2 as SP2_module
from mypackage.SP.SP2 import SP2Sol, solve_SP2_with_completion_time


class SP2CompletionTimeFallbackTests(unittest.TestCase):
    def test_returns_best_schedule_when_target_is_unreachable(self):
        tote = SimpleNamespace(
            id="R1",
            temp={},
            initial_loc=SimpleNamespace(aisle=1, tier=1),
        )

        def make_plan(route_id):
            shuttle = SimpleNamespace(moves=[(0, route_id, tote)])
            return shuttle, [], 0.0

        plans = [make_plan(route_id) for route_id in (1, 2, 3)]
        solution_data = {
            1: {
                1: {
                    "Shuttle": plans[0][0],
                    "Availability times": plans[0][1],
                    "Start time": plans[0][2],
                    "Execution time": 0.0,
                    "Constructed plans": plans,
                }
            }
        }
        solution = SP2Sol(solution_data)
        sp3_solution = SimpleNamespace(
            subsets=[[tote]],
            _update_availability_times=lambda: None,
        )
        instance = SimpleNamespace(R_totes=[tote], distances=None)
        completion_by_route = {1: 130.0, 2: 105.0, 3: 110.0}

        class FakeSimul:
            def __init__(self, configured_solution, distances):
                self.solution = configured_solution

            @staticmethod
            def reset_pickup_drop_times(totes):
                for current_tote in totes:
                    current_tote.temp.clear()

            def process(self):
                if self.solution is solution:
                    shuttle = self.solution.shuttles[1][1]
                    route_id = shuttle.moves[0][1]
                    tote.temp["drop_SP2"] = completion_by_route[route_id]
                    tote.temp["completion"] = completion_by_route[route_id]
                    return 1.0, 0.0, 0.0
                return 0.0, 0.0

        with (
            patch.object(SP2_module, "Simul", FakeSimul),
            patch.object(
                SP2_module,
                "total_completion_time_cartons",
                side_effect=lambda totes: totes[0].temp["completion"],
            ),
        ):
            result = solve_SP2_with_completion_time(
                instance,
                solution,
                sp3_solution,
                completion_time=100.0,
            )

        self.assertIs(result, solution)
        self.assertEqual(result.shuttles[1][1].moves[0][1], 2)
        self.assertIs(result.sol[1][1]["Shuttle"], result.shuttles[1][1])
        self.assertEqual(tote.temp["completion"], 105.0)


if __name__ == "__main__":
    unittest.main()
