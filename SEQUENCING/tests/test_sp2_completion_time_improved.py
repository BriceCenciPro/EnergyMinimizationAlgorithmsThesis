import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import mypackage.SP.SP2 as SP2_module
from mypackage.SP.SP2 import SP2Sol, solve_with_completion_time_improved


class SP2CompletionTimeImprovedTests(unittest.TestCase):
    def _make_solution(self, tote, route_ids):
        def make_plan(route_id):
            shuttle = SimpleNamespace(moves=[(0, route_id, tote)])
            return shuttle, [], 0.0

        plans = [make_plan(route_id) for route_id in route_ids]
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
        return SP2Sol(solution_data)

    def _run_with_mocked_simulation(
        self,
        solution,
        tote,
        energy_by_route,
        completion_by_route,
        target,
    ):
        class FakeSimul:
            def __init__(self, configured_solution, distances):
                self.solution = configured_solution

            @staticmethod
            def reset_pickup_drop_times(totes):
                for current_tote in totes:
                    current_tote.temp["completion_time"] = float("nan")

            def process(self):
                if isinstance(self.solution, SP2Sol):
                    move = self.solution.shuttles[1][1].moves[0]
                    route_id = move[1]
                    move[2].temp["completion_time"] = (
                        completion_by_route[route_id]
                    )
                    return energy_by_route[route_id], 0.0, 0.0
                return 0.0, 0.0

        sp3_solution = SimpleNamespace(
            _update_availability_times=lambda: None
        )
        instance = SimpleNamespace(
            R_totes=[tote],
            distances=None,
        )
        with (
            patch.object(SP2_module, "Simul", FakeSimul),
            patch.object(
                SP2_module,
                "total_completion_time_cartons",
                side_effect=lambda totes: totes[0].temp["completion_time"],
            ),
        ):
            return solve_with_completion_time_improved(
                instance,
                solution,
                sp3_solution,
                target,
            )

    def test_selects_lowest_energy_feasible_plan_and_refines_local_choice(self):
        tote = SimpleNamespace(id="R1", temp={})
        solution = self._make_solution(tote, (1, 2, 3, 4))

        result = self._run_with_mocked_simulation(
            solution,
            tote,
            energy_by_route={1: 6.0, 2: 2.0, 3: 3.0, 4: 4.0},
            completion_by_route={1: 95.0, 2: 110.0, 3: 99.0, 4: 80.0},
            target=100.0,
        )

        self.assertIs(result, solution)
        self.assertEqual(result.shuttles[1][1].moves[0][1], 3)
        self.assertIs(
            result.sol[1][1]["Shuttle"],
            result.shuttles[1][1],
        )

    def test_reports_best_improvement_if_target_remains_unreachable(self):
        tote = SimpleNamespace(id="R1", temp={})
        solution = self._make_solution(tote, (1, 2, 3))

        with self.assertRaisesRegex(ValueError, "best observed=105.00"):
            self._run_with_mocked_simulation(
                solution,
                tote,
                energy_by_route={1: 1.0, 2: 5.0, 3: 7.0},
                completion_by_route={1: 130.0, 2: 120.0, 3: 105.0},
                target=100.0,
            )

    def test_raises_when_no_candidate_improves_infeasible_schedule(self):
        tote = SimpleNamespace(id="R1", temp={})
        solution = self._make_solution(tote, (1, 2))

        with self.assertRaisesRegex(ValueError, "best observed=120.00"):
            self._run_with_mocked_simulation(
                solution,
                tote,
                energy_by_route={1: 1.0, 2: 2.0},
                completion_by_route={1: 130.0, 2: 120.0},
                target=100.0,
            )


if __name__ == "__main__":
    unittest.main()
