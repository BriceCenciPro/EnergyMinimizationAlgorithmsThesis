import sys
import types
import unittest
from unittest.mock import patch

try:
    from pyblossom_v2 import PerfectMatching
except ImportError:
    pyblossom_shim = types.ModuleType("pyblossom_v2")
    pyblossom_shim.PerfectMatching = type("PerfectMatching", (), {})
    sys.modules["pyblossom_v2"] = pyblossom_shim

from scripts.with_due_dates import SP2_solution


class SP2SolutionRetryTests(unittest.TestCase):
    def test_infeasible_schedule_uses_a_new_seed_then_returns_replication(self):
        expected_rows = [{"Replication": 0}]
        with patch.object(
            SP2_solution,
            "_run_replication",
            side_effect=[
                ValueError(SP2_solution.SP2_INFEASIBLE_ERROR),
                expected_rows,
            ],
        ) as run_replication, patch("builtins.print"):
            rows = SP2_solution._run_replication_with_retries(
                instance_index=0, replication=0, size=(27, 128)
            )

        self.assertEqual(rows, expected_rows)
        self.assertEqual(
            [entry.args[3] for entry in run_replication.call_args_list],
            [42, 42 + SP2_solution.NB_REPLICATIONS],
        )

    def test_unrelated_value_error_is_not_retried(self):
        with patch.object(
            SP2_solution,
            "_run_replication",
            side_effect=ValueError("Invalid input"),
        ) as run_replication:
            with self.assertRaisesRegex(ValueError, "Invalid input"):
                SP2_solution._run_replication_with_retries(
                    instance_index=0,
                    replication=0,
                    size=(27, 128),
                )

        run_replication.assert_called_once()

    def test_stops_after_maximum_attempts(self):
        with patch.object(
            SP2_solution,
            "_run_replication",
            side_effect=ValueError(SP2_solution.SP2_INFEASIBLE_ERROR),
        ) as run_replication, patch("builtins.print"):
            with self.assertRaisesRegex(
                RuntimeError,
                f"after {SP2_solution.MAX_REPLICATION_ATTEMPTS} attempts",
            ):
                SP2_solution._run_replication_with_retries(
                    instance_index=0,
                    replication=0,
                    size=(27, 128),
                )

        self.assertEqual(
            run_replication.call_count,
            SP2_solution.MAX_REPLICATION_ATTEMPTS,
        )


if __name__ == "__main__":
    unittest.main()
