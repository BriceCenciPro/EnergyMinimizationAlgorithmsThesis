import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "with_due_dates"))

import SP2_solution as experiment
from mypackage.utils.create_instances import Instance, InstanceConfig


class PostProcessSP2RegressionTests(unittest.TestCase):
    def test_post_process_does_not_increase_carton_lateness(self):
        size = experiment.SIZES[1]
        tote_count = int(size[0] * size[1] * experiment.DENSITY)
        instance = Instance(
            rack_shape=size,
            nb_storages=1,
            nb_retrievals=int(tote_count * experiment.RETRIEVAL_PERCENTAGE),
            config=InstanceConfig(
                nb_aisles=1,
                weight_range=(10, 32),
                seed=46,
                due_date_scale=1_000_000,
            ),
        )
        fcfs_energy, _ = experiment._run_fcfs(instance)
        due_date_sets = [
            experiment._due_dates_for_throughput(instance.R_totes, throughput)
            for throughput in experiment.NB_TOTES_PER_HOUR[1]
        ]
        for tote, due_date in zip(instance.R_totes, due_date_sets[0]):
            tote.due_date = due_date

        baseline = experiment._run_backpropagation(
            instance,
            float(experiment.ALPHA),
            "energy_min",
            fcfs_energy,
            due_date_sets,
        )
        post_processed = experiment._run_backpropagation(
            instance,
            float(experiment.ALPHA),
            "energy_min",
            fcfs_energy,
            due_date_sets,
            apply_post_process=True,
        )

        for index in range(1, len(due_date_sets) + 1):
            metric = f"Carton lateness SP3 ({index})"
            self.assertLessEqual(
                post_processed[metric],
                baseline[metric] + 1e-8,
                f"Post-processing increased {metric}.",
            )


if __name__ == "__main__":
    unittest.main()
