import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pySlap.F.create_instances import (
    INSTANCE_POSITION_COUNTS,
    InstanceSet,
)


class InstanceSetTests(unittest.TestCase):
    def test_generates_and_loads_250_specs_with_valid_rack_shapes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.pkl"
            InstanceSet.generate(path)
            loaded_set = InstanceSet.load(path)

        self.assertEqual(
            sum(len(specs) for specs in loaded_set.specs.values()),
            250,
        )
        for size, nb_positions in INSTANCE_POSITION_COUNTS.items():
            specs = loaded_set.specs[size]
            self.assertEqual(len(specs), 50)
            self.assertGreater(len({spec.rack_shape for spec in specs}), 1)
            for spec in specs:
                nb_tiers, nb_cols = spec.rack_shape
                self.assertEqual(nb_tiers * nb_cols, nb_positions)
                self.assertAlmostEqual(spec.b_factor, nb_tiers / nb_cols)
                self.assertLessEqual(spec.b_factor, 1)

    def test_iteration_filters_specs_and_builds_instances_lazily(self):
        with tempfile.TemporaryDirectory() as directory:
            instance_set = InstanceSet.generate(
                Path(directory) / "benchmark.pkl",
                position_counts={"small": 400},
            )

        selected_specs = instance_set.select_specs("small", (0.0, 0.5))
        self.assertTrue(selected_specs)
        self.assertTrue(all(spec.b_factor <= 0.5 for spec in selected_specs))

        sentinel = object()
        with patch(
            "pySlap.F.create_instances.Instance",
            return_value=sentinel,
        ) as instance_constructor:
            instances = instance_set.iter_instances("small", (0.0, 0.5))
            self.assertIs(next(instances), sentinel)

        first_spec = selected_specs[0]
        instance_constructor.assert_called_once_with(
            rack_shape=first_spec.rack_shape,
            nb_waves=10,
            k_waves=1,
            nb_aisles=3,
            seed=first_spec.seed,
        )

    def test_new_set_uses_a_separate_file_and_does_not_replace_existing_set(self):
        with tempfile.TemporaryDirectory() as directory:
            original_path = Path(directory) / "original.pkl"
            new_path = Path(directory) / "new.pkl"
            original_set = InstanceSet.generate(
                original_path,
                position_counts={"small": 400},
                instances_per_size=2,
            )
            new_set = InstanceSet.generate(
                new_path,
                position_counts={"custom": 900},
                instances_per_size=3,
            )

            with self.assertRaises(FileExistsError):
                InstanceSet.generate(original_path)

            self.assertEqual(InstanceSet.load(original_path).specs, original_set.specs)
            self.assertEqual(InstanceSet.load(new_path).specs, new_set.specs)


if __name__ == "__main__":
    unittest.main()
