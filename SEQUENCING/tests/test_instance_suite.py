import sys
import unittest
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mypackage.utils.instance_suite import (
    ASPECT_FACTORS,
    SIZE_POSITION_COUNTS,
    STORAGE_RETRIEVAL_RATE_BY_SIZE,
    USABLE_POSITION_RATE,
    generate_instance_specs,
)


class SharedInstanceSuiteTests(unittest.TestCase):
    def test_generates_ten_shapes_per_size_with_fixed_capacity(self):
        specs = generate_instance_specs()

        self.assertEqual(len(specs), 30)
        self.assertEqual(
            Counter(spec.size_class for spec in specs),
            {"small": 10, "medium": 10, "large": 10},
        )
        for size_class, positions in SIZE_POSITION_COUNTS.items():
            sized_specs = [
                spec for spec in specs if spec.size_class == size_class
            ]
            expected_requests = int(
                STORAGE_RETRIEVAL_RATE_BY_SIZE[size_class]
                * USABLE_POSITION_RATE
                * positions
            )
            self.assertEqual(
                {spec.nb_positions for spec in sized_specs},
                {positions},
            )
            self.assertEqual(
                {spec.nb_storages for spec in sized_specs},
                {expected_requests},
            )
            self.assertEqual(
                {spec.nb_retrievals for spec in sized_specs},
                {expected_requests},
            )
            self.assertIn(
                (int(positions**0.5), int(positions**0.5)),
                {spec.rack_shape for spec in sized_specs},
            )

    def test_aspect_factors_generate_exact_rack_shapes(self):
        specs = generate_instance_specs()

        self.assertEqual(len(ASPECT_FACTORS), 10)
        self.assertEqual(
            {spec.b for spec in specs if spec.size_class == "small"},
            set(ASPECT_FACTORS),
        )
        for spec in specs:
            height, length = spec.rack_shape
            self.assertEqual(height * length, spec.nb_positions)
            self.assertAlmostEqual(float(spec.b), height / length)


if __name__ == "__main__":
    unittest.main()
