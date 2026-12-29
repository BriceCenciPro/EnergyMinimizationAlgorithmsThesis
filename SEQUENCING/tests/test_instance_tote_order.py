import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mypackage.utils.create_instances import (
    Instance,
    InstanceConfig,
    _shuffle_storage_totes,
)
from mypackage.utils.objects import Location, Tote


class InstanceToteOrderTests(unittest.TestCase):
    def test_shuffled_order_is_reproducible_for_the_same_seed(self):
        config = InstanceConfig(seed=42)
        first = Instance((4, 4), 3, 3, config)
        second = Instance((4, 4), 3, 3, config)

        self.assertEqual(
            [tote.id for tote in first.S_totes],
            [tote.id for tote in second.S_totes],
        )
        self.assertEqual(
            [tote.id for tote in first.R_totes],
            [tote.id for tote in second.R_totes],
        )

    def test_storage_batches_limit_each_tier_and_retrievals_are_shuffled(self):
        with patch(
            "mypackage.utils.create_instances.random.shuffle",
            side_effect=lambda totes: totes.reverse(),
        ) as shuffle:
            instance = Instance(
                rack_shape=(4, 4),
                nb_storages=3,
                nb_retrievals=3,
                config=InstanceConfig(seed=42),
            )

        self.assertGreaterEqual(shuffle.call_count, 2)
        self.assertEqual(
            sorted(tote.id for tote in instance.S_totes),
            ["S_1", "S_2", "S_3"],
        )
        for aisle_id in range(1, instance.nb_aisles + 1):
            aisle_totes = [
                tote
                for tote in instance.S_totes
                if tote.destination_loc.aisle == aisle_id
            ]
            for start in range(0, len(aisle_totes), 4):
                tier_counts = {}
                for tote in aisle_totes[start : start + 4]:
                    tier = tote.destination_loc.tier
                    tier_counts[tier] = tier_counts.get(tier, 0) + 1
                self.assertLessEqual(max(tier_counts.values(), default=0), 2)
        self.assertEqual(
            [tote.id for tote in instance.R_totes],
            ["R_3", "R_2", "R_1"],
        )
        self.assertEqual(
            [tote.id for tote in instance.totes],
            [tote.id for tote in instance.S_totes + instance.R_totes],
        )

    def test_storage_order_rejects_an_impossible_tier_distribution(self):
        totes = [
            Tote(
                id=f"S_{index}",
                product="p",
                weight=10,
                destination_location=Location(1, "right", 2, index),
            )
            for index in range(3)
        ]

        with self.assertRaisesRegex(ValueError, "tier counts"):
            _shuffle_storage_totes(totes)

    def test_storage_batches_respect_the_limit_per_aisle(self):
        totes = []
        for aisle in (1, 2):
            for tier, count in ((1, 4), (2, 3), (3, 1)):
                for index in range(count):
                    totes.append(
                        Tote(
                            id=f"S_{aisle}_{tier}_{index}",
                            product="p",
                            weight=10,
                            destination_location=Location(
                                aisle,
                                "right",
                                tier,
                                tier + index,
                            ),
                        )
                    )

        shuffled = _shuffle_storage_totes(totes)

        for aisle in (1, 2):
            aisle_totes = [
                tote
                for tote in shuffled
                if tote.destination_loc.aisle == aisle
            ]
            for start in range(0, len(aisle_totes), 4):
                counts = {}
                for tote in aisle_totes[start : start + 4]:
                    tier = tote.destination_loc.tier
                    counts[tier] = counts.get(tier, 0) + 1
                self.assertLessEqual(max(counts.values()), 2)


if __name__ == "__main__":
    unittest.main()
