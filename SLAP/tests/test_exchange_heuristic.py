import unittest
from types import SimpleNamespace

from pySlap.F.objects import Position, Tote
from pySlap.SL.exchange_heuristic import (
    _improve_assignment,
    exchange_heuristic,
)


def make_tote(tote_id, product, aisle, rack, tier, loc):
    position = Position(aisle, rack, tier, loc)
    return Tote(
        id=tote_id,
        product=product,
        weight=1.0,
        initial_location=position,
        destination_location=position,
    )


def make_instance(open_tiers=(1, 2)):
    positions = [
        Position(1, "left", 1, 1),
        Position(1, "left", 2, 2),
        Position(1, "left", 1, 3, "p1"),
        Position(1, "left", 2, 4, "p2"),
        Position(1, "left", 1, 5),
        Position(1, "left", 2, 6),
        Position(1, "left", 1, 7),
        Position(1, "left", 2, 8),
    ]
    if open_tiers == (1,):
        positions = [
            position
            for position in positions
            if position.product is not None
            or position.is_buffer
            or position.tier == 1
        ]

    p1 = make_tote("t1", "p1", 1, "left", 1, 3)
    p2 = make_tote("t2", "p2", 1, "left", 2, 4)
    p3 = make_tote("t3", "p3", 1, "left", 1, 1)
    p4 = make_tote("t4", "p4", 1, "left", 2, 2)
    return (
        SimpleNamespace(
            tiers=[1, 2],
            nb_tiers=2,
            products_to_classes={
                "p1": "A",
                "p2": "B",
                "p3": "A",
                "p4": "B",
            },
            etat=SimpleNamespace(
                _positions={position.cle: position for position in positions}
            ),
            totes=[p1, p2, p3, p4],
        ),
        [p3, p4],
    )


class ExchangeHeuristicTests(unittest.TestCase):
    def test_builds_feasible_assignment_without_mutating_instance(self):
        instance, storage_totes = make_instance()
        original_positions = {
            key: position.product
            for key, position in instance.etat._positions.items()
        }
        original_tiers = [
            tote.current_loc.tier for tote in instance.totes
        ]

        chosen_locs = exchange_heuristic(
            instance,
            storage_totes,
            class_dispersion_interval=(1.0, 1.0),
            tote_dispersion_interval=(1.0, 1.0),
            correlated_products=[("p3", "p4")],
        )

        self.assertEqual(set(chosen_locs), set(storage_totes))
        self.assertNotEqual(chosen_locs[storage_totes[0]][2],
                            chosen_locs[storage_totes[1]][2])
        self.assertEqual(
            original_positions,
            {
                key: position.product
                for key, position in instance.etat._positions.items()
            },
        )
        self.assertEqual(
            original_tiers,
            [tote.current_loc.tier for tote in instance.totes],
        )

    def test_weight_priority_precedes_return_probability(self):
        positions = [
            Position(1, "left", 1, 1),
            Position(1, "left", 2, 2),
            Position(1, "left", 1, 3),
            Position(1, "left", 2, 4),
        ]
        instance = SimpleNamespace(
            tiers=[1, 2],
            nb_tiers=2,
            products_to_classes={"light": "A", "heavy": "A"},
            etat=SimpleNamespace(
                _positions={position.cle: position for position in positions}
            ),
            totes=[],
        )
        light = make_tote("light", "light", 1, "left", 1, 3)
        heavy = make_tote("heavy", "heavy", 1, "left", 2, 4)
        heavy.weight = 10.0

        chosen_locs = exchange_heuristic(
            instance,
            [light, heavy],
            class_dispersion_interval=(1.0, 1.0),
            tote_dispersion_interval=(1.0, 1.0),
            correlated_products=[],
            return_probabilities=[0.9, 0.1],
        )

        self.assertLess(chosen_locs[heavy][2], chosen_locs[light][2])

    def test_return_probability_places_more_likely_tote_nearer_buffer(self):
        positions = [
            Position(1, "left", 1, 1),
            Position(1, "left", 2, 2),
            Position(1, "left", 1, 3),
            Position(1, "left", 1, 5),
            Position(1, "left", 2, 4),
        ]
        instance = SimpleNamespace(
            tiers=[1, 2],
            nb_tiers=2,
            products_to_classes={"less_likely": "A", "more_likely": "A"},
            etat=SimpleNamespace(
                _positions={position.cle: position for position in positions}
            ),
            totes=[],
        )
        less_likely = make_tote(
            "less_likely", "less_likely", 1, "left", 1, 3
        )
        more_likely = make_tote(
            "more_likely", "more_likely", 1, "left", 1, 5
        )

        chosen_locs = exchange_heuristic(
            instance,
            [less_likely, more_likely],
            class_dispersion_interval=(0.0, 0.0),
            tote_dispersion_interval=(0.0, 0.0),
            correlated_products=[],
            return_probabilities=[0.1, 0.9],
        )

        self.assertLess(
            (chosen_locs[more_likely][3] - chosen_locs[more_likely][2]) // 2,
            (chosen_locs[less_likely][3] - chosen_locs[less_likely][2]) // 2,
        )

    def test_balanced_cross_class_exchange_improves_weighted_buffer_distance(self):
        positions = [
            Position(1, "left", 1, 1),
            Position(1, "left", 2, 2),
            Position(1, "left", 1, 3),
            Position(1, "left", 2, 6),
            Position(1, "left", 1, 9),
            Position(1, "left", 2, 8),
        ]
        instance = SimpleNamespace(
            tiers=[1, 2],
            nb_tiers=2,
            products_to_classes={
                "a1": "A",
                "a2": "A",
                "b1": "B",
                "b2": "B",
            },
            etat=SimpleNamespace(
                _positions={position.cle: position for position in positions}
            ),
            totes=[],
        )
        a1 = make_tote("a1", "a1", 1, "left", 1, 9)
        a2 = make_tote("a2", "a2", 1, "left", 2, 8)
        b1 = make_tote("b1", "b1", 1, "left", 1, 3)
        b2 = make_tote("b2", "b2", 1, "left", 2, 6)
        a1.weight = 10.0
        a2.weight = 10.0
        totes = [a1, a2, b1, b2]
        initial_assignment = {
            a1: (1, "left", 1, 9),
            a2: (1, "left", 2, 8),
            b1: (1, "left", 1, 3),
            b2: (1, "left", 2, 6),
        }

        improved_assignment = _improve_assignment(
            instance,
            totes,
            initial_assignment,
            [],
            (1.0, 1.0),
            (1.0, 1.0),
            {tote: 0.0 for tote in totes},
        )

        self.assertEqual(improved_assignment[a1], initial_assignment[b2])
        self.assertEqual(improved_assignment[a2], initial_assignment[b1])
        self.assertEqual(improved_assignment[b1], initial_assignment[a2])
        self.assertEqual(improved_assignment[b2], initial_assignment[a1])

    def test_raises_when_correlated_products_have_only_one_available_tier(self):
        instance, storage_totes = make_instance(open_tiers=(1,))

        with self.assertRaisesRegex(ValueError, "Aucun étage disponible"):
            exchange_heuristic(
                instance,
                storage_totes,
                class_dispersion_interval=(0.0, 1.0),
                tote_dispersion_interval=(0.0, 1.0),
                correlated_products=[("p3", "p4")],
            )

    def test_rejects_invalid_dispersion_interval(self):
        instance, storage_totes = make_instance()

        with self.assertRaisesRegex(ValueError, "class_dispersion_interval"):
            exchange_heuristic(
                instance,
                storage_totes,
                class_dispersion_interval=(0.8, 0.2),
                tote_dispersion_interval=(0.0, 1.0),
                correlated_products=[],
            )


if __name__ == "__main__":
    unittest.main()
