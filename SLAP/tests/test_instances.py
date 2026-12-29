import unittest

import numpy as np

from pySlap.F.create_instances import Instance


class CreateProductsTests(unittest.TestCase):
    def setUp(self):
        self.instance = Instance.__new__(Instance)

    def test_creates_requested_number_of_named_products(self):
        self.instance.nb_totes = 10
        np.random.seed(42)

        products_and_weights = self.instance._create_products()

        self.assertEqual(len(products_and_weights), 10)
        self.assertEqual(
            [product for product, _ in products_and_weights],
            [f"p{i}" for i in range(10)],
        )

    def test_top_twenty_percent_of_products_represent_eighty_percent_of_turnover(self):
        self.instance.nb_totes = 10
        np.random.seed(42)

        products_and_weights = self.instance._create_products()
        turnovers = [turnover for _, turnover in products_and_weights]

        nb_high_turnover = 2
        self.assertTrue(all(1 <= turnover < 2 for turnover in turnovers[nb_high_turnover:]))
        self.assertTrue(all(turnover > 2 for turnover in turnovers[:nb_high_turnover]))
        self.assertAlmostEqual(
            sum(sorted(turnovers, reverse=True)[:nb_high_turnover]) / sum(turnovers),
            0.8,
        )

    def test_top_turnover_products_are_class_a(self):
        self.instance.nb_totes = 10
        np.random.seed(42)
        self.instance.products_and_weights = self.instance._create_products()

        products_by_class, class_by_product = (
            self.instance._compute_product_classes()
        )

        self.assertEqual(len(products_by_class["A"]), 2)
        turnover_by_product = dict(self.instance.products_and_weights)
        class_a_turnover = sum(
            turnover_by_product[product]
            for product in products_by_class["A"]
        )
        self.assertAlmostEqual(
            class_a_turnover / sum(turnover_by_product.values()),
            0.8,
        )

    def test_product_count_is_correct_when_tote_count_is_not_multiple_of_five(self):
        self.instance.nb_totes = 7

        products_and_weights = self.instance._create_products()

        self.assertEqual(len(products_and_weights), self.instance.nb_totes)


class ComputeProductClassesTests(unittest.TestCase):
    def setUp(self):
        self.instance = Instance.__new__(Instance)

    def test_assigns_classes_at_cumulative_turnover_boundaries(self):
        self.instance.products_and_weights = [
            ("pA", 60),
            ("pB", 20),
            ("pC", 10),
            ("pD", 5),
            ("pE", 5),
        ]

        products_by_class, class_by_product = (
            self.instance._compute_product_classes()
        )

        self.assertEqual(
            products_by_class,
            {"A": ["pA", "pB"], "B": ["pC"], "C": ["pD"], "D": ["pE"]},
        )
        self.assertEqual(
            class_by_product,
            {"pA": "A", "pB": "A", "pC": "B", "pD": "C", "pE": "D"},
        )

    def test_empty_products_returns_empty_class_mapping(self):
        self.instance.products_and_weights = []

        products_by_class, class_by_product = (
            self.instance._compute_product_classes()
        )

        self.assertEqual(products_by_class, {"A": [], "B": [], "C": [], "D": []})
        self.assertEqual(class_by_product, {})


if __name__ == "__main__":
    unittest.main()
