import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "without_due_dates"))

import square_rect


class RackEnergyComparisonTests(unittest.TestCase):
    def test_comparison_preserves_instance_and_b_metadata(self):
        mean_results = pd.DataFrame(
            [
                {
                    "Instance type": "small_06",
                    "Size class": "small",
                    "b": 1.0,
                    "Rack shape": "(20, 20)",
                    "Method": "FCFS",
                    "Total energy": 2.0,
                },
                {
                    "Instance type": "small_06",
                    "Size class": "small",
                    "b": 1.0,
                    "Rack shape": "(20, 20)",
                    "Method": "SP1",
                    "Total energy": 1.5,
                },
            ]
        )

        comparison = square_rect._prepare_comparison(
            mean_results,
            "Total energy",
            "FCFS",
            "SP1",
        )

        self.assertEqual(comparison.loc[0, "Instance type"], "small_06")
        self.assertEqual(comparison.loc[0, "Size class"], "small")
        self.assertEqual(comparison.loc[0, "b"], 1.0)
        self.assertEqual(comparison.loc[0, "Baseline energy (kWh)"], 2.0)
        self.assertEqual(comparison.loc[0, "Target energy (kWh)"], 1.5)

    def test_reduction_categories_split_b_and_include_b_equal_to_one(self):
        b_values = (0.05, 0.25, 0.5, 1.0, 1.5625)

        def comparison_rows(reductions):
            return pd.DataFrame(
                [
                    {
                        "Instance type": f"small_{index:02d}",
                        "Size class": "small",
                        "b": b_value,
                        "Baseline energy (kWh)": 10.0,
                        "Target energy (kWh)": 10.0 - reduction,
                    }
                    for index, (b_value, reduction) in enumerate(
                        zip(b_values, reductions),
                        start=1,
                    )
                ]
            )

        contributions = square_rect._reduction_contributions(
            comparison_rows((100, 2, 1, 1, 100)),
            comparison_rows((100, 1, 2, 1, 100)),
            comparison_rows((100, 1, 1, 1, 100)),
        ).set_index("b category")

        self.assertEqual(
            contributions.loc["(0.05, 0.5]", "Shuttles (%)"],
            37.5,
        )
        self.assertEqual(
            contributions.loc["(0.05, 0.5]", "Shuttles (Wh)"],
            1500,
        )
        self.assertEqual(
            contributions.loc["(0.05, 0.5]", "SP1 (Wh)"],
            1500,
        )
        self.assertEqual(
            contributions.loc["(0.05, 0.5]", "SP3 (Wh)"],
            1000,
        )
        self.assertAlmostEqual(
            contributions.loc["(0.5, 1]", "Shuttles (%)"],
            1 / 3 * 100,
        )
        self.assertAlmostEqual(
            contributions.loc["(0.5, 1]", "Elevators (%)"],
            2 / 3 * 100,
        )

    def test_wh_values_average_absolute_differences_per_b(self):
        def comparison(target_energies):
            return pd.DataFrame(
                {
                    "b": [0.25, 0.25, 0.5],
                    "Baseline energy (kWh)": [10.0, 10.0, 10.0],
                    "Target energy (kWh)": target_energies,
                }
            )

        contributions = square_rect._reduction_contributions(
            comparison([9.0, 13.0, 6.0]),
            comparison([9.0, 8.0, 11.0]),
            comparison([9.0, 9.0, 9.0]),
        )

        self.assertEqual(
            contributions.loc[0, "SP1 (Wh)"],
            3000.0,
        )

    def test_reduction_contributions_allow_a_single_available_b_category(self):
        def comparison():
            return pd.DataFrame(
                [
                    {
                        "Instance type": "small_01",
                        "Size class": "small",
                        "b": 0.25,
                        "Baseline energy (kWh)": 10.0,
                        "Target energy (kWh)": 9.0,
                    }
                ]
            )

        contributions = square_rect._reduction_contributions(
            comparison(),
            comparison(),
            comparison(),
        )

        self.assertEqual(
            contributions["b category"].tolist(),
            ["(0.05, 0.5]"],
        )

    def test_contribution_bar_labels_percentages_and_gains_in_wh(self):
        contributions = pd.DataFrame(
            [
                {
                    "b category": "(0.05, 0.5]",
                    "Shuttles (%)": 33.34,
                    "Shuttles (Wh)": 1000.0,
                    "Elevators (%)": 66.66,
                    "SP1 (%)": 33.33,
                    "SP1 (Wh)": 2000.0,
                    "SP3 (%)": 33.33,
                    "SP3 (Wh)": 1000.0,
                },
                {
                    "b category": "(0.5, 1]",
                    "Shuttles (%)": 40.0,
                    "Shuttles (Wh)": 2000.0,
                    "Elevators (%)": 60.0,
                    "SP1 (%)": 30.0,
                    "SP1 (Wh)": 1500.0,
                    "SP3 (%)": 30.0,
                    "SP3 (Wh)": 1500.0,
                },
            ]
        )
        original_subplots = square_rect.plt.subplots
        captured_axes = []

        def capture_subplots(*args, **kwargs):
            figure, axis = original_subplots(*args, **kwargs)
            captured_axes.append(axis)
            return figure, axis

        with tempfile.TemporaryDirectory() as output_dir:
            with patch.object(
                square_rect.plt,
                "subplots",
                side_effect=capture_subplots,
            ):
                square_rect._plot_reduction_contributions(
                    contributions,
                    Path(output_dir) / "contributions.png",
                )

        labels = [text.get_text() for text in captured_axes[0].texts]
        percentages = []
        for label in labels:
            percentage = label.splitlines()[0].split(": ")[1].rstrip("%")
            percentages.append(float(percentage))
        self.assertEqual(percentages[:3], [33.4, 33.3, 33.3])
        self.assertEqual(percentages[3:], [40.0, 30.0, 30.0])
        self.assertEqual(round(sum(percentages[:3]), 1), 100.0)
        self.assertEqual(round(sum(percentages[3:]), 1), 100.0)
        self.assertIn("SP2: 33.4%\n(1000.0 Wh)", labels)
        self.assertIn("SP1: 33.3%\n(2000.0 Wh)", labels)
        self.assertIn("SP3: 33.3%\n(1000.0 Wh)", labels)
        self.assertEqual(
            captured_axes[0].get_ylabel(),
            "Share of total energy savings (%)",
        )
        self.assertEqual(
            [label.get_text() for label in captured_axes[0].get_xticklabels()],
            ["(0.05, 0.5]", "(0.5, 1]"],
        )
        self.assertEqual(captured_axes[0].get_title(), "")

    def test_contribution_curves_emphasize_sp2(self):
        contributions = pd.DataFrame(
            [
                {
                    "Size class": size_class,
                    "b": 0.25,
                    "Shuttles (%)": 40.0,
                    "Elevators (%)": 60.0,
                }
                for size_class in square_rect.SIZE_CLASSES
            ]
        )
        original_subplots = square_rect.plt.subplots
        captured_axes = []

        def capture_subplots(*args, **kwargs):
            figure, axis = original_subplots(*args, **kwargs)
            captured_axes.append(axis)
            return figure, axis

        with tempfile.TemporaryDirectory() as output_dir:
            with patch.object(
                square_rect.plt,
                "subplots",
                side_effect=capture_subplots,
            ):
                square_rect._plot_contribution_curves(
                    contributions,
                    Path(output_dir),
                    log_x=False,
                )

        for axis in captured_axes[:3]:
            sp2_line, other_line = axis.lines
            self.assertEqual(sp2_line.get_color(), "#4d4d4d")
            self.assertGreater(
                sp2_line.get_linewidth(),
                other_line.get_linewidth(),
            )
            self.assertGreater(
                sp2_line.get_markersize(),
                other_line.get_markersize(),
            )
            self.assertEqual(sp2_line.get_linestyle(), "-")
            self.assertEqual(other_line.get_linestyle(), "--")
            self.assertEqual(sp2_line.get_marker(), "o")
            self.assertEqual(other_line.get_marker(), "s")
            self.assertEqual(other_line.get_markerfacecolor(), "white")
        all_sizes_sp2 = captured_axes[3].lines[::2]
        all_sizes_other = captured_axes[3].lines[1::2]
        for sp2_line, other_line in zip(all_sizes_sp2, all_sizes_other):
            self.assertGreater(
                sp2_line.get_linewidth(),
                other_line.get_linewidth(),
            )
            self.assertGreater(
                sp2_line.get_markersize(),
                other_line.get_markersize(),
            )
            self.assertEqual(sp2_line.get_linestyle(), "-")
            self.assertEqual(other_line.get_linestyle(), "--")
            self.assertEqual(other_line.get_markerfacecolor(), "white")

    def test_main_writes_category_plot_and_four_b_contribution_plots(self):
        shapes_by_size = {
            "small": ((10, 40), (16, 25), (20, 20), (25, 16)),
            "medium": ((20, 80), (32, 50), (40, 40), (50, 32)),
            "large": ((30, 120), (48, 75), (60, 60), (75, 48)),
        }
        b_values = (0.25, 0.64, 1.0, 1.5625)

        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir) / "data"
            output_dir = Path(temp_dir) / "plots"
            data_dir.mkdir()
            rows_by_file = {
                "SP1_vs_FCFS.csv": [],
                "SP2_SingleObjTP_vs_FCFS.csv": [],
                "SP3_vs_FCFS_backpropagation.csv": [],
            }

            for size_class, shapes in shapes_by_size.items():
                for index, (rack_shape, b_value) in enumerate(
                    zip(shapes, b_values),
                    start=1,
                ):
                    instance_type = f"{size_class}_{index:02d}"
                    metadata = {
                        "Instance type": instance_type,
                        "Size class": size_class,
                        "b": b_value,
                        "Rack shape": str(rack_shape),
                    }
                    rows_by_file["SP1_vs_FCFS.csv"].extend(
                        [
                            {**metadata, "Method": "FCFS", "Total energy": 10.0},
                            {**metadata, "Method": "SP1", "Total energy": 9.0},
                        ]
                    )
                    rows_by_file["SP2_SingleObjTP_vs_FCFS.csv"].extend(
                        [
                            {
                                **metadata,
                                "Method": "FCFS PDPWTW",
                                "Total energy": 8.0,
                            },
                            {**metadata, "Method": "TP", "Total energy": 7.0},
                        ]
                    )
                    rows_by_file["SP3_vs_FCFS_backpropagation.csv"].extend(
                        [
                            {
                                **metadata,
                                "Method": "FCFS",
                                "Total Energy (kWh)": 6.0,
                            },
                            {
                                **metadata,
                                "Method": "DMH",
                                "Total Energy (kWh)": 5.0,
                            },
                        ]
                    )

            for filename, rows in rows_by_file.items():
                pd.DataFrame(rows).to_csv(data_dir / filename, index=False)

            output_paths = square_rect.main(data_dir, output_dir)

            self.assertEqual(len(output_paths), 5)
            self.assertTrue(all(path.is_file() for path in output_paths))
            self.assertEqual(
                output_paths[-1].name,
                "energy_contribution_by_b_all_sizes.png",
            )


if __name__ == "__main__":
    unittest.main()
