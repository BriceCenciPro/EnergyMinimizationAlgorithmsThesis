import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "without_due_dates"))

import rack_shape_influence


class RackShapeInfluenceTests(unittest.TestCase):
    def test_find_crossings_interpolates_using_the_plot_x_scale(self):
        linear_crossing = rack_shape_influence._find_crossings(
            [0.1, 1.0],
            [0.8, 0.2],
            [0.2, 0.8],
        )
        log_crossing = rack_shape_influence._find_crossings(
            [0.1, 1.0],
            [0.8, 0.2],
            [0.2, 0.8],
            log_x=True,
        )

        self.assertAlmostEqual(linear_crossing[0][0], 0.55)
        self.assertAlmostEqual(linear_crossing[0][1], 0.5)
        self.assertAlmostEqual(log_crossing[0][0], 0.1**0.5)
        self.assertAlmostEqual(log_crossing[0][1], 0.5)

    def test_b_range_filter_includes_both_boundaries(self):
        data = rack_shape_influence.pd.DataFrame(
            {"b": [0.1, 0.2, 0.25, 0.3], "value": [1, 2, 3, 4]}
        )

        filtered = rack_shape_influence._filter_by_b_range(
            data,
            min_b=0.2,
            max_b=0.25,
        )

        self.assertEqual(filtered["b"].tolist(), [0.2, 0.25])

    def test_max_b_filter_includes_boundary_and_excludes_larger_values(self):
        data = rack_shape_influence.pd.DataFrame(
            {"b": [0.2, 0.25, 0.5], "value": [1, 2, 3]}
        )

        filtered = rack_shape_influence._filter_by_max_b(data, max_b=0.25)

        self.assertEqual(filtered["b"].tolist(), [0.2, 0.25])

    def test_plot_sp_share_uses_only_rows_inside_b_range(self):
        data = {
            "b": [0.1, 0.2, 0.25, 0.5, 0.75],
            "FCFS SP1 (kWh)": [10.0, 15.0, 20.0, 25.0, 30.0],
            "SP1 optimal (kWh)": [8.0, 12.0, 18.0, 22.0, 28.0],
            "FCFS SP2 (kWh)": [10.0, 15.0, 20.0, 25.0, 30.0],
            "SP2 energy_min (kWh)": [8.0, 12.0, 18.0, 22.0, 28.0],
            "FCFS SP3 (kWh)": [10.0, 15.0, 20.0, 25.0, 30.0],
            "SP3 DMH (kWh)": [8.0, 12.0, 18.0, 22.0, 28.0],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "results.csv"
            pd = rack_shape_influence.pd
            pd.DataFrame(data).to_csv(csv_path, index=False)
            original_subplots = rack_shape_influence.plt.subplots
            captured_axes = []

            def capture_subplots(*args, **kwargs):
                figure, axis = original_subplots(*args, **kwargs)
                captured_axes.append(axis)
                return figure, axis

            with (
                patch.object(rack_shape_influence.plt, "show"),
                patch.object(
                    rack_shape_influence.plt,
                    "subplots",
                    side_effect=capture_subplots,
                ),
                patch.object(
                    rack_shape_influence,
                    "_find_crossings",
                    return_value=[(0.375, 0.5)],
                ) as find_crossings,
            ):
                rack_shape_influence.plot_sp_share(
                    csv_path=csv_path,
                    min_b=0.25,
                    max_b=0.5,
                )

        find_crossings.assert_called_once()
        self.assertFalse(find_crossings.call_args.kwargs["log_x"])
        self.assertEqual(captured_axes[0].lines[0].get_xdata().tolist(), [0.25, 0.5])
        self.assertEqual(len(captured_axes[0].lines), 2)
        self.assertEqual(captured_axes[0].get_xscale(), "linear")
        self.assertEqual(captured_axes[0].get_xlim()[0], 0)
        sp2_line, other_line = captured_axes[0].lines[:2]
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
        self.assertEqual(sp2_line.get_marker(), "^")
        self.assertEqual(other_line.get_marker(), "o")
        self.assertEqual(other_line.get_markerfacecolor(), "white")
        band = captured_axes[0].patches[0]
        self.assertAlmostEqual(band.get_x(), 0.2)
        self.assertAlmostEqual(band.get_width(), 0.1)
        self.assertEqual(band.get_y(), 0)
        self.assertEqual(band.get_height(), 1)
        self.assertEqual(captured_axes[0].get_title(), "")

    def test_square_rect_graphs_support_a_max_b_with_one_category(self):
        rows = []
        for index, size_class in enumerate(("small", "medium", "large")):
            row = {
                "Instance type": f"{size_class}_01",
                "Size class": size_class,
                "b": 0.25,
                "Rack shape": "10x40",
            }
            for fcfs_column, solution_column in (
                rack_shape_influence.ENERGY_COLUMNS.values()
            ):
                row[fcfs_column] = 10.0 + index
                row[solution_column] = 8.0 + index
            rows.append(row)
        mean_results = rack_shape_influence.pd.DataFrame(rows)

        with tempfile.TemporaryDirectory() as output_dir:
            original_subplots = rack_shape_influence.plt.subplots
            captured_axes = []

            def capture_subplots(*args, **kwargs):
                figure, axis = original_subplots(*args, **kwargs)
                captured_axes.append(axis)
                return figure, axis

            with patch.object(
                rack_shape_influence.plt,
                "subplots",
                side_effect=capture_subplots,
            ):
                paths = rack_shape_influence._plot_square_rect_graphs(
                    mean_results,
                    Path(output_dir),
                    max_b=0.25,
                )
            self.assertEqual(len(paths), 5)
            self.assertTrue(all(path.is_file() for path in paths))

        for axis in captured_axes[1:]:
            self.assertEqual(axis.get_xscale(), "linear")
            self.assertEqual(axis.get_xlim()[0], 0)
            band = axis.patches[0]
            self.assertAlmostEqual(band.get_x(), 0.2)
            self.assertAlmostEqual(band.get_width(), 0.1)
            self.assertEqual(band.get_y(), 0)
            self.assertEqual(band.get_height(), 1)
            self.assertEqual(axis.get_title(), "")

    def test_dimension_graphs_start_x_axis_at_zero(self):
        rows = []
        for size_class in ("small", "medium", "large"):
            row = {
                "Size class": size_class,
                "b": 0.25,
                "Height": 10,
                "Length": 40,
            }
            for fcfs_column, solution_column in (
                rack_shape_influence.ENERGY_COLUMNS.values()
            ):
                row[fcfs_column] = 10.0
                row[solution_column] = 8.0
            for gain_column in rack_shape_influence.GAIN_COLUMNS.values():
                row[gain_column] = 20.0
            rows.append(row)
        mean_results = rack_shape_influence.pd.DataFrame(rows)
        original_subplots = rack_shape_influence.plt.subplots
        captured_axes = []

        def capture_subplots(*args, **kwargs):
            figure, axis = original_subplots(*args, **kwargs)
            captured_axes.extend(axis)
            return figure, axis

        with tempfile.TemporaryDirectory() as output_dir:
            with patch.object(
                rack_shape_influence.plt,
                "subplots",
                side_effect=capture_subplots,
            ):
                rack_shape_influence._plot_energy_by_dimension(
                    mean_results,
                    "Height",
                    "Rack height",
                    Path(output_dir) / "energy.png",
                )
                rack_shape_influence._plot_gains_by_dimension(
                    mean_results,
                    "Height",
                    "Rack height",
                    Path(output_dir) / "gains.png",
                )

        self.assertEqual(len(captured_axes), 6)
        self.assertTrue(all(axis.get_xlim()[0] == 0 for axis in captured_axes))
        self.assertTrue(all(axis.get_title() == "" for axis in captured_axes))

    def test_energy_gain_is_positive_for_reduced_consumption(self):
        self.assertEqual(rack_shape_influence._energy_gain_percentage(10, 8), 20)
        self.assertEqual(rack_shape_influence._energy_gain_percentage(10, 12), -20)

    def test_energy_gain_rejects_zero_baseline(self):
        with self.assertRaises(ZeroDivisionError):
            rack_shape_influence._energy_gain_percentage(0, 1)

    def test_sp1_uses_a_600_second_conveyor_gap_for_both_methods(self):
        instance = object()
        for method in ("FCFS", "Optimal"):
            with self.subTest(method=method):
                with patch.object(rack_shape_influence, "SP1") as sp1:
                    solution = rack_shape_influence._solve_sp1(
                        instance,
                        method,
                    )

                self.assertIs(solution, sp1.return_value.solve.return_value)
                sp1.assert_called_once_with(
                    instance,
                    conveyor=rack_shape_influence.SP1_CONVEYOR,
                )
                sp1.return_value.solve.assert_called_once_with(method=method)
        self.assertEqual(rack_shape_influence.SP1_CONVEYOR.tprep, 600.0)

    def test_experiment_writes_replications_means_and_all_plots(self):
        fcfs_energies = {"SP1": 10.0, "SP2": 20.0, "SP3": 30.0}
        solution_energies = {"SP1": 8.0, "SP2": 15.0, "SP3": 24.0}
        with tempfile.TemporaryDirectory() as output_dir:
            with patch.object(
                rack_shape_influence,
                "Instance",
                return_value=object(),
            ) as instance_factory:
                with patch.object(
                    rack_shape_influence,
                    "_run_fcfs",
                    return_value=fcfs_energies,
                ):
                    with patch.object(
                        rack_shape_influence,
                        "_run_optimized",
                        return_value=solution_energies,
                    ):
                        means, replications = (
                            rack_shape_influence.run_experiment(
                                output_dir=Path(output_dir),
                                nb_replications=2,
                            )
                        )

            self.assertEqual(
                len(means),
                len(rack_shape_influence.INSTANCE_SPECS),
            )
            self.assertEqual(
                len(replications),
                len(rack_shape_influence.INSTANCE_SPECS) * 2,
            )
            self.assertEqual(instance_factory.call_count, len(replications))
            expected_specs = {
                spec.instance_id: spec
                for spec in rack_shape_influence.INSTANCE_SPECS
            }
            for _, row in replications.iterrows():
                spec = expected_specs[row["Instance type"]]
                self.assertEqual(row["Positions"], spec.nb_positions)
                self.assertEqual(row["Storages"], spec.nb_storages)
                self.assertEqual(row["Retrievals"], spec.nb_retrievals)
            self.assertTrue((replications["SP1 energy gain (%)"] == 20).all())

            expected_files = {
                "rack_shape_influence_all_replications.csv",
                "rack_shape_influence_mean.csv",
                "energy_by_rack_height.png",
                "energy_by_rack_length.png",
                "energy_gains_by_rack_height.png",
                "energy_gains_by_rack_length.png",
                "energy_reduction_contributions.png",
                "energy_contribution_by_b_small.png",
                "energy_contribution_by_b_medium.png",
                "energy_contribution_by_b_large.png",
                "energy_contribution_by_b_all_sizes.png",
            }
            self.assertEqual(
                {path.name for path in Path(output_dir).iterdir()},
                expected_files,
            )


if __name__ == "__main__":
    unittest.main()
