"""Plot energy savings and consumption from the mean rack-size result CSVs."""

import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "results" / "without_DES" / "without_due_dates"
PLOT_DIR = PROJECT_ROOT / "results" / "plots"
B_RANGE_CATEGORIES = (
    ("(0.05, 0.5]", lambda values: (values > 0.05) & (values <= 0.5)),
    ("(0.5, 1]", lambda values: (values > 0.5) & (values <= 1)),
)
SIZE_CLASSES = ("small", "medium", "large")
SIZE_CLASS_COLORS = {
    "small": "#333333",
    "medium": "#737373",
    "large": "#bdbdbd",
}


def _parse_rack_shape(value):
    try:
        shape = ast.literal_eval(value) if isinstance(value, str) else value
    except (SyntaxError, ValueError) as error:
        raise ValueError(f"Invalid rack shape: {value!r}.") from error

    if (
        not isinstance(shape, (tuple, list))
        or len(shape) != 2
        or any(not isinstance(size, int) or size <= 0 for size in shape)
    ):
        raise ValueError(f"Invalid rack shape: {value!r}.")
    return int(shape[0]), int(shape[1])


def _prepare_comparison(
    data: pd.DataFrame,
    energy_column: str,
    baseline_method: str,
    target_method: str,
) -> pd.DataFrame:
    required_columns = {
        "Instance type",
        "Size class",
        "b",
        "Rack shape",
        "Method",
        energy_column,
    }
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required result columns: {sorted(missing_columns)}."
        )
    if data.empty:
        raise ValueError("The mean-results CSV contains no rows.")

    selected = data.loc[
        data["Method"].isin([baseline_method, target_method]),
        [
            "Instance type",
            "Size class",
            "b",
            "Rack shape",
            "Method",
            energy_column,
        ],
    ].copy()
    if selected.empty:
        raise ValueError(
            f"No rows found for methods {baseline_method!r} and "
            f"{target_method!r}."
        )
    if selected.duplicated(["Instance type", "Method"]).any():
        raise ValueError("Expected one mean row per instance and method.")

    rack_dimensions = selected["Rack shape"].map(_parse_rack_shape)
    selected["Height"] = rack_dimensions.map(lambda shape: shape[0])
    selected["Length"] = rack_dimensions.map(lambda shape: shape[1])
    selected["b"] = pd.to_numeric(selected["b"], errors="raise")
    if not np.isfinite(selected["b"]).all() or (selected["b"] <= 0).any():
        raise ValueError("'b' must contain finite positive values.")
    shape_b = selected["Height"] / selected["Length"]
    if not np.allclose(selected["b"], shape_b):
        raise ValueError("'b' must equal rack height divided by rack length.")
    selected[energy_column] = pd.to_numeric(
        selected[energy_column],
        errors="raise",
    )
    if not np.isfinite(selected[energy_column]).all():
        raise ValueError(f"{energy_column!r} contains non-finite values.")

    comparison = selected.pivot(
        index=[
            "Instance type",
            "Size class",
            "b",
            "Rack shape",
            "Height",
            "Length",
        ],
        columns="Method",
        values=energy_column,
    ).reset_index()
    for method in (baseline_method, target_method):
        if method not in comparison.columns:
            raise ValueError(f"No mean rows found for method {method!r}.")
    if comparison[[baseline_method, target_method]].isna().any().any():
        raise ValueError(
            f"Both methods must have a mean result for every rack shape."
        )
    if (comparison[baseline_method] <= 0).any():
        raise ValueError(
            f"Baseline energy for {baseline_method!r} must be positive."
        )

    comparison = comparison.rename(
        columns={
            baseline_method: "Baseline energy (kWh)",
            target_method: "Target energy (kWh)",
        }
    )
    return comparison.sort_values(
        ["Size class", "b", "Instance type"]
    ).reset_index(drop=True)


def _load_comparisons(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    comparisons = {
        "SP1": _prepare_comparison(
            pd.read_csv(data_dir / "SP1_vs_FCFS.csv"),
            "Total energy",
            "FCFS",
            "SP1",
        ),
        "SP2": _prepare_comparison(
            pd.read_csv(data_dir / "SP2_SingleObjTP_vs_FCFS.csv"),
            "Total energy",
            "FCFS PDPWTW",
            "TP",
        ),
        "SP3": _prepare_comparison(
            pd.read_csv(data_dir / "SP3_vs_FCFS_backpropagation.csv"),
            "Total Energy (kWh)",
            "FCFS",
            "DMH",
        ),
    }

    instance_types = {
        name: set(data["Instance type"])
        for name, data in comparisons.items()
    }
    if not (
        instance_types["SP1"]
        == instance_types["SP2"]
        == instance_types["SP3"]
    ):
        missing_by_script = {
            name: sorted(instance_types["SP1"] - types)
            for name, types in instance_types.items()
            if types != instance_types["SP1"]
        }
        raise ValueError(
            "SP1, SP2, and SP3 mean CSVs must cover the same generated "
            f"instances. Missing from CSVs: {missing_by_script}."
        )

    reference_metadata = {
        tuple(row)
        for row in comparisons["SP1"][
            ["Instance type", "Size class", "b", "Rack shape"]
        ].itertuples(index=False, name=None)
    }
    for name in ("SP2", "SP3"):
        metadata = {
            tuple(row)
            for row in comparisons[name][
                ["Instance type", "Size class", "b", "Rack shape"]
            ].itertuples(index=False, name=None)
        }
        if metadata != reference_metadata:
            raise ValueError(
                f"{name} mean CSV instance metadata does not match SP1."
            )
    return comparisons


def _reduction_contributions(
    sp1: pd.DataFrame,
    sp2: pd.DataFrame,
    sp3: pd.DataFrame,
) -> pd.DataFrame:
    """Compute aggregate shares and mean absolute energy differences by b."""
    contributions = []
    for b_category, selector in B_RANGE_CATEGORIES:
        sp1_racks = sp1.loc[selector(sp1["b"])]
        sp2_racks = sp2.loc[selector(sp2["b"])]
        sp3_racks = sp3.loc[selector(sp3["b"])]
        empty_stages = (
            sp1_racks.empty,
            sp2_racks.empty,
            sp3_racks.empty,
        )
        if all(empty_stages):
            continue
        if any(empty_stages):
            raise ValueError(
                f"No complete results found for b category {b_category!r}."
            )

        sp1_reduction = (
            sp1_racks["Baseline energy (kWh)"].sum()
            - sp1_racks["Target energy (kWh)"].sum()
        )
        shuttle_reduction = (
            sp2_racks["Baseline energy (kWh)"].sum()
            - sp2_racks["Target energy (kWh)"].sum()
        )
        sp3_reduction = (
            sp3_racks["Baseline energy (kWh)"].sum()
            - sp3_racks["Target energy (kWh)"].sum()
        )
        elevator_reduction = sp1_reduction + sp3_reduction
        total_reduction = elevator_reduction + shuttle_reduction
        if np.isclose(total_reduction, 0):
            raise ZeroDivisionError(
                f"Total energy reduction is zero for b category {b_category!r}."
            )
        contributions.append(
            {
                "b category": b_category,
                "Shuttles (%)": 100 * shuttle_reduction / total_reduction,
                "Shuttles (Wh)": _mean_absolute_difference_wh_by_b(
                    sp2_racks
                ),
                "SP1 (%)": 100 * sp1_reduction / total_reduction,
                "SP1 (Wh)": _mean_absolute_difference_wh_by_b(sp1_racks),
                "SP3 (%)": 100 * sp3_reduction / total_reduction,
                "SP3 (Wh)": _mean_absolute_difference_wh_by_b(sp3_racks),
                "Elevators (%)": 100 * elevator_reduction / total_reduction,
                "Elevators (Wh)": (
                    _mean_absolute_difference_wh_by_b(sp1_racks)
                    + _mean_absolute_difference_wh_by_b(sp3_racks)
                ),
            }
        )
    if not contributions:
        raise ValueError("No complete rack results found in any b category.")
    return pd.DataFrame(contributions)


def _mean_absolute_difference_wh_by_b(data: pd.DataFrame) -> float:
    differences_wh = (
        data["Baseline energy (kWh)"] - data["Target energy (kWh)"]
    ).abs() * 1000
    return differences_wh.groupby(data["b"]).mean().mean()


def _rounded_shares_to_100(shares: tuple[float, float, float]) -> np.ndarray:
    values = np.asarray(shares, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("Exactly three finite energy shares are required.")
    if not np.isclose(values.sum(), 100.0, rtol=0.0, atol=1e-8):
        raise ValueError("The three energy shares must sum to 100%.")

    tenths = values * 10
    rounded_tenths = np.floor(tenths).astype(int)
    remaining_tenths = 1000 - int(rounded_tenths.sum())
    remainders = tenths - rounded_tenths
    order = np.argsort(-remainders, kind="stable")
    rounded_tenths[order[:remaining_tenths]] += 1
    return rounded_tenths / 10


def _contribution_curve_data(
    sp1: pd.DataFrame,
    sp2: pd.DataFrame,
    sp3: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["Instance type", "Size class", "b", "Rack shape"]
    comparisons = []
    for name, data in (("SP1", sp1), ("SP2", sp2), ("SP3", sp3)):
        if data.duplicated(keys).any():
            raise ValueError(f"{name} has duplicate rows for a rack instance.")
        stage = data[keys].copy()
        stage[f"{name} reduction (kWh)"] = (
            data["Baseline energy (kWh)"] - data["Target energy (kWh)"]
        )
        comparisons.append(stage)

    contributions = comparisons[0]
    for stage in comparisons[1:]:
        contributions = contributions.merge(
            stage,
            on=keys,
            how="inner",
            validate="one_to_one",
        )
    if len(contributions) != len(sp1):
        raise ValueError("SP1, SP2, and SP3 rows could not be fully aligned.")

    elevator_reduction = (
        contributions["SP1 reduction (kWh)"]
        + contributions["SP3 reduction (kWh)"]
    )
    total_reduction = elevator_reduction + contributions["SP2 reduction (kWh)"]
    zero_reductions = np.isclose(total_reduction, 0)
    if zero_reductions.any():
        instances = contributions.loc[zero_reductions, "Instance type"].tolist()
        raise ZeroDivisionError(
            "Total energy reduction is zero for instances: "
            f"{instances}."
        )

    contributions["Shuttles (%)"] = (
        100 * contributions["SP2 reduction (kWh)"] / total_reduction
    )
    contributions["Elevators (%)"] = (
        100 * elevator_reduction / total_reduction
    )
    if not np.isfinite(
        contributions[["Shuttles (%)", "Elevators (%)"]]
    ).all().all():
        raise ValueError("Contribution percentages contain non-finite values.")

    size_classes = set(contributions["Size class"])
    if size_classes != set(SIZE_CLASSES):
        raise ValueError(
            "Expected results for all three size classes; found "
            f"{sorted(size_classes)}."
        )
    return contributions.sort_values(
        ["Size class", "b", "Instance type"]
    ).reset_index(drop=True)


def _plot_reduction_contributions(
    contributions: pd.DataFrame,
    output_path: Path,
) -> None:
    category_order = [category for category, _ in B_RANGE_CATEGORIES]
    categories = [
        category
        for category in category_order
        if category in set(contributions["b category"])
    ]
    plot_data = contributions.set_index("b category").loc[categories]
    x_positions = np.arange(len(categories))
    shuttles = plot_data["Shuttles (%)"].to_numpy()
    shuttle_gains_wh = plot_data["Shuttles (Wh)"].to_numpy()
    elevators = plot_data["Elevators (%)"].to_numpy()
    sp1 = plot_data["SP1 (%)"].to_numpy()
    sp1_gains_wh = plot_data["SP1 (Wh)"].to_numpy()
    sp3 = plot_data["SP3 (%)"].to_numpy()
    sp3_gains_wh = plot_data["SP3 (Wh)"].to_numpy()
    bar_width = 0.72

    fig, axis = plt.subplots(figsize=(8, 6))
    axis.bar(
        x_positions,
        shuttles,
        width=bar_width,
        label="Shuttles",
        color="#737373",
    )
    axis.bar(
        x_positions,
        elevators,
        width=bar_width,
        bottom=shuttles,
        label="Elevators (SP1 + SP3)",
        color="#bdbdbd",
    )
    for index in range(len(categories)):
        separator_y = shuttles[index] + sp1[index]
        axis.hlines(
            separator_y,
            x_positions[index] - bar_width / 2,
            x_positions[index] + bar_width / 2,
            color="#333333",
            linestyle=":",
            linewidth=2,
            zorder=5,
        )
    for index, value in enumerate(shuttles):
        displayed_sp2, displayed_sp1, displayed_sp3 = (
            _rounded_shares_to_100(
                (value, sp1[index], sp3[index])
            )
        )
        axis.text(
            x_positions[index],
            value / 2,
            f"SP2: {displayed_sp2:.1f}%\n"
            f"({shuttle_gains_wh[index]:.1f} Wh)",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
        axis.text(
            x_positions[index],
            shuttles[index] + sp1[index] / 2,
            f"SP1: {displayed_sp1:.1f}%\n"
            f"({sp1_gains_wh[index]:.1f} Wh)",
            ha="center",
            va="center",
            color="black",
            fontweight="bold",
        )
        axis.text(
            x_positions[index],
            shuttles[index] + sp1[index] + sp3[index] / 2,
            f"SP3: {displayed_sp3:.1f}%\n"
            f"({sp3_gains_wh[index]:.1f} Wh)",
            ha="center",
            va="center",
            color="black",
            fontweight="bold",
        )
    axis.plot(
        [],
        [],
        color="#333333",
        linestyle=":",
        linewidth=2,
        label="SP1 / SP3 boundary",
    )

    axis.set_xticks(x_positions, categories)
    axis.set_ylabel("Share of total energy savings (%)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    axis.set_axisbelow(True)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_contribution_curves(
    contributions: pd.DataFrame,
    output_dir: Path,
    log_x: bool = True,
    highlight_b_range=None,
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []
    b_values = sorted(contributions["b"].unique())
    x_tick_labels = [f"{value:g}" for value in b_values]

    for size_class in SIZE_CLASSES:
        data = contributions.loc[
            contributions["Size class"] == size_class
        ].sort_values("b")
        if data.empty:
            raise ValueError(f"No contribution data for {size_class} instances.")

        fig, axis = plt.subplots(figsize=(8, 5))
        if highlight_b_range is not None:
            axis.axvspan(
                highlight_b_range[0],
                highlight_b_range[1],
                color="lightgray",
                alpha=0.5,
                zorder=0,
            )
        axis.plot(
            data["b"],
            data["Shuttles (%)"],
            color="#4d4d4d",
            linestyle="-",
            marker="o",
            linewidth=2.2,
            markersize=7,
            markeredgecolor="#333333",
            markeredgewidth=0.7,
            zorder=4,
            label="Shuttles",
        )
        axis.plot(
            data["b"],
            data["Elevators (%)"],
            color="#a6a6a6",
            linestyle="--",
            marker="s",
            linewidth=1.8,
            markersize=6,
            markerfacecolor="white",
            markeredgecolor="#a6a6a6",
            markeredgewidth=1.2,
            zorder=3,
            label="Elevators (SP1 + SP3)",
        )
        if log_x:
            axis.set_xscale("log")
        else:
            axis.set_xlim(left=0)
        axis.set_xticks(b_values, x_tick_labels)
        axis.set_xlabel("Rack aspect factor b (tiers / columns)")
        axis.set_ylabel("Share of total energy reduction (%)")
        axis.grid(axis="both", linestyle="--", alpha=0.35)
        axis.set_axisbelow(True)
        axis.legend()
        fig.tight_layout()

        output_path = output_dir / f"energy_contribution_by_b_{size_class}.png"
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        output_paths.append(output_path)

    fig, axis = plt.subplots(figsize=(10, 6))
    if highlight_b_range is not None:
        axis.axvspan(
            highlight_b_range[0],
            highlight_b_range[1],
            color="lightgray",
            alpha=0.5,
            zorder=0,
        )
    for size_class in SIZE_CLASSES:
        data = contributions.loc[
            contributions["Size class"] == size_class
        ].sort_values("b")
        color = SIZE_CLASS_COLORS[size_class]
        axis.plot(
            data["b"],
            data["Shuttles (%)"],
            color=color,
            linestyle="-",
            marker="o",
            linewidth=2.2,
            markersize=7,
            markeredgecolor="#333333",
            markeredgewidth=0.6,
            zorder=4,
            label=f"{size_class.title()} - shuttles",
        )
        axis.plot(
            data["b"],
            data["Elevators (%)"],
            color=color,
            linestyle="--",
            marker="s",
            linewidth=1.8,
            markersize=6,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.2,
            zorder=3,
            label=f"{size_class.title()} - elevators",
        )
    if log_x:
        axis.set_xscale("log")
    else:
        axis.set_xlim(left=0)
    axis.set_xticks(b_values, x_tick_labels)
    axis.set_xlabel("Rack aspect factor b (tiers / columns)")
    axis.set_ylabel("Share of total energy reduction (%)")
    axis.grid(axis="both", linestyle="--", alpha=0.35)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    fig.tight_layout(rect=(0, 0.1, 1, 1))

    output_path = output_dir / "energy_contribution_by_b_all_sizes.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    output_paths.append(output_path)
    return output_paths


def main(
    data_dir: Path = DATA_DIR,
    output_dir: Path = PLOT_DIR,
) -> list[Path]:
    comparisons = _load_comparisons(data_dir)
    output_dir = Path(output_dir)
    plot_path = output_dir / "energy_reduction_contributions.png"

    contributions = _reduction_contributions(
        comparisons["SP1"],
        comparisons["SP2"],
        comparisons["SP3"],
    )
    _plot_reduction_contributions(contributions, plot_path)

    curve_data = _contribution_curve_data(
        comparisons["SP1"],
        comparisons["SP2"],
        comparisons["SP3"],
    )
    curve_paths = _plot_contribution_curves(curve_data, output_dir)
    plot_paths = [plot_path, *curve_paths]
    for path in plot_paths:
        print(f"Plot written: {path}")
    return plot_paths


if __name__ == "__main__":
    main()
