"""
A script to compare backpropagation solution of sequencing problem and FCFS
"""
from mypackage.SP.SP1 import SP1
from mypackage.SP.SP2 import SP2
from mypackage.SP.SP3 import SP3
from mypackage.utils.simulation import Simul
from mypackage.utils.create_instances import Instance,InstanceConfig
from mypackage.utils.global_functions import (
    compute_finish_time,
    nb_late_totes,
    total_completion_time_cartons,
    total_lateness_cartons,
    total_lateness_SP2,
)
from mypackage.utils.objects import Tote
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from typing import Any, Callable, Iterable, Mapping, Optional
from scipy.stats import friedmanchisquare

RESULT_COLUMNS = [
    "Instance",
    "Replication",
    "Method",
    "Total Energy",
    "Finish time",
    "Carton completion time",
    "Energy savings",
    "Execution time",
    "Late totes (%) (1)",
    "Carton lateness SP3 (1)",
    "Carton completion time difference (1)",
    "Late totes (%) (2)",
    "Carton lateness SP3 (2)",
    "Carton completion time difference (2)",
    "Late totes (%) (3)",
    "Carton lateness SP3 (3)",
    "Carton completion time difference (3)",
    "Energy savings SP1",
    "Energy savings SP2",
    "Energy savings SP3",
]

LATE_TOTE_COLUMNS = (
    "Late totes (%) (1)",
    "Late totes (%) (2)",
    "Late totes (%) (3)",
)
CARTON_LATENESS_COLUMNS = (
    "Carton lateness SP3 (1)",
    "Carton lateness SP3 (2)",
    "Carton lateness SP3 (3)",
)
COMPLETION_TIME_DIFFERENCE_COLUMNS = (
    "Carton completion time difference (1)",
    "Carton completion time difference (2)",
    "Carton completion time difference (3)",
)

ALPHA_PATTERN = (
    r"alpha\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)
COMPLETION_TIME_TARGETS = (
    ("High", 1.0),
    ("Mean", 0.75),
    ("Low", 0.5),
)
GRAYSCALE_LINE_COLORS = ("#222222", "#666666", "#AAAAAA", "#444444")

MAX_REPLICATION_ATTEMPTS = 50
SP2_INFEASIBLE_ERROR = (
    "No feasible SP2 schedule satisfies the storage pickup intervals."
)

def _equilivrate_S_totes(instance:Instance):
    """Storages are equally dispatched along the horizon planning"""
    sp2_sol = SP2(instance=instance, method="TP").solve(method="FCFS",cycle='DC')
    _, temp,max_temp = Simul(sp2_sol, instance.distances).process()
    Simul.reset_pickup_drop_times(instance.totes)
    nb_batch = len(instance.S_totes)//4
    times = np.linspace(0,max_temp, nb_batch)
    new_times = np.repeat(times, 4)
    #increase inter_times 
    for idx in range(3,len(new_times)):
        i = idx//4  # Position de 1 à len(liste)
        new_times[idx] += 35 * i
    #new_times[4:] = new_times[4:]+60
    return new_times

def set_due_dates(
    totes: list[Tote],
    nb_totes_hour: int,
    t_conveyor: float = 0.0,
    t_buff: float = 0.0,
    t_prep: float = 0.0,
) -> list[float]:
    """Calculate due dates from tote drop-off times and retrieval 
    capacity.

    The due dates are adjusted so the latest one accounts for the time needed to
    retrieve all totes at the specified throughput. Tote objects are not modified.

    Args:
        totes: Non-empty collection of totes with ``temp['drop_SP3']`` values.
        nb_totes_hour: Retrieval throughput in totes per hour.
        t_conveyor: mean spent time on conveyor in seconds.
        t_buff:  mean spent time in buffer in seconds.
        t_prep:  mean preparation time in seconds.

    Returns:
        The due date, in seconds, for each tote.

    """

    nb_retrievals = len(totes)
    if nb_totes_hour <= 0:
        raise ValueError("nb_totes_hour must be positive.")
    if nb_retrievals == 0:
        raise ValueError("At least one tote is required to set due dates.")

    processing_time = t_conveyor + t_buff + t_prep
    carton_due_dates = [
        tote.temp["drop_SP3"] + processing_time for tote in totes
    ]
    threshold = (nb_retrievals * 3600) / nb_totes_hour
    gap = threshold - max(carton_due_dates)
    if gap < 0:
        gap = 0
        print("Throughput is too high to define correct due dates with current drop times")

    return [
        due_date + gap - processing_time for due_date in carton_due_dates
    ]


def _fcfs_completion_targets(fcfs_completion_time: float) -> list[float]:
    """Return the three completion-time thresholds derived from the FCFS run."""
    return [
        fcfs_completion_time / factor
        for _, factor in COMPLETION_TIME_TARGETS
    ]


def _completion_time_for_due_dates(
    totes: list[Tote],
    due_dates: list[float],
) -> float:
    """Measure carton completion time using a consistent due-date ordering."""
    if len(due_dates) != len(totes):
        raise ValueError("A due date is required for each tote.")

    original_due_dates = [tote.due_date for tote in totes]
    try:
        for tote, due_date in zip(totes, due_dates):
            tote.due_date = due_date
        return total_completion_time_cartons(totes)
    finally:
        for tote, due_date in zip(totes, original_due_dates):
            tote.due_date = due_date


def _compute_lateness_metrics(
    totes: list[Tote],
    due_date_sets: list[list[float]],
    carton_completion_time: float,
    fcfs_completion_targets: list[float],
) -> dict[str, float]:
    """Compute late-tote percentages and completion-time deltas per target."""
    if len(due_date_sets) != len(LATE_TOTE_COLUMNS):
        raise ValueError("A due-date set is required for each throughput level.")
    if len(fcfs_completion_targets) != len(COMPLETION_TIME_DIFFERENCE_COLUMNS):
        raise ValueError("A FCFS completion-time target is required per level.")

    original_due_dates = [tote.due_date for tote in totes]
    metrics: dict[str, float] = {}
    try:
        for index, due_dates in enumerate(due_date_sets):
            if len(due_dates) != len(totes):
                raise ValueError(
                    "Each due-date set must contain one value per tote."
                )
            for tote, due_date in zip(totes, due_dates):
                tote.due_date = due_date
            late_percentage = (
                100 * nb_late_totes(totes) / len(totes) if totes else 0.0
            )
            metrics[LATE_TOTE_COLUMNS[index]] = late_percentage
            metrics[CARTON_LATENESS_COLUMNS[index]] = (
                total_lateness_cartons(totes)
            )
            metrics[COMPLETION_TIME_DIFFERENCE_COLUMNS[index]] = (
                carton_completion_time - fcfs_completion_targets[index]
            )
    finally:
        for tote, due_date in zip(totes, original_due_dates):
            tote.due_date = due_date
    return metrics


def _build_result_row(
    instance_index: int,
    replication: int,
    method: str,
    total_energy: float,
    finish_time: float,
    energy_savings: float,
    execution_time: float,
    carton_completion_time: float,
    lateness_metrics: Mapping[str, float],
    component_energy_savings: tuple[float, float, float],
) -> dict[str, float | int | str]:
    """Build a complete result record matching the exported CSV schema."""
    row: dict[str, float | int | str] = {
        "Instance": instance_index,
        "Replication": replication,
        "Method": method,
        "Total Energy": total_energy,
        "Finish time": finish_time,
        "Carton completion time": carton_completion_time,
        "Energy savings": energy_savings,
        "Execution time": execution_time,
        **lateness_metrics,
        "Energy savings SP1": component_energy_savings[0],
        "Energy savings SP2": component_energy_savings[1],
        "Energy savings SP3": component_energy_savings[2],
    }
    if set(row) != set(RESULT_COLUMNS):
        raise ValueError("Result record does not match the dataframe schema.")
    return row


def _plot_alpha_series(
    values: Iterable[float],
    alphas: Iterable[float],
    *,
    y_label: str,
    primary_label: Optional[str] = None,
    additional_series: Optional[Mapping[str, Iterable[float]]] = None,
    horizontal_lines: Optional[Mapping[str, float]] = None,
    save: bool = False,
    file: str,
) -> None:
    """Validate and plot one or more measurements against alpha."""
    alpha_values = np.asarray(list(alphas), dtype=float)
    primary_values = np.asarray(list(values), dtype=float)
    if alpha_values.size == 0:
        raise ValueError("alphas must contain at least one value.")
    if primary_values.ndim != 1 or primary_values.size != alpha_values.size:
        raise ValueError("The plotted values and alphas must have the same length.")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        alpha_values,
        primary_values,
        marker="o",
        color=GRAYSCALE_LINE_COLORS[0],
        label=primary_label,
    )
    for index, (label, series) in enumerate(
        (additional_series or {}).items(),
        start=1,
    ):
        series_values = np.asarray(list(series), dtype=float)
        if series_values.ndim != 1 or series_values.size != alpha_values.size:
            plt.close(fig)
            raise ValueError(
                f"Series {label!r} and alphas must have the same length."
            )
        ax.plot(
            alpha_values,
            series_values,
            marker="o",
            color=GRAYSCALE_LINE_COLORS[
                index % len(GRAYSCALE_LINE_COLORS)
            ],
            label=label,
        )

    line_styles = ("--", ":", "-.")
    for index, (label, value) in enumerate(
        (horizontal_lines or {}).items()
    ):
        ax.axhline(
            y=value,
            color=GRAYSCALE_LINE_COLORS[
                (index + 1) % len(GRAYSCALE_LINE_COLORS)
            ],
            linestyle=line_styles[index % len(line_styles)],
            label=f"{label} ({value:.2f} s)",
        )

    ax.set_xlabel("Alpha")
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    if primary_label is not None or additional_series or horizontal_lines:
        ax.legend()
    fig.tight_layout()
    if save:
        fig.savefig(file, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


def late_totes_vs_alpha(
    nb_late_totes: Iterable[float],
    alphas: Iterable[float],
    save: bool = False,
    file: str = "late_totes_vs_alpha.png",
    *,
    additional_series: Optional[Mapping[str, Iterable[float]]] = None,
    series_labels: Optional[Iterable[str]] = None,
) -> None:
    """Plot late-tote percentages against backpropagation alpha values.

    All plotted series must contain one value for each alpha. Additional
    series are useful for comparing multiple throughput levels on one chart.
    When saving is enabled, the figure is written to ``file`` and not shown;
    otherwise it is displayed interactively.

    Args:
        nb_late_totes: Late-tote values for the primary plotted series.
        alphas: Alpha values corresponding to the late-tote measurements.
        save: Whether to save the chart instead of displaying it.
        file: Destination path used when ``save`` is ``True``.
        additional_series: Optional mapping of legend labels to additional
            late-tote value iterables, each aligned with ``alphas``.

    Raises:
        ValueError: If there are no alpha values or any series has a different
            number of observations from ``alphas``.
    """
    primary_label = "Late totes (%) (1)"
    labeled_additional_series = additional_series
    if series_labels is not None:
        labels = list(series_labels)
        additional_values = list((additional_series or {}).values())
        if len(labels) != len(additional_values) + 1:
            raise ValueError(
                "series_labels must provide one label for each plotted series."
            )
        primary_label = labels[0]
        labeled_additional_series = dict(
            zip(labels[1:], additional_values)
        )

    _plot_alpha_series(
        nb_late_totes,
        alphas,
        y_label="Late totes (%)",
        primary_label=primary_label,
        additional_series=labeled_additional_series,
        save=save,
        file=file,
    )

def energy_savings_sp3_vs_alpha(
    energy_savings_sp3: Iterable[float],
    alphas: Iterable[float],
    save: bool = False,
    file: str = "energy_savings_sp3_vs_alpha.png",
) -> None:
    """Plot SP3 energy savings relative to FCFS against alpha values.

    Args:
        energy_savings_sp3: SP3 energy savings relative to the FCFS energy
            baseline, expressed as percentages.
        alphas: Alpha values corresponding to the energy-savings measurements.
        save: Whether to save the chart instead of displaying it.
        file: Destination path used when ``save`` is ``True``.

    Raises:
        ValueError: If ``alphas`` is empty or the two iterables have different
            lengths.
    """
    _plot_alpha_series(
        energy_savings_sp3,
        alphas,
        y_label="Energy savings (%)",
        save=save,
        file=file,
    )

def completion_time_vs_alpha(
    completion_time_differences: Iterable[float],
    alphas: Iterable[float],
    save: bool = False,
    file: str = "completion_time_vs_alpha.png",
) -> None:
    """Plot completion-time differences from FCFS, centered on its baseline."""
    _plot_alpha_series(
        completion_time_differences,
        alphas,
        y_label="Carton completion time difference vs FCFS (s)",
        primary_label="Lift-priority approach",
        horizontal_lines={"FCFS baseline": 0.0},
        save=save,
        file=file,
    )


def carton_lateness_vs_alpha(
    carton_lateness: Iterable[float],
    alphas: Iterable[float],
    save: bool = False,
    file: str = "carton_lateness_vs_alpha.png",
    *,
    additional_series: Optional[Mapping[str, Iterable[float]]] = None,
) -> None:
    """Plot carton completion-time differences for the three FCFS targets."""
    _plot_alpha_series(
        carton_lateness,
        alphas,
        y_label="Accumulated carton lateness (s)",
        primary_label=CARTON_LATENESS_COLUMNS[0],
        additional_series=additional_series,
        save=save,
        file=file,
    )


def _plot_metrics_by_instance(
    replications: pd.DataFrame,
    output_dir: str,
    plot_specs: list[
        tuple[list[str], str, str, Callable[..., None]]
    ],
) -> None:
    """Create per-instance alpha plots for configured metric groups."""
    data = replications.copy()
    data["Alpha"] = pd.to_numeric(
        data["Method"].str.extract(ALPHA_PATTERN, expand=False),
        errors="coerce",
    )
    alpha_data = data.dropna(subset=["Alpha"])
    for metric_columns, subdirectory, filename_prefix, plot_function in plot_specs:
        metric_output_dir = os.path.join(output_dir, subdirectory)
        os.makedirs(metric_output_dir, exist_ok=True)
        for instance_id in replications["Instance"].dropna().unique():
            instance_rows = alpha_data.loc[
                alpha_data["Instance"] == instance_id
            ]
            if instance_rows.empty:
                raise ValueError(
                    f"No alpha-based measurements found for instance {instance_id}."
                )
            mean_by_alpha = (
                instance_rows.groupby("Alpha", as_index=False)[metric_columns]
                .mean()
                .sort_values("Alpha")
            )
            plot_kwargs = {}
            if len(metric_columns) > 1:
                plot_kwargs["additional_series"] = {
                    column: mean_by_alpha[column]
                    for column in metric_columns[1:]
                }
            if plot_function is late_totes_vs_alpha:
                fcfs_rows = data.loc[
                    (data["Instance"] == instance_id)
                    & (data["Method"] == "FCFS")
                ]
                if fcfs_rows.empty:
                    raise ValueError(
                        f"No FCFS baseline found for instance {instance_id}."
                    )
                if "Carton completion time" not in fcfs_rows.columns:
                    raise ValueError(
                        "FCFS rows must contain 'Carton completion time' "
                        "to label the throughput levels."
                    )
                fcfs_completion_time = pd.to_numeric(
                    fcfs_rows["Carton completion time"],
                    errors="raise",
                ).mean()
                plot_kwargs["series_labels"] = [
                    f"{level_name} makespan limit"
                    for level_name, multiplier in COMPLETION_TIME_TARGETS
                ]
            plot_function(
                mean_by_alpha[metric_columns[0]],
                mean_by_alpha["Alpha"],
                save=True,
                file=os.path.join(
                    metric_output_dir,
                    f"{filename_prefix}_instance_{instance_id}.png",
                ),
                **plot_kwargs,
            )


def analyze_alpha_influence(
    all_replications_csv: str | os.PathLike[str],
    statistics_csv: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Test alpha effects on energy, completion time, and late-tote rates.

    A Friedman test is applied to repeated measurements across alpha values,
    blocking by instance and replication. P-values are Holm-adjusted across
    all five tested outcomes.
    """
    all_replications_path = os.fspath(all_replications_csv)
    if statistics_csv is None:
        statistics_csv = os.path.join(
            os.path.dirname(all_replications_path),
            "Back_vs_FCFS_alpha_influence_statistics.csv",
        )

    required_columns = (
        "Instance",
        "Replication",
        "Method",
        "Energy savings",
        COMPLETION_TIME_DIFFERENCE_COLUMNS[0],
        *LATE_TOTE_COLUMNS,
    )
    results = pd.read_csv(all_replications_path)
    missing_columns = [
        column for column in required_columns if column not in results.columns
    ]
    if missing_columns:
        raise ValueError(
            f"All-replications CSV is missing required columns: "
            f"{missing_columns}."
        )
    if results[["Instance", "Replication", "Method"]].isna().any().any():
        raise ValueError(
            "All-replications CSV contains missing instance, replication, "
            "or method values."
        )

    results["Replication"] = pd.to_numeric(
        results["Replication"],
        errors="raise",
    )
    fcfs_results = results.loc[results["Method"] == "FCFS"]
    backpropagation = results.loc[results["Method"] != "FCFS"].copy()
    if fcfs_results.empty or backpropagation.empty:
        raise ValueError(
            "All-replications CSV must contain FCFS and backpropagation rows."
        )

    block_columns = ["Instance", "Replication"]
    if fcfs_results.duplicated(block_columns).any():
        raise ValueError(
            "All-replications CSV contains more than one FCFS row per "
            "instance and replication."
        )
    backpropagation_blocks = backpropagation[block_columns].drop_duplicates()
    matched_blocks = backpropagation_blocks.merge(
        fcfs_results[block_columns],
        on=block_columns,
        how="left",
        indicator=True,
    )
    if (matched_blocks["_merge"] != "both").any():
        raise ValueError(
            "Some backpropagation rows have no matching FCFS replication."
        )

    alpha_text = backpropagation["Method"].str.extract(
        ALPHA_PATTERN,
        expand=False,
    )
    if alpha_text.isna().any():
        raise ValueError(
            "Could not extract alpha from every backpropagation method label."
        )
    backpropagation["Alpha"] = pd.to_numeric(alpha_text, errors="raise")
    if not np.isfinite(backpropagation["Alpha"].to_numpy(dtype=float)).all():
        raise ValueError("Alpha values in Method labels must be finite.")
    if backpropagation.duplicated([*block_columns, "Alpha"]).any():
        raise ValueError(
            "All-replications CSV contains duplicate alpha values for an "
            "instance and replication."
        )

    metric_specs = (
        ("Energy savings vs FCFS (%)", "Energy savings"),
        (
            "Carton completion time difference vs FCFS (s)",
            COMPLETION_TIME_DIFFERENCE_COLUMNS[0],
        ),
        *(
            (
                f"Late totes (%) ({level_name} makespan)",
                metric_column,
            )
            for (level_name, _), metric_column in zip(
                COMPLETION_TIME_TARGETS,
                LATE_TOTE_COLUMNS,
            )
        ),
    )
    raw_results: list[dict[str, Any]] = []
    for measurement, metric_column in metric_specs:
        backpropagation[metric_column] = pd.to_numeric(
            backpropagation[metric_column],
            errors="raise",
        )
        metric_values = backpropagation[metric_column].to_numpy(dtype=float)
        if np.isinf(metric_values).any():
            raise ValueError(
                f"Metric {metric_column!r} contains infinite values."
            )

        pivoted = backpropagation.pivot(
            index=block_columns,
            columns="Alpha",
            values=metric_column,
        ).sort_index(axis=1)
        alpha_levels = list(pivoted.columns)
        if len(alpha_levels) < 3:
            raise ValueError(
                "At least three distinct alpha values are required for "
                "the Friedman test."
            )

        complete_blocks = pivoted.dropna()
        if len(complete_blocks) < 2:
            raise ValueError(
                f"At least two complete instance-replication blocks are "
                f"required for {measurement!r}."
            )
        observations = complete_blocks.to_numpy(dtype=float)
        if np.all(np.ptp(observations, axis=1) <= 1e-12):
            statistic = 0.0
            p_value = 1.0
        else:
            test_result = friedmanchisquare(
                *(complete_blocks[alpha].to_numpy() for alpha in alpha_levels)
            )
            statistic = float(test_result.statistic)
            p_value = float(test_result.pvalue)
            if not np.isfinite(statistic) or not np.isfinite(p_value):
                raise ValueError(
                    f"The Friedman test could not produce finite statistics "
                    f"for {measurement!r}."
                )

        complete_count = len(complete_blocks)
        alpha_count = len(alpha_levels)
        raw_results.append(
            {
                "Measure": measurement,
                "Test": "Friedman repeated-measures test",
                "Friedman statistic": statistic,
                "p-value": p_value,
                "Kendall W": statistic / (complete_count * (alpha_count - 1)),
                "Complete instance-replications": complete_count,
                "Dropped incomplete instance-replications": (
                    len(pivoted) - complete_count
                ),
                "Alpha levels": ", ".join(
                    format(float(alpha), ".12g") for alpha in alpha_levels
                ),
            }
        )

    sorted_indices = sorted(
        range(len(raw_results)),
        key=lambda index: raw_results[index]["p-value"],
    )
    adjusted_p_values = [0.0] * len(raw_results)
    previous_adjusted = 0.0
    for rank, index in enumerate(sorted_indices):
        adjusted = min(
            1.0,
            (len(raw_results) - rank) * raw_results[index]["p-value"],
        )
        previous_adjusted = max(previous_adjusted, adjusted)
        adjusted_p_values[index] = previous_adjusted

    for result, adjusted_p in zip(raw_results, adjusted_p_values):
        result["Holm-adjusted p-value"] = adjusted_p
        result["Significant (Holm-adjusted, 0.05)"] = adjusted_p < 0.05

    statistics = pd.DataFrame.from_records(raw_results)
    statistics.to_csv(statistics_csv, index=False)
    return statistics


def write_alpha_influence_latex(
    statistics_csv: str | os.PathLike[str],
) -> str:
    """Convert the existing Friedman statistics CSV to a same-name LaTeX table."""
    csv_path = os.fspath(statistics_csv)
    tex_path = os.path.splitext(csv_path)[0] + ".tex"
    required_columns = (
        "Measure",
        "Friedman statistic",
        "p-value",
    )
    statistics = pd.read_csv(csv_path)
    missing_columns = [
        column for column in required_columns if column not in statistics.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Friedman statistics CSV is missing columns: {missing_columns}."
        )
    if statistics.empty:
        raise ValueError("Friedman statistics CSV contains no results.")
    if statistics[list(required_columns)].isna().any().any():
        raise ValueError("Friedman statistics CSV contains missing values.")

    numeric_columns = (
        "Friedman statistic",
        "p-value",
    )
    for column in numeric_columns:
        statistics[column] = pd.to_numeric(statistics[column], errors="raise")
    if not np.isfinite(statistics[list(numeric_columns)].to_numpy()).all():
        raise ValueError("Friedman statistics CSV contains non-finite values.")

    def escape_latex(value: Any) -> str:
        replacements = {
            "\\": r"\textbackslash{}",
            "&": r"\&",
            "%": r"\%",
            "$": r"\$",
            "#": r"\#",
            "_": r"\_",
            "{": r"\{",
            "}": r"\}",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
        }
        return "".join(
            replacements.get(character, character) for character in str(value)
        )

    headers = [
        "Measure",
        "Friedman statistic",
        "p-value",
    ]
    column_spec = "lrr"
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\hline",
        " & ".join(escape_latex(header) for header in headers) + r" \\",
        r"\hline",
    ]
    for _, row in statistics.iterrows():
        cells = [
            escape_latex(row["Measure"]),
            f"{row['Friedman statistic']:.4g}",
            f"{row['p-value']:.3g}",
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            (
                r"\caption{Friedman tests of the effect of alpha on energy "
                r"savings, carton completion-time difference, and late-tote "
                r"percentages. P-values are adjusted using Holm's method.}"
            ),
            r"\label{tab:backpropagation-alpha-friedman}",
            r"\end{table}",
            "",
        ]
    )
    with open(tex_path, "w", encoding="utf-8", newline="\n") as tex_file:
        tex_file.write("\n".join(lines))
    return tex_path


def _run_replication(
    instance_index: int,
    replication: int,
    size: tuple[int, int],
    nb_totes_hour: list[int],
    alphas: Iterable[float],
    seed: int,
) -> list[dict[str, float | int | str]]:
    config = InstanceConfig(
        nb_aisles=1,
        weight_range=(10, 32),
        seed=seed,
        due_date_scale=1_000_000,
    )
    instance = Instance(
        rack_shape=size,
        nb_retrievals=100,
        nb_storages=100,
        config=config,
    )
    replication_rows = []

    Simul.reset_pickup_drop_times(instance.totes)
    times = _equilivrate_S_totes(instance)
    sp1_sol = SP1(instance,equilibrate=times).solve(method="FCFS")
    fcfs_sp1_E, _ = Simul(sp1_sol, instance.distances).process()

    sp2 = SP2(instance=instance, method="PDPWTW")
    sp2_sol = sp2.solve(method="FCFS")
    fcfs_sp2_E, _,_ = Simul(sp2_sol, instance.distances).process()

    sp3 = SP3(instance=instance)
    sp3_sol = sp3.solve(method="FCFS", double_load=False)
    fcfs_sp3_E, _ = Simul(sp3_sol, instance.distances).process()

    fcfs_energy = fcfs_sp1_E + fcfs_sp2_E + fcfs_sp3_E
    finish = compute_finish_time(instance.R_totes)
    fcfs_due_dates = [tote.due_date for tote in instance.R_totes]
    fcfs_completion_time = _completion_time_for_due_dates(
        instance.R_totes,
        fcfs_due_dates,
    )
    fcfs_completion_targets = _fcfs_completion_targets(fcfs_completion_time)
    fcfs_exec_time = (
        sp1_sol.exec_time + sp2_sol.exec_time + sp3_sol.exec_time
    )

    due_date_sets = [
        set_due_dates(instance.R_totes, throughput)
        for throughput in nb_totes_hour
    ]
    fcfs_lateness_metrics = _compute_lateness_metrics(
        instance.R_totes,
        due_date_sets,
        fcfs_completion_time,
        fcfs_completion_targets,
    )
    replication_rows.append(
        _build_result_row(
            instance_index,
            replication,
            "FCFS",
            fcfs_energy,
            finish,
            0.0,
            fcfs_exec_time,
            fcfs_completion_time,
            fcfs_lateness_metrics,
            (0.0, 0.0, 0.0),
        )
    )

    for tote, due_date in zip(instance.R_totes, due_date_sets[0]):
        tote.due_date = due_date

    for alpha in alphas:
        Simul.reset_pickup_drop_times(instance.totes)

        times = _equilivrate_S_totes(instance)
        sp1 = SP1(instance,equilibrate=times)
        sp1_sol = sp1.solve(method="FCFS")
        sp1_E, _ = Simul(sp1_sol, instance.distances).process()

        sp3 = SP3(instance=instance, routes="2")
        sp3_sol = sp3.solve(
            method="SPPS",
            SPPS_method="DMH",
            batch_cost="Optimal",
            alpha=alpha,
            nb_totes_tier=3,
            perc_diff=100,
        )
        Simul(sp3_sol, instance.distances).process()

        sp2 = SP2(instance=instance, method="PDPWTW")
        sp2_sol = sp2.solve(method="FCFS")
        sp2_E, _,_= Simul(sp2_sol, instance.distances).process()

        sp3_sol._update_availability_times()
        sp3_E, _ = Simul(sp3_sol, instance.distances).process()
        Simul.are_pickup_drop_times_coherent(instance.totes)

        retro_sp_energy = sp1_E + sp2_E + sp3_E
        energy_savings = (
            (fcfs_energy - retro_sp_energy) / fcfs_energy * 100
        )
        component_energy_savings = (
            (fcfs_sp1_E - sp1_E) / fcfs_sp1_E * 100,
            (fcfs_sp2_E - sp2_E) / fcfs_sp2_E * 100,
            (fcfs_sp3_E - sp3_E) / fcfs_sp3_E * 100,
        )
        carton_completion_time = _completion_time_for_due_dates(
            instance.R_totes,
            fcfs_due_dates,
        )
        lateness_metrics = _compute_lateness_metrics(
            instance.R_totes,
            due_date_sets,
            carton_completion_time,
            fcfs_completion_targets,
        )
        finish = compute_finish_time(instance.R_totes)
        exec_time = (
            sp1_sol.exec_time + sp2_sol.exec_time + sp3_sol.exec_time
        )
        replication_rows.append(
            _build_result_row(
                instance_index,
                replication,
                f"Back with alpha = {alpha}",
                retro_sp_energy,
                finish,
                energy_savings,
                exec_time,
                carton_completion_time,
                lateness_metrics,
                component_energy_savings,
            )
        )

    return replication_rows


def _run_replication_with_retries(
    instance_index: int,
    replication: int,
    size: tuple[int, int],
    nb_totes_hour: list[int],
    alphas: Iterable[float],
    seed_stride: int,
) -> list[dict[str, float | int | str]]:
    base_seed = 42 + instance_index + replication
    alpha_values = tuple(alphas)
    for attempt in range(MAX_REPLICATION_ATTEMPTS):
        seed = base_seed + attempt * seed_stride
        try:
            return _run_replication(
                instance_index,
                replication,
                size,
                nb_totes_hour,
                alpha_values,
                seed,
            )
        except ValueError as error:
            if str(error) != SP2_INFEASIBLE_ERROR:
                raise
            if attempt + 1 == MAX_REPLICATION_ATTEMPTS:
                raise RuntimeError(
                    f"Replication {replication + 1} for instance "
                    f"{instance_index + 1} remained infeasible after "
                    f"{MAX_REPLICATION_ATTEMPTS} attempts."
                ) from error
            print(
                f"SP2 found no feasible schedule for instance "
                f"{instance_index + 1}, replication {replication + 1}; "
                f"retrying with seed {seed + seed_stride} "
                f"({attempt + 2}/{MAX_REPLICATION_ATTEMPTS})."
            )

    raise RuntimeError("Replication retry loop ended unexpectedly.")


def run_experiment(
    output_dir: str | None = None,
    only_plots: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run simulations and plot results, or plot existing CSV files only."""
    output_dir = os.path.abspath(
        output_dir
        or os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "results",
            "without_DES",
            "with_due_dates",
            "alpha_influence",
        )
    )
    mean_csv = os.path.join(
        output_dir,
        "Back_vs_FCFS_alpha_throughput_mean.csv",
    )
    all_csv = os.path.join(
        output_dir,
        "Back_vs_FCFS_alpha_throughput_all.csv",
    )
    statistics_csv = os.path.join(
        output_dir,
        "Back_vs_FCFS_alpha_influence_statistics.csv",
    )

    if only_plots:
        missing_csvs = [
            path
            for path in (mean_csv, all_csv, statistics_csv)
            if not os.path.isfile(path)
        ]
        if missing_csvs:
            raise FileNotFoundError(
                "CSV result files required for only_plots=True are missing: "
                + ", ".join(missing_csvs)
            )
        resultats = pd.read_csv(mean_csv)
        all_replications = pd.read_csv(all_csv)
        write_alpha_influence_latex(statistics_csv)
    else:
        os.makedirs(output_dir, exist_ok=True)
        sizes = [(27, 128), (27, 116), (23, 88)]  
        nb_instances = len(sizes)
        nb_replications = 10
        max_throughput = [800, 900, 400]
        throughput_levels = [1, 0.75, 0.5]
        nb_totes_hour = [
            [
                int(max_throughput[index] * level)
                for level in throughput_levels
            ]
            for index in range(nb_instances)
        ]
        alphas = np.linspace(0.01, 3, 20)
        result_rows: list[dict[str, float | int | str]] = []

        for instance_index, size in enumerate(sizes):
            for replication in range(nb_replications):
                result_rows.extend(
                    _run_replication_with_retries(
                        instance_index,
                        replication,
                        size,
                        nb_totes_hour[instance_index],
                        alphas,
                        nb_replications,
                    )
                )
                print(
                    f"Replication {replication + 1}/{nb_replications} "
                    "done!"
                )
            print(
                f"Instance {instance_index + 1}/{nb_instances} done!"
            )

        all_replications = pd.DataFrame.from_records(
            result_rows,
            columns=RESULT_COLUMNS,
        )
        metric_columns = [
            column
            for column in all_replications.columns
            if column not in ("Instance", "Replication", "Method")
        ]
        resultats = (
            all_replications.groupby(
                ["Instance", "Method"],
                as_index=False,
            )[metric_columns]
            .mean()
        )
        resultats.to_csv(mean_csv, index=False)
        all_replications.to_csv(all_csv, index=False)

    if not only_plots:
        analyze_alpha_influence(all_csv, statistics_csv)
        write_alpha_influence_latex(statistics_csv)
    _plot_metrics_by_instance(
        all_replications,
        output_dir,
        [
            (
                list(LATE_TOTE_COLUMNS),
                "late_totes_vs_alpha",
                "late_totes",
                late_totes_vs_alpha,
            ),
            (
                ["Energy savings SP3"],
                "energy_savings_sp3_vs_alpha",
                "energy_savings_sp3",
                energy_savings_sp3_vs_alpha,
            ),
            (
                list(CARTON_LATENESS_COLUMNS),
                "carton_lateness_vs_alpha",
                "carton_lateness",
                carton_lateness_vs_alpha,
            ),
            (
                [COMPLETION_TIME_DIFFERENCE_COLUMNS[0]],
                "completion_time_vs_alpha",
                "completion_time",
                completion_time_vs_alpha,
            ),
        ],
    )

    return all_replications, resultats


if __name__ == "__main__":
    run_experiment(only_plots=True)
        