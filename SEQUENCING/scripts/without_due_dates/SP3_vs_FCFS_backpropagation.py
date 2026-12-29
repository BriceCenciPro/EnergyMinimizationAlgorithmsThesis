"""Compare SP3 FCFS with DMH for the backpropagation configuration."""

from pathlib import Path
import random

import numpy as np
import pandas as pd

from mypackage.SP.SP3 import SP3
from mypackage.utils.create_instances import Instance, InstanceConfig
from mypackage.utils.instance_suite import generate_instance_specs
from mypackage.utils.simulation import Simul


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = PROJECT_ROOT / "results" / "without_DES" / "without_due_dates"
NB_REPLICATIONS = 10
ONLY_PLOTS = True
B_MIN = 0.05
B_MAX = 1
INSTANCE_SPECS = tuple(
    spec
    for spec in generate_instance_specs()
    if B_MIN <= spec.b <= B_MAX
)
DMH_ALPHA = 100
DMH_NB_TOTES_TIER = 2
DMH_PERC_DIFF = 100
RESULT_COLUMNS = [
    "Instance type",
    "Size class",
    "b",
    "Rack shape",
    "Positions",
    "Retrievals",
    "Storages",
    "Method",
    "Total Energy (kWh)",
    "Total time (min)",
    "Energy savings",
    "Time savings",
    "Execution time",
]
REPLICATION_COLUMNS = ["Instance", "Replication", *RESULT_COLUMNS]
LATEX_COLUMNS = [
    "Instance",
    "Retrievals",
    "Method",
    "Total Energy (kWh)",
    "Energy savings",
    "Execution time",
]


def determine_retrieving_order(totes):
    """Assign a virtual SP2 drop time to each tote to define its FCFS order."""
    for tote in totes:
        tote.temp["drop_SP2"] = random.randint(0, 1000)


def _percentage_gap(value, baseline, metric):
    if baseline == 0:
        raise ZeroDivisionError(
            f"Cannot calculate the {metric} gap against a zero FCFS value."
        )
    return 100 * (value - baseline) / baseline


def _read_filtered_results(csv_path):
    data = pd.read_csv(csv_path)
    if "b" not in data.columns:
        raise ValueError(f"{csv_path} does not contain a b column.")
    data["b"] = pd.to_numeric(data["b"], errors="raise")
    return data.loc[(data["b"] >= B_MIN) & (data["b"] <= B_MAX)].copy()


def _write_latex_table(csv_path, output_path, include_replication=False):
    """Convert the experiment's summary or replication CSV into a LaTeX table."""
    data = _read_filtered_results(csv_path)
    if "Method" not in data.columns:
        raise ValueError(f"{csv_path} does not contain a Method column.")
    if not include_replication:
        instance_ids = data["Instance type"].drop_duplicates().tolist()
        instance_numbers = {
            instance_id: index + 1
            for index, instance_id in enumerate(instance_ids)
        }
        data["Instance"] = data["Instance type"].map(instance_numbers)

    columns = [
        *(["Instance", "Replication"] if include_replication else []),
        *(
            LATEX_COLUMNS[1:]
            if include_replication
            else LATEX_COLUMNS
        ),
    ]
    missing_columns = [column for column in columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"{csv_path} is missing table columns: {missing_columns}.")
    if data.empty:
        raise ValueError(f"{csv_path} contains no rows for the LaTeX table.")
    data = data.loc[:, columns].rename(
        columns={
            "Total Energy (kWh)": "Total Energy (Wh)",
            "Energy savings": r"Energy savings (\%)",
            "Execution time": "CPU time (s)",
        }
    )
    columns = data.columns.tolist()

    if include_replication:
        caption = (
            "SP3 energy savings of DMH relative to FCFS for each replication."
        )
        label = "tab:SP3_vs_FCFS_backpropagation_all_replications"
    else:
        caption = "Mean SP3 energy savings of DMH relative to FCFS."
        label = "tab:SP3_vs_FCFS_backpropagation"

    alignments = {
        "Instance": "c",
        "Replication": "c",
        "Retrievals": "c",
        "Method": "c",
        "Total Energy (Wh)": "r",
        r"Energy savings (\%)": "r",
        "CPU time (s)": "r",
    }

    def format_cell(column, value):
        if pd.isna(value):
            return ""
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            decimals = 1 if column == "Total Energy (Wh)" else 2
            return (
                str(int(value))
                if float(value).is_integer()
                else f"{value:.{decimals}f}"
            )
        return str(value)

    column_spec = "".join(alignments.get(column, "r") for column in columns)
    lines = [
        r"% Dans le préambule : \usepackage{multirow}",
        r"\begin{table}[H]",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabularx}{\textwidth}{" + column_spec + "}",
        r"    \toprule",
        "    "
        + " & ".join(f"\\textbf{{{column}}}" for column in columns)
        + r" \\",
        r"    \midrule",
    ]
    group_columns = ["Instance"]
    if include_replication:
        group_columns.append("Replication")
    for group_index, (_, group) in enumerate(
        data.groupby(group_columns, sort=False, dropna=False)
    ):
        if group_index:
            lines.append(r"    \midrule")
        for row_index, (_, row) in enumerate(group.iterrows()):
            cells = []
            for column in columns:
                value = row[column]
                if column in group_columns:
                    cells.append(
                        rf"\multirow{{{len(group)}}}{{*}}{{{value}}}"
                        if row_index == 0
                        else ""
                    )
                elif column == "Retrievals":
                    cells.append(
                        rf"\multirow{{{len(group)}}}{{*}}{{{value}}}"
                        if row_index == 0
                        else ""
                    )
                elif column == "Total Energy (Wh)" and pd.notna(value):
                    cells.append(format_cell(column, value * 1000))
                elif column == r"Energy savings (\%)" and pd.notna(value):
                    cells.append(format_cell(column, -value))
                elif column == "CPU time (s)" and pd.notna(value) and value < 0.1:
                    cells.append(r"$<0.1$")
                else:
                    cells.append(format_cell(column, value))
            lines.append("    " + " & ".join(cells) + r" \\")
    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabularx}",
            r"  \caption{" + caption + "}",
            r"  \label{" + label + "}",
            r"\end{table}",
        ]
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    latex = "\n".join(lines)
    output_path.write_text(latex, encoding="utf-8")
    print(f"LaTeX table written: {output_path}")
    return latex


def run_experiment(output_dir=None, only_plots=False):
    """Run replications, or regenerate LaTeX tables from existing CSVs."""
    output_dir = Path(output_dir) if output_dir is not None else RESULT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    mean_csv = output_dir / "SP3_vs_FCFS_backpropagation.csv"
    replication_csv = (
        output_dir / "SP3_vs_FCFS_backpropagation_all_replications.csv"
    )

    if only_plots:
        _write_latex_table(
            mean_csv,
            output_dir / "SP3_vs_FCFS_backpropagation.tex",
        )
        _write_latex_table(
            replication_csv,
            output_dir / "SP3_vs_FCFS_backpropagation_all_replications.tex",
            include_replication=True,
        )
        return

    mean_rows = []
    replication_rows = []

    for instance_index, spec in enumerate(INSTANCE_SPECS):
        rack_shape = spec.rack_shape
        retrievals = spec.nb_retrievals
        storages = spec.nb_storages
        accumulated = {
            "FCFS": np.zeros(3, dtype=float),
            "DMH": np.zeros(3, dtype=float),
        }

        for replication in range(NB_REPLICATIONS):
            config = InstanceConfig(
                nb_aisles=1,
                seed=spec.seed + replication,
                due_date_scale=10**5,
            )
            instance = Instance(
                rack_shape=rack_shape,
                nb_storages=storages,
                nb_retrievals=retrievals,
                config=config,
            )
            determine_retrieving_order(instance.R_totes)

            fcfs_solution = SP3(instance).solve(
                method="FCFS",
                double_load=False,
            )
            fcfs_energy, fcfs_time = Simul(
                fcfs_solution, instance.distances
            ).process()

            Simul.reset_pickup_drop_times(instance.R_totes)
            dmh_solution = SP3(instance, routes="2").solve(
                method="SPPS",
                SPPS_method="DMH",
                buffer_limit=False,
                batch_cost="Optimal",
                alpha=DMH_ALPHA,
                nb_totes_tier=DMH_NB_TOTES_TIER,
                perc_diff=DMH_PERC_DIFF,
            )
            dmh_energy, dmh_time = Simul(
                dmh_solution, instance.distances
            ).process()

            replication_metrics = {
                "FCFS": (fcfs_energy, fcfs_time, fcfs_solution.exec_time),
                "DMH": (dmh_energy, dmh_time, dmh_solution.exec_time),
            }
            for method, (energy, total_time, execution_time) in (
                replication_metrics.items()
            ):
                accumulated[method] += np.array(
                    [energy, total_time, execution_time]
                )
                replication_rows.append(
                    {
                        "Instance type": spec.instance_id,
                        "Size class": spec.size_class,
                        "b": float(spec.b),
                        "Instance": instance_index + 1,
                        "Replication": replication + 1,
                        "Rack shape": rack_shape,
                        "Positions": spec.nb_positions,
                        "Retrievals": retrievals,
                        "Storages": storages,
                        "Method": method,
                        "Total Energy (kWh)": energy,
                        "Total time (min)": total_time,
                        "Energy savings": _percentage_gap(
                            energy, fcfs_energy, "energy"
                        ),
                        "Time savings": _percentage_gap(
                            total_time, fcfs_time, "time"
                        ),
                        "Execution time": execution_time,
                    }
                )

            print(
                f"Replication {replication + 1}/{NB_REPLICATIONS} "
                f"of instance {spec.instance_id} "
                f"({instance_index + 1}/{len(INSTANCE_SPECS)}) solved."
            )

        mean_values = {
            method: accumulated[method] / NB_REPLICATIONS
            for method in ("FCFS", "DMH")
        }
        fcfs_mean_energy, fcfs_mean_time, _ = mean_values["FCFS"]
        for method in ("FCFS", "DMH"):
            mean_energy, mean_time, mean_execution_time = mean_values[method]
            mean_rows.append(
                {
                    "Instance type": spec.instance_id,
                    "Size class": spec.size_class,
                    "b": float(spec.b),
                    "Rack shape": rack_shape,
                    "Positions": spec.nb_positions,
                    "Retrievals": retrievals,
                    "Storages": storages,
                    "Method": method,
                    "Total Energy (kWh)": mean_energy,
                    "Total time (min)": mean_time,
                    "Energy savings": _percentage_gap(
                        mean_energy, fcfs_mean_energy, "energy"
                    ),
                    "Time savings": _percentage_gap(
                        mean_time, fcfs_mean_time, "time"
                    ),
                    "Execution time": mean_execution_time,
                }
            )
        print(f"Instance {spec.instance_id} solved.")

    mean_results = pd.DataFrame(mean_rows, columns=RESULT_COLUMNS)
    all_replications = pd.DataFrame(
        replication_rows,
        columns=REPLICATION_COLUMNS,
    )
    mean_results.to_csv(mean_csv, index=False)
    all_replications.to_csv(replication_csv, index=False)
    _write_latex_table(
        mean_csv,
        output_dir / "SP3_vs_FCFS_backpropagation.tex",
    )
    _write_latex_table(
        replication_csv,
        output_dir / "SP3_vs_FCFS_backpropagation_all_replications.tex",
        include_replication=True,
    )
    return mean_results, all_replications


if __name__ == "__main__":
    run_experiment(only_plots=ONLY_PLOTS)
