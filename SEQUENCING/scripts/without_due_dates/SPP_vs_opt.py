"""Compare SP3 SPP variants and DMH across retrieval-order replications."""

from pathlib import Path
import random

import numpy as np
import pandas as pd

from mypackage.SP.SP3 import SP3
from mypackage.utils.create_instances import Instance, InstanceConfig
from mypackage.utils.simulation import Simul


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = PROJECT_ROOT / "results" / "without_DES" / "without_due_dates"
NB_REPLICATIONS = 10
RETRIEVAL_COUNTS = (8, 12, 16, 20, 24)
RACK_SHAPE = (20, 20)
NB_STORAGES = 0
BASE_SEED = 42
METHODS = ("SPP", "SPP-4", "DMH")
RESULT_COLUMNS = [
    "Instance type",
    "Size class",
    "b",
    "Rack shape",
    "Positions",
    "Number of totes",
    "Method",
    "Energy (kWh)",
    "Total time (min)",
    "Energy gap with optimal",
    "Time gap with optimal",
    "Execution time",
]
REPLICATION_COLUMNS = ["Instance", "Replication", *RESULT_COLUMNS]
LATEX_COLUMNS = [
    "Instance type",
    "Number of totes",
    "Method",
    "Energy (kWh)",
    "Energy gap with optimal",
    "Execution time",
]
LATEX_COLUMN_LABELS = {
    "Instance type": "Instance",
    "Energy (kWh)": "Energy (Wh)",
    "Energy gap with optimal": r"Energy gap with optimal (\%)",
    "Execution time": "CPU time (s)",
}


def determine_retrieving_order(totes):
    """Assign a virtual SP2 drop time to each tote to define its FCFS order."""
    for tote in totes:
        tote.temp["drop_SP2"] = random.randint(0, 1000)


def _percentage_difference(value, baseline, metric):
    if baseline == 0:
        raise ZeroDivisionError(
            f"Cannot calculate the {metric} gap against a zero SPP value."
        )
    return 100 * (value - baseline) / baseline


def _energy_saving(value, baseline):
    if baseline == 0:
        raise ZeroDivisionError(
            "Cannot calculate energy savings against zero SPP energy."
        )
    return 100 * (baseline - value) / baseline


def _write_latex_table(csv_path, output_path, include_replication=False):
    """Create the SPP comparison table using the existing DMH table layout."""
    data = pd.read_csv(csv_path)
    if data.empty:
        raise ValueError(f"{csv_path} contains no rows for the LaTeX table.")

    columns = [
        *(["Replication"] if include_replication else []),
        *LATEX_COLUMNS,
    ]
    missing_columns = [column for column in columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"{csv_path} is missing table columns: {missing_columns}.")
    data = data.loc[:, columns].rename(columns=LATEX_COLUMN_LABELS)

    instance_ids = data["Instance"].drop_duplicates().tolist()
    instance_numbers = {
        instance_id: index + 1
        for index, instance_id in enumerate(instance_ids)
    }
    data["Instance"] = data["Instance"].map(instance_numbers)
    alignments = {
        "Instance": "c",
        "Replication": "c",
        "Number of totes": "X",
        "Method": "X",
        "Energy (Wh)": "r",
        r"Energy gap with optimal (\%)": "r",
        "CPU time (s)": "r",
    }
    column_spec = "".join(alignments.get(column, "r") for column in data.columns)
    if include_replication:
        caption = (
            "SPP, SPP-4, and DMH energy comparisons for each retrieval-order "
            "replication."
        )
        label = "tab:SPP_vs_opt_all_replications"
    else:
        caption = (
            "Mean energy consumption and gap to SPP for SPP-4 and DMH."
        )
        label = "tab:SPP_vs_opt"

    def format_cell(column, value):
        if pd.isna(value):
            return ""
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            decimals = 1 if column == "Energy (Wh)" else 2
            return (
                str(int(value))
                if float(value).is_integer()
                else f"{value:.{decimals}f}"
            )
        return str(value)

    lines = [
        r"% Dans le préambule : \usepackage{multirow}",
        r"\begin{table}[H]",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabularx}{\textwidth}{" + column_spec + "}",
        r"    \toprule",
        "    "
        + " & ".join(f"\\textbf{{{column}}}" for column in data.columns)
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
            for column in data.columns:
                value = row[column]
                if column in group_columns or column == "Number of totes":
                    cells.append(
                        rf"\multirow{{{len(group)}}}{{*}}{{{format_cell(column, value)}}}"
                        if row_index == 0
                        else ""
                    )
                elif column == "Energy (Wh)" and pd.notna(value):
                    cells.append(format_cell(column, value * 1000))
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


def run_experiment(output_dir=None):
    """Run all instances and export averaged and per-replication results."""
    output_dir = Path(output_dir) if output_dir is not None else RESULT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    mean_rows = []
    replication_rows = []

    for instance_index, retrievals in enumerate(RETRIEVAL_COUNTS):
        rack_shape = RACK_SHAPE
        storages = NB_STORAGES
        instance_type = f"retrievals_{retrievals}"
        instance_seed = BASE_SEED + 100 * instance_index
        accumulated = {
            method: np.zeros(3, dtype=float)
            for method in METHODS
        }

        for replication in range(NB_REPLICATIONS):
            config = InstanceConfig(
                nb_aisles=1,
                seed=instance_seed + replication,
                due_date_scale=10**5,
            )
            instance = Instance(
                rack_shape=rack_shape,
                nb_storages=storages,
                nb_retrievals=retrievals,
                config=config,
            )
            determine_retrieving_order(instance.R_totes)

            spp_solution = SP3(instance).solve(
                method="SPPS",
                SPPS_method="Cplex",
                buffer_limit=False,
                batch_cost="Optimal",
                alpha=100,
                nb_totes_tier=4,
                perc_diff=100,
            )
            spp4_solution = SP3(instance, routes="4").solve(
                method="SPPS",
                SPPS_method="Cplex",
                buffer_limit=False,
                batch_cost="Optimal",
                alpha=100,
                nb_totes_tier=4,
                perc_diff=100,
            )
            dmh_solution = SP3(instance, routes="2").solve(
                method="SPPS",
                SPPS_method="DMH",
                buffer_limit=False,
                batch_cost="Optimal",
                alpha=100,
                nb_totes_tier=4,
                perc_diff=100,
            )

            solutions = {
                "SPP": spp_solution,
                "SPP-4": spp4_solution,
                "DMH": dmh_solution,
            }
            replication_metrics = {}
            for method, solution in solutions.items():
                energy, total_time = Simul(
                    solution,
                    instance.distances,
                ).process()
                replication_metrics[method] = (
                    energy,
                    total_time / 60,
                    solution.exec_time,
                )

            spp_energy, spp_time, _ = replication_metrics["SPP"]
            for method in METHODS:
                energy, total_time, execution_time = replication_metrics[method]
                accumulated[method] += np.array(
                    [energy, total_time, execution_time]
                )
                replication_rows.append(
                    {
                        "Instance type": instance_type,
                        "Size class": "fixed",
                        "b": rack_shape[0] / rack_shape[1],
                        "Instance": instance_index + 1,
                        "Replication": replication + 1,
                        "Rack shape": rack_shape,
                        "Positions": rack_shape[0] * rack_shape[1],
                        "Number of totes": retrievals,
                        "Method": method,
                        "Energy (kWh)": energy,
                        "Total time (min)": total_time,
                        "Energy gap with optimal": _energy_saving(
                            energy,
                            spp_energy,
                        ),
                        "Time gap with optimal": _percentage_difference(
                            total_time,
                            spp_time,
                            "time",
                        ),
                        "Execution time": execution_time,
                    }
                )

            print(
                f"Replication {replication + 1}/{NB_REPLICATIONS} "
                f"of instance {instance_type} "
                f"({instance_index + 1}/{len(RETRIEVAL_COUNTS)}) "
                "solved."
            )

        mean_values = {
            method: accumulated[method] / NB_REPLICATIONS
            for method in METHODS
        }
        spp_mean_energy, spp_mean_time, _ = mean_values["SPP"]
        for method in METHODS:
            mean_energy, mean_time, mean_execution_time = mean_values[method]
            mean_rows.append(
                {
                    "Instance type": instance_type,
                    "Size class": "fixed",
                    "b": rack_shape[0] / rack_shape[1],
                    "Rack shape": rack_shape,
                    "Positions": rack_shape[0] * rack_shape[1],
                    "Number of totes": retrievals,
                    "Method": method,
                    "Energy (kWh)": mean_energy,
                    "Total time (min)": mean_time,
                    "Energy gap with optimal": _energy_saving(
                        mean_energy,
                        spp_mean_energy,
                    ),
                    "Time gap with optimal": _percentage_difference(
                        mean_time,
                        spp_mean_time,
                        "time",
                    ),
                    "Execution time": mean_execution_time,
                }
            )
        print(f"Instance {instance_type} solved.")

    mean_results = pd.DataFrame(mean_rows, columns=RESULT_COLUMNS)
    all_replications = pd.DataFrame(
        replication_rows,
        columns=REPLICATION_COLUMNS,
    )
    mean_csv = output_dir / "SPP_vs_SPP-4_vs_DMH.csv"
    replication_csv = output_dir / "SPP_vs_SPP-4_vs_DMH_all_replications.csv"
    mean_results.to_csv(mean_csv, index=False)
    all_replications.to_csv(replication_csv, index=False)
    _write_latex_table(
        mean_csv,
        output_dir / "SPP_vs_SPP-4_vs_DMH.tex",
    )
    _write_latex_table(
        replication_csv,
        output_dir / "SPP_vs_SPP-4_vs_DMH_all_replications.tex",
        include_replication=True,
    )
    return mean_results, all_replications


if __name__ == "__main__":
    run_experiment()
