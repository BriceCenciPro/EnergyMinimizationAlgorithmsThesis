"""Compare the optimal and FCFS solutions for SP1 and export result tables."""

from pathlib import Path

import numpy as np
import pandas as pd

from mypackage.SP.SP1 import SP1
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
RESULT_COLUMNS = [
    "Instance",
    "Instance type",
    "Size class",
    "b",
    "Rack shape",
    "Positions",
    "Storages",
    "Method",
    "Total energy",
    "Total time",
    "Energy savings",
    "Total time savings",
    "Execution time",
]
REPLICATION_COLUMNS = ["Replication", *RESULT_COLUMNS]
def _percentage_saving(value, baseline, metric):
    if baseline == 0:
        raise ZeroDivisionError(
            f"Cannot calculate {metric} savings against a zero FCFS value."
        )
    return 100 * (baseline - value) / baseline


def _read_filtered_results(csv_path):
    data = pd.read_csv(csv_path)
    if "b" not in data.columns:
        raise ValueError(f"{csv_path} does not contain a b column.")
    data["b"] = pd.to_numeric(data["b"], errors="raise")
    return data.loc[(data["b"] >= B_MIN) & (data["b"] <= B_MAX)].copy()


def _write_latex_table(csv_path, output_path, include_replication=False):
    """Convert the SP1 rows in a result CSV to the experiment's LaTeX table."""
    data = _read_filtered_results(csv_path)
    if "Method" not in data.columns:
        raise ValueError(f"{csv_path} does not contain a Method column.")

    data = data.loc[data["Method"] == "SP1"].copy()
    columns = [
        "Instance",
        *(["Replication"] if include_replication else []),
        "Storages",
        "Total energy",
        "Energy savings",
        "Execution time",
    ]
    missing_columns = [column for column in columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"{csv_path} is missing table columns: {missing_columns}.")
    if data.empty:
        raise ValueError(f"{csv_path} contains no SP1 rows for its table.")

    data = data.loc[:, columns].rename(
        columns={
            "Storages": "Storages",
            "Total energy": "Energy (Wh)",
            "Energy savings": r"$\Delta$E (\%)",
            "Execution time": "CPU time (s)",
        }
    )

    alignment = {
        "Instance": "c",
        "Replication": "c",
        "Storages": "r",
        "Energy (Wh)": "r",
        r"$\Delta$E (\%)": "r",
        "CPU time (s)": "r",
    }
    column_spec = "".join(alignment[column] for column in data.columns)
    if include_replication:
        caption = "SP1 energy and time savings relative to FCFS for each replication."
        label = "tab:SP1_vs_FCFS_all_replications"
    else:
        caption = "Mean SP1 energy and time savings relative to FCFS."
        label = "tab:SP1_vs_FCFS"

    def format_cell(value):
        if pd.isna(value):
            return ""
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            if float(value).is_integer():
                return str(int(value))
            return f"{value:.2f}"
        return str(value)

    lines = [
        r"\begin{table}[H]",
        r"  \centering",
        r"  \begin{tabularx}{\textwidth}{" + column_spec + "}",
        r"    \toprule",
        "    "
        + " & ".join(f"\\textbf{{{column}}}" for column in data.columns)
        + r" \\",
        r"    \midrule",
    ]
    for _, row in data.iterrows():
        cells = []
        for column, value in row.items():
            if column == "Energy (Wh)" and pd.notna(value):
                value = value * 1000
            if column == "CPU time (s)" and pd.notna(value) and value < 0.1:
                cells.append(r"$<0.1$")
            else:
                cells.append(format_cell(value))
        lines.append(
            "    " + " & ".join(cells) + r" \\"
        )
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
    mean_csv = output_dir / "SP1_vs_FCFS.csv"
    replication_csv = output_dir / "SP1_vs_FCFS_all_replications.csv"

    if only_plots:
        _write_latex_table(mean_csv, output_dir / "SP1_vs_FCFS.tex")
        _write_latex_table(
            replication_csv,
            output_dir / "SP1_vs_FCFS_all_replications.tex",
            include_replication=True,
        )
        return

    mean_rows = []
    replication_rows = []
    methods = ("FCFS", "SP1")

    for instance_index, spec in enumerate(INSTANCE_SPECS):
        rack_shape = spec.rack_shape
        storages = spec.nb_storages
        accumulated = {
            method: np.zeros(3, dtype=float) for method in methods
        }

        for replication in range(NB_REPLICATIONS):
            config = InstanceConfig(
                nb_aisles=1,
                weight_range=(10, 32),
                seed=spec.seed + replication,
                buffer_limit=100,
            )
            instance = Instance(
                rack_shape=rack_shape,
                nb_storages=storages,
                nb_retrievals=spec.nb_retrievals,
                config=config,
            )

            sp1 = SP1(instance)
            optimal_solution = sp1.solve(method="Optimal")
            optimal_energy, optimal_time = Simul(
                optimal_solution, instance.distances
            ).process()

            Simul.reset_pickup_drop_times(instance.S_totes)
            fcfs_solution = sp1.solve(method="FCFS")
            fcfs_energy, fcfs_time = Simul(
                fcfs_solution, instance.distances
            ).process()

            replication_metrics = {
                "SP1": (
                    optimal_energy,
                    optimal_time,
                    optimal_solution.exec_time,
                ),
                "FCFS": (
                    fcfs_energy,
                    fcfs_time,
                    fcfs_solution.exec_time,
                ),
            }
            for method in methods:
                energy, total_time, execution_time = replication_metrics[method]
                accumulated[method] += np.array(
                    [energy, total_time, execution_time]
                )
                replication_rows.append(
                    {
                        "Instance": instance_index + 1,
                        "Instance type": spec.instance_id,
                        "Size class": spec.size_class,
                        "b": float(spec.b),
                        "Replication": replication + 1,
                        "Rack shape": rack_shape,
                        "Positions": spec.nb_positions,
                        "Storages": storages,
                        "Method": method,
                        "Total energy": energy,
                        "Total time": total_time,
                        "Energy savings": _percentage_saving(
                            energy, fcfs_energy, "energy"
                        ),
                        "Total time savings": _percentage_saving(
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
            for method in methods
        }
        fcfs_mean_energy, fcfs_mean_time, _ = mean_values["FCFS"]
        for method in methods:
            mean_energy, mean_time, mean_execution_time = mean_values[method]
            mean_rows.append(
                {
                    "Instance": instance_index + 1,
                    "Instance type": spec.instance_id,
                    "Size class": spec.size_class,
                    "b": float(spec.b),
                    "Rack shape": rack_shape,
                    "Positions": spec.nb_positions,
                    "Storages": storages,
                    "Method": method,
                    "Total energy": mean_energy,
                    "Total time": mean_time,
                    "Energy savings": _percentage_saving(
                        mean_energy, fcfs_mean_energy, "energy"
                    ),
                    "Total time savings": _percentage_saving(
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

    _write_latex_table(mean_csv, output_dir / "SP1_vs_FCFS.tex")
    _write_latex_table(
        replication_csv,
        output_dir / "SP1_vs_FCFS_all_replications.tex",
        include_replication=True,
    )
    return mean_results, all_replications


if __name__ == "__main__":
    run_experiment(only_plots=ONLY_PLOTS)
