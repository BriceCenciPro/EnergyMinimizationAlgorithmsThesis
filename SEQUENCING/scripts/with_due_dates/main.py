"""Compare FCFS with the configured backpropagation variants."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mypackage.SP.SP1 import SP1
from mypackage.SP.SP2 import SP2, solve_SP2_with_completion_time
from mypackage.SP.SP3 import SP3
from mypackage.utils.create_instances import Instance, InstanceConfig
from mypackage.utils.global_functions import (
    compute_finish_time,
    nb_late_totes,
    total_lateness_cartons,
    total_completion_time_cartons,
)
from mypackage.utils.simulation import Simul

SIZES = [(27, 128), (27, 116), (23, 88)]
DENSITY = 0.92
NB_REPLICATIONS = 10
MAX_THROUGHPUT = [800, 900, 400]
THROUGHPUT_LEVELS = (
    ("Maximum", 1.0),
    ("Mean", 0.75),
    ("Minimum", 0.5),
)

BACKPROPAGATION_CONFIGURATIONS = (
    {
        "Method": "Backpropagation (alpha=1, solve_with_completion_time)",
        "Alpha": 1.5,
        "SP2 initial choice": "energy_min",
        "SP2 choice": "solve_with_completion_time",
    },
)

MAX_REPLICATION_ATTEMPTS = 50
SP2_INFEASIBLE_ERROR = (
    "No feasible SP2 schedule satisfies the storage pickup intervals."
)

RESULT_COLUMNS = [
    "Instance",
    "Replication",
    "Seed",
    "Throughput level",
    "Totes per hour",
    "Method",
    "Alpha",
    "SP2 choice",
    "Total Energy",
    "Finish time",
    "Carton completion time",
    "Completion time target",
    "Energy savings",
    "Execution time",
    "Late totes (%)",
    "Carton lateness",
    "Energy savings SP1",
    "Energy savings SP2",
    "Energy savings SP3",
]


def _default_output_dir() -> str:
    return os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "results",
            "without_DES",
            "with_due_dates",
            "BACK_vs_FCFS",
        )
    )


def generate_comparison_summary(
    all_results_csv: str | os.PathLike[str] | None = None,
    summary_csv: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Summarize paired FCFS/backpropagation results and export them to CSV."""
    if all_results_csv is None:
        all_results_csv = os.path.join(
            _default_output_dir(),
            "FCFS_vs_backpropagation_all.csv",
        )

    all_results_path = Path(all_results_csv)
    if summary_csv is None:
        summary_csv = all_results_path.with_name(
            "FCFS_vs_backpropagation_summary.csv"
        )

    required_columns = (
        "Instance",
        "Replication",
        "Seed",
        "Throughput level",
        "Totes per hour",
        "Method",
        "Total Energy",
        "Execution time",
        "Carton completion time",
        "Completion time target",
    )
    results = pd.read_csv(all_results_path)
    missing_columns = [
        column for column in required_columns if column not in results.columns
    ]
    if missing_columns:
        raise ValueError(
            "Results CSV is missing required columns: "
            f"{missing_columns}. Regenerate it with the current script."
        )

    numeric_columns = (
        "Replication",
        "Seed",
        "Totes per hour",
        "Total Energy",
        "Execution time",
        "Carton completion time",
        "Completion time target",
    )
    for column in numeric_columns:
        results[column] = pd.to_numeric(results[column], errors="raise")
    if results[list(numeric_columns)].isna().any().any():
        raise ValueError("Results CSV contains missing numeric values.")
    if results[list(required_columns)].isna().any().any():
        raise ValueError("Results CSV contains missing comparison keys.")

    comparison_keys = [
        "Instance",
        "Throughput level",
        "Totes per hour",
        "Replication",
        "Seed",
    ]
    duplicate_rows = results.duplicated(
        [*comparison_keys, "Method"],
        keep=False,
    )
    if duplicate_rows.any():
        raise ValueError(
            "Results CSV contains duplicate method rows for the same "
            "instance, throughput, and replication."
        )

    fcfs_results = results.loc[results["Method"] == "FCFS"]
    comparison_methods = [
        method
        for method in results["Method"].drop_duplicates().tolist()
        if method != "FCFS"
    ]
    if fcfs_results.empty or not comparison_methods:
        raise ValueError(
            "Results CSV must contain FCFS and at least one comparison method."
        )

    grouping_columns = [
        "Instance",
        "Throughput level",
        "Totes per hour",
    ]
    output_rows: list[dict[str, Any]] = []
    selected_columns = [
        *comparison_keys,
        "Total Energy",
        "Execution time",
        "Carton completion time",
    ]
    for method in comparison_methods:
        solution_results = results.loc[results["Method"] == method]
        fcfs = fcfs_results[selected_columns].rename(
            columns={
                "Total Energy": "FCFS energy",
                "Execution time": "FCFS execution time",
                "Carton completion time": "FCFS completion time",
            }
        )
        solution = solution_results[
            [*selected_columns, "Completion time target"]
        ].rename(
            columns={
                "Total Energy": "Comparison energy",
                "Execution time": "Comparison execution time",
                "Carton completion time": "Comparison completion time",
            }
        )
        paired = fcfs.merge(
            solution,
            on=comparison_keys,
            how="outer",
            indicator=True,
            validate="one_to_one",
        )
        if (paired["_merge"] != "both").any():
            raise ValueError(
                f"Method {method!r} does not have matching FCFS rows for "
                "every instance, throughput, and replication."
            )
        paired = paired.drop(columns="_merge")
        if (paired["FCFS energy"] == 0).any():
            raise ZeroDivisionError(
                "Cannot calculate energy differences against zero-energy FCFS."
            )
        paired["Energy savings (%)"] = (
            100
            * (paired["FCFS energy"] - paired["Comparison energy"])
            / paired["FCFS energy"]
        )
        paired["Completion time difference (s)"] = (
            paired["Comparison completion time"]
            - paired["FCFS completion time"]
        )
        paired["Comparison makespan achieved"] = (
            paired["Comparison completion time"]
            < paired["Completion time target"]
        )

        for group_values, group in paired.groupby(
            grouping_columns,
            sort=False,
            dropna=False,
        ):
            row: dict[str, Any] = dict(zip(grouping_columns, group_values))
            row["Comparison method"] = method
            row["Replication count"] = len(group)
            row["Comparison makespan achieved count"] = int(
                group["Comparison makespan achieved"].sum()
            )
            row["Makespan comparison count"] = len(group)
            for label, column in (
                ("FCFS energy", "FCFS energy"),
                ("Comparison energy", "Comparison energy"),
                ("FCFS execution time (s)", "FCFS execution time"),
                ("Comparison execution time (s)", "Comparison execution time"),
                ("Energy savings (%)", "Energy savings (%)"),
                (
                    "Carton completion time difference (s)",
                    "Completion time difference (s)",
                ),
            ):
                values = group[column]
                row[f"{label} mean"] = values.mean()
                row[f"{label} max"] = values.max()
                row[f"{label} min"] = values.min()
            output_rows.append(row)

    summary_columns = [
        *grouping_columns,
        "Comparison method",
        "Replication count",
        "Comparison makespan achieved count",
        "Makespan comparison count",
        "FCFS energy mean",
        "FCFS energy max",
        "FCFS energy min",
        "Comparison energy mean",
        "Comparison energy max",
        "Comparison energy min",
        "FCFS execution time (s) mean",
        "FCFS execution time (s) max",
        "FCFS execution time (s) min",
        "Comparison execution time (s) mean",
        "Comparison execution time (s) max",
        "Comparison execution time (s) min",
        "Energy savings (%) mean",
        "Energy savings (%) max",
        "Energy savings (%) min",
        "Carton completion time difference (s) mean",
        "Carton completion time difference (s) max",
        "Carton completion time difference (s) min",
    ]
    summary = pd.DataFrame.from_records(output_rows, columns=summary_columns)
    summary.to_csv(summary_csv, index=False)
    return summary


def generate_latex_table(
    summary_csv: str | os.PathLike[str],
    output_tex: str | os.PathLike[str] | None = None,
) -> str:
    """Write FCFS and LPH rows averaged across throughput cases per instance."""
    summary_path = Path(summary_csv)
    if output_tex is None:
        output_tex = summary_path.with_suffix(".tex")

    required_columns = (
        "Instance",
        "Comparison method",
        "Replication count",
        "Comparison makespan achieved count",
        "Makespan comparison count",
        "FCFS energy mean",
        "FCFS energy min",
        "FCFS energy max",
        "Comparison energy mean",
        "Comparison energy min",
        "Comparison energy max",
        "FCFS execution time (s) mean",
        "FCFS execution time (s) min",
        "FCFS execution time (s) max",
        "Comparison execution time (s) mean",
        "Comparison execution time (s) min",
        "Comparison execution time (s) max",
        "Energy savings (%) mean",
        "Energy savings (%) min",
        "Energy savings (%) max",
    )
    summary = pd.read_csv(summary_path)
    missing_columns = [
        column for column in required_columns if column not in summary.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Summary CSV is missing required columns: {missing_columns}."
        )

    if summary.empty:
        raise ValueError("Summary CSV contains no comparison results.")

    numeric_columns = (
        "Replication count",
        "Comparison makespan achieved count",
        "Makespan comparison count",
        "FCFS energy mean",
        "FCFS energy min",
        "FCFS energy max",
        "Comparison energy mean",
        "Comparison energy min",
        "Comparison energy max",
        "FCFS execution time (s) mean",
        "FCFS execution time (s) min",
        "FCFS execution time (s) max",
        "Comparison execution time (s) mean",
        "Comparison execution time (s) min",
        "Comparison execution time (s) max",
        "Energy savings (%) mean",
        "Energy savings (%) min",
        "Energy savings (%) max",
    )
    for column in numeric_columns:
        summary[column] = pd.to_numeric(summary[column], errors="raise")
    if summary[list(numeric_columns)].isna().any().any():
        raise ValueError("Summary CSV contains missing numeric values.")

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

    latex_lines = [
        r"% Requires \usepackage{multirow}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\begin{tabular}{llrrrrrrrrrr}",
        r"\hline",
        (
            r"\multirow{2}{*}{Instance} & \multirow{2}{*}{Method} "
            r"& \multicolumn{3}{c}{CPU time (s)} "
            r"& \multicolumn{3}{c}{Energy consumption (Wh)} "
            r"& \multicolumn{3}{c}{$\Delta E$ (\%)} "
            r"& \multirow{2}{*}{Makespan} \\"
        ),
        r"\cline{3-11}",
        r"& & min & mean & max & min & mean & max & min & mean & max & \\",
        r"\hline",
    ]
    for instance, instance_group in summary.groupby(
        "Instance",
        sort=False,
        dropna=False,
    ):
        comparison_methods = instance_group["Comparison method"].unique()
        if len(comparison_methods) != 1:
            raise ValueError(
                f"Instance {instance!r} must have exactly one LPH "
                "comparison method."
            )

        group = instance_group
        replication_counts = group["Replication count"]
        total_replications = int(replication_counts.sum())
        makespan_comparisons = int(group["Makespan comparison count"].sum())
        if total_replications <= 0 or makespan_comparisons <= 0:
            raise ValueError(
                f"Instance {instance!r} has no replication results."
            )
        if makespan_comparisons != total_replications:
            raise ValueError(
                f"Instance {instance!r} has inconsistent "
                "Makespan comparison counts."
            )
        comparison_achievements = int(
            group["Comparison makespan achieved count"].sum()
        )
        if not 0 <= comparison_achievements <= makespan_comparisons:
            raise ValueError(
                f"Instance {instance!r} has invalid LPH Makespan counts."
            )

        def format_statistics(
            prefix: str,
            multiplier: float = 1.0,
        ) -> tuple[str, str, str]:
            mean = np.average(
                group[f"{prefix} mean"],
                weights=replication_counts,
            )
            minimum = group[f"{prefix} min"].min()
            maximum = group[f"{prefix} max"].max()
            return (
                f"{minimum * multiplier:.2f}",
                f"{mean * multiplier:.2f}",
                f"{maximum * multiplier:.2f}",
            )

        fcfs_cpu_min, fcfs_cpu_mean, fcfs_cpu_max = format_statistics(
            "FCFS execution time (s)"
        )
        (
            comparison_cpu_min,
            comparison_cpu_mean,
            comparison_cpu_max,
        ) = format_statistics("Comparison execution time (s)")
        (
            fcfs_energy_min,
            fcfs_energy_mean,
            fcfs_energy_max,
        ) = format_statistics(
            "FCFS energy",
            multiplier=1000,
        )
        (
            comparison_energy_min,
            comparison_energy_mean,
            comparison_energy_max,
        ) = format_statistics(
            "Comparison energy",
            multiplier=1000,
        )
        savings_min, savings_mean, savings_max = format_statistics(
            "Energy savings (%)"
        )
        escaped_instance = escape_latex(instance)
        latex_lines.append(
            rf"\multirow{{2}}{{*}}{{{escaped_instance}}} & FCFS "
            rf"& {fcfs_cpu_min} & {fcfs_cpu_mean} & {fcfs_cpu_max} "
            rf"& {fcfs_energy_min} & {fcfs_energy_mean} & {fcfs_energy_max} "
            rf"& -- & -- & -- & -- \\"
        )
        latex_lines.append(
            rf" & LPH (backpropagation) "
            rf"& {comparison_cpu_min} & {comparison_cpu_mean} "
            rf"& {comparison_cpu_max} "
            rf"& {comparison_energy_min} & {comparison_energy_mean} "
            rf"& {comparison_energy_max} "
            rf"& {savings_min} & {savings_mean} & {savings_max} "
            rf"& {comparison_achievements}/{makespan_comparisons} \\"
        )
        latex_lines.append(r"\hline")

    latex_lines.extend(
        [
            r"\end{tabular}",
            (
                r"\caption{FCFS and LPH (backpropagation) results averaged "
                r"across throughput cases; CPU time, energy consumption, and "
                r"$\Delta E$ are split into minimum, mean, and maximum columns. "
                r"$\Delta E$ is the energy saving "
                r"relative to FCFS; Makespan reports completions below target "
                r"as successes / total comparisons.}"
            ),
            r"\label{tab:fcfs-backpropagation-summary}",
            r"\end{table}",
            "",
        ]
    )
    latex = "\n".join(latex_lines)
    with open(output_tex, "w", encoding="utf-8", newline="\n") as tex_file:
        tex_file.write(latex)
    return os.fspath(output_tex)


def _due_dates_for_throughput(
    totes: list[Any],
    totes_per_hour: int,
) -> list[float]:
    """Create carton due dates relative to the FCFS completion times."""
    if not totes:
        raise ValueError("Cannot create due dates for an empty tote list.")
    if totes_per_hour <= 0:
        raise ValueError("totes_per_hour must be positive.")

    drop_times = [float(tote.temp["drop_SP3"]) for tote in totes]
    if not np.all(np.isfinite(drop_times)):
        raise ValueError("All totes must have a finite FCFS SP3 drop time.")
    target_finish_time = len(totes) * 3600 / totes_per_hour
    gap = max(0.0, target_finish_time - max(drop_times))
    return [drop_time + gap for drop_time in drop_times]

def _lateness_metrics(
    totes: list[Any],
    due_dates: list[float],
) -> dict[str, float]:
    """Compute late-tote and propagated carton lateness for one throughput."""
    if len(totes) != len(due_dates):
        raise ValueError("The due-date list must match the retrieval tote count.")

    original_due_dates = [tote.due_date for tote in totes]
    try:
        for tote, due_date in zip(totes, due_dates):
            tote.due_date = due_date
        return {
            "Late totes (%)": (
                100 * nb_late_totes(totes) / len(totes) if totes else 0.0
            ),
            "Carton lateness": total_lateness_cartons(totes),
        }
    finally:
        for tote, due_date in zip(totes, original_due_dates):
            tote.due_date = due_date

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

def _run_fcfs(
    instance: Instance,
) -> tuple[dict[str, float], dict[str, float]]:
    """Solve and simulate all three stages using FCFS."""
    Simul.reset_pickup_drop_times(instance.totes)
    times = _equilivrate_S_totes(instance)
    sp1_sol = SP1(instance,equilibrate=times).solve(method="FCFS")
    sp1_energy, _ = Simul(sp1_sol, instance.distances).process()

    sp2_sol = SP2(instance=instance, method="PDPWTW").solve(method="FCFS")
    sp2_energy, _, _ = Simul(sp2_sol, instance.distances).process()

    sp3_sol = SP3(instance=instance).solve(
        method="FCFS",
        double_load=False,
    )
    sp3_energy, _ = Simul(sp3_sol, instance.distances).process()

    energy = {
        "SP1": sp1_energy,
        "SP2": sp2_energy,
        "SP3": sp3_energy,
    }
    metrics = {
        "Total Energy": sum(energy.values()),
        "Finish time": compute_finish_time(instance.R_totes),
        "Carton completion time": total_completion_time_cartons(
            instance.R_totes
        ),
        "Execution time": (
            sp1_sol.exec_time + sp2_sol.exec_time + sp3_sol.exec_time
        ),
    }
    return energy, metrics


def _run_backpropagation(
    instance: Instance,
    alpha: float,
    pareto_choice: str,
    fcfs_energy: dict[str, float],
    due_dates: list[float],
    completion_time_target: float,
) -> dict[str, float]:
    """Solve backpropagation with an SP2 carton-completion-time target."""
    if len(instance.R_totes) != len(due_dates):
        raise ValueError("The due-date list must match the retrieval tote count.")
    for tote, due_date in zip(instance.R_totes, due_dates):
        tote.due_date = due_date

    Simul.reset_pickup_drop_times(instance.totes)
    times = _equilivrate_S_totes(instance)
    sp1_sol = SP1(instance, equilibrate=times).solve(method="Optimal")
    sp1_energy, _ = Simul(sp1_sol, instance.distances).process()

    sp3_sol = SP3(instance=instance, routes="2").solve(
        method="SPPS",
        SPPS_method="DMH",
        batch_cost="Optimal",
        double_load=True,
        alpha=alpha,
        nb_totes_tier=3,
        perc_diff=100
    )
    Simul(sp3_sol, instance.distances).process()

    for subset in sp3_sol.subsets:
        gap = min(tote.due_date for tote in subset) - subset[0].temp["drop_SP3"]
        if gap > 0:
            for tote in subset:
                tote.temp["pick_SP3"] += gap

    sp2_sol = SP2(instance=instance, method="PDPWTW").solve(
        method="DP",
        pareto_choice=pareto_choice,
    )
    sp2_energy, _, _ = Simul(sp2_sol, instance.distances).process()

    sp3_sol._update_availability_times()
    sp3_energy, _ = Simul(sp3_sol, instance.distances).process()

    completion_solver_start = time.process_time()
    sp2_sol = solve_SP2_with_completion_time(
        instance,
        sp2_sol,
        sp3_sol,
        completion_time=completion_time_target,
    )
    completion_solver_execution_time = (
        time.process_time() - completion_solver_start
    )
    sp2_energy, _, _ = Simul(sp2_sol, instance.distances).process()
    sp3_sol._update_availability_times()
    sp3_energy, _ = Simul(sp3_sol, instance.distances).process()

    Simul.are_pickup_drop_times_coherent(instance.totes)

    energy = {
        "SP1": sp1_energy,
        "SP2": sp2_energy,
        "SP3": sp3_energy,
    }
    baseline_total = sum(fcfs_energy.values())
    if baseline_total == 0 or any(fcfs_energy[stage] == 0 for stage in energy):
        raise ZeroDivisionError(
            "Cannot calculate energy savings against a zero-energy FCFS stage."
        )

    return {
        "Total Energy": sum(energy.values()),
        "Finish time": compute_finish_time(instance.R_totes),
        "Carton completion time": total_completion_time_cartons(
            instance.R_totes
        ),
        "Completion time target": completion_time_target,
        "Execution time": (
            sp1_sol.exec_time
            + sp2_sol.exec_time
            + sp3_sol.exec_time
            + completion_solver_execution_time
        ),
        "Energy savings": (
            100 * (baseline_total - sum(energy.values())) / baseline_total
        ),
        "Energy savings SP1": (
            100 * (fcfs_energy["SP1"] - energy["SP1"]) / fcfs_energy["SP1"]
        ),
        "Energy savings SP2": (
            100 * (fcfs_energy["SP2"] - energy["SP2"]) / fcfs_energy["SP2"]
        ),
        "Energy savings SP3": (
            100 * (fcfs_energy["SP3"] - energy["SP3"]) / fcfs_energy["SP3"]
        ),
        **_lateness_metrics(instance.R_totes, due_dates),
    }


def _run_replication(
    instance_index: int,
    replication: int,
    size: tuple[int, int],
    seed: int,
) -> list[dict[str, Any]]:
    instance = Instance(
        rack_shape=size,
        nb_retrievals=100,
        nb_storages=100,
        config=InstanceConfig(
            nb_aisles=1,
            weight_range=(10, 32),
            seed=seed,
            due_date_scale=1_000_000,
        ),
    )
    fcfs_energy, fcfs_metrics = _run_fcfs(instance)
    replication_rows: list[dict[str, Any]] = []
    due_dates_by_throughput: list[
        tuple[str, int, int, list[float], float]
    ] = []

    for level_name, multiplier in THROUGHPUT_LEVELS:
        totes_per_hour = int(MAX_THROUGHPUT[instance_index] * multiplier)
        completion_time_target = (
            fcfs_metrics["Carton completion time"] / multiplier
        )
        due_dates = _due_dates_for_throughput(
            instance.R_totes,
            totes_per_hour,
        )
        due_dates_by_throughput.append(
            (
                level_name,
                multiplier,
                totes_per_hour,
                due_dates,
                completion_time_target,
            )
        )

        fcfs_lateness = _lateness_metrics(instance.R_totes, due_dates)
        replication_rows.append(
            {
                "Instance": f"{size[0]}x{size[1]}",
                "Replication": replication + 1,
                "Seed": seed,
                "Throughput level": level_name,
                "Totes per hour": totes_per_hour,
                "Method": "FCFS",
                "Alpha": np.nan,
                "SP2 choice": "FCFS",
                **fcfs_metrics,
                "Completion time target": completion_time_target,
                "Energy savings": 0.0,
                **fcfs_lateness,
                "Energy savings SP1": 0.0,
                "Energy savings SP2": 0.0,
                "Energy savings SP3": 0.0,
            }
        )

    for configuration in BACKPROPAGATION_CONFIGURATIONS:
        for (
            level_name,
            _,
            totes_per_hour,
            due_dates,
            completion_time_target,
        ) in due_dates_by_throughput:
            metrics = _run_backpropagation(
                instance,
                alpha=configuration["Alpha"],
                pareto_choice=configuration["SP2 initial choice"],
                fcfs_energy=fcfs_energy,
                due_dates=due_dates,
                completion_time_target=completion_time_target,
            )
            replication_rows.append(
                {
                    "Instance": f"{size[0]}x{size[1]}",
                    "Replication": replication + 1,
                    "Seed": seed,
                    "Throughput level": level_name,
                    "Totes per hour": totes_per_hour,
                    "Method": configuration["Method"],
                    "Alpha": configuration["Alpha"],
                    "SP2 choice": configuration["SP2 choice"],
                    **metrics,
                }
            )

    return replication_rows


def _run_replication_with_retries(
    instance_index: int,
    replication: int,
    size: tuple[int, int],
) -> list[dict[str, Any]]:
    base_seed = 42 + instance_index + replication
    for attempt in range(MAX_REPLICATION_ATTEMPTS):
        seed = base_seed + attempt * NB_REPLICATIONS
        try:
            return _run_replication(
                instance_index,
                replication,
                size,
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
                f"retrying with seed {seed + NB_REPLICATIONS} "
                f"({attempt + 2}/{MAX_REPLICATION_ATTEMPTS})."
            )

    raise RuntimeError("Replication retry loop ended unexpectedly.")


def run_experiment(
    output_dir: str | None = None,
    only_results: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run simulations or regenerate summaries from existing result CSVs.

    The raw CSV contains one row per instance, replication, throughput level,
    and method. The mean CSV averages numeric results by instance, throughput,
    and method. The paired comparison summary CSV retains throughput-level
    groups, while the LaTeX table averages those cases per instance and method.
    Replications with no feasible SP2 schedule are retried with a new seed. If
    ``only_results`` is true, the existing raw and mean CSVs are read and only
    the summary CSV and LaTeX table are regenerated.
    """
    if output_dir is None:
        output_dir = _default_output_dir()

    all_results_path = os.path.join(
        output_dir,
        "FCFS_vs_backpropagation_all.csv",
    )
    mean_results_path = os.path.join(
        output_dir,
        "FCFS_vs_backpropagation_mean.csv",
    )
    summary_csv = os.path.join(
        output_dir,
        "FCFS_vs_backpropagation_summary.csv",
    )

    if only_results:
        missing_csvs = [
            path
            for path in (all_results_path, mean_results_path)
            if not os.path.isfile(path)
        ]
        if missing_csvs:
            raise FileNotFoundError(
                "CSV result files required for only_results=True are missing: "
                + ", ".join(missing_csvs)
            )
        all_results = pd.read_csv(all_results_path)
        mean_results = pd.read_csv(mean_results_path)
        generate_comparison_summary(all_results_path, summary_csv)
        generate_latex_table(summary_csv)
        return all_results, mean_results

    os.makedirs(output_dir, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for instance_index, size in enumerate(SIZES):
        for replication in range(NB_REPLICATIONS):
            rows.extend(
                _run_replication_with_retries(
                    instance_index,
                    replication,
                    size,
                )
            )
            print(
                f"Instance {instance_index + 1}/{len(SIZES)}, "
                f"replication {replication + 1}/{NB_REPLICATIONS} complete."
            )

    all_results = pd.DataFrame.from_records(rows, columns=RESULT_COLUMNS)
    grouping_columns = [
        "Instance",
        "Throughput level",
        "Totes per hour",
        "Method",
        "SP2 choice",
    ]
    mean_columns = [
        column
        for column in RESULT_COLUMNS
        if column not in {*grouping_columns, "Replication", "Seed"}
    ]
    grouped_results = all_results.groupby(
        grouping_columns,
        dropna=False,
    )
    mean_results = grouped_results[mean_columns].mean().reset_index()
    replication_counts = (
        grouped_results.size()
        .rename("Replication count")
        .reset_index()
    )
    mean_results = mean_results.merge(
        replication_counts,
        on=grouping_columns,
        validate="one_to_one",
    )
    all_results.to_csv(all_results_path, index=False)
    mean_results.to_csv(mean_results_path, index=False)
    generate_comparison_summary(all_results_path, summary_csv)
    generate_latex_table(summary_csv)
    return all_results, mean_results


if __name__ == "__main__":
    run_experiment(only_results=True)
