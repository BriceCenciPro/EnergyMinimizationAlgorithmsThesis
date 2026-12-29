"""Compare SP2 Pareto-front choices during backpropagation experiments."""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mypackage.SP.SP1 import SP1
from mypackage.SP.SP2 import (SP2,
                              solve_SP2_with_completion_time)
from mypackage.SP.SP3 import SP3
from mypackage.utils.create_instances import Instance, InstanceConfig
from mypackage.utils.global_functions import (
    compute_finish_time,
    nb_late_totes,
    total_lateness_cartons,
    total_completion_time_cartons,
    compute_shuttle_round_trip_time,
    _distance_components
)
from mypackage.utils.simulation import Simul

SIZES = [(27, 128), (27, 116), (23, 88)]
DENSITY = 0.92
NB_REPLICATIONS = 10
EQUILIBRATE_REQUESTS = False
MAX_REPLICATION_ATTEMPTS = 50
SP2_INFEASIBLE_ERROR = (
    "No feasible SP2 schedule satisfies the storage pickup intervals."
)
max_throughput = [800,900,400]
throughput_levels = [1,0.75,0.5]
NB_TOTES_PER_HOUR = [[int(max_throughput[i]*level) for level in throughput_levels] for i in range(len(SIZES))]
ALPHA = 1#set to the best observed value
SP2_alpha = 0.1
SP2_PARETO_CHOICES = (
    "energy_min",
    "drop_time_min",
    "knee_point",
)
SP2_CHOICE_LABELS = {
    "energy_min": "Minimum energy",
    "drop_time_min": "Minimum retrieval drop-time sum",
    "knee_point": "Elbow point",
}
SP2_CHOICE_COLORS = ("#222222", "#666666", "#AAAAAA")
COMPLETION_TIME_TARGET_COLORS = ("#444444", "#888888", "#CCCCCC")
RESULTS_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "results",
        "without_DES",
        "with_due_dates",
        "pareto_sol_SP2",
    )
)
COMPLETION_TIME_TARGETS = (
    ("Low makespan", 1.0),
    ("Medium makespan", 0.75),
    ("Max makespan", 0.5),
)

PLOT_FILE = 'SP2_pareto_choice'

RESULT_COLUMNS = [
    "Instance",
    "Replication",
    "Method",
    "Alpha",
    "SP2 choice",
    "Total Energy",
    "Finish time",
    "Energy savings",
    "Execution time",
    "Carton completion time",
    "Completion time target",
    "Completion time target index",
    "Energy savings SP1",
    "Energy savings SP2",
    "Energy savings SP3",
]


def plot_sp2_choice_comparison(
    results: pd.DataFrame,
    save: bool = False,
    file: str | None = None,
    output_dir: str | None = None,
) -> list[str]:
    """Plot energy savings and carton completion time across SP2 strategies."""
    required_columns = {
        "Method",
        "SP2 choice",
        "Energy savings SP2",
        "Carton completion time",
        "Completion time target",
        "Completion time target index",
    }
    missing_columns = required_columns.difference(results.columns)
    if missing_columns:
        raise ValueError(
            f"Results are missing columns: {sorted(missing_columns)}."
        )
    if save and not file:
        raise ValueError("A filename prefix must be provided when save=True.")

    backpropagation_rows = results.loc[
        (results["Method"] == "Backpropagation")
    ]
    pareto_rows = backpropagation_rows.loc[
        backpropagation_rows["SP2 choice"].isin(SP2_PARETO_CHOICES)
    ]
    completion_rows = backpropagation_rows.loc[
        backpropagation_rows["SP2 choice"] == "completion_time"
    ]
    missing_choices = set(SP2_PARETO_CHOICES).difference(
        pareto_rows["SP2 choice"].unique()
    )
    if missing_choices:
        raise ValueError(
            f"Results contain no measurements for SP2 choices: "
            f"{sorted(missing_choices)}."
        )

    target_indexes = range(1, len(COMPLETION_TIME_TARGETS) + 1)
    missing_targets = set(target_indexes).difference(
        completion_rows["Completion time target index"].dropna().astype(int)
    )
    if missing_targets:
        raise ValueError(
            "Results contain no completion-time measurements for target "
            f"indexes: {sorted(missing_targets)}."
        )

    pareto_means = pareto_rows.groupby("SP2 choice").mean(numeric_only=True)
    target_means = completion_rows.groupby(
        "Completion time target index"
    ).mean(numeric_only=True)

    labels = [
        SP2_CHOICE_LABELS[choice] for choice in SP2_PARETO_CHOICES
    ]
    labels.append("GHPC")
    pareto_energy_values = [
        pareto_means.loc[choice, "Energy savings SP2"]
        for choice in SP2_PARETO_CHOICES
    ]
    target_energy_values = [
        target_means.loc[index, "Energy savings SP2"]
        for index in target_indexes
    ]
    pareto_completion_time_values = [
        pareto_means.loc[choice, "Carton completion time"]
        for choice in SP2_PARETO_CHOICES
    ]
    target_completion_time_values = [
        target_means.loc[index, "Carton completion time"]
        for index in target_indexes
    ]

    output_dir = os.path.abspath(output_dir or RESULTS_DIR)
    if save:
        os.makedirs(output_dir, exist_ok=True)
        prefix, extension = os.path.splitext(os.path.basename(file))
        extension = extension or ".png"
        if extension.lower() != ".png":
            raise ValueError("Saved comparison charts must use the .png format.")

    plot_specs = (
        (
            "energy",
            "SP2 energy savings relative to FCFS (%)",
            pareto_energy_values,
            target_energy_values,
        ),
        (
            "carton_completion_time",
            "Makespan (s)",
            pareto_completion_time_values,
            target_completion_time_values,
        ),
    )
    saved_files: list[str] = []
    for metric_name, y_label, pareto_values, target_values in plot_specs:
        fig, ax = plt.subplots(figsize=(12, 5))
        positions = np.arange(len(labels))
        category_width = 0.8
        pareto_bars = ax.bar(
            positions[:-1],
            pareto_values,
            width=category_width,
            color=SP2_CHOICE_COLORS,
        )
        ax.bar_label(pareto_bars, fmt="%.2f")

        target_width = category_width / len(COMPLETION_TIME_TARGETS)
        target_group_left = positions[-1] - category_width / 2
        target_bars = []
        for index, value in enumerate(target_values):
            target_bar = ax.bar(
                target_group_left + (index + 0.5) * target_width,
                value,
                width=target_width,
                color=COMPLETION_TIME_TARGET_COLORS[index],
                edgecolor=COMPLETION_TIME_TARGET_COLORS[index],
                linewidth=0,
            )
            target_bars.append(target_bar)
            label_padding = (
                10
                if metric_name == "carton_completion_time" and index == 0
                else 3
            )
            ax.bar_label(
                target_bar,
                fmt="%.2f",
                padding=label_padding,
                fontsize=8,
            )

        legend_handles = [bars.patches[0] for bars in target_bars]
        legend_labels = [
            f"{target_label} "
            f"({target_means.loc[index, 'Completion time target']:.2f} s)"
            for index, (target_label, _) in enumerate(
                COMPLETION_TIME_TARGETS,
                start=1,
            )
        ]
        if metric_name == "carton_completion_time":
            for index in range(1, len(COMPLETION_TIME_TARGETS) + 1):
                target_value = target_means.loc[
                    index, "Completion time target"
                ]
                ax.axhline(
                    y=target_value,
                    color=COMPLETION_TIME_TARGET_COLORS[index - 1],
                    linestyle=("--", ":", "-.")[index - 1],
                    linewidth=2.0,
                )
        ax.legend(legend_handles, legend_labels)

        ax.set_ylabel(y_label)
        ax.grid(axis="y", alpha=0.3)
        ax.set_xticks(positions, labels)
        ax.tick_params(axis="x", rotation=12)
        fig.tight_layout()

        if save:
            output_path = os.path.join(
                output_dir,
                f"{prefix}_{metric_name}{extension}",
            )
            fig.savefig(output_path, bbox_inches="tight")
            saved_files.append(output_path)
        else:
            plt.show()
        plt.close(fig)

    return saved_files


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
                
def _due_dates_for_throughput(
    totes: list[Any], totes_per_hour: int
) -> list[float]:
    """Build carton due dates using the FCFS drop times and target throughput."""
    if not totes:
        raise ValueError("Cannot create due dates for an empty tote list.")
    if totes_per_hour <= 0:
        raise ValueError("totes_per_hour must be positive.")

    drop_times = [float(tote.temp["drop_SP3"]) for tote in totes]
    if not np.all(np.isfinite(drop_times)):
        raise ValueError("All totes must have a finite FCFS SP3 drop time.")
    threshold = len(totes) * 3600 / totes_per_hour
    gap = threshold - max(drop_times)
    if gap < 0:
        gap = 0
        print(
            "Throughput is too high for the current FCFS drop times. Max throughput is set"
        )
    return [drop_time + gap for drop_time in drop_times]


def _lateness_metrics(
    totes: list[Any], due_date_sets: list[list[float]]
) -> dict[str, float]:
    """Calculate the six lateness metrics and restore tote due dates."""
    original_due_dates = [tote.due_date for tote in totes]
    metrics: dict[str, float] = {}
    try:
        for index, due_dates in enumerate(due_date_sets, start=1):
            if len(due_dates) != len(totes):
                raise ValueError("Each due-date set must match the tote count.")
            for tote, due_date in zip(totes, due_dates):
                tote.due_date = due_date
            metrics[f"Late totes (%) ({index})"] = (
                100 * nb_late_totes(totes) / len(totes) if totes else 0.0
            )
            metrics[f"Carton lateness SP3 ({index})"] = (
                total_lateness_cartons(totes)
            )
            metrics[f"Carton completion time ({index})"] = (
                total_completion_time_cartons(totes)
            )
    finally:
        for tote, due_date in zip(totes, original_due_dates):
            tote.due_date = due_date
    return metrics


def _run_fcfs(instance: Instance) -> tuple[dict[str, float], dict[str, float]]:
    """Run the FCFS baseline and return its energy and result metrics."""
    Simul.reset_pickup_drop_times(instance.totes)
    times = _equilivrate_S_totes(instance)
    sp1_sol = SP1(instance,equilibrate=times).solve(method="FCFS")
    sp1_energy, _ = Simul(sp1_sol, instance.distances).process()

    sp2_sol = SP2(instance=instance, method="PDPWTW").solve(method="FCFS")
    sp2_energy, _,_ = Simul(sp2_sol, instance.distances).process()

    sp3_sol = SP3(instance=instance).solve(
        method="FCFS", double_load=False
    )
    sp3_energy, _ = Simul(sp3_sol, instance.distances).process()

    baseline_energy = {
        "SP1": sp1_energy,
        "SP2": sp2_energy,
        "SP3": sp3_energy,
    }
    return baseline_energy, {
        "Total Energy": sum(baseline_energy.values()),
        "Finish time": compute_finish_time(instance.R_totes),
        "Carton completion time": total_completion_time_cartons(
            instance.R_totes
        ),
        "Execution time": (
            sp1_sol.exec_time + sp2_sol.exec_time + sp3_sol.exec_time
        ),
    }


def _run_backpropagation(
    instance: Instance,
    alpha: float,
    pareto_choice: str,
    fcfs_energy: dict[str, float],
    completion_time_target: float | None = None,
    completion_time_target_index: int | None = None,
) -> dict[str, float]:
    """Run backpropagation with the selected SP2 strategy."""
    Simul.reset_pickup_drop_times(instance.totes)
    times = _equilivrate_S_totes(instance)
    sp1_sol = SP1(instance,equilibrate=times).solve(method="Optimal")
    sp1_energy, _ = Simul(sp1_sol, instance.distances).process()

    sp3_sol = SP3(instance=instance, routes="2").solve(
        method="SPPS",
        SPPS_method="DMH",
        batch_cost="Optimal",
        alpha=float(alpha),
        nb_totes_tier = 3,
        perc_diff= 100
    )
    Simul(sp3_sol, instance.distances).process()
    
    if pareto_choice == "completion_time":
        if completion_time_target is None or completion_time_target_index is None:
            raise ValueError(
                "Completion-time solutions require a target and target index."
            )
        sp2_sol = SP2(instance=instance, method="PDPWTW").solve(
            method="DP",
            pareto_choice="energy_min",
            able_S_lateness=False,
            alpha=float(SP2_alpha),
        )
        sp2_sol = solve_SP2_with_completion_time(
            instance,sp2_sol,sp3_sol,
            completion_time=completion_time_target,
        )
    else:
        sp2_sol = SP2(instance=instance, method="PDPWTW").solve(
            method="DP",
            pareto_choice=pareto_choice,
            able_S_lateness=False,
            alpha=float(SP2_alpha),
        )
    sp2_energy, _,_ = Simul(sp2_sol, instance.distances).process()

    sp3_sol._update_availability_times()
    sp3_energy, _ = Simul(sp3_sol, instance.distances).process()

    Simul.are_pickup_drop_times_coherent(instance.totes)

    energy = {
        "SP1": sp1_energy,
        "SP2": sp2_energy,
        "SP3": sp3_energy,
    }
    if any(fcfs_energy[name] == 0 for name in energy):
        raise ZeroDivisionError(
            "Cannot calculate energy savings against a zero-energy FCFS stage."
        )
    metrics = {
        "Total Energy": sum(energy.values()),
        "Finish time": compute_finish_time(instance.R_totes),
        "Carton completion time": total_completion_time_cartons(
            instance.R_totes
        ),
        "Execution time": (
            sp1_sol.exec_time
            + sp2_sol.exec_time
            + sp3_sol.exec_time
        ),
        "Energy savings": (
            100
            * (
                sum(fcfs_energy.values()) - sum(energy.values())
            )
            / sum(fcfs_energy.values())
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
    }
    return metrics


def _run_replication(
    instance_index: int,
    replication: int,
    size: tuple[int, int],
    seed: int,
) -> list[dict[str, Any]]:
    config = InstanceConfig(
        nb_aisles=1,
        weight_range=(10, 32),
        seed=seed,
        due_date_scale=1_000_000,
        equilibrate_requests= EQUILIBRATE_REQUESTS
    )
    instance = Instance(
        rack_shape=size,
        nb_retrievals=100,
        nb_storages=100,
        config=config,
    )

    fcfs_energy, fcfs_result = _run_fcfs(instance)
    replication_rows = [
        {
            "Instance": instance_index,
            "Replication": replication,
            "Method": "FCFS",
            "Alpha": np.nan,
            "SP2 choice": "FCFS",
            **fcfs_result,
            "Energy savings": 0.0,
            "Energy savings SP1": 0.0,
            "Energy savings SP2": 0.0,
            "Energy savings SP3": 0.0,
        }
    ]

    for sp2_choice in SP2_PARETO_CHOICES:
        metrics = _run_backpropagation(
            instance,
            float(ALPHA),
            sp2_choice,
            fcfs_energy,
        )
        replication_rows.append(
            {
                "Instance": instance_index,
                "Replication": replication,
                "Method": "Backpropagation",
                "Alpha": float(ALPHA),
                "SP2 choice": sp2_choice,
                **metrics,
            }
        )

    fcfs_completion_time = fcfs_result["Carton completion time"]
    for target_index, (_, target_factor) in enumerate(
        COMPLETION_TIME_TARGETS, start=1
    ):
        completion_time_target = fcfs_completion_time / target_factor
        metrics = _run_backpropagation(
            instance,
            float(ALPHA),
            "completion_time",
            fcfs_energy,
            completion_time_target=completion_time_target,
            completion_time_target_index=target_index,
        )
        replication_rows.append(
            {
                "Instance": instance_index,
                "Replication": replication,
                "Method": "Backpropagation",
                "Alpha": float(ALPHA),
                "SP2 choice": "completion_time",
                "Completion time target": completion_time_target,
                "Completion time target index": target_index,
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
    only_plots: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run simulations and plot results, or plot existing CSV results only."""
    output_dir = os.path.abspath(output_dir or RESULTS_DIR)
    all_results_path = os.path.join(
        output_dir,
        "SP2_solution_choices_all.csv",
    )
    mean_results_path = os.path.join(
        output_dir,
        "SP2_solution_choices_mean.csv",
    )

    if only_plots:
        missing_csvs = [
            path
            for path in (all_results_path, mean_results_path)
            if not os.path.isfile(path)
        ]
        if missing_csvs:
            raise FileNotFoundError(
                "CSV result files required for only_plots=True are missing: "
                + ", ".join(missing_csvs)
            )
        all_results = pd.read_csv(all_results_path)
        mean_results = pd.read_csv(mean_results_path)
    else:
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

        all_results = pd.DataFrame.from_records(
            rows,
            columns=RESULT_COLUMNS,
        )
        mean_results = (
            all_results.groupby(
                [
                    "Instance",
                    "Method",
                    "Alpha",
                    "SP2 choice",
                    "Completion time target index",
                ],
                as_index=False,
                dropna=False,
            )
            .mean(numeric_only=True)
        )
        all_results.to_csv(all_results_path, index=False)
        mean_results.to_csv(mean_results_path, index=False)

    plot_sp2_choice_comparison(
        all_results,
        save=True,
        file="SP2_solution_choices",
        output_dir=output_dir,
    )
    return all_results, mean_results


if __name__ == "__main__":
    run_experiment(only_plots=True)
