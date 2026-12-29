"""Compare buffer occupancy for FCFS and backpropagation."""

from __future__ import annotations

import numpy as np 
from typing import Any
from collections import defaultdict

from mypackage.SP.SP1 import SP1
from mypackage.SP.SP2 import SP2,post_process_SP2
from mypackage.SP.SP3 import SP3
from mypackage.utils.simulation import Simul
from mypackage.utils.create_instances import Instance, InstanceConfig
from mypackage.utils.global_functions import (
    compute_sp3_buffer_metrics,
    full_buffer_percentage,
    verify_sp3_routes
)


TOTES_PER_HOUR = 800


def _buffer_percentages(
    instance: Instance,
) -> tuple[
    dict[str, dict[tuple[int, int], float]],
    dict[str, dict[tuple[int, int], int]],
    float,
]:
    """Compute buffer metrics with propagated capacity waits."""
    #define a dict with (aisle,tier) = [totes S_i] for 
    #each to that has to be stored in a position of that aisle and tier
    storage_buffers = defaultdict(list)
    for tote in instance.S_totes:
        storage_buffers[(tote.initial_loc.aisle, tote.initial_loc.tier)].append(tote)
    #define a dict with (aisle,position) = [totes R_j] for 
    #each to that has to be delivered in that (buffer) position of that aisle
    storage_percentages = {}
    retrieval_percentages = {}
    storage_mean_wait_time = {}
    retrieval_mean_wait_time = {}
    storage_window_counts = {}
    retrieval_window_counts = {}
    sp3_buffer_metrics, final_sp3_delay = compute_sp3_buffer_metrics(
        instance.totes,
        buffer_capacity=instance.buffer_limit,
    )

    for aisle in range(1, instance.nb_aisles + 1):
        for tier in instance.tiers:
            buffer_id = (aisle, tier)
            storage_totes = storage_buffers[buffer_id]
            (
                storage_percentages[buffer_id],
                storage_mean_wait_time[buffer_id],
            ) = full_buffer_percentage(
                storage_totes,
                pickup_key="pick_SP2",
                drop_key="drop_SP1",
                buffer_capacity=instance.buffer_limit,
            )
            storage_window_counts[buffer_id] = max(
                0, len(storage_totes) - instance.buffer_limit
            )

            buffer_metrics = sp3_buffer_metrics.get(buffer_id)
            if buffer_metrics is None:
                retrieval_percentages[buffer_id] = 0.0
                retrieval_mean_wait_time[buffer_id] = 0.0
                retrieval_window_counts[buffer_id] = 0
                continue

            windows = buffer_metrics.window_count
            retrieval_window_counts[buffer_id] = windows
            retrieval_percentages[buffer_id] = (
                100.0 * buffer_metrics.blocked_deposits / windows
                if windows
                else 0.0
            )
            retrieval_mean_wait_time[buffer_id] = (
                buffer_metrics.total_wait_s / windows if windows else 0.0
            )

    metrics = {
        "SP1->SP2 (%)": storage_percentages,
        "SP2->SP3 (%)": retrieval_percentages,
        "SP1->SP2 (s)": storage_mean_wait_time,
        "SP2->SP3 (s)": retrieval_mean_wait_time,
    }
    window_counts = {
        "SP1->SP2 (%)": storage_window_counts,
        "SP2->SP3 (%)": retrieval_window_counts,
        "SP1->SP2 (s)": storage_window_counts,
        "SP2->SP3 (s)": retrieval_window_counts,
    }
    return metrics, window_counts, final_sp3_delay


def _run_fcfs_single_load(
    instance: Instance,
) -> tuple[
    dict[str, dict[tuple[int, int], float]],
    dict[str, dict[tuple[int, int], int]],
    float,
]:
    """Solve and simulate each stage with FCFS."""
    Simul.reset_pickup_drop_times(instance.totes)

    sp1_solution = SP1(instance).solve(method="FCFS")
    Simul(sp1_solution, instance.distances).process()

    sp2_solution = SP2(instance, method="PDPWTW").solve(method="FCFS")
    Simul(sp2_solution, instance.distances).process()

    sp3_solution = SP3(instance).solve(method="FCFS", double_load=False)
    Simul(sp3_solution, instance.distances).process()
    
    #tests
    Simul.are_pickup_drop_times_coherent(instance.R_totes)
    verify_sp3_routes(instance.R_totes,file_name="dropSP2_pickSP3_FCFS.txt")

    return _buffer_percentages(instance)

def _run_fcfs_double_load(
    instance: Instance,
) -> tuple[
    dict[str, dict[tuple[int, int], float]],
    dict[str, dict[tuple[int, int], int]],
    float,
]:
    """Solve and simulate each stage with FCFS."""
    Simul.reset_pickup_drop_times(instance.totes)

    sp1_solution = SP1(instance).solve(method="FCFS")
    Simul(sp1_solution, instance.distances).process()

    sp2_solution = SP2(instance, method="PDPWTW").solve(method="FCFS")
    Simul(sp2_solution, instance.distances).process()

    sp3_solution = SP3(instance).solve(method="FCFS", double_load=True)
    Simul(sp3_solution, instance.distances).process()

    return _buffer_percentages(instance)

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

def _define_SP2_due_dates(sp3_sol):
    for subset in sp3_sol.subsets:
        gap = (min(tote.due_date for tote in subset) - subset[0].temp['drop_SP3'])
        if gap > 0:
            for tote in subset:
                tote.temp['pick_SP3'] += gap
                
def _run_backpropagation(
    instance: Instance,
    due_dates: list[float],
) -> tuple[
    dict[str, dict[tuple[int, int], float]],
    dict[str, dict[tuple[int, int], int]],
    float,
]:
    """Solve and simulate the stages in backpropagation order."""
    
    #Attribute due dates to totes
    if len(instance.R_totes) != len(due_dates):
        raise ValueError("The due-date list must match the retrieval tote count.")
    for tote, due_date in zip(instance.R_totes, due_dates):
        tote.due_date = due_date

    Simul.reset_pickup_drop_times(instance.totes)


    sp1_solution = SP1(instance).solve(method="Optimal")
    Simul(sp1_solution, instance.distances).process()


    sp3_solver = SP3(instance, routes="2")
    sp3_solution = sp3_solver.solve(
        method="SPPS",
        SPPS_method="DMH",
        batch_cost="Optimal",
        alpha=1,
        nb_totes_tier=1,perc_diff=25)
    Simul(sp3_solution, instance.distances).process()

    _define_SP2_due_dates(sp3_solution)
    
    sp2_solution = SP2(instance, method="PDPWTW").solve(method= 'DP',
                                                        pareto_choice='energy_min')
    
    
    Simul(sp2_solution, instance.distances).process()

    sp3_solution._update_availability_times()
    Simul(sp3_solution, instance.distances).process()
    
    sp2_solution,sp3_solution = post_process_SP2(instance,sp2_solution,sp3_solution,max_delay_seconds=15)
    
    #tests
    Simul.are_pickup_drop_times_coherent(instance.R_totes)
    verify_sp3_routes(instance.R_totes,file_name="dropSP2_pickSP3_Back.txt")
    
    return _buffer_percentages(instance)

def _print_results(
    method: str,
    percentages_n_wait_times: dict[str, dict[tuple[int, int], float]],
    window_counts: dict[str, dict[tuple[int, int], int]],
) -> None:
    for flow, buffer_values in percentages_n_wait_times.items():
        if flow[-3:] == '(%)':
            for (aisle, tier), percentage in buffer_values.items():
                print(
                    f"{method} | {flow} | buffer (aisle {aisle}, tier {tier}) : "
                    f"{percentage:.2f} %"
                )
            total_windows = sum(window_counts[flow].values())
            average = (
                sum(
                    value * window_counts[flow][buffer_id]
                    for buffer_id, value in buffer_values.items()
                )
                / total_windows
                if total_windows
                else 0.0
            )
            print(f"{method} | moyenne {flow} : {average:.2f} %")
        if flow[-3:] == '(s)':
            for (aisle, tier), wait_time in buffer_values.items():
                print(
                    f"{method} | {flow} | buffer (aisle {aisle}, tier {tier}) : "
                    f"{wait_time:.2f} seconds"
                )
            total_windows = sum(window_counts[flow].values())
            average = (
                sum(
                    value * window_counts[flow][buffer_id]
                    for buffer_id, value in buffer_values.items()
                )
                / total_windows
                if total_windows
                else 0.0
            )
            print(f"{method} | moyenne {flow} : {average:.2f} seconds")


def main() -> None:
    instance = Instance(
        rack_shape=(27, 128),
        nb_storages=100,
        nb_retrievals=100,
        config=InstanceConfig(
            nb_aisles=1,
            seed=42,
            buffer_limit=2,
        ),
    )

    fcfs_percentages, fcfs_window_counts, fcfs_delay = _run_fcfs_single_load(
        instance
    )
    _print_results("FCFS", fcfs_percentages, fcfs_window_counts)
    print(f"FCFS single load | final delay SP3 : {fcfs_delay:.2f} s")
    
    # fcfs_percentages, fcfs_windows, fcfs_delay = _run_fcfs_double_load(instance)
    # _print_results("FCFS", fcfs_percentages, fcfs_windows)
    # print(f"FCFS double load | final delay SP3 : {fcfs_delay:.2f} s")

    due_dates = _due_dates_for_throughput(instance.R_totes, totes_per_hour=TOTES_PER_HOUR)
    (
        backpropagation_percentages,
        backpropagation_window_counts,
        backpropagation_delay,
    ) = _run_backpropagation(instance, due_dates)
    _print_results(
        "Backpropagation",
        backpropagation_percentages,
        backpropagation_window_counts,
    )
    print(f"Backpropagation | final delay SP3 : {backpropagation_delay:.2f} s")


if __name__ == "__main__":
    main()
