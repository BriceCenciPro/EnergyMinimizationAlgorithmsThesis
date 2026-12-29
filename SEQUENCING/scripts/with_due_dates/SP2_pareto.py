"""Generate and save the SP2 Pareto fronts during backpropagation experiments.

Pipeline per replication: FCFS baseline (only to build the due dates), then
SP1 -> SP3 -> SP2 (DP). SP2 plots and saves the Pareto front of every tier
(see ``solve_on_the_fly``) in a dedicated sub-folder of the output directory:

    <output_dir>/instance_<rows>x<cols>/replication_<r>/pareto_front_tier_<tier>.png
"""

from __future__ import annotations

import glob
import os
import time

import numpy as np

from mypackage.SP.SP1 import SP1
from mypackage.SP.SP2 import SP2
from mypackage.SP.SP3 import SP3
from mypackage.utils.create_instances import Instance, InstanceConfig
from mypackage.utils.simulation import Simul

SIZES = [(10, 80)]
NB_REPLICATIONS = 1
MAX_REPLICATION_ATTEMPTS = 50
SP2_INFEASIBLE_ERROR = (
    "No feasible SP2 schedule satisfies the storage pickup intervals."
)
ALPHA = 1  # set to the best observed value
TOTES_PER_HOUR = 800
# Default folder of the Pareto plots; override with run_experiment(output_dir=...)
RESULTS_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "results",
        "without_DES",
        "with_due_dates",
        "pareto_sol_SP2",
        "Pareto fronts"
    )
)


def _equilivrate_S_totes(instance: Instance):
    """Storages are equally dispatched along the horizon planning"""
    sp2_sol = SP2(instance=instance, method="TP").solve(method="FCFS", cycle='DC')
    _, temp, max_temp = Simul(sp2_sol, instance.distances).process()
    Simul.reset_pickup_drop_times(instance.totes)
    nb_batch = len(instance.S_totes) // 4
    times = np.linspace(0, max_temp, nb_batch)
    new_times = np.repeat(times, 4)
    # increase inter_times
    for idx in range(3, len(new_times)):
        i = idx // 4  # Position de 1 à len(liste)
        new_times[idx] += 20 * i
    return new_times


def _due_dates_for_throughput(
    totes: list, totes_per_hour: int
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


def _run_fcfs(instance: Instance) -> None:
    """Run the FCFS baseline: its SP3 drop times are needed for the due dates."""
    Simul.reset_pickup_drop_times(instance.totes)
    times = _equilivrate_S_totes(instance)
    sp1_sol = SP1(instance, equilibrate=times).solve(method="FCFS")
    Simul(sp1_sol, instance.distances).process()

    sp2_sol = SP2(instance=instance, method="PDPWTW").solve(method="FCFS")
    Simul(sp2_sol, instance.distances).process()

    sp3_sol = SP3(instance=instance).solve(method="FCFS", double_load=False)
    Simul(sp3_sol, instance.distances).process()


def _save_sp2_pareto_fronts(
    instance: Instance, alpha: float, pareto_dir: str
) -> None:
    """Run SP1 -> SP3 -> SP2 (DP) and save the SP2 Pareto fronts in pareto_dir.

    The front does not depend on ``pareto_choice`` (it only decides which
    solution is returned and tagged "(selected)" in the plot), and the plot
    already highlights the three choices, so a single DP run is enough.
    """
    Simul.reset_pickup_drop_times(instance.totes)
    times = _equilivrate_S_totes(instance)
    sp1_sol = SP1(instance, equilibrate=times).solve(method="Optimal")
    Simul(sp1_sol, instance.distances).process()

    sp3_sol = SP3(instance=instance, routes="2").solve(
        method="SPPS",
        SPPS_method="DMH",
        batch_cost="Optimal",
        alpha=float(alpha),
        nb_totes_tier=3,
        perc_diff=100
    )
    Simul(sp3_sol, instance.distances).process()

    # One file per tier (pareto_front_tier_<tier>.png) is written in pareto_dir.
    # No pareto_filename is passed on purpose: a single name would be reused
    # by every tier and each tier would overwrite the previous plot.
    SP2(instance=instance, method="PDPWTW").solve(
        method="DP",
        pareto_choice="knee_point",
        ordered_pairing=False,
        able_S_lateness=True,
        save_pareto=True,
        output_dir=pareto_dir,
    )


def _run_replication(
    instance_index: int,
    replication: int,
    size: tuple[int, int],
    seed: int,
    output_dir: str,
) -> None:
    config = InstanceConfig(
        nb_aisles=1,
        weight_range=(10, 32),
        seed=seed,
        due_date_scale=1_000_000,
        equilibrate_requests=True
    )
    instance = Instance(
        rack_shape=size,
        nb_retrievals=100,
        nb_storages=100,
        config=config,
    )

    # Due dates from the FCFS throughput (they influence the SP3 solution)
    _run_fcfs(instance)
    due_dates = _due_dates_for_throughput(instance.R_totes, TOTES_PER_HOUR)
    for tote, due_date in zip(instance.R_totes, due_dates):
        tote.due_date = due_date

    pareto_dir = os.path.join(
        output_dir,
        f"instance_{size[0]}x{size[1]}",
        f"replication_{replication + 1}",
    )
    os.makedirs(pareto_dir, exist_ok=True)
    _save_sp2_pareto_fronts(instance, float(ALPHA), pareto_dir)


def _run_replication_with_retries(
    instance_index: int,
    replication: int,
    size: tuple[int, int],
    output_dir: str,
) -> None:
    base_seed = 42 + instance_index + replication
    for attempt in range(MAX_REPLICATION_ATTEMPTS):
        seed = base_seed + attempt * NB_REPLICATIONS
        try:
            _run_replication(
                instance_index, replication, size, seed, output_dir
            )
            return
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


def run_experiment(output_dir: str | None = None) -> list[str]:
    """Save the SP2 Pareto fronts of every instance/replication.

    Returns the paths of the plots written during this run. Raises if no plot
    was written, so a silent misconfiguration cannot go unnoticed.
    """
    output_dir = os.path.abspath(output_dir or RESULTS_DIR)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Pareto plots will be saved in: {output_dir}")
    started = time.time()

    for instance_index, size in enumerate(SIZES):
        for replication in range(NB_REPLICATIONS):
            _run_replication_with_retries(
                instance_index, replication, size, output_dir
            )
            print(
                f"Instance {instance_index + 1}/{len(SIZES)}, "
                f"replication {replication + 1}/{NB_REPLICATIONS} complete."
            )

    saved = sorted(
        path
        for path in glob.glob(
            os.path.join(output_dir, "**", "*.png"), recursive=True
        )
        if os.path.getmtime(path) >= started - 1
    )
    if not saved:
        raise RuntimeError(
            f"No Pareto plot was written in {output_dir}. Check that "
            "SP2.solve forwards save_pareto and output_dir to solve_on_the_fly."
        )
    print(f"{len(saved)} Pareto plot(s) saved:")
    for path in saved:
        print(f"  {path}")
    return saved


if __name__ == "__main__":
    run_experiment()