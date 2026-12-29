"""Compare FCFS with the LPH backpropagation strategy without due dates."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mypackage.SP.SP1 import SP1
from mypackage.SP.SP2 import SP2
from mypackage.SP.SP3 import SP3
from mypackage.utils.create_instances import Instance, InstanceConfig
from mypackage.utils.instance_suite import InstanceSpec, generate_instance_specs
from mypackage.utils.objects import Conveyor
from mypackage.utils.simulation import Simul


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "without_DES"
    / "without_due_dates"
    / "FCFS_vs_LPH"
)
NB_REPLICATIONS = 10
MAX_REPLICATION_ATTEMPTS = 50
ONLY_RESULTS = True
B_MIN = 0.05
B_MAX = 1
DMH_ALPHA = 100
DMH_NB_TOTES_TIER = 2
DMH_PERC_DIFF = 100
SP1_CONVEYOR = Conveyor(tprep=20.0, length=70, speed=0.8)
SP2_INFEASIBLE_ERROR = (
    "No feasible SP2 schedule satisfies the storage pickup intervals."
)

INSTANCE_SPECS = tuple(
    spec
    for spec in generate_instance_specs()
    if B_MIN <= spec.b <= B_MAX
)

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
    "Execution time (s)",
    "Energy savings (%)",
]
RAW_RESULT_COLUMNS = ["Replication", "Seed", *RESULT_COLUMNS]
MEAN_GROUP_COLUMNS = [
    "Instance type",
    "Size class",
    "b",
    "Rack shape",
    "Positions",
    "Retrievals",
    "Storages",
    "Method",
]
MEAN_VALUE_COLUMNS = [
    "Total Energy (kWh)",
    "Execution time (s)",
    "Energy savings (%)",
]


def _solve_sp1(instance: Instance, method: str):
    return SP1(instance, conveyor=SP1_CONVEYOR).solve(method=method)


def _run_fcfs(instance: Instance) -> dict[str, float]:
    """Run SP1, SP2, and SP3 sequentially using FCFS."""
    Simul.reset_pickup_drop_times(instance.totes)

    sp1_solution = _solve_sp1(instance, method="FCFS")
    sp1_energy, _ = Simul(sp1_solution, instance.distances).process()

    sp2_solution = SP2(instance, method="PDPWTW").solve(method="FCFS")
    sp2_energy, _, _ = Simul(
        sp2_solution,
        instance.distances,
    ).process()

    sp3_solution = SP3(instance).solve(
        method="FCFS",
        double_load=False,
    )
    sp3_energy, _ = Simul(sp3_solution, instance.distances).process()

    return {
        "Total Energy (kWh)": sp1_energy + sp2_energy + sp3_energy,
        "Execution time (s)": (
            sp1_solution.exec_time
            + sp2_solution.exec_time
            + sp3_solution.exec_time
        ),
    }


def _run_lph(instance: Instance, seed: int) -> dict[str, float]:
    """Run SP1 optimal, SP3 DMH, then SP2 with the energy-min Pareto choice."""
    Simul.reset_pickup_drop_times(instance.totes)

    sp1_solution = _solve_sp1(instance, method="Optimal")
    sp1_energy, _ = Simul(sp1_solution, instance.distances).process()

    order_rng = random.Random(seed)
    for tote in instance.R_totes:
        tote.temp["drop_SP2"] = order_rng.random() * 1000

    sp3_solution = SP3(instance, routes="2").solve(
        method="SPPS",
        SPPS_method="DMH",
        buffer_limit=False,
        batch_cost="Optimal",
        double_load=False,
        alpha=DMH_ALPHA,
        nb_totes_tier=DMH_NB_TOTES_TIER,
        perc_diff=DMH_PERC_DIFF,
    )
    Simul(sp3_solution, instance.distances).process()

    sp2_solution = SP2(instance, method="PDPWTW").solve(
        method="DP",
        pareto_choice="energy_min",
        able_S_lateness=True,
    )
    sp2_energy, _, _ = Simul(
        sp2_solution,
        instance.distances,
    ).process()

    sp3_solution._update_availability_times()
    sp3_energy, _ = Simul(sp3_solution, instance.distances).process()

    return {
        "Total Energy (kWh)": sp1_energy + sp2_energy + sp3_energy,
        "Execution time (s)": (
            sp1_solution.exec_time
            + sp2_solution.exec_time
            + sp3_solution.exec_time
        ),
    }


def _run_replication(
    spec: InstanceSpec,
    replication: int,
    seed: int,
) -> list[dict[str, Any]]:
    instance = Instance(
        rack_shape=spec.rack_shape,
        nb_storages=spec.nb_storages,
        nb_retrievals=spec.nb_retrievals,
        config=InstanceConfig(
            nb_aisles=1,
            seed=seed,
            due_date_scale=10**5,
        ),
    )
    fcfs_results = _run_fcfs(instance)
    lph_results = _run_lph(instance, seed)
    baseline_energy = fcfs_results["Total Energy (kWh)"]
    if baseline_energy == 0:
        raise ZeroDivisionError(
            "Cannot calculate energy savings against zero-energy FCFS."
        )

    rows = []
    for method, metrics in (
        ("FCFS", fcfs_results),
        ("LPH", lph_results),
    ):
        energy_savings = (
            100
            * (baseline_energy - metrics["Total Energy (kWh)"])
            / baseline_energy
            if method == "LPH"
            else 0.0
        )
        rows.append(
            {
                "Replication": replication + 1,
                "Seed": seed,
                "Instance type": spec.instance_id,
                "Size class": spec.size_class,
                "b": float(spec.b),
                "Rack shape": spec.rack_shape,
                "Positions": spec.nb_positions,
                "Retrievals": spec.nb_retrievals,
                "Storages": spec.nb_storages,
                "Method": method,
                **metrics,
                "Energy savings (%)": energy_savings,
            }
        )
    return rows


def _run_replication_with_retries(
    spec: InstanceSpec,
    replication: int,
) -> list[dict[str, Any]]:
    """Retry the full paired run with a new seed after known SP2 infeasibility."""
    base_seed = spec.seed + replication
    for attempt in range(MAX_REPLICATION_ATTEMPTS):
        seed = base_seed + attempt * NB_REPLICATIONS
        try:
            return _run_replication(spec, replication, seed)
        except ValueError as error:
            if str(error) != SP2_INFEASIBLE_ERROR:
                raise
            if attempt + 1 == MAX_REPLICATION_ATTEMPTS:
                raise RuntimeError(
                    f"Replication {replication + 1} of {spec.instance_id} "
                    f"remained infeasible after {MAX_REPLICATION_ATTEMPTS} "
                    "attempts."
                ) from error
            print(
                f"SP2 found no feasible schedule for {spec.instance_id}, "
                f"replication {replication + 1}; retrying with seed "
                f"{seed + NB_REPLICATIONS} "
                f"({attempt + 2}/{MAX_REPLICATION_ATTEMPTS})."
            )
    raise RuntimeError("Replication retry loop ended unexpectedly.")


def _filter_result_rows(results: pd.DataFrame) -> pd.DataFrame:
    if "b" not in results.columns:
        raise ValueError("Result CSV must contain a b column.")
    results["b"] = pd.to_numeric(results["b"], errors="raise")
    filtered = results.loc[
        (results["b"] >= B_MIN) & (results["b"] <= B_MAX)
    ].copy()
    if filtered.empty:
        raise ValueError(f"No result rows found with {B_MIN} <= b <= {B_MAX}.")
    return filtered


def _format_mean(
    values: pd.Series,
    multiplier: float = 1.0,
) -> str:
    return f"{values.mean() * multiplier:.1f}"


def generate_latex_table(
    results_csv: str | Path,
    output_tex: str | Path | None = None,
) -> str:
    """Write the FCFS/LPH LaTeX table from the replication-results CSV."""
    results_path = Path(results_csv)
    if output_tex is None:
        output_tex = results_path.with_name("FCFS_vs_LPH.tex")

    results = _filter_result_rows(pd.read_csv(results_path))
    required_columns = (
        "Instance type",
        "Size class",
        "Replication",
        "Seed",
        "Method",
        "Total Energy (kWh)",
        "Execution time (s)",
    )
    missing_columns = [
        column for column in required_columns if column not in results.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Results CSV is missing required columns: {missing_columns}."
        )

    for column in (
        "Replication",
        "Seed",
        "Total Energy (kWh)",
        "Execution time (s)",
    ):
        results[column] = pd.to_numeric(results[column], errors="raise")
    if results[list(required_columns)].isna().any().any():
        raise ValueError("Results CSV contains missing table values.")

    paired_keys = ["Instance type", "Size class", "Replication", "Seed"]
    duplicate_rows = results.duplicated([*paired_keys, "Method"], keep=False)
    if duplicate_rows.any():
        raise ValueError("Results CSV contains duplicate method rows.")
    methods = set(results["Method"].unique())
    if methods != {"FCFS", "LPH"}:
        raise ValueError("Results CSV must contain exactly FCFS and LPH rows.")

    fcfs = results.loc[results["Method"] == "FCFS"][
        [*paired_keys, "Total Energy (kWh)", "Execution time (s)"]
    ].rename(
        columns={
            "Total Energy (kWh)": "FCFS energy (kWh)",
            "Execution time (s)": "FCFS execution time (s)",
        }
    )
    lph = results.loc[results["Method"] == "LPH"][
        [*paired_keys, "Total Energy (kWh)", "Execution time (s)"]
    ].rename(
        columns={
            "Total Energy (kWh)": "LPH energy (kWh)",
            "Execution time (s)": "LPH execution time (s)",
        }
    )
    paired = fcfs.merge(
        lph,
        on=paired_keys,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    if (paired["_merge"] != "both").any():
        raise ValueError("Each FCFS row must have a matching LPH row.")
    paired = paired.drop(columns="_merge")
    if (paired["FCFS energy (kWh)"] == 0).any():
        raise ZeroDivisionError(
            "Cannot calculate energy savings against zero-energy FCFS."
        )
    paired["Energy savings (%)"] = (
        100
        * (paired["FCFS energy (kWh)"] - paired["LPH energy (kWh)"])
        / paired["FCFS energy (kWh)"]
    )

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

    lines = [
        r"% Requires \usepackage{graphicx} and \usepackage{multirow}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\resizebox{8.4cm}{!}{%",
        r"\begin{tabular}{llrrr}",
        r"\hline",
        (
            r"\multirow{2}{*}{Instance} & \multirow{2}{*}{Method} "
            r"& CPU time (s) & Energy consumption (Wh) "
            r"& $\Delta E$ (\%) \\"
        ),
        r"\hline",
    ]
    size_classes = ("small", "medium", "large")
    available_size_classes = set(paired["Size class"])
    missing_size_classes = set(size_classes) - available_size_classes
    if missing_size_classes:
        raise ValueError(
            "Results CSV is missing size classes: "
            f"{sorted(missing_size_classes)}."
        )
    for size_class in size_classes:
        group = paired.loc[paired["Size class"] == size_class]
        if group.empty:
            raise ValueError(
                f"Results CSV contains no paired results for {size_class}."
            )
        fcfs_cpu = _format_mean(group["FCFS execution time (s)"])
        lph_cpu = _format_mean(group["LPH execution time (s)"])
        fcfs_energy = _format_mean(
            group["FCFS energy (kWh)"],
            multiplier=1000,
        )
        lph_energy = _format_mean(
            group["LPH energy (kWh)"],
            multiplier=1000,
        )
        lph_savings = _format_mean(group["Energy savings (%)"])
        escaped_size_class = escape_latex(size_class.title())
        lines.append(
            rf"\multirow{{2}}{{*}}{{{escaped_size_class}}} & FCFS "
            rf"& {fcfs_cpu} & {fcfs_energy} & -- \\"
        )
        lines.append(
            rf" & LPH & {lph_cpu} & {lph_energy} & {lph_savings} \\"
        )
        lines.append(r"\hline")
    lines.extend(
        [
            r"\end{tabular}",
            r"}",
            (
                r"\caption{FCFS and LPH results averaged over replications. "
                r"Energy savings are positive when LPH uses less energy.}"
            ),
            r"\label{tab:fcfs-lph-without-due-dates}",
            r"\end{table}",
            "",
        ]
    )

    output_path = Path(output_tex)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    latex = "\n".join(lines)
    output_path.write_text(latex, encoding="utf-8")
    return latex


def _read_results(results_csv: Path) -> pd.DataFrame:
    if not results_csv.is_file():
        raise FileNotFoundError(f"Result CSV does not exist: {results_csv}")
    return _filter_result_rows(pd.read_csv(results_csv))


def _mean_results(results: pd.DataFrame) -> pd.DataFrame:
    return (
        results.groupby(MEAN_GROUP_COLUMNS, as_index=False, dropna=False)[
            MEAN_VALUE_COLUMNS
        ]
        .mean()
        .sort_values(["Instance type", "Method"])
        .reset_index(drop=True)
    )


def run_experiment(
    output_dir: str | Path | None = None,
    only_results: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run paired FCFS/LPH replications or regenerate outputs from their CSV."""
    output_dir = Path(output_dir) if output_dir is not None else RESULT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results_path = output_dir / "FCFS_vs_LPH_all_replications.csv"
    mean_results_path = output_dir / "FCFS_vs_LPH_mean.csv"
    latex_path = output_dir / "FCFS_vs_LPH.tex"

    if only_results:
        all_results = _read_results(all_results_path)
    else:
        if not INSTANCE_SPECS:
            raise ValueError("No instance specifications are in the b range.")
        replication_rows = []
        for spec in INSTANCE_SPECS:
            for replication in range(NB_REPLICATIONS):
                replication_rows.extend(
                    _run_replication_with_retries(spec, replication)
                )
                print(
                    f"{spec.instance_id}: replication "
                    f"{replication + 1}/{NB_REPLICATIONS} complete."
                )
        all_results = pd.DataFrame.from_records(
            replication_rows,
            columns=RAW_RESULT_COLUMNS,
        )
        all_results.to_csv(all_results_path, index=False)

    mean_results = _mean_results(all_results)
    mean_results.to_csv(mean_results_path, index=False)
    generate_latex_table(all_results_path, latex_path)
    return all_results, mean_results


if __name__ == "__main__":
    run_experiment(only_results=ONLY_RESULTS)
