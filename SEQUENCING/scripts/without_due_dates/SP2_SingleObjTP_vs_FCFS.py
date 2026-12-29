"""Compare SP2 FCFS variants with the single-objective transport solution."""

from pathlib import Path

import numpy as np
import pandas as pd

from mypackage.SP.SP1 import SP1
from mypackage.SP.SP2 import SP2
from mypackage.utils.create_instances import Instance, InstanceConfig
from mypackage.utils.instance_suite import generate_instance_specs
from mypackage.utils.simulation import Simul


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = PROJECT_ROOT / "results" / "without_DES" / "without_due_dates"
NB_REPLICATIONS = 1
MAX_REPLICATION_ATTEMPTS = 50
B_MIN = 0.05
B_MAX = 1
SP2_INFEASIBLE_ERROR = (
    "No feasible SP2 schedule satisfies the storage pickup intervals."
)
INSTANCE_SPECS = tuple(
    spec
    for spec in generate_instance_specs()
    if B_MIN <= spec.b <= B_MAX
)
METHODS = (
    "FCFS SC",
    "FCFS DC",
    "FCFS PDPWTW",
    "E_min PDPWTW",
    "TP",
)
RESULT_COLUMNS = [
    "Instance",
    "Instance type",
    "Size class",
    "b",
    "Rack shape",
    "Positions",
    "Retrievals",
    "Storages",
    "Method",
    "Total energy",
    "Total time",
    "Energy savings",
    "Total time savings",
    "Execution time",
]
REPLICATION_COLUMNS = ["Replication", *RESULT_COLUMNS]
LATEX_METHODS = (
    "FCFS PDPWTW",
    "E_min PDPWTW",
    "FCFS DC",
    "TP",
)
LATEX_METHOD_LABELS = {"E_min PDPWTW": "State-based"}

def _equilivrate_S_totes(instance: Instance):
    """Storages are equally dispatched along the horizon planning"""
    sp2_sol = SP2(instance=instance, method="TP").solve(method="FCFS", cycle='DC')
    _, temp, max_temp = Simul(sp2_sol, instance.distances).process()
    Simul.reset_pickup_drop_times(instance.totes)
    nb_batches = (len(instance.S_totes) + 3) // 4
    times = np.linspace(0, max_temp, nb_batches)
    new_times = np.repeat(times, 4)[:len(instance.S_totes)]
    # increase inter_times
    for idx in range(3, len(new_times)):
        i = idx // 4  # Position de 1 à len(liste)
        new_times[idx] += 45 * i
    return new_times

def _percentage_gap(value, baseline, metric):
    if baseline == 0:
        raise ZeroDivisionError(
            f"Cannot calculate the {metric} gap against a zero FCFS SC value."
        )
    return 100 * (value - baseline) / baseline


def _write_latex_table(csv_path, output_path, include_replication=False):
    """Write a LaTeX table using the column selection from the SP2 converter."""
    data = pd.read_csv(csv_path)
    if "Method" not in data.columns:
        raise ValueError(f"{csv_path} does not contain a Method column.")

    data = data.loc[data["Method"].isin(LATEX_METHODS)].copy()
    columns = ["Instance"]
    if include_replication:
        columns.append("Replication")
    else:
        columns.append("Retrievals")
    columns.extend(
        [
            "Execution time",
            "Retrievals" if include_replication else "Storages",
        ]
    )
    if include_replication:
        columns.append("Storages")
    columns.extend(["Method", "Total energy", "Energy savings"])
    missing_columns = [column for column in columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"{csv_path} is missing table columns: {missing_columns}.")
    if data.empty:
        raise ValueError(f"{csv_path} contains no rows for the LaTeX table.")

    method_order = {method: index for index, method in enumerate(LATEX_METHODS)}
    data["_method_order"] = data["Method"].map(method_order)
    sort_columns = ["Instance"]
    if include_replication:
        sort_columns.append("Replication")
    data = data.sort_values([*sort_columns, "_method_order"])
    data["Method"] = data["Method"].replace(LATEX_METHOD_LABELS)
    data = data.loc[:, columns].rename(
        columns={
            "Instance": "Inst.",
            "Retrievals": r"\#Retr.",
            "Storages": r"\#Stor.",
            "Total energy": "Energy (Wh)",
            "Energy savings": r"$\Delta$E(\%)",
            "Execution time": "CPU time (s)",
        }
    )
    alignments = {
        "Inst.": "c",
        "Replication": "c",
        r"\#Retr.": "c",
        r"\#Stor.": "c",
        "Method": "c",
        "Energy (Wh)": "r",
        r"$\Delta$E(\%)": "r",
        "CPU time (s)": "r",
    }
    column_spec = "".join(alignments[column] for column in data.columns)
    if include_replication:
        caption = (
            "SP2 energy and time gaps relative to FCFS SC for each replication."
        )
        label = "tab:SP2_SingleObjTP_vs_FCFS_all_replications"
    else:
        caption = (
            "Mean SP2 energy and time gaps relative to FCFS SC for each method."
        )
        label = "tab: PART E SP2_vs_FCFS"

    lines = [
        r"% Dans le préambule : \usepackage{booktabs,graphicx,multirow}",
        r"\begin{table}[H]",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \resizebox{\textwidth}{!}{%",
        r"  \begin{tabular}{" + column_spec + "}",
        r"    \toprule",
        "    "
        + " & ".join(f"\\textbf{{{column}}}" for column in data.columns)
        + r" \\",
        r"    \midrule",
    ]
    group_columns = ["Inst.", r"\#Retr.", r"\#Stor."]
    if include_replication:
        group_columns.append("Replication")
    for group_index, (_, group) in enumerate(
        data.groupby(group_columns, sort=False, dropna=False)
    ):
        if group_index:
            lines.append(r"    \midrule")
        for row_index, (_, row) in enumerate(group.iterrows()):
            cells = []
            for column, value in row.items():
                if column in group_columns:
                    if row_index == 0:
                        cells.append(
                            rf"\multirow{{{len(group)}}}{{*}}{{{value}}}"
                        )
                    else:
                        cells.append("")
                elif pd.isna(value):
                    cells.append("")
                elif column == "Energy (Wh)":
                    energy_wh = value * 1000
                    cells.append(f"{energy_wh:.1f}")
                elif column in {
                    r"$\Delta$E(\%)",
                    "Total time savings",
                }:
                    cells.append(f"{abs(value):.1f}")
                elif column == "CPU time (s)" and value < 0.1:
                    cells.append(r"$< 0.1$")
                elif isinstance(value, (int, np.integer)):
                    cells.append(str(int(value)))
                elif isinstance(value, (float, np.floating)):
                    cells.append(f"{value:.1f}")
                else:
                    cells.append(str(value))
            lines.append("    " + " & ".join(cells) + r" \\")
    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"  }",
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

"""
Trace la différence absolue de gain énergétique (colonne "Energy savings")
entre FCFS DC et TP, en fonction de b.
"""
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "SP2_SingleObjTP_vs_FCFS_all_replications.csv"


def plot_energy_savings_diff(b_min=None, b_max=None, csv_path=CSV_PATH,
                             show_std=True, save_path=None):
    """
    Trace |Energy savings(TP) - Energy savings(FCFS DC)| en fonction de b.

    Paramètres
    ----------
    b_min, b_max : float, optionnels
        Bornes de l'axe des abscisses (incluses). Par défaut, les valeurs
        commencent à B_MIN.
    csv_path : str
        Chemin du fichier CSV.
    show_std : bool
        Affiche une bande ±1 écart-type autour de la moyenne.
    save_path : str, optionnel
        Si renseigné, sauvegarde la figure à ce chemin.
    """
    b_min = B_MIN if b_min is None else b_min
    df = pd.read_csv(csv_path)

    # Un tableau par méthode, aligné sur (Replication, Instance, b)
    keys = ["Replication", "Instance", "b"]
    dc = (df[df["Method"] == "FCFS DC"]
          .set_index(keys)["Energy savings"].rename("dc"))
    tp = (df[df["Method"] == "TP"]
          .set_index(keys)["Energy savings"].rename("tp"))
    both = pd.concat([dc, tp], axis=1).dropna()

    # Différence absolue (en points de pourcentage) pour chaque instance
    both["diff"] = (both["tp"] - both["dc"]).abs()

    # Filtrage sur b
    both = both.reset_index()
    if b_min is not None:
        both = both[both["b"] >= b_min]
    if b_max is not None:
        both = both[both["b"] <= b_max]
    if both.empty:
        raise ValueError("Aucune valeur de b dans l'intervalle demandé.")

    # Agrégation par valeur de b (moyenne sur instances et réplications)
    stats = both.groupby("b")["diff"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(stats["b"], stats["mean"], marker="o", color="tab:grey",
            label="Mean")
    if show_std:
        ax.fill_between(stats["b"],
                        stats["mean"] - stats["std"],
                        stats["mean"] + stats["std"],
                        color="tab:grey", alpha=0.2, label="+/- 1 std")

    ax.set_xlim(left=b_min)
    ax.set_xlabel("b")
    ax.set_ylabel("Relative energy saving difference (%)")
    ax.set_title("")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200)
    plt.show()
    return stats


def _run_pdpwtw(instance, solve_method, pareto_choice=None):
    """Run PDPWTW after setting the storage availability times with SP1."""
    Simul.reset_pickup_drop_times(instance.totes)
    times = _equilivrate_S_totes(instance)
    sp1_solution = SP1(instance,equilibrate=times).solve(method="FCFS")
    Simul(sp1_solution, instance.distances).process()

    sp2 = SP2(instance=instance, method="PDPWTW")
    solve_options = {"method": solve_method}
    if pareto_choice is not None:
        solve_options["pareto_choice"] = pareto_choice
        solve_options["able_S_lateness"] = True
    solution = sp2.solve(**solve_options)
    energy, total_time,_ = Simul(solution, instance.distances).process()
    return energy, total_time, solution.exec_time


def _run_pdpwtw_fcfs(instance):
    """Run the FCFS ordering variant of PDPWTW."""
    return _run_pdpwtw(instance, solve_method="FCFS")


def _run_pdpwtw_energy_min(instance):
    """Run PDPWTW using the minimum-energy Pareto-front solution."""
    return _run_pdpwtw(
        instance,
        solve_method="DP",
        pareto_choice="energy_min",
    )


def _run_replication(spec, seed):
    """Run every comparison method for one instance seed."""
    instance = Instance(
        rack_shape=spec.rack_shape,
        nb_retrievals=spec.nb_retrievals,
        nb_storages=spec.nb_storages,
        config=InstanceConfig(
            nb_aisles=1,
            weight_range=(10, 32),
            seed=seed,
            due_date_scale=10**5,
            buffer_limit=100,
        ),
    )

    replication_metrics = {}
    for cycle, method in (("SC", "FCFS SC"), ("DC", "FCFS DC")):
        Simul.reset_pickup_drop_times(instance.totes)
        solution = SP2(instance=instance, method="TP").solve(
            method="FCFS",
            cycle=cycle,
        )
        energy, total_time, _ = Simul(
            solution,
            instance.distances,
        ).process()
        replication_metrics[method] = (
            energy,
            total_time,
            solution.exec_time,
        )

    Simul.reset_pickup_drop_times(instance.totes)
    tp_solution = SP2(instance=instance, method="TP").solve(method="MILP")
    tp_energy, tp_time, _ = Simul(
        tp_solution,
        instance.distances,
    ).process()
    replication_metrics["TP"] = (
        tp_energy,
        tp_time,
        tp_solution.exec_time,
    )
    replication_metrics["FCFS PDPWTW"] = _run_pdpwtw_fcfs(instance)
    replication_metrics["E_min PDPWTW"] = _run_pdpwtw_energy_min(instance)
    return replication_metrics


def _run_replication_with_retries(spec, replication):
    """Retry a full replication with a new seed after PDPWTW infeasibility."""
    base_seed = spec.seed + replication
    for attempt in range(MAX_REPLICATION_ATTEMPTS):
        seed = base_seed + attempt * NB_REPLICATIONS
        try:
            return _run_replication(spec, seed)
        except ValueError as error:
            if str(error) != SP2_INFEASIBLE_ERROR:
                raise
            if attempt + 1 == MAX_REPLICATION_ATTEMPTS:
                raise RuntimeError(
                    f"Replication {replication + 1} for instance "
                    f"{spec.instance_id} remained infeasible after "
                    f"{MAX_REPLICATION_ATTEMPTS} attempts."
                ) from error
            print(
                f"PDPWTW found no feasible schedule for instance "
                f"{spec.instance_id}, replication {replication + 1}; "
                f"retrying with seed {seed + NB_REPLICATIONS} "
                f"({attempt + 2}/{MAX_REPLICATION_ATTEMPTS})."
            )

    raise RuntimeError("Replication retry loop ended unexpectedly.")


def run_experiment(output_dir=None,graphic_only:bool=False):
    """Run all replications and export mean and individual results."""
    output_dir = Path(output_dir) if output_dir is not None else RESULT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    if not graphic_only:
        mean_rows = []
        replication_rows = []

        for instance_index, spec in enumerate(INSTANCE_SPECS):
            rack_shape = spec.rack_shape
            storages = spec.nb_storages
            retrievals = spec.nb_retrievals
            accumulated = {
                method: np.zeros(3, dtype=float) for method in METHODS
            }

            for replication in range(NB_REPLICATIONS):
                replication_metrics = _run_replication_with_retries(
                    spec,
                    replication,
                )
                fcfs_energy, fcfs_time, _ = replication_metrics["FCFS SC"]

                for method in METHODS:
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
                            "Retrievals": retrievals,
                            "Storages": storages,
                            "Method": method,
                            "Total energy": energy,
                            "Total time": total_time,
                            "Energy savings": _percentage_gap(
                                energy, fcfs_energy, "energy"
                            ),
                            "Total time savings": _percentage_gap(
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
                for method in METHODS
            }
            fcfs_mean_energy, fcfs_mean_time, _ = mean_values["FCFS SC"]
            for method in METHODS:
                mean_energy, mean_time, mean_execution_time = mean_values[method]
                mean_rows.append(
                    {
                        "Instance": instance_index + 1,
                        "Instance type": spec.instance_id,
                        "Size class": spec.size_class,
                        "b": float(spec.b),
                        "Rack shape": rack_shape,
                        "Positions": spec.nb_positions,
                        "Retrievals": retrievals,
                        "Storages": storages,
                        "Method": method,
                        "Total energy": mean_energy,
                        "Total time": mean_time,
                        "Energy savings": _percentage_gap(
                            mean_energy, fcfs_mean_energy, "energy"
                        ),
                        "Total time savings": _percentage_gap(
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
        mean_csv = output_dir / "SP2_SingleObjTP_vs_FCFS.csv"
        replication_csv = (
            output_dir / "SP2_SingleObjTP_vs_FCFS_all_replications.csv"
        )
        mean_results.to_csv(mean_csv, index=False)
        all_replications.to_csv(replication_csv, index=False)
        return mean_results, all_replications
        
    #latex table and graphics
    mean_csv = output_dir / "SP2_SingleObjTP_vs_FCFS.csv"
    replication_csv = (
        output_dir / "SP2_SingleObjTP_vs_FCFS_all_replications.csv"
    )
    _write_latex_table(mean_csv, output_dir / "SP2_SingleObjTP_vs_FCFS.tex")
    _write_latex_table(
        replication_csv,
        output_dir / "SP2_SingleObjTP_vs_FCFS_all_replications.tex",
        include_replication=True,
    )
    plot_energy_savings_diff(b_min=None,b_max=None,
                             csv_path=replication_csv,
                             show_std=True,
                             save_path="C:\\Users\\bcenci\\Desktop\\Python_projects\\SEQUENCING\\results\\plots\\FCFSDC_vs_TP_by_b")
    


if __name__ == "__main__":
    run_experiment(graphic_only=True)
