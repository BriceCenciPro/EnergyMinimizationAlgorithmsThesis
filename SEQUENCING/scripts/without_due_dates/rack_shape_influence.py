"""Compare FCFS and optimized energy by rack shape at fixed rack capacity."""

import random
from pathlib import Path
from typing import Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import square_rect
from mypackage.SP.SP1 import SP1, SP1Sol
from mypackage.SP.SP2 import SP2
from mypackage.SP.SP3 import SP3
from mypackage.utils.create_instances import Instance, InstanceConfig
from mypackage.utils.instance_suite import InstanceSpec, generate_instance_specs
from mypackage.utils.objects import Conveyor
from mypackage.utils.simulation import Simul


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = PROJECT_ROOT / "results" / "plots" / "rack_shape_influence"
NB_REPLICATIONS = 10
INSTANCE_SPECS = generate_instance_specs()
B_MIN = 0.05
B_MAX = 1
B_HIGHLIGHT_RANGE = (0.2, 0.3)
DMH_ALPHA = 100
DMH_NB_TOTES_TIER = 2
DMH_PERC_DIFF = 100
SP1_CONVEYOR = Conveyor(tprep=20.0, length=70, speed=0.8)

ENERGY_COLUMNS = {
    "SP1": ("FCFS SP1 (kWh)", "SP1 optimal (kWh)"),
    "SP2": ("FCFS SP2 (kWh)", "SP2 energy_min (kWh)"),
    "SP3": ("FCFS SP3 (kWh)", "SP3 DMH (kWh)"),
}
GAIN_COLUMNS = {
    "SP1": "SP1 energy gain (%)",
    "SP2": "SP2 energy gain (%)",
    "SP3": "SP3 energy gain (%)",
}
STAGE_COLORS = {
    "SP1": "#333333",
    "SP2": "#666666",
    "SP3": "#999999",
}
STAGE_MARKERS = {"SP1": "o", "SP2": "s", "SP3": "^"}


def _energy_gain_percentage(fcfs_energy: float, solution_energy: float) -> float:
    if not np.isfinite(fcfs_energy) or not np.isfinite(solution_energy):
        raise ValueError("Energy values must be finite.")
    if fcfs_energy == 0:
        raise ZeroDivisionError("Cannot calculate a gain from zero FCFS energy.")
    return 100 * (fcfs_energy - solution_energy) / fcfs_energy


def _filter_by_b_range(data: pd.DataFrame, min_b=None, max_b=None) -> pd.DataFrame:
    min_b = B_MIN if min_b is None else min_b
    max_b = B_MAX if max_b is None else max_b
    try:
        min_b = float(min_b)
        max_b = float(max_b)
    except (TypeError, ValueError) as error:
        raise ValueError("B_MIN and B_MAX must be finite numbers.") from error
    if not np.isfinite(min_b) or not np.isfinite(max_b):
        raise ValueError("B_MIN and B_MAX must be finite numbers.")
    if min_b > max_b:
        raise ValueError("B_MIN must be less than or equal to B_MAX.")
    if "b" not in data.columns:
        raise ValueError("Result data must contain a b column.")
    b_values = pd.to_numeric(data["b"], errors="raise")
    filtered = data.loc[(b_values >= min_b) & (b_values <= max_b)].copy()
    if filtered.empty:
        raise ValueError(f"No result rows found with {min_b} <= b <= {max_b}.")
    return filtered


def _filter_by_max_b(data: pd.DataFrame, max_b=None) -> pd.DataFrame:
    """Keep the legacy max_b helper while applying the configured lower bound."""
    return _filter_by_b_range(data, max_b=max_b)


def _solve_sp1(instance: Instance, method: str) -> SP1Sol:
    return SP1(instance, conveyor=SP1_CONVEYOR).solve(method=method)


def _run_fcfs(instance: Instance) -> dict[str, float]:
    """Run the sequential FCFS baseline and measure each stage's energy."""
    Simul.reset_pickup_drop_times(instance.totes)

    sp1_solution = _solve_sp1(instance, method="FCFS")
    sp1_energy, _ = Simul(sp1_solution, instance.distances).process()

    sp2_solution = SP2(instance, method="PDPWTW").solve(method="FCFS")
    sp2_energy, _ = Simul(sp2_solution, instance.distances).process()

    sp3_solution = SP3(instance).solve(method="FCFS", double_load=False)
    sp3_energy, _ = Simul(sp3_solution, instance.distances).process()

    return {"SP1": sp1_energy, "SP2": sp2_energy, "SP3": sp3_energy}


def _run_optimized(instance: Instance, seed: int) -> dict[str, float]:
    """Run SP1 optimal, SP2 energy_min, and SP3 DMH in backpropagation order."""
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
    sp2_energy, _ = Simul(sp2_solution, instance.distances).process()

    sp3_solution._update_availability_times()
    sp3_energy, _ = Simul(sp3_solution, instance.distances).process()

    return {"SP1": sp1_energy, "SP2": sp2_energy, "SP3": sp3_energy}


def _plot_energy_by_dimension(
    mean_results: pd.DataFrame,
    dimension: str,
    dimension_label: str,
    output_path: Path,
    max_b=None,
    min_b=None,
) -> None:
    mean_results = _filter_by_b_range(mean_results, min_b, max_b)
    size_classes = ("small", "medium", "large")
    fig, axes = plt.subplots(
        1,
        len(size_classes),
        figsize=(17, 5.5),
        sharey=True,
    )
    for axis, size_class in zip(axes, size_classes):
        data = mean_results.loc[
            mean_results["Size class"] == size_class
        ].sort_values(dimension)
        for stage, (fcfs_column, solution_column) in ENERGY_COLUMNS.items():
            color = STAGE_COLORS[stage]
            marker = STAGE_MARKERS[stage]
            axis.plot(
                data[dimension],
                data[solution_column],
                color=color,
                linestyle="-",
                marker=marker,
                linewidth=2,
                label=f"{stage} solution",
            )
            axis.plot(
                data[dimension],
                data[fcfs_column],
                color=color,
                linestyle=":",
                marker=marker,
                linewidth=1.8,
                label=f"{stage} FCFS",
            )

        axis.set_xlabel(dimension_label)
        axis.set_xticks(sorted(data[dimension].unique()))
        axis.set_xlim(left=0)
        axis.grid(True, linestyle="--", color="#d0d0d0", alpha=0.7)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Energy consumption (kWh)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=6,
        loc="lower center",
        bbox_to_anchor=(0.5, 0),
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_gains_by_dimension(
    mean_results: pd.DataFrame,
    dimension: str,
    dimension_label: str,
    output_path: Path,
    max_b=None,
    min_b=None,
) -> None:
    mean_results = _filter_by_b_range(mean_results, min_b, max_b)
    size_classes = ("small", "medium", "large")
    fig, axes = plt.subplots(
        1,
        len(size_classes),
        figsize=(17, 5.5),
        sharey=True,
    )
    for axis, size_class in zip(axes, size_classes):
        data = mean_results.loc[
            mean_results["Size class"] == size_class
        ].sort_values(dimension)
        for stage, gain_column in GAIN_COLUMNS.items():
            axis.plot(
                data[dimension],
                data[gain_column],
                color=STAGE_COLORS[stage],
                marker=STAGE_MARKERS[stage],
                linewidth=2,
                label=stage,
            )

        axis.axhline(0, color="#555555", linewidth=1, linestyle="--")
        axis.set_xlabel(dimension_label)
        axis.set_xticks(sorted(data[dimension].unique()))
        axis.set_xlim(left=0)
        axis.grid(True, linestyle="--", color="#d0d0d0", alpha=0.7)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Energy gain vs. FCFS (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0),
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_square_rect_graphs(
    mean_results: pd.DataFrame,
    output_dir: Path,
    max_b=None,
    min_b=None,
) -> list[Path]:
    mean_results = _filter_by_b_range(mean_results, min_b, max_b)
    comparison_data = {}
    metadata_columns = ["Instance type", "Size class", "b", "Rack shape"]
    for stage, (baseline_column, target_column) in ENERGY_COLUMNS.items():
        comparison_data[stage] = mean_results[
            metadata_columns + [baseline_column, target_column]
        ].rename(
            columns={
                baseline_column: "Baseline energy (kWh)",
                target_column: "Target energy (kWh)",
            }
        )

    reductions = square_rect._reduction_contributions(
        comparison_data["SP1"],
        comparison_data["SP2"],
        comparison_data["SP3"],
    )
    bar_path = Path(output_dir) / "energy_reduction_contributions.png"
    square_rect._plot_reduction_contributions(reductions, bar_path)

    curves = square_rect._contribution_curve_data(
        comparison_data["SP1"],
        comparison_data["SP2"],
        comparison_data["SP3"],
    )
    return [
        bar_path,
        *square_rect._plot_contribution_curves(
            curves,
            output_dir,
            log_x=False,
            highlight_b_range=B_HIGHLIGHT_RANGE,
        ),
    ]
    
    
"""
Part relative attribuable à chaque sous-problème (SP1, SP2, SP3) en fonction de b.

Deux courbes :
  - SP2
  - SP1 + SP3 (sommés)
Une ligne verticale en pointillés marque le croisement des deux courbes.
Des bandes ±1σ, ±2σ, ±3σ (écart-type sur les instances et réplications)
peuvent être affichées ou masquées individuellement.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

CSV_PATH = "rack_shape_influence_all_replications.csv"

# (colonne "référence FCFS", colonne "optimisée") pour chaque SP
SP_COLUMNS = {
    "SP1": ("FCFS SP1 (kWh)", "SP1 optimal (kWh)"),
    "SP2": ("FCFS SP2 (kWh)", "SP2 energy_min (kWh)"),
    "SP3": ("FCFS SP3 (kWh)", "SP3 DMH (kWh)"),
}


def _find_crossings(b, y_a, y_b, log_x=False):
    """Find curve intersections using linear interpolation on the plotted x scale."""
    b, y_a, y_b = map(np.asarray, (b, y_a, y_b))
    d = y_a - y_b
    x_values = np.log10(b) if log_x else b
    out = []
    for i in range(len(b) - 1):
        if d[i] == 0:
            out.append((b[i], y_a[i]))
        elif d[i] * d[i + 1] < 0:
            t = d[i] / (d[i] - d[i + 1])
            x_crossing = x_values[i] + t * (
                x_values[i + 1] - x_values[i]
            )
            y_c = y_a[i] + t * (y_a[i + 1] - y_a[i])
            b_crossing = 10 ** x_crossing if log_x else x_crossing
            out.append((b_crossing, y_c))
    if d[-1] == 0:
        out.append((b[-1], y_a[-1]))
    return out


def plot_sp_share(show_1sigma=True, show_2sigma=True, show_3sigma=True,
                  mode="gain", csv_path=CSV_PATH, log_x=False,
                  save_path=None, max_b=None, min_b=None):
    """
    Trace la part relative de SP2 et de (SP1 + SP3) en fonction de b.

    Paramètres
    ----------
    show_1sigma, show_2sigma, show_3sigma : bool
        Affichent ou non les bandes ±1sigma, ±2sigma, ±3sigma autour de chaque courbe
        (sigma = écart-type sur les instances/réplications pour chaque b).
    mode : {"gain", "consumption"}
        "gain"        : part de chaque SP dans le gain énergétique total
                        (kWh économisés = FCFS - optimisé), par SP.
        "consumption" : part de chaque SP dans la consommation FCFS totale.
    csv_path : str
        Chemin du fichier CSV.
    log_x : bool
        Échelle logarithmique en abscisse.
    save_path : str, optionnel
        Sauvegarde la figure à ce chemin.

    Renvoie le DataFrame des statistiques par b et la liste des croisements.
    """
    df = pd.read_csv(csv_path)
    df = _filter_by_b_range(df, min_b, max_b)

    # Quantité attribuée à chaque SP, pour chaque ligne (instance × réplication)
    if mode == "gain":
        q = {sp: df[ref] - df[opt] for sp, (ref, opt) in SP_COLUMNS.items()}
    elif mode == "consumption":
        q = {sp: df[ref] for sp, (ref, _) in SP_COLUMNS.items()}
    else:
        raise ValueError('mode doit valoir "gain" ou "consumption".')

    total = q["SP1"] + q["SP2"] + q["SP3"]
    df["share_SP2"] = q["SP2"] / total
    df["share_SP13"] = (q["SP1"] + q["SP3"]) / total

    stats = df.groupby("b").agg(
        sp2_mean=("share_SP2", "mean"), sp2_std=("share_SP2", "std"),
        sp13_mean=("share_SP13", "mean"), sp13_std=("share_SP13", "std"),
    ).reset_index()

    c2 = "#4d4d4d"
    c13 = "#888888"
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.axvspan(*B_HIGHLIGHT_RANGE, color="lightgray", alpha=0.5, zorder=0)

    # Bandes : de la plus large à la plus étroite, pour que la plus étroite
    # (la plus foncée) reste visible au-dessus.
    bands = [(3, show_3sigma, 0.10), (2, show_2sigma, 0.15),
             (1, show_1sigma, 0.25)]
    for k, shown, alpha in bands:
        if not shown:
            continue
        for pre, color in (("sp2", c2), ("sp13", c13)):
            lo = np.clip(stats[f"{pre}_mean"] - k * stats[f"{pre}_std"], 0, 1)
            hi = np.clip(stats[f"{pre}_mean"] + k * stats[f"{pre}_std"], 0, 1)
            ax.fill_between(stats["b"], lo, hi, color=color, alpha=alpha,
                            linewidth=0)

    ax.plot(
        stats["b"],
        stats["sp2_mean"],
        "-^",
        color=c2,
        linewidth=2.2,
        markersize=7,
        markeredgecolor="#333333",
        markeredgewidth=0.7,
        zorder=4,
        label="SP2",
    )
    ax.plot(
        stats["b"],
        stats["sp13_mean"],
        "--o",
        color=c13,
        linewidth=2,
        markersize=6,
        markerfacecolor="white",
        markeredgecolor=c13,
        markeredgewidth=1.2,
        zorder=3,
        label="SP1 + SP3",
    )

    # Croisement(s) : ligne verticale pointillée + valeur de b
    crossings = _find_crossings(
        stats["b"],
        stats["sp2_mean"],
        stats["sp13_mean"],
        log_x=log_x,
    )
    for b_c, y_c in crossings:
        ax.vlines(b_c, 0, y_c, colors="k", linestyles="dotted")
        ax.annotate(f"b ≈ {b_c:.3g}", xy=(b_c, 0), xytext=(5, 6),
                    textcoords="offset points", ha="left", va="bottom",
                    fontsize=10)

    # Légende : courbes + bandes affichées
    handles, labels = ax.get_legend_handles_labels()
    for k, shown, alpha in bands[::-1]:
        if shown:
            handles.append(plt.Rectangle((0, 0), 1, 1, color="gray",
                                         alpha=alpha + 0.1))
            labels.append(f"± {k} std")
    ax.legend(handles, labels, loc="center right")

    if log_x:
        ax.set_xscale("log")
        ax.set_xticks(stats["b"])
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.tick_params(axis="x", rotation=45)
    min_b = stats["b"].min()
    max_b_value = stats["b"].max()
    if min_b == max_b_value:
        if log_x:
            ax.set_xlim(min_b / 1.2, max_b_value * 1.2)
        else:
            ax.set_xlim(left=0)
    else:
        if log_x:
            ax.set_xlim(min_b, max_b_value)
        else:
            ax.set_xlim(left=0)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("b")
    ylabel = ("Total energy reduction share" if mode == "gain"
              else "Total energy consumption share")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200)
    plt.show()
    
"""
Génère un fichier .tex contenant un tableau récapitulatif (FCFS vs Back),
agrégé par taille d'instance.

Packages LaTeX requis dans le document qui inclut le tableau :
    \\usepackage{booktabs}
    \\usepackage{multirow}
"""
import pandas as pd

CSV_PATH = "rack_shape_influence_all_replications.csv"
TEX_PATH = "summary_table.tex"

# Colonnes (FCFS, optimisé) de chaque SP : le total est la somme des trois SP
SP_COLUMNS = {
    "SP1": ("FCFS SP1 (kWh)", "SP1 optimal (kWh)"),
    "SP2": ("FCFS SP2 (kWh)", "SP2 energy_min (kWh)"),
    "SP3": ("FCFS SP3 (kWh)", "SP3 DMH (kWh)"),
}
SIZE_ORDER = ["small", "medium", "large"]


def format_cpu_time(t):
    """<1s si t < 1 ; secondes si t < 60 ; sinon minutes. '--' si inconnu."""
    if t is None or pd.isna(t):
        return "--"
    if t < 1:
        return r"$<$1s"
    if t < 60:
        return f"{t:.1f}s"
    return f"{t / 60:.1f}\\,min"


def make_summary_table(csv_path=CSV_PATH, tex_path=TEX_PATH,
                       time_col_fcfs=None, time_col_back=None,
                       caption="Summary of results by instance size.",
                       label="tab:summary"):
    """
    Écrit dans `tex_path` un tableau LaTeX (une ligne FCFS et une ligne Back
    par taille).

    Colonnes : #Requests (Storages + Retrievals), Energy (Wh), Energy reduction (%), CPU time.

    Paramètres
    ----------
    time_col_fcfs, time_col_back : str, optionnels
        Noms des colonnes du CSV contenant le temps d'exécution (en secondes)
        de FCFS et de Back. Si None (ou colonne absente), "--" est affiché.
    """
    df = pd.read_csv(csv_path)
    df["Size class"] = df["Size class"].str.lower()

    # Consommation totale (kWh) par ligne : somme des trois SP
    df["fcfs_total"] = sum(df[ref] for ref, _ in SP_COLUMNS.values())
    df["back_total"] = sum(df[opt] for _, opt in SP_COLUMNS.values())
    df["back_gain"] = 100 * (1 - df["back_total"] / df["fcfs_total"])
    df["requests"] = df["Storages"] + df["Retrievals"]

    for name, col in (("FCFS", time_col_fcfs), ("Back", time_col_back)):
        if col is None or col not in df.columns:
            print(f"[info] Pas de colonne de temps pour {name} : '--' affiché.")

    def mean_time(sub, col):
        return sub[col].mean() if col in sub.columns else None

    sizes = [s for s in SIZE_ORDER if s in set(df["Size class"])]
    sizes += sorted(set(df["Size class"]) - set(sizes))

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lrlrrr}",
        r"\toprule",
        r"Size & \#Requests & Method & Energy (Wh) & Energy reduction (\%) & CPU time \\",
        r"\midrule",
    ]
    for i, size in enumerate(sizes):
        sub = df[df["Size class"] == size]
        n_req = sub["requests"].mean()
        n_req = f"{n_req:.0f}" if n_req == round(n_req) else f"{n_req:.1f}"
        wh_fcfs = 1000 * sub["fcfs_total"].mean()
        wh_back = 1000 * sub["back_total"].mean()
        gain_back = sub["back_gain"].mean()
        t_fcfs = format_cpu_time(mean_time(sub, time_col_fcfs))
        t_back = format_cpu_time(mean_time(sub, time_col_back))
        lines.append(f"\\multirow{{2}}{{*}}{{{size.capitalize()}}}"
                     f" & \\multirow{{2}}{{*}}{{{n_req}}} & FCFS & {wh_fcfs:.1f} & -- & {t_fcfs} \\\\")
        lines.append(f" & & Back & {wh_back:.1f} & {gain_back:.1f}"
                     f" & {t_back} \\\\")
        if i < len(sizes) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Tableau écrit dans {tex_path}")


def run_experiment(
    output_dir: Path = RESULT_DIR,
    instance_specs: Sequence[InstanceSpec] = INSTANCE_SPECS,
    nb_replications: int = NB_REPLICATIONS,
    graphic_only: bool = False,
    max_b=None,
    min_b=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run all replications and save measurements and influence plots."""
    instance_specs = tuple(instance_specs)
    if not instance_specs:
        raise ValueError("At least one instance specification is required.")
    if nb_replications <= 0:
        raise ValueError("nb_replications must be positive.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    replication_rows = []
    if not graphic_only:
        for instance_index, spec in enumerate(instance_specs, start=1):
            rack_shape = spec.rack_shape
            height, length = rack_shape
            for replication in range(nb_replications):
                seed = spec.seed + replication
                instance = Instance(
                    rack_shape=rack_shape,
                    nb_storages=spec.nb_storages,
                    nb_retrievals=spec.nb_retrievals,
                    config=InstanceConfig(
                        nb_aisles=1,
                        weight_range=(10, 32),
                        seed=seed,
                        due_date_scale=10**5,
                        buffer_limit=100,
                    ),
                )

                fcfs_energies = _run_fcfs(instance)
                solution_energies = _run_optimized(instance, seed)
                row = {
                    "Instance": instance_index,
                    "Instance type": spec.instance_id,
                    "Size class": spec.size_class,
                    "b": float(spec.b),
                    "Replication": replication + 1,
                    "Rack shape": f"{height}x{length}",
                    "Height": height,
                    "Length": length,
                    "Positions": spec.nb_positions,
                    "Storages": spec.nb_storages,
                    "Retrievals": spec.nb_retrievals,
                }
                for stage, (fcfs_column, solution_column) in ENERGY_COLUMNS.items():
                    row[fcfs_column] = fcfs_energies[stage]
                    row[solution_column] = solution_energies[stage]
                    row[GAIN_COLUMNS[stage]] = _energy_gain_percentage(
                        fcfs_energies[stage],
                        solution_energies[stage],
                    )
                replication_rows.append(row)
                print(
                    f"Replication {replication + 1}/{nb_replications} "
                    f"of instance {spec.instance_id} completed."
                )

        replication_results = pd.DataFrame(replication_rows)
        numeric_columns = [
            column
            for pair in ENERGY_COLUMNS.values()
            for column in pair
        ] + list(GAIN_COLUMNS.values())
        group_columns = [
            "Instance",
            "Instance type",
            "Size class",
            "b",
            "Rack shape",
            "Height",
            "Length",
            "Positions",
            "Storages",
            "Retrievals",
        ]
        mean_results = (
            replication_results.groupby(group_columns, as_index=False)[numeric_columns]
            .mean()
            .sort_values("Instance")
            .reset_index(drop=True)
        )

        replication_results.to_csv(
            output_dir / "rack_shape_influence_all_replications.csv",
            index=False,
        )
        mean_results.to_csv(
            output_dir / "rack_shape_influence_mean.csv",
            index=False,
        )
        return mean_results, replication_results

    #plots 
    mean_results = pd.read_csv(output_dir / "rack_shape_influence_mean.csv")
    replication_results = pd.read_csv(output_dir / "rack_shape_influence_all_replications.csv")
    plots = (
        (
            _plot_energy_by_dimension,
            "Height",
            "Rack height (tiers)",
            "energy_by_rack_height.png",
        ),
        (
            _plot_energy_by_dimension,
            "Length",
            "Rack length (columns)",
            "energy_by_rack_length.png",
        ),
        (
            _plot_gains_by_dimension,
            "Height",
            "Rack height (tiers)",
            "energy_gains_by_rack_height.png",
        ),
        (
            _plot_gains_by_dimension,
            "Length",
            "Rack length (columns)",
            "energy_gains_by_rack_length.png",
        )
    )
    for plotter, dimension, label, filename in plots:
        plotter(
            mean_results,
            dimension,
            label,
            output_dir / filename,
            max_b=max_b,
            min_b=min_b,
        )
        print(f"Plot written: {output_dir / filename}")

    for path in _plot_square_rect_graphs(
        mean_results,
        output_dir,
        max_b=max_b,
        min_b=min_b,
    ):
        print(f"Plot written: {path}")
    
    plot_sp_share(show_1sigma=True,show_2sigma=False,show_3sigma=False,
                  mode='gain',csv_path=output_dir / "rack_shape_influence_all_replications.csv",
                  log_x=False, save_path=output_dir / "sp_share_on_all_sizes.png",
                  max_b=max_b, min_b=min_b)
    
    make_summary_table(csv_path=output_dir / "rack_shape_influence_all_replications.csv", 
                       tex_path=output_dir / "summary.tex",
                       time_col_fcfs=None, time_col_back=None,
                       caption="Energy reductions of Backpropagation approach against FCFS over all instances.",
                       label="tab: Backpropagation_vs_FCFS")

    


if __name__ == "__main__":
    run_experiment(graphic_only=True, min_b=B_MIN, max_b=B_MAX)
