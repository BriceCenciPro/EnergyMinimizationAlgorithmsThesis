"""Run Savoye/FCFS on the saved instance set and plot tote dispersion."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pySlap.F.create_instances import InstanceSet
from pySlap.F.global_functions import _tote_dispersion
from pySlap.SL.heuristics import HSLP

RESULT_COLUMNS = ("Instance", "Size", "b", "Dispersion")


def compute_dispersion_values(instance_set: InstanceSet) -> pd.DataFrame:
    """Run HSLP with Savoye and FCFS on every saved instance specification."""
    rows = []
    for size in instance_set.specs:
        selected_specs = instance_set.select_specs(size)
        instances = instance_set.iter_instances(size)

        for spec, instance in zip(selected_specs, instances):
            print(
                f"Running HSLP for {size} instance "
                f"{spec.number}/{len(selected_specs)}..."
            )
            HSLP(
                instance,
                slap_method="Savoye",
                seq_method="FCFS",
                randomstate=spec.seed,
            )
            rows.append(
                {
                    "Instance": f"{spec.size}_{spec.number:03d}",
                    "Size": spec.size,
                    "b": spec.b_factor,
                    "Dispersion": _tote_dispersion(instance),
                }
            )
            del instance

    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def plot_dispersion_values(
    results: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save one dispersion point per instance, grouped by instance size."""
    if results.empty:
        raise ValueError("Aucune valeur de dispersion à tracer.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(14, 6))
    group_centers = []
    for size, group in results.groupby("Size", sort=False):
        x_values = group.index.to_numpy() + 1
        axis.scatter(x_values, group["Dispersion"], label=size, s=24)
        group_centers.append((x_values[0] + x_values[-1]) / 2)

    axis.set_title("Dispersion des bacs après HSLP (Savoye / FCFS)")
    axis.set_xlabel("Instances (groupées par taille)")
    axis.set_ylabel("Dispersion")
    axis.set_ylim(0, 1)
    axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    axis.set_xticks(group_centers, results["Size"].drop_duplicates())
    axis.grid(axis="y", alpha=0.3)
    axis.legend(title="Taille")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> pd.DataFrame:
    instance_set = InstanceSet.load()
    results = compute_dispersion_values(instance_set)

    project_root = Path(__file__).resolve().parents[1]
    output_path = plot_dispersion_values(
        results,
        project_root / "results" / "dispersion_values.png",
    )
    print(f"Graphique sauvegardé : {output_path}")
    return results


if __name__ == "__main__":
    main()
