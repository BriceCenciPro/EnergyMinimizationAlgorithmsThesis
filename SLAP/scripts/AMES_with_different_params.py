"""Compare named AMES configurations with the Savoye storage strategy."""

import json
import os
import shutil
from typing import Final

import numpy as np
import pandas as pd

from pySlap.F.create_instances import Instance, InstanceMatrix
from pySlap.F.global_functions import _class_dispersion, _mean_cycle_time
from pySlap.SL.heuristics import HSLP

QUALITY_COLUMNS: Final = (
    "Balance score A",
    "Balance score B",
    "Balance score C",
    "Balance score D",
    "Mean S request time (s)",
    "Mean R request time (s)",
    "Requests per hour",
)


def prepare_output_dir(path: str) -> None:
    """Create an output directory and remove its previous contents."""
    os.makedirs(path, exist_ok=True)
    for entry in os.scandir(path):
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry.path)
        else:
            os.remove(entry.path)


def _serialize_kwargs(kwargs: dict) -> str:
    """Serialize AMES options for inclusion in the result files."""
    serializable_kwargs = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in kwargs.items()
    }
    return json.dumps(serializable_kwargs, sort_keys=True)


def _quality_metrics(instance: Instance, result: dict) -> dict[str, object]:
    class_scores = _class_dispersion(instance)
    mean_s_time, mean_r_time, requests_per_hour = _mean_cycle_time(
        result["Command_durations"], instance.totes
    )
    metrics = {
        f"Balance score {product_class}": class_scores[product_class][
            "balance_score"
        ]
        for product_class in ("A", "B", "C", "D")
    }
    metrics.update(
        {
            "Mean S request time (s)": mean_s_time,
            "Mean R request time (s)": mean_r_time,
            "Requests per hour": requests_per_hour,
        }
    )
    return metrics


def _mean_quality_metrics(
    rows: list[dict],
    prefix: str = "",
) -> dict[str, float | None]:
    means = {}
    for metric in QUALITY_COLUMNS:
        values = [
            row[f"{prefix}{metric}"]
            for row in rows
            if row[f"{prefix}{metric}"] is not None
            and np.isfinite(row[f"{prefix}{metric}"])
        ]
        means[metric] = float(np.mean(values)) if values else None
    return means


def _comparison_row(
    instance_number: int,
    replication: int | None,
    config_name: str,
    kwargs: dict,
    ames_result: dict,
    savoye_result: dict,
    ames_metrics: dict[str, object],
    savoye_metrics: dict[str, object],
) -> dict:
    """Build a result row with AMES energy differences relative to Savoye."""
    ames_energies = {
        "Total energy": sum(
            ames_result[f"SP{stage}_energy"] for stage in range(1, 4)
        )
    }
    savoye_energies = {
        "Savoye total energy": sum(
            savoye_result[f"SP{stage}_energy"] for stage in range(1, 4)
        )
    }
    for stage in range(1, 4):
        ames_energies[f"SP{stage} energy"] = ames_result[f"SP{stage}_energy"]
        savoye_energies[f"Savoye SP{stage} energy"] = savoye_result[
            f"SP{stage}_energy"
        ]

    row = {
        "Instance": instance_number,
        "AMES config": config_name,
        "AMES kwargs": _serialize_kwargs(kwargs),
    }
    if replication is not None:
        row["Replication"] = replication
    row.update(ames_energies)
    row.update(savoye_energies)
    row.update(ames_metrics)
    row.update(
        {f"Savoye {metric}": value for metric, value in savoye_metrics.items()}
    )

    for metric, ames_energy in ames_energies.items():
        savoye_metric = (
            "Savoye total energy"
            if metric == "Total energy"
            else f"Savoye {metric}"
        )
        difference_label = (
            "Energy difference vs Savoye (%)"
            if metric == "Total energy"
            else f"{metric} difference vs Savoye (%)"
        )
        row[difference_label] = (
            (ames_energy - savoye_energies[savoye_metric])
            / savoye_energies[savoye_metric]
            * 100
        )
    row["Execution time"] = ames_result["Execution time"]
    return row


def _save_result_plots(
    matrix: InstanceMatrix,
    product_plots_dir: str,
    weight_plots_dir: str,
    result_name: str,
) -> None:
    matrix.plot_product_matrices(
        aisle=1,
        save=True,
        show=False,
        save_dir=product_plots_dir,
        file=f"{result_name}_product_matrices",
    )
    matrix.plot_weight_matrices(
        aisle=1,
        save=True,
        show=False,
        save_dir=weight_plots_dir,
        file=f"{result_name}_weight_matrices",
    )


# INSTANCE PARAMETERS
RACK_SHAPES: Final = [(20,40)]
NB_REPLICATIONS: Final = 1
INITIAL_STORAGE: Final = "savoye"
RESULT_DIR_NAME: Final = "AMES with different params"
NB_WAVES: Final = 20
K_WAVES: Final = 4
SEQ_METHOD: Final = "FCFS"

# Add, remove, or edit named configurations here. Each one is run against
# Savoye using the same instance and storage order.
AMES_CONFIGS: Final = {
    "grad4_with_probs_det": {
                    "probs": 'det',
                    "method": "Savoye current state",
                    "weights": np.ones(3)/3,
                    "grad": 4,
                },
    "grad4_with_probs_rd": {
                    "probs": 'rd',
                    "method": "Savoye current state",
                    "weights": np.ones(3)/3,
                    "grad": 4,
                },
    "MinE_grad0": {
        "probs": None,
        "method": "Savoye current state",
        "weights": np.array([0, 1]),
        "grad": 0,
    },
     "MinRk_grad0": {
            "probs": None,
            "method": "Savoye current state",
            "weights": np.array([1, 0]),
            "grad": 0,
        },
    "grad10": {
        "probs": None,
        "method": "Savoye current state",
        "weights": np.array([1/2, 1/2]),
        "grad": 10,
    },
    "grad0": {
            "probs": None,
            "method": "Savoye current state",
            "weights": np.array([1/2, 1/2]),
            "grad": 0,
        },
    
}

if __name__ == "__main__":
    result_dir = os.path.join(
        "results", "simple_heuristics", RESULT_DIR_NAME
    )
    os.makedirs(result_dir, exist_ok=True)
    all_rows = []
    mean_rows = []

    for instance_number, rack_shape in enumerate(RACK_SHAPES, start=1):
        instance_dir = os.path.join(result_dir, f"Instance {instance_number}")
        prepare_output_dir(instance_dir)
        instance_rows = []

        for replication in range(1, NB_REPLICATIONS + 1):
            instance = Instance(
                rack_shape=rack_shape,
                nb_waves=NB_WAVES,
                k_waves=K_WAVES,
                nb_aisles=1,
                weight_range=(10, 32),
                seed=42 + instance_number + replication,
                buffer_limit=2,
                placement_strategy=INITIAL_STORAGE,
            )
            matrix = InstanceMatrix(instance)

            replication_dir = (
                os.path.join(instance_dir, f"Replication {replication}")
                if NB_REPLICATIONS > 1
                else instance_dir
            )
            if NB_REPLICATIONS > 1:
                prepare_output_dir(replication_dir)
            product_plots_dir = os.path.join(replication_dir, "product plots")
            weight_plots_dir = os.path.join(replication_dir, "weight plots")
            os.makedirs(product_plots_dir, exist_ok=True)
            os.makedirs(weight_plots_dir, exist_ok=True)

            _save_result_plots(
                matrix, product_plots_dir, weight_plots_dir, "initial"
            )

            # Use the same seed so every strategy sees the same storage order.
            randomstate = instance.seed
            savoye_result = HSLP(
                instance,
                slap_method="Savoye",
                seq_method=SEQ_METHOD,
                randomstate=randomstate,
            )
            savoye_metrics = _quality_metrics(instance, savoye_result)
            _save_result_plots(
                matrix, product_plots_dir, weight_plots_dir, "Savoye"
            )
            instance.reset()

            for config_name, kwargs in AMES_CONFIGS.items():
                ames_result = HSLP(
                    instance,
                    slap_method="AMES",
                    seq_method=SEQ_METHOD,
                    randomstate=randomstate,
                    **kwargs,
                )
                ames_metrics = _quality_metrics(instance, ames_result)
                _save_result_plots(
                    matrix,
                    product_plots_dir,
                    weight_plots_dir,
                    f"AMES_{config_name}",
                )
                instance_rows.append(
                    _comparison_row(
                        instance_number,
                        replication,
                        config_name,
                        kwargs,
                        ames_result,
                        savoye_result,
                        ames_metrics,
                        savoye_metrics,
                    )
                )
                all_rows.append(instance_rows[-1])
                instance.reset()

            print(
                f"Replication {replication} of instance "
                f"{instance_number} solved."
            )

        for config_name, kwargs in AMES_CONFIGS.items():
            config_rows = [
                row
                for row in instance_rows
                if row["AMES config"] == config_name
            ]
            mean_ames_result = {
                f"SP{stage}_energy": np.mean(
                    [row[f"SP{stage} energy"] for row in config_rows]
                )
                for stage in range(1, 4)
            }
            mean_ames_result["Execution time"] = np.mean(
                [row["Execution time"] for row in config_rows]
            )
            mean_savoye_result = {
                f"SP{stage}_energy": np.mean(
                    [row[f"Savoye SP{stage} energy"] for row in config_rows]
                )
                for stage in range(1, 4)
            }
            mean_ames_metrics = _mean_quality_metrics(config_rows)
            mean_savoye_metrics = _mean_quality_metrics(
                config_rows, prefix="Savoye "
            )
            mean_rows.append(
                _comparison_row(
                    instance_number,
                    None,
                    config_name,
                    kwargs,
                    mean_ames_result,
                    mean_savoye_result,
                    mean_ames_metrics,
                    mean_savoye_metrics,
                )
            )

        print(f"Instance {instance_number} solved.")

    pd.DataFrame(mean_rows).to_csv(
        os.path.join(result_dir, "mean_results.csv"), index=False
    )
    pd.DataFrame(all_rows).to_csv(
        os.path.join(result_dir, "all_results.csv"), index=False
    )
