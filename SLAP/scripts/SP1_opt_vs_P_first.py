"""Compare SP1's optimal solution with the P-first storage heuristic."""

from pathlib import Path

import pandas as pd

from pySlap.F.create_instances import Instance
from pySlap.F.simulation import Simul
from pySlap.SQ.SP1 import SP1


RACK_SHAPES = ((27, 128), (27, 116), (23, 88))
NB_REPLICATIONS = 10
STORAGE_RATE = 0.015


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "results" / "csv"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    methods = {"Optimal": "Optimal", "P-first": "P_first"}

    for instance_number, rack_shape in enumerate(RACK_SHAPES, start=1):
        nb_locations = (rack_shape[0] * rack_shape[1] - rack_shape[0]) * 0.92
        nb_storages = int(STORAGE_RATE * nb_locations)
        energy_totals = {name: 0.0 for name in methods}
        time_totals = {name: 0.0 for name in methods}
        execution_time_totals = {name: 0.0 for name in methods}

        for replication in range(NB_REPLICATIONS):
            instance = Instance(
                rack_shape=rack_shape,
                nb_waves=1,
                k_waves=0,
                nb_aisles=1,
                fill_rate=0.92,
                weight_range=(10, 32),
                seed=42 + instance_number - 1 + replication,
                buffer_limit=100,
                totes_in_waves=nb_storages,
            )
            storage_totes = instance.totes_waves[0]
            solver = SP1(instance, storage_totes)

            for result_name, method in methods.items():
                Simul.reset_pickup_drop_times(storage_totes)
                solution = solver.solve(method=method)
                energy, total_time = Simul(
                    solution, instance.distances
                ).process()

                energy_totals[result_name] += energy
                time_totals[result_name] += total_time
                execution_time_totals[result_name] += solution.exec_time

            print(
                f"Instance {instance_number}/{len(RACK_SHAPES)}, "
                f"replication {replication + 1}/{NB_REPLICATIONS} complete."
            )

        optimal_energy_mean = energy_totals["Optimal"] / NB_REPLICATIONS
        for result_name in methods:
            mean_energy = energy_totals[result_name] / NB_REPLICATIONS
            energy_gap = (
                0.0
                if optimal_energy_mean == 0
                else (mean_energy - optimal_energy_mean) / optimal_energy_mean * 100
            )
            results.append(
                {
                    "Instance": instance_number,
                    "Rack shape": f"{rack_shape[0]}x{rack_shape[1]}",
                    "Storages": nb_storages,
                    "Method": result_name,
                    "Mean energy (kWh)": mean_energy,
                    "Mean total time (s)": time_totals[result_name] / NB_REPLICATIONS,
                    "Mean solver time (s)": (
                        execution_time_totals[result_name] / NB_REPLICATIONS
                    ),
                    "Energy gap vs optimal (%)": energy_gap,
                }
            )

        print(f"Instance {instance_number} complete.")

    output_file = output_dir / "SP1_opt_vs_P_first.csv"
    pd.DataFrame(results).to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
