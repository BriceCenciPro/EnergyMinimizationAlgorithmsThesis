"""Benchmark registered methods on the saved instance set."""

from collections.abc import Callable, Iterable, Mapping

import pandas as pd

from pySlap.F.create_instances import Instance, InstanceSet

RESULT_COLUMNS = (
    "Instance",
    "Method",
    "Makespan",
    "Energy consumption",
)

MethodRunner = Callable[[Instance], tuple[float, float]]

# Add method callbacks here. Each callback receives an Instance and returns
# (makespan, energy consumption).
METHODS: dict[str, MethodRunner] = {}


def run_benchmark(
    instance_set: InstanceSet,
    methods: Mapping[str, MethodRunner] | None = None,
    sizes: Iterable[str] | None = None,
    b_range: tuple[float, float] = (0.0, 1.0),
) -> pd.DataFrame:
    """Run each registered method on the selected instances and collect results."""
    methods_to_run = METHODS if methods is None else methods
    results = pd.DataFrame(columns=RESULT_COLUMNS)
    if not methods_to_run:
        return results

    sizes_to_run = instance_set.specs if sizes is None else sizes
    for size in sizes_to_run:
        selected_specs = instance_set.select_specs(size, b_range)
        instances = instance_set.iter_instances(size, b_range)

        for spec, instance in zip(selected_specs, instances):
            instance_name = f"{spec.size}_{spec.number:03d}"
            for method_name, method in methods_to_run.items():
                instance.reset()
                makespan, energy_consumption = method(instance)
                results.loc[len(results)] = {
                    "Instance": instance_name,
                    "Method": method_name,
                    "Makespan": makespan,
                    "Energy consumption": energy_consumption,
                }

    return results


def main() -> pd.DataFrame:
    """Load the saved instance set and run all callbacks registered in METHODS."""
    instance_set = InstanceSet.load()
    if not METHODS:
        print("No methods registered yet; the result DataFrame will be empty.")
    return run_benchmark(instance_set)


if __name__ == "__main__":
    results = main()
    print(results)