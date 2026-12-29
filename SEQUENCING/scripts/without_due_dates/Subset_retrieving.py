"""Compare the elevator energy and time for every order of four totes.

For every batch, the 24 permutations are summarized first. The boxplots then
show the average of those summaries over the 100 generated batches.
"""

from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mypackage.utils.create_instances import Instance, InstanceConfig
from mypackage.utils.global_functions import compute_energy_elevator_numba
from mypackage.utils.objects import Lift


NB_BATCHES = 100
NB_TOTES_PER_BATCH = 4
RACK_SHAPE = (5, 15)
OUTPUT_DIRECTORY = Path("results") / "plots"


def evaluate_order(totes, order, distances):
	"""Return elevator energy and time for one order of one batch."""
	lift = Lift(aisle_id=1000, side="left", position=-1)
	lift.retrieve([totes[index] for index in order], drop_to=-1)
	result = compute_energy_elevator_numba(lift.moves, distances, get_time=True)
	if result is None:
		raise RuntimeError("The elevator simulation returned no result.")
	return result


def collect_results(nb_batches=NB_BATCHES):
	"""Evaluate all 24 orders for each generated batch."""
	orders = list(permutations(range(NB_TOTES_PER_BATCH)))
	energies = np.empty((len(orders), nb_batches), dtype=float)
	times = np.empty_like(energies)

	for batch_number in range(nb_batches):
		instance = Instance(
			rack_shape=RACK_SHAPE,
			nb_storages=0,
			nb_retrievals=NB_TOTES_PER_BATCH,
			config=InstanceConfig(seed=42 + batch_number),
		)

		for order_number, order in enumerate(orders):
			energy, elapsed_time = evaluate_order(
				instance.R_totes,
				order,
				instance.distances,
			)
			energies[order_number, batch_number] = energy
			times[order_number, batch_number] = elapsed_time

		print(f"Lot {batch_number + 1}/{nb_batches} termine")

	return orders, energies, times


def average_statistics(values):
	"""Average batch statistics computed over the 24 permutations."""
	return {
		"min": float(np.mean(np.min(values, axis=0))),
		"q1": float(np.mean(np.percentile(values, 25, axis=0))),
		"median": float(np.mean(np.median(values, axis=0))),
		"q3": float(np.mean(np.percentile(values, 75, axis=0))),
		"max": float(np.mean(np.max(values, axis=0))),
		"mean": float(np.mean(np.mean(values, axis=0))),
		"std": float(np.mean(np.std(values, axis=0))),
	}


def print_statistics(statistics, unit):
	"""Print statistics averaged over all generated batches."""
	print(f"\nStatistiques ({unit})")
	print("min\tq1\tmediane\tq3\tmax\tmoyenne\tstd")
	print("\t".join(f"{statistics[key]:.6f}" for key in ("min", "q1", "median", "q3", "max", "mean", "std")))


def plot_boxplot(statistics, ylabel, title, output_path):
	"""Create one boxplot from the averaged batch statistics."""
	figure, axis = plt.subplots(figsize=(16, 8))
	axis.bxp([{
		"label": "100 lots",
		"whislo": statistics["min"],
		"q1": statistics["q1"],
		"med": statistics["median"],
		"q3": statistics["q3"],
		"whishi": statistics["max"],
		"mean": statistics["mean"],
		"fliers": [],
	}], showmeans=True, showfliers=False)
	value_min = statistics["min"]
	value_max = statistics["max"]
	value_range = value_max - value_min
	margin = max(value_range * 0.05, np.finfo(float).eps)
	axis.set_ylim(value_min - margin, value_max + margin)
	axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
	axis.set_xlabel("Statistiques moyennes sur les 100 lots")
	axis.set_ylabel(ylabel)
	axis.set_title(title)
	axis.grid(axis="y", linestyle="--", alpha=0.35)
	figure.tight_layout()
	figure.savefig(output_path, dpi=200)
	return figure


def main():
	orders, energies, times = collect_results()
	OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
	average_energies = average_statistics(energies)
	average_times = average_statistics(times)

	print_statistics(average_energies, "energie (kWh)")
	print_statistics(average_times, "temps (s)")

	plot_boxplot(
		average_energies,
		"Energie (kWh)",
		"Energie de recuperation des 4 totes selon l'ordre",
		OUTPUT_DIRECTORY / "elevator_energy_4_totes_boxplot.png",
	)
	plot_boxplot(
		average_times,
		"Temps (s)",
		"Temps de recuperation des 4 totes selon l'ordre",
		OUTPUT_DIRECTORY / "elevator_time_4_totes_boxplot.png",
	)
	plt.show()


if __name__ == "__main__":
	main()
