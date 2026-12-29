"""Compare initial tote storage using access time and the Savoye criterion."""

import copy
from pathlib import Path

from pySlap.F.create_instances import Instance, InstanceMatrix


INSTANCE_SHAPES = ((10, 10), (10, 15), (15, 20))#((27, 128), (27, 116), (23, 88))
CLASS_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3}


def place_by_access_time(instance: Instance) -> None:
    """Place class A totes in the closest (time) locations, followed by B, C, and D."""
    time_matrix = InstanceMatrix.compute_time_matrix(instance)
    positions = sorted(
        (position for position in instance.etat._positions.values() if not position.is_buffer),
        key=lambda position: (
            time_matrix[
                position.tier - 1,
                (position.loc - position.tier) // instance.nb_rows,
            ],
            position.aisle,
            position.rack,
            position.tier,
            position.loc,
        ),
    )
    totes = sorted(
        instance.totes,
        key=lambda tote: CLASS_ORDER[instance.classes_to_products[tote.product]],
    )
    if len(positions) < len(totes):
        raise ValueError(
            f"Not enough non-buffer locations for {len(totes)} totes "
            f"({len(positions)} locations available)."
        )

    for position in instance.etat._positions.values():
        if position.product is not None:
            instance.etat.liberer(position.aisle, position.rack, position.loc)

    for tote, position in zip(totes, positions):
        instance.etat.occuper(
            position.aisle,
            position.rack,
            position.loc,
            tote.product,
        )
        tote.initial_loc = copy.deepcopy(position)
        tote.current_loc = copy.deepcopy(position)
        tote.destination_loc = copy.deepcopy(position)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "results" / "time_vs_savoye"
    output_dir.mkdir(parents=True, exist_ok=True)

    for instance_number, rack_shape in enumerate(INSTANCE_SHAPES, start=1):
        savoye_instance = Instance(
            rack_shape=rack_shape,
            nb_waves=5,
            k_waves=1,
            nb_aisles=1,
            fill_rate=0.92,
            weight_range=(10, 32),
            buffer_limit=2,
            seed=41 + instance_number,
            placement_strategy="savoye",
        )
        time_instance = copy.deepcopy(savoye_instance)
        place_by_access_time(time_instance)

        for strategy, instance in (
            ("time", time_instance),
            ("savoye", savoye_instance),
        ):
            filename = f"instance_{instance_number}_{strategy}.png"
            InstanceMatrix(instance).plot_product_matrices(
                aisle=1,
                save_dir=str(output_dir),
                file=filename,
            )
            print(
                f"Instance {instance_number} ({rack_shape[0]}x{rack_shape[1]}), "
                f"{strategy}: {len(instance.totes)} bacs -> {output_dir / filename}"
            )


if __name__ == "__main__":
    main()
