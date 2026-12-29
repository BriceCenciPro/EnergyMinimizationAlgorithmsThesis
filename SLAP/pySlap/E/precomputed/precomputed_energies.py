"""Precompute elevator energy for payloads and vertical tier-to-tier moves.

Run from the project root with:
    python pySlap\\E\\precomputed\\precomputed_energies.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(project_root))

from pySlap.E.elevator import ElevatorFast
from pySlap.E.shuttle import NavetteSegment
from pySlap.F.global_functions import INTER_STEP, LOC_DIM


MIN_MASS_KG = 40
MAX_MASS_KG = 128
MASS_STEP_KG = 1
MIN_TIER = 1
MAX_TIER = 30
OUTPUT_PATH = Path(__file__).with_name("elevator_energy_by_tier.csv")
MIN_SHUTTLE_MASS_KG = 0
MAX_SHUTTLE_MASS_KG = 32
SHUTTLE_MASS_STEP_KG = 1
MIN_SHUTTLE_POSITION = 1
MAX_SHUTTLE_POSITION = 150
SHUTTLE_OUTPUT_PATH = Path(__file__).with_name("shuttle_energy_by_position.csv")


def write_precomputed_energies(output_path: Path = OUTPUT_PATH) -> int:
    """Write energy in joules and kWh for each mass and signed tier distance.

    Elevator moves are sampled from tier 1 upward and from ``MAX_TIER``
    downward. The signed distance distinguishes ascent from descent, while
    avoiding repeated calculations for equivalent tier-to-tier moves.
    """
    masses_kg = list(range(MIN_MASS_KG, MAX_MASS_KG + 1, MASS_STEP_KG))
    if masses_kg[-1] != MAX_MASS_KG:
        masses_kg.append(MAX_MASS_KG)

    elevator_moves = [
        (MIN_TIER, destination_tier)
        for destination_tier in range(MIN_TIER, MAX_TIER + 1)
    ] + [
        (MAX_TIER, destination_tier)
        for destination_tier in range(MIN_TIER, MAX_TIER)
    ]
    tier_pitch_m = LOC_DIM[1] + INTER_STEP
    signed_distances_m = np.asarray(
        [
            (destination_tier - source_tier) * tier_pitch_m
            for source_tier, destination_tier in elevator_moves
        ],
        dtype=float,
    )
    commands_m = np.concatenate(([0.0], np.cumsum(signed_distances_m)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "mass_kg",
                "distance_m",
                "energy_j",
                "energy_kwh",
            ]
        )

        for mass_kg in masses_kg:
            elevator = ElevatorFast(
                commands_m,
                np.full(len(elevator_moves), mass_kg, dtype=float),
            )
            energy_j, *_ = elevator.compute_energy_segments()

            for signed_distance_m, energy in zip(signed_distances_m, energy_j):
                writer.writerow(
                    [
                        mass_kg,
                        f"{signed_distance_m:.6f}",
                        f"{energy:.6f}",
                        f"{energy * ElevatorFast.Joule_kWh:.12f}",
                    ]
                )

    return len(masses_kg) * len(elevator_moves)


def write_shuttle_energies(
    output_path: Path = SHUTTLE_OUTPUT_PATH,
) -> int:
    """Write translation energy for each payload and travel distance."""
    masses_kg = np.arange(
        MIN_SHUTTLE_MASS_KG,
        MAX_SHUTTLE_MASS_KG + SHUTTLE_MASS_STEP_KG,
        SHUTTLE_MASS_STEP_KG,
        dtype=float,
    )
    destinations = np.arange(
        MIN_SHUTTLE_POSITION,
        MAX_SHUTTLE_POSITION + 1,
        dtype=int,
    )
    position_pitch_m = LOC_DIM[0] + INTER_STEP
    distances_m = (destinations - 1) * position_pitch_m

    # Each simulator segment is an independent move from position 1 to one
    # destination; cumulative coordinates encode those segment distances.
    segment_distances = np.tile(distances_m, len(masses_kg))
    payloads_kg = np.repeat(masses_kg, len(destinations))
    positions_m = np.concatenate(([0.0], np.cumsum(segment_distances)))
    pose_data = np.column_stack(
        (
            positions_m,
            np.zeros(positions_m.size),
            np.zeros(positions_m.size),
            np.zeros(positions_m.size),
        )
    )
    result = NavetteSegment(pose_data, payloads_kg).compute_energy_segments(
        verbose=False
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "mass_kg",
                "distance_m",
                "energy_j",
                "energy_kwh",
            ]
        )

        for mass_kg, distance_m, energy_j in zip(
            payloads_kg,
            segment_distances,
            result.E_tr_seg,
        ):
            writer.writerow(
                [
                    f"{mass_kg:.0f}",
                    f"{distance_m:.6f}",
                    f"{energy_j:.6f}",
                    f"{energy_j * NavetteSegment.Joule_kWh:.12f}",
                ]
            )

    return int(payloads_kg.size)


if __name__ == "__main__":
    elevator_row_count = write_precomputed_energies()
    shuttle_row_count = write_shuttle_energies()
    print(f"{elevator_row_count} elevator energy values written to {OUTPUT_PATH}")
    print(
        f"{shuttle_row_count} shuttle energy values written to "
        f"{SHUTTLE_OUTPUT_PATH}"
    )