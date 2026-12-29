"""Shared fixed-capacity instance definitions for experiment scripts."""

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Tuple


SIZE_POSITION_COUNTS = {
    "small": 400,
    "medium": 1600,
    "large": 3600,
}
ASPECT_FACTORS = (
    Fraction(1, 25),
    Fraction(1, 16),
    Fraction(4, 25),
    Fraction(1, 4),
    Fraction(16, 25),
    Fraction(1, 1),
    Fraction(25, 16),
    Fraction(4, 1),
    Fraction(25, 4),
    Fraction(16, 1),
)
BASE_SEED = 42
USABLE_POSITION_RATE = 0.92
STORAGE_RETRIEVAL_RATE_BY_SIZE = {
    "small": 0.10,
    "medium": 0.10,
    "large": 0.10,
}


@dataclass(frozen=True)
class InstanceSpec:
    """Immutable parameters shared by all experiment scripts."""

    instance_id: str
    size_class: str
    b: Fraction
    rack_shape: Tuple[int, int]
    nb_positions: int
    nb_storages: int
    nb_retrievals: int
    seed: int


def _rack_shape_from_factor(
    nb_positions: int,
    b: Fraction,
) -> Tuple[int, int]:
    height_squared = Fraction(nb_positions) * b
    if height_squared.denominator != 1:
        raise ValueError(
            f"Factor b={b} does not produce an integer rack height "
            f"for {nb_positions} positions."
        )
    height = math.isqrt(height_squared.numerator)
    if height * height != height_squared.numerator:
        raise ValueError(
            f"Factor b={b} does not produce an integer rack height "
            f"for {nb_positions} positions."
        )
    length = nb_positions // height
    if Fraction(height, length) != b:
        raise ValueError(
            f"Factor b={b} is incompatible with {nb_positions} positions."
        )
    return height, length


def generate_instance_specs() -> Tuple[InstanceSpec, ...]:
    """Generate ten rack shapes for each of the three fixed-size classes."""
    specs = []
    for size_index, (size_class, nb_positions) in enumerate(
        SIZE_POSITION_COUNTS.items()
    ):
        requests = int(
            STORAGE_RETRIEVAL_RATE_BY_SIZE[size_class]
            * USABLE_POSITION_RATE
            * nb_positions
        )
        for type_index, b in enumerate(ASPECT_FACTORS, start=1):
            rack_shape = _rack_shape_from_factor(nb_positions, b)
            height, length = rack_shape
            available_positions = 2 * height * (length - 1)
            if available_positions < 2 * requests:
                raise ValueError(
                    f"{size_class}_{type_index:02d} has too few usable "
                    "positions for its storage and retrieval requests."
                )
            specs.append(
                InstanceSpec(
                    instance_id=f"{size_class}_{type_index:02d}",
                    size_class=size_class,
                    b=b,
                    rack_shape=rack_shape,
                    nb_positions=nb_positions,
                    nb_storages=requests,
                    nb_retrievals=requests,
                    seed=BASE_SEED + 100 * size_index,
                )
            )
    return tuple(specs)
