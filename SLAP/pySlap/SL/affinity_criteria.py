from __future__ import annotations

import csv
from itertools import combinations, permutations
from pathlib import Path
from typing import TYPE_CHECKING

from pySlap.F.objects import Position,Tote
from pySlap.F.global_functions import INTER_STEP, LOC_DIM, distance_positions
from pySlap.E.elevator import approximate_elevator_energy
from pySlap.E.shuttle import approximate_shuttle_energy
from pySlap.SQ.SP1 import SP1
import numpy as np


#precomputed energies 
#load all precomputed energies into a structure that allows easy access
#in functions 
class PrecomputedEnergies:
    """Load precomputed shuttle and elevator energies and look them up by position."""

    def __init__(
        self,
        elevator_csv: str | Path | None = None,
        shuttle_csv: str | Path | None = None,
    ) -> None:
        precomputed_dir = (
            Path(__file__).resolve().parents[1] / "E" / "precomputed"
        )
        self._elevator_path = Path(elevator_csv) if elevator_csv else (
            precomputed_dir / "elevator_energy_by_tier.csv"
        )
        self._shuttle_path = Path(shuttle_csv) if shuttle_csv else (
            precomputed_dir / "shuttle_energy_by_position.csv"
        )
        self._elevator_energies = self._load_elevator_energies(self._elevator_path)
        self._shuttle_energies = self._load_shuttle_energies(self._shuttle_path)
        if not self._elevator_energies:
            raise ValueError(
                f"The elevator energy table is empty: {self._elevator_path}"
            )
        tier_pitch_m = LOC_DIM[1] + INTER_STEP
        max_elevator_distance_m = max(
            abs(distance_m) for _, distance_m in self._elevator_energies
        )
        self.nb_tiers = round(max_elevator_distance_m / tier_pitch_m) + 1
        #keep the set of weight to have the unique weight occurence
        self._elevator_weights = sorted(
            {key[0] for key in self._elevator_energies}
        )
        self._shuttle_weights = sorted(
            {key[0] for key in self._shuttle_energies}
        )

    @staticmethod
    def _load_elevator_energies(path: Path) -> dict[tuple[float, float], float]:
        """Read elevator energies keyed by mass and signed travel distance."""
        with path.open(newline="", encoding="utf-8") as csv_file:
            return {
                (float(row["mass_kg"]), round(float(row["distance_m"]), 6)):
                    float(row["energy_j"])
                for row in csv.DictReader(csv_file)
            }

    @staticmethod
    def _load_shuttle_energies(path: Path) -> dict[tuple[float, float], float]:
        """Read shuttle energies keyed by mass and travel distance."""
        with path.open(newline="", encoding="utf-8") as csv_file:
            return {
                (float(row["mass_kg"]), round(float(row["distance_m"]), 6)):
                    float(row["energy_j"])
                for row in csv.DictReader(csv_file)
            }

    @staticmethod
    def _nearest_weight(weight: float, available_weights: list[float]) -> float:
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("weight must be a finite non-negative number.")
        if not available_weights:
            raise ValueError("The precomputed energy table contains no weights.")
        return min(available_weights, key=lambda candidate: abs(candidate - weight))

    def get_elevator_energy(
        self, x: Position, y: Position, weight: float
    ) -> float:
        """Return elevator energy in joules for the tier move from x to y."""
        selected_weight = self._nearest_weight(weight, self._elevator_weights)
        tier_pitch_m = LOC_DIM[1] + INTER_STEP
        signed_distance_m = round((y.tier - x.tier) * tier_pitch_m, 6)
        key = (selected_weight, signed_distance_m)
        try:
            return self._elevator_energies[key]
        except KeyError as error:
            raise ValueError(
                f"No precomputed elevator energy for tiers {x.tier} to {y.tier}."
            ) from error

    def get_shuttle_energy(
        self, x: Position, y: Position, weight: float
    ) -> float:
        """Return shuttle energy in joules for the horizontal move from x to y."""
        selected_weight = self._nearest_weight(weight, self._shuttle_weights)
        x_column = (x.loc - x.tier) // self.nb_tiers
        y_column = (y.loc - y.tier) // self.nb_tiers
        distance_m = round(
            abs(y_column - x_column) * (LOC_DIM[0] + INTER_STEP),
            6,
        )
        key = (selected_weight, distance_m)
        try:
            return self._shuttle_energies[key]
        except KeyError as error:
            raise ValueError(
                f"No precomputed shuttle energy for a {distance_m}-meter move."
            ) from error

    def get_energy(self, x: Position, y: Position, weight: float) -> float:
        """Return combined elevator and shuttle energy in joules."""
        return self.get_elevator_energy(x, y, weight) + self.get_shuttle_energy(
            x, y, weight
        )

if TYPE_CHECKING:
    from pySlap.F.create_instances import Position


def _rack_order(rack: str) -> int:
    """Return the requested ordering for a rack rack."""
    if rack == "left": return 0
    elif rack == "right": return 1
    else : 
        raise ValueError("rack must be a string variable either equals to left or right")
    

def _rank_key_order(
    position_key: tuple[int, str, int, int],
) -> tuple[int, int, int, int]:
    """Sort an ``(aisle, rack, tier, loc)`` rank key like a position."""
    aisle, rack, tier, loc = position_key
    return (_rack_order(rack), loc, aisle, tier)


def couple_value(rank: int, classe: str) -> float:
    """Return the affinity score for a product class and position rank.

    Args:
        rank: Position rank, from 1 to 4.
        classe: Product class, from A to D.

    Raises:
        ValueError: If the rank and product class are not a valid pair.

    Returns:
        The affinity score for this class and rank.
    """
    match (rank,classe):
        case (1,'A') | (2,'B') |(3,'C')|(4,'D'):
            return 1
        case (2,'A') | (1,'B') |(2,'C')|(3,'D'):
            return 0.75
        case (3,'A') | (3,'B') |(4,'C')|(2,'D'):
            return 0.5
        case (4,'A') | (4,'B') |(1,'C')|(1,'D'):
            return 0.25
        case _:
            raise ValueError(f"{rank} and {classe} are not a valid pair")
    
def class_criterion(
    classes: list[str], ranks: dict[tuple[int, str, int, int], int], grad: int = 0
) -> np.ndarray:
    """Return the class-affinity matrix.

    Args:
        classes: Product class for each tote.
        ranks: Mapping from ``(aisle, rack, tier, loc)`` to position rank.
            Columns are ordered by rack (left, then right) and ascending
            ``loc`` within each rack.
        grad: Number of linear decrements toward the next rank's score. A high value increases
        subdivision's precision.

    Returns:
        A two-dimensional array with shape ``(len(classes), len(ranks))``.

    Raises:
        ValueError: If ``grad`` is negative or a rank/class pair is invalid.
    """
    if not isinstance(grad, int) or grad < 0:
        raise ValueError("grad must be a non-negative integer")
    
    class_matrix = np.zeros((len(classes), len(ranks)))
    for i, classe in enumerate(classes):
        for pos_key,rank in ranks.items():
            #get all position indices of same rank as pos_key
            positions = [
                j for j, current_rank in enumerate(ranks.values())
                if current_rank == rank
            ]
            value = couple_value(rank, classe)#get base value of the couple rank -- classe
            #for tote i (of class classe), the base value for positions of same rank is value
            class_matrix[i, positions] = value

            #use grad to smooth out numeric leaps between base values
            if rank < 4 and grad > 0 and len(positions) > 1:
                next_value = couple_value(rank + 1, classe)
                steps = min(grad, len(positions) - 1)
                transition_start = len(positions) - steps - 1
                class_matrix[i,positions[transition_start:]] = np.linspace(
                    value,
                    next_value,
                    steps + 1,
                )
    return class_matrix
    

def prob_criterion(
    probs: np.ndarray, ranks: dict[tuple[int, str, int, int], int]
) -> np.ndarray:
    """Return the probability criterion matrix for each tote and position.

    Args:
        probs: Probability for each tote.
        ranks: Mapping from ``(aisle, rack, tier, loc)`` to position rank.
            Columns are ordered by rack rack (left, then right) and ascending
            ``loc`` within each rack.

    Returns:
        A two-dimensional array with shape ``(len(probs), len(ranks))``.
    """
    ordered_ranks = [
        ranks[position_key]
        for position_key in sorted(ranks, key=_rank_key_order)
    ]

    def formulap(p: float) -> float:
        """Normalize a probability using a logarithmic scale."""
        return np.log1p(1+2*p)/np.log1p(1+2)
    
    def formula123(p: float, score_min: float, score_max: float) -> float:
        """Map a probability to a score range using the normalized value.

        Args:
            p: Probability to map.
            score_min: Score at probability zero.
            score_max: Score at probability one.
        """
        return score_min + (score_max - score_min)*formulap(p)
    
    def formula4(p: float, score_min: float, score_max: float) -> float:
        """Map a probability to a score range in reverse order.

        Args:
            p: Probability to map.
            score_min: Score at probability one.
            score_max: Score at probability zero.
        """
        return score_min + (score_max - score_min)*(1-formulap(p))
    
    def interpolation(p: float, rk: int) -> float:
        """Return the probability score for one probability and rank."""
        match rk:
            case 1:
                return formula123(p,1,0)
            case 2:
                return formula123(p,0.70,0.10)
            case 3:
                 return formula123(p,0.50,0.30)
            case 4:
                 return formula4(p,0,1)
            case _:
                raise ValueError("Not a valid rank")
    
    return np.array(
        [[interpolation(p, rank) for rank in ordered_ranks] for p in probs]
    ).reshape((len(probs), len(ordered_ranks)))
     
    
def _E_lift_criterion(totes:list[Tote],positions:list[Position]):
    """Return cumulative elevator energy for each tote and candidate position.

    Totes are evaluated in batches of four. For each distinct assignment of
    available tiers to a batch, SP1's P-first route determines the drop order.
    The carried mass is reduced after each drop, and each cell is the mean
    cumulative energy observed for that tote at that tier.
    """
    energy_matrix = np.zeros((len(totes), len(positions)), dtype=float)
    if not totes or not positions:
        return energy_matrix

    tiers = sorted({position.tier for position in positions})
    precomputed = PrecomputedEnergies()
    if not tiers or tiers[0] < 1 or tiers[-1] > precomputed.nb_tiers:
        raise ValueError(
            f"Position tiers must be between 1 and {precomputed.nb_tiers}."
        )
    if len(tiers) < min(4, len(totes)):
        raise ValueError(
            "There must be at least one distinct candidate tier per tote in a batch."
        )

    tier_positions = {
        tier: Position(aisle=0, rack="left", tier=tier, loc=tier)
        for tier in set(tiers) | {1}
    }
    energy_sums = np.zeros((len(totes), precomputed.nb_tiers + 1), dtype=float)
    energy_counts = np.zeros_like(energy_sums)
    source_tiers = sorted(set(tiers) | {1})
    energy_tables: dict[float, np.ndarray] = {}

    for batch_start in range(0, len(totes), 4):
        batch = totes[batch_start:batch_start + 4]
        batch_size = len(batch)
        weights = [float(tote.weight) for tote in batch]
        batch_combinations = np.asarray(
            list(combinations(tiers, batch_size)),
            dtype=np.intp,
        )

        def energy_table(load_weight: float) -> np.ndarray:
            table = energy_tables.get(load_weight)
            if table is None:
                table = np.zeros(
                    (precomputed.nb_tiers + 1, precomputed.nb_tiers + 1),
                    dtype=float,
                )
                for source_tier in source_tiers:
                    for destination_tier in tiers:
                        table[source_tier, destination_tier] = (
                            precomputed.get_elevator_energy(
                                tier_positions[source_tier],
                                tier_positions[destination_tier],
                                load_weight,
                            )
                        )
                energy_tables[load_weight] = table
            return table

        # Cache the load-dependent matrices once for every possible remaining
        # tote subset in this batch.
        for dropped_count in range(batch_size):
            for dropped in combinations(range(batch_size), dropped_count):
                dropped_indices = set(dropped)
                load_weight = sum(
                    weight for index, weight in enumerate(weights)
                    if index not in dropped_indices
                )
                energy_table(load_weight)

        for tier_ranks in permutations(range(batch_size)):
            _, route = SP1._select_p_first_route(
                list(tier_ranks),
                SP1.P_FIRST_CONFIGS,
                SP1.P_FIRST_ROUTES,
            )
            assigned_tiers = batch_combinations[:, tier_ranks]
            previous_tiers = np.ones(len(batch_combinations), dtype=np.intp)
            cumulative_energy = np.zeros(len(batch_combinations), dtype=float)
            dropped_indices: set[int] = set()

            for tote_index in route:
                if tote_index >= batch_size:
                    continue
                load_weight = sum(
                    weight for index, weight in enumerate(weights)
                    if index not in dropped_indices
                )
                destination_tiers = assigned_tiers[:, tote_index]
                segment_energies = energy_table(load_weight)[
                    previous_tiers,
                    destination_tiers,
                ]
                cumulative_energy += segment_energies

                row = batch_start + tote_index
                energy_sums[row] += np.bincount(
                    destination_tiers,
                    weights=cumulative_energy,
                    minlength=precomputed.nb_tiers + 1,
                )
                energy_counts[row] += np.bincount(
                    destination_tiers,
                    minlength=precomputed.nb_tiers + 1,
                )
                previous_tiers = destination_tiers
                dropped_indices.add(tote_index)

    for row, tote in enumerate(totes):
        for column, position in enumerate(positions):
            count = energy_counts[row, position.tier]
            if count == 0:
                raise ValueError(
                    f"No P-first tier assignment evaluated tote {tote.id!r} "
                    f"at tier {position.tier}."
                )
            energy_matrix[row, column] = (
                energy_sums[row, position.tier] / count
            )
    return energy_matrix

def _E_shuttle_criterion(totes:list[Tote],positions:list[Position]):
    """Return shuttle energy in joules for every tote and storage position.

    Energies are read from the precomputed table. Since shuttle travel is
    horizontal, positions on the same rack column share an energy value across
    all tiers.
    """
    energy_matrix = np.zeros((len(totes), len(positions)), dtype=float)
    if not totes or not positions:
        return energy_matrix

    precomputed = PrecomputedEnergies()

    for row, tote in enumerate(totes):
        for column, position in enumerate(positions):
            buffer_position = Position(
                aisle=position.aisle,
                rack=position.rack,
                tier=position.tier,
                loc=position.tier,
            )
            energy_matrix[row, column] = precomputed.get_shuttle_energy(
                buffer_position,
                position,
                float(tote.weight),
            )
    return energy_matrix

def E_criterion(totes:list[Tote],positions:list[Position]):
    """Return normalized energy scores, with lower energies scoring higher."""
    
    #energy matrix for lift
    L_matrix = np.asarray(_E_lift_criterion(totes, positions), dtype=float)
    #energy matrix for shuttle
    S_matrix = np.asarray(_E_shuttle_criterion(totes, positions), dtype=float)
    
    if L_matrix.shape != S_matrix.shape:
        raise ValueError("Lift and shuttle energy matrices must have the same shape.")
    #global energy matrix
    energy_matrix = L_matrix + S_matrix
    if not np.all(np.isfinite(energy_matrix)):
        raise ValueError("The combined energy matrix must contain only finite values.")
    if energy_matrix.size == 0:
        return energy_matrix

    #normalize energy values between 0 and 1 (lowest energy value --> 1, biggest energy value --> 0)
    min_energy = np.min(energy_matrix)
    energy_range = np.max(energy_matrix) - min_energy
    if energy_range == 0:
        return np.ones_like(energy_matrix)

    return (np.max(energy_matrix) - energy_matrix) / energy_range