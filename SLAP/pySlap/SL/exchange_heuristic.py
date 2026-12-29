"""Constraint-aware initial placement for the exchange heuristic."""

from bisect import bisect_left
from collections import defaultdict
from copy import copy
from itertools import product
from math import isfinite
from typing import TYPE_CHECKING

from pySlap.F.global_functions import _class_dispersion, _tote_dispersion
from pySlap.F.objects import Position, Tote

if TYPE_CHECKING:
    from pySlap.F.create_instances import Instance


def _validate_interval(
    interval: tuple[float, float],
    name: str,
) -> tuple[float, float]:
    if not isinstance(interval, tuple) or len(interval) != 2:
        raise ValueError(f"{name} doit être un tuple (minimum, maximum).")
    try:
        minimum, maximum = map(float, interval)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} doit contenir deux nombres.") from error
    if (
        not isfinite(minimum)
        or not isfinite(maximum)
        or not 0 <= minimum <= maximum <= 1
    ):
        raise ValueError(f"{name} doit être un intervalle valide dans [0, 1].")
    return minimum, maximum


def _balance_score(tier_counts: dict[int, int]) -> float | None:
    tier_count = len(tier_counts)
    product_count = sum(tier_counts.values())
    if product_count == 0:
        return None
    if tier_count <= 1:
        return 1.0

    mean_count = product_count / tier_count
    observed_dispersion = sum(
        (count - mean_count) ** 2 for count in tier_counts.values()
    )
    quotient, remainder = divmod(product_count, tier_count)
    minimum_dispersion = sum(
        (count - mean_count) ** 2
        for count in (
            [quotient + 1] * remainder
            + [quotient] * (tier_count - remainder)
        )
    )
    maximum_dispersion = (
        (product_count - mean_count) ** 2
        + (tier_count - 1) * mean_count**2
    )
    if maximum_dispersion == minimum_dispersion:
        return 1.0
    return max(
        0.0,
        min(
            1.0,
            (maximum_dispersion - observed_dispersion)
            / (maximum_dispersion - minimum_dispersion),
        ),
    )


def _tote_score(tier_counts: dict[int, int]) -> float:
    tier_count = len(tier_counts)
    tote_count = sum(tier_counts.values())
    if tier_count <= 1 or tote_count == 0:
        return 0.0
    diversity = 1.0 - sum(
        (count / tote_count) ** 2 for count in tier_counts.values()
    )
    maximum_diversity = 1.0 - 1.0 / tier_count
    return max(0.0, min(1.0, diversity / maximum_diversity))


def _interval_cost(
    value: float | None,
    interval: tuple[float, float],
) -> tuple[float, float]:
    if value is None:
        return 0.0, 0.0
    minimum, maximum = interval
    violation = max(minimum - value, 0.0, value - maximum)
    midpoint = (minimum + maximum) / 2
    return violation**2, (value - midpoint) ** 2


def _candidate_quality(
    class_counts: dict[str, dict[int, int]],
    tote_counts: dict[int, int],
    product_class: str | None,
    tier: int,
    class_interval: tuple[float, float],
    tote_interval: tuple[float, float],
) -> tuple[float, float]:
    violation_cost = 0.0
    midpoint_cost = 0.0

    for current_class, counts in class_counts.items():
        projected = counts.copy()
        if current_class == product_class:
            projected[tier] += 1
        violation, midpoint = _interval_cost(
            _balance_score(projected),
            class_interval,
        )
        violation_cost += violation
        midpoint_cost += midpoint

    projected_totes = tote_counts.copy()
    projected_totes[tier] += 1
    violation, midpoint = _interval_cost(
        _tote_score(projected_totes),
        tote_interval,
    )
    return violation_cost + violation, midpoint_cost + midpoint


def _candidate_instance(
    instance: "Instance",
    totes: list[Tote],
    chosen_locs: dict[Tote, tuple[int, str, int, int]],
) -> "Instance":
    selected_products = {tote.product for tote in totes}
    positions = instance.etat._positions.copy()

    for key, position in positions.items():
        if position.product in selected_products:
            cleared_position = copy(position)
            cleared_position.product = None
            positions[key] = cleared_position

    updated_totes = {}
    for tote, (aisle, rack, tier, loc) in chosen_locs.items():
        position_key = (aisle, rack, loc)
        if position_key not in positions:
            raise ValueError(
                f"La position {(aisle, rack, tier, loc)} n'existe pas."
            )
        if positions[position_key].product is not None:
            raise ValueError(
                f"La position {(aisle, rack, tier, loc)} n'est pas libre."
            )
        assigned_position = copy(positions[position_key])
        assigned_position.product = tote.product
        positions[position_key] = assigned_position

        updated_tote = copy(tote)
        updated_tote.current_loc = Position(
            aisle=aisle,
            rack=rack,
            tier=tier,
            loc=loc,
        )
        updated_totes[tote.product] = updated_tote

    candidate = copy(instance)
    candidate.etat = copy(instance.etat)
    candidate.etat._positions = positions
    candidate.totes = [
        updated_totes.get(tote.product, tote)
        for tote in instance.totes
    ]
    instance_products = {tote.product for tote in instance.totes}
    candidate.totes.extend(
        updated_totes[tote.product]
        for tote in totes
        if tote.product not in instance_products
    )
    return candidate


def _correlations_are_valid(
    instance: "Instance",
    correlated_products: list[tuple[str, str]],
) -> bool:
    product_tiers: dict[str, set[int]] = defaultdict(set)
    for position in instance.etat._positions.values():
        if position.product is not None:
            product_tiers[position.product].add(position.tier)
    for tote in instance.totes:
        if tote.product is not None:
            product_tiers[tote.product].add(tote.current_loc.tier)

    return all(
        not (product_tiers[first] & product_tiers[second])
        for first, second in correlated_products
    )


def _constraints_are_satisfied(
    instance: "Instance",
    class_interval: tuple[float, float],
    tote_interval: tuple[float, float],
    correlated_products: list[tuple[str, str]],
) -> bool:
    class_scores = _class_dispersion(instance)
    for class_result in class_scores.values():
        if not isinstance(class_result, dict):
            raise TypeError("Le résultat de _class_dispersion est invalide.")
        score = class_result.get("balance_score")
        if score is not None and not class_interval[0] <= score <= class_interval[1]:
            return False

    tote_score = _tote_dispersion(instance)
    if not tote_interval[0] <= tote_score <= tote_interval[1]:
        return False
    return _correlations_are_valid(instance, correlated_products)


def _location_depth(location: tuple[int, str, int, int], nb_tiers: int) -> int:
    _, _, tier, loc = location
    return (loc - tier) // nb_tiers


def _assignment_objective(
    totes: list[Tote],
    chosen_locs: dict[Tote, tuple[int, str, int, int]],
    return_probabilities: dict[Tote, float],
    nb_tiers: int,
) -> tuple[float, float, float]:
    """Return weighted tier, weighted buffer-distance, then probability costs."""
    weighted_tier = 0.0
    weighted_depth = 0.0
    probability_depth = 0.0
    for tote in totes:
        location = chosen_locs[tote]
        depth = _location_depth(location, nb_tiers)
        weighted_tier += tote.weight * location[2]
        weighted_depth += tote.weight * depth
        probability_depth += return_probabilities[tote] * depth
    return weighted_tier, weighted_depth, probability_depth


def _objective_after_updates(
    objective: tuple[float, float, float],
    current_assignment: dict[Tote, tuple[int, str, int, int]],
    updates: dict[Tote, tuple[int, str, int, int]],
    return_probabilities: dict[Tote, float],
    nb_tiers: int,
) -> tuple[float, float, float]:
    updated_objective = list(objective)
    for tote, new_location in updates.items():
        old_location = current_assignment[tote]
        old_depth = _location_depth(old_location, nb_tiers)
        new_depth = _location_depth(new_location, nb_tiers)
        updated_objective[0] += tote.weight * (
            new_location[2] - old_location[2]
        )
        updated_objective[1] += tote.weight * (new_depth - old_depth)
        updated_objective[2] += return_probabilities[tote] * (
            new_depth - old_depth
        )
    return tuple(updated_objective)


def _assignment_with_updates(
    chosen_locs: dict[Tote, tuple[int, str, int, int]],
    updates: dict[Tote, tuple[int, str, int, int]],
) -> dict[Tote, tuple[int, str, int, int]]:
    updated = chosen_locs.copy()
    updated.update(updates)
    return updated


def _free_locations(
    instance: "Instance",
    totes: list[Tote],
    chosen_locs: dict[Tote, tuple[int, str, int, int]],
) -> list[tuple[int, str, int, int]]:
    selected_products = {tote.product for tote in totes}
    assigned_locations = set(chosen_locs.values())
    return sorted(
        (
            (position.aisle, position.rack, position.tier, position.loc)
            for position in instance.etat._positions.values()
            if not position.is_buffer
            and position.product in (None, *selected_products)
            and (
                position.aisle,
                position.rack,
                position.tier,
                position.loc,
            )
            not in assigned_locations
        ),
        key=lambda location: (
            location[2],
            _location_depth(location, instance.nb_tiers),
            location[0],
            location[1],
            location[3],
        ),
    )


def _improve_assignment(
    instance: "Instance",
    totes: list[Tote],
    chosen_locs: dict[Tote, tuple[int, str, int, int]],
    correlated_products: list[tuple[str, str]],
    class_interval: tuple[float, float],
    tote_interval: tuple[float, float],
    return_probabilities: dict[Tote, float],
) -> dict[Tote, tuple[int, str, int, int]]:
    """Apply improving admissible moves until the assignment is locally optimal."""
    assignment = chosen_locs.copy()
    objective = _assignment_objective(
        totes,
        assignment,
        return_probabilities,
        instance.nb_tiers,
    )

    def try_move(
        updates: dict[Tote, tuple[int, str, int, int]],
    ) -> bool:
        nonlocal assignment, objective
        candidate_objective = _objective_after_updates(
            objective,
            assignment,
            updates,
            return_probabilities,
            instance.nb_tiers,
        )
        if candidate_objective >= objective:
            return False
        candidate_assignment = _assignment_with_updates(assignment, updates)
        candidate = _candidate_instance(instance, totes, candidate_assignment)
        if not _constraints_are_satisfied(
            candidate,
            class_interval,
            tote_interval,
            correlated_products,
        ):
            return False
        assignment = candidate_assignment
        objective = candidate_objective
        return True

    classes = {
        tote: instance.products_to_classes.get(tote.product)
        for tote in totes
    }

    while True:
        improved = False

        # Move 1: swap two totes of the same class.
        for first_index, first in enumerate(totes):
            first_class = classes[first]
            if first_class is None:
                continue
            for second in totes[first_index + 1 :]:
                if classes[second] != first_class:
                    continue
                first_location = assignment[first]
                second_location = assignment[second]
                if first_location == second_location:
                    continue
                if try_move(
                    {
                        first: second_location,
                        second: first_location,
                    }
                ):
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # Move 2: move one tote to a currently unused, non-buffer location.
        free_locations = _free_locations(instance, totes, assignment)
        for tote in totes:
            for location in free_locations:
                if try_move({tote: location}):
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # Move 3: cross-swap two classes in two tiers, preserving class counts
        # in both tiers.
        totes_by_class_and_tier: dict[
            tuple[str, int], list[Tote]
        ] = defaultdict(list)
        for tote in totes:
            product_class = classes[tote]
            if product_class is not None:
                totes_by_class_and_tier[
                    (product_class, assignment[tote][2])
                ].append(tote)

        class_names = sorted(
            {
                product_class
                for product_class in classes.values()
                if product_class is not None
            }
        )
        tiers = list(instance.tiers)
        for first_class_index, first_class in enumerate(class_names):
            for second_class in class_names[first_class_index + 1 :]:
                for first_tier_index, first_tier in enumerate(tiers):
                    for second_tier in tiers[first_tier_index + 1 :]:
                        first_class_first_tier = totes_by_class_and_tier[
                            (first_class, first_tier)
                        ]
                        first_class_second_tier = totes_by_class_and_tier[
                            (first_class, second_tier)
                        ]
                        second_class_first_tier = totes_by_class_and_tier[
                            (second_class, first_tier)
                        ]
                        second_class_second_tier = totes_by_class_and_tier[
                            (second_class, second_tier)
                        ]
                        if not all(
                            (
                                first_class_first_tier,
                                first_class_second_tier,
                                second_class_first_tier,
                                second_class_second_tier,
                            )
                        ):
                            continue

                        first_tier_pairs = [
                            (first_tote, second_tote)
                            for first_tote, second_tote in product(
                                first_class_first_tier,
                                second_class_first_tier,
                            )
                        ]
                        second_tier_pairs = [
                            (
                                first_tote,
                                second_tote,
                                first_tote.weight + second_tote.weight,
                            )
                            for first_tote, second_tote in product(
                                first_class_second_tier,
                                second_class_second_tier,
                            )
                        ]
                        second_tier_pairs.sort(key=lambda pair: pair[2])
                        second_tier_weights = [
                            pair[2] for pair in second_tier_pairs
                        ]

                        for first_first, second_first in first_tier_pairs:
                            first_tier_weight = (
                                first_first.weight + second_first.weight
                            )
                            first_candidate = bisect_left(
                                second_tier_weights,
                                first_tier_weight,
                            )
                            for pair_index in range(
                                first_candidate,
                                len(second_tier_pairs),
                            ):
                                first_second, second_second, _ = (
                                    second_tier_pairs[pair_index]
                                )
                                updates = {
                                    first_first: assignment[second_second],
                                    second_second: assignment[first_first],
                                    second_first: assignment[first_second],
                                    first_second: assignment[second_first],
                                }
                                if try_move(updates):
                                    improved = True
                                    break
                            if improved:
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            return assignment


def exchange_heuristic(
    instance: "Instance",
    totes: list[Tote],
    class_dispersion_interval: tuple[float, float],
    tote_dispersion_interval: tuple[float, float],
    correlated_products: list[tuple[str, str]],
    return_probabilities: list[float] | None = None,
) -> dict[Tote, tuple[int, str, int, int]]:
    """Build and improve a constraint-feasible storage assignment.

    After greedy initialization, the heuristic repeatedly applies improving
    admissible same-class swaps, single-tote relocations, or balanced
    cross-class exchanges. It stops at a local optimum for the lexicographic
    objective: weighted tier first, weighted distance from the buffer second,
    and return-probability-weighted distance last. Return probabilities follow
    the order of ``totes``.

    Returns:
        A mapping from each tote to its ``(aisle, rack, tier, loc)`` destination.

    Raises:
        ValueError: If the input is invalid, no placement is available, or the
            constructed assignment does not satisfy all constraints or
            probabilities are invalid.
    """
    class_interval = _validate_interval(
        class_dispersion_interval,
        "class_dispersion_interval",
    )
    tote_interval = _validate_interval(
        tote_dispersion_interval,
        "tote_dispersion_interval",
    )

    normalized_correlations = []
    for pair in correlated_products:
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or not all(isinstance(product, str) and product for product in pair)
            or pair[0] == pair[1]
        ):
            raise ValueError(
                "Chaque corrélation doit être un tuple de deux produits distincts."
            )
        normalized_correlations.append(pair)

    if len({id(tote) for tote in totes}) != len(totes):
        raise ValueError("La liste des bacs contient un même objet plusieurs fois.")
    if len(set(totes)) != len(totes):
        raise ValueError(
            "La liste contient des bacs qui ne peuvent pas être distingués."
        )
    products = [tote.product for tote in totes]
    if any(not isinstance(product, str) or not product for product in products):
        raise ValueError("Chaque bac à stocker doit avoir un produit valide.")
    if len(set(products)) != len(products):
        raise ValueError("Chaque bac à stocker doit avoir un produit distinct.")
    if return_probabilities is None:
        return_probabilities = [0.0] * len(totes)
    if len(return_probabilities) != len(totes):
        raise ValueError(
            "return_probabilities doit contenir une probabilité par bac."
        )
    try:
        probabilities = [float(probability) for probability in return_probabilities]
    except (TypeError, ValueError) as error:
        raise ValueError("Les probabilités doivent être des nombres.") from error
    if any(
        not isfinite(probability) or not 0 <= probability <= 1
        for probability in probabilities
    ):
        raise ValueError("Les probabilités doivent être comprises entre 0 et 1.")
    probabilities_by_tote = dict(zip(totes, probabilities))

    tiers = list(instance.tiers)
    if not tiers:
        raise ValueError("L'instance doit contenir au moins un étage.")
    tier_set = set(tiers)
    selected_products = set(products)

    open_positions = [
        position
        for position in instance.etat._positions.values()
        if not position.is_buffer
        and (
            position.product is None
            or position.product in selected_products
        )
    ]
    positions_by_tier: dict[int, list[Position]] = {
        tier: [] for tier in tiers
    }
    for position in open_positions:
        positions_by_tier[position.tier].append(position)
    for positions in positions_by_tier.values():
        positions.sort(
            key=lambda position: (
                position.aisle,
                0 if position.rack == "left" else 1,
                position.loc,
            )
        )

    available_counts = {
        tier: len(positions) for tier, positions in positions_by_tier.items()
    }
    if sum(available_counts.values()) < len(totes):
        raise ValueError(
            "Le nombre de positions libres est insuffisant pour les bacs à stocker."
        )

    class_details = _class_dispersion(instance)
    class_counts: dict[str, dict[int, int]] = {}
    for product_class, details in class_details.items():
        if not isinstance(details, dict):
            raise TypeError("Le résultat de _class_dispersion est invalide.")
        raw_counts = details.get("products_per_tier")
        if not isinstance(raw_counts, dict):
            raise TypeError("Les effectifs par étage des classes sont invalides.")
        class_counts[product_class] = {
            tier: int(raw_counts.get(tier, 0))
            for tier in tiers
        }

    selected_products_in_positions = set()
    for position in instance.etat._positions.values():
        product = position.product
        if (
            product in selected_products
            and product is not None
            and not position.is_buffer
        ):
            if product in selected_products_in_positions:
                raise ValueError(
                    f"Le produit {product!r} apparaît sur plusieurs positions."
                )
            selected_products_in_positions.add(product)
            product_class = instance.products_to_classes.get(product)
            if product_class in class_counts:
                class_counts[product_class][position.tier] -= 1

    tote_counts = {tier: 0 for tier in tiers}
    base_product_tiers: dict[str, set[int]] = defaultdict(set)
    for tote in instance.totes:
        if tote.product in selected_products:
            continue
        tier = tote.current_loc.tier
        if tier not in tier_set:
            raise ValueError(
                f"Le bac {tote.id!r} est associé à un étage inconnu : {tier!r}."
            )
        tote_counts[tier] += 1
        base_product_tiers[tote.product].add(tier)

    for position in instance.etat._positions.values():
        if (
            position.product is not None
            and position.product not in selected_products
        ):
            base_product_tiers[position.product].add(position.tier)

    partners: dict[str, set[str]] = defaultdict(set)
    for first, second in normalized_correlations:
        partners[first].add(second)
        partners[second].add(first)
        if base_product_tiers[first] & base_product_tiers[second]:
            raise ValueError(
                f"Les produits corrélés {first!r} et {second!r} sont déjà "
                "sur le même étage."
            )

    original_order = {id(tote): index for index, tote in enumerate(totes)}
    tote_order = sorted(
        totes,
        key=lambda tote: (
            -len(partners[tote.product]),
            original_order[id(tote)],
        ),
    )
    remaining_counts = available_counts.copy()
    assigned_product_tiers: dict[str, set[int]] = defaultdict(set)
    assigned_tiers: dict[int, int] = {}

    for tote in tote_order:
        product_class = instance.products_to_classes.get(tote.product)
        best_tier = None
        best_quality = None
        for tier in tiers:
            if remaining_counts[tier] == 0:
                continue
            if any(
                tier in (
                    base_product_tiers[partner]
                    | assigned_product_tiers[partner]
                )
                for partner in partners[tote.product]
            ):
                continue

            quality = _candidate_quality(
                class_counts,
                tote_counts,
                product_class,
                tier,
                class_interval,
                tote_interval,
            )
            selection_key = (*quality, tier)
            if best_quality is None or selection_key < best_quality:
                best_tier = tier
                best_quality = selection_key

        if best_tier is None:
            raise ValueError(
                f"Aucun étage disponible ne respecte les corrélations du "
                f"produit {tote.product!r}."
            )

        assigned_tiers[id(tote)] = best_tier
        remaining_counts[best_tier] -= 1
        tote_counts[best_tier] += 1
        assigned_product_tiers[tote.product].add(best_tier)
        if product_class is not None and product_class in class_counts:
            class_counts[product_class][best_tier] += 1

    chosen_locs = {}
    for tote in totes:
        tier = assigned_tiers[id(tote)]
        position = positions_by_tier[tier].pop(0)
        chosen_locs[tote] = (
            position.aisle,
            position.rack,
            position.tier,
            position.loc,
        )

    candidate = _candidate_instance(instance, totes, chosen_locs)
    if not _constraints_are_satisfied(
        candidate,
        class_interval,
        tote_interval,
        normalized_correlations,
    ):
        raise ValueError(
            "L'affectation initiale gloutonne ne satisfait pas tous les "
            "intervalles de dispersion et corrélations demandés."
        )
    return _improve_assignment(
        instance,
        totes,
        chosen_locs,
        normalized_correlations,
        class_interval,
        tote_interval,
        probabilities_by_tote,
    )
