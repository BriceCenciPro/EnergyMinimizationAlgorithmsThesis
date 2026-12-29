from itertools import cycle
import os
import copy
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import random
import pickle
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from .objects import Tote, Position,StatutPosition
from .global_functions import (
    all_distances,
    compute_coordinates,
    compute_energy_elevator,
    compute_energy_shuttle,
)
from typing import Iterator, Tuple, Optional

SP1_BATCH_SIZE = 4
MAX_STORAGE_TOTES_PER_TIER_BATCH = 2
INSTANCE_POSITION_COUNTS = {
    "very_small": 400,
    "small": 900,
    "medium": 1600,
    "large": 2500,
    "very_large": 4000,
}
INSTANCES_PER_SIZE = 50
INSTANCE_SET_AISLES = 3
DEFAULT_INSTANCE_CATALOG_PATH = Path(__file__).with_name(
    "instance_catalog.pkl"
)


@dataclass(frozen=True)
class InstanceSpec:
    """Lightweight, reproducible description of an instance to build on demand."""

    size: str
    number: int
    rack_shape: tuple[int, int]
    nb_positions: int
    b_factor: float
    seed: int


def _rack_shapes_for_position_count(
    nb_positions: int,
) -> list[tuple[int, int]]:
    """Return all ``(tiers, columns)`` shapes with b=tiers/columns in (0, 1]."""
    shapes = []
    for nb_cols in range(2, nb_positions + 1):
        if nb_positions % nb_cols == 0:
            nb_tiers = nb_positions // nb_cols
            if nb_tiers <= nb_cols:
                shapes.append((nb_tiers, nb_cols))
    return shapes


class InstanceSet:
    """Persist and lazily build a reusable collection of warehouse instances.

    Example:
        instance_set = InstanceSet.load()
        for instance in instance_set.iter_instances("small", (0.0, 0.5)):
            run_algorithm(instance)

    Use a different ``path`` when generating another set; existing files are
    protected from accidental replacement unless ``overwrite=True`` is given.
    """

    def __init__(self, specs: dict[str, list[InstanceSpec]]):
        if not isinstance(specs, dict) or any(
            not isinstance(size_specs, list)
            or any(not isinstance(spec, InstanceSpec) for spec in size_specs)
            for size_specs in specs.values()
        ):
            raise ValueError("Le catalogue fourni n'est pas valide.")
        self.specs = specs

    @classmethod
    def generate(
        cls,
        path: str | Path = DEFAULT_INSTANCE_CATALOG_PATH,
        position_counts: dict[str, int] | None = None,
        instances_per_size: int = INSTANCES_PER_SIZE,
        seed: int = 1,
        overwrite: bool = False,
    ) -> "InstanceSet":
        """Create and save a set of reproducible instance specifications."""
        catalog_path = Path(path)
        if catalog_path.exists() and not overwrite:
            raise FileExistsError(
                f"Le jeu d'instances existe déjà : {catalog_path}"
            )
        if instances_per_size <= 0:
            raise ValueError("instances_per_size doit être strictement positif.")

        counts_by_size = (
            INSTANCE_POSITION_COUNTS
            if position_counts is None
            else position_counts
        )
        if not counts_by_size or any(
            not size or not isinstance(count, int) or count <= 0
            for size, count in counts_by_size.items()
        ):
            raise ValueError(
                "position_counts doit associer chaque taille à un nombre "
                "positif de positions."
            )

        catalog = {}
        next_seed = seed
        for size, nb_positions in counts_by_size.items():
            rack_shapes = _rack_shapes_for_position_count(nb_positions)
            if not rack_shapes:
                raise ValueError(
                    f"Aucune forme de rack valide pour {nb_positions} positions."
                )

            specs = []
            for index in range(instances_per_size):
                rack_shape = rack_shapes[index % len(rack_shapes)]
                nb_tiers, nb_cols = rack_shape
                specs.append(
                    InstanceSpec(
                        size=size,
                        number=index + 1,
                        rack_shape=rack_shape,
                        nb_positions=nb_positions,
                        b_factor=nb_tiers / nb_cols,
                        seed=next_seed,
                    )
                )
                next_seed += 1
            catalog[size] = specs

        instance_set = cls(catalog)
        instance_set.save(catalog_path, overwrite=overwrite)
        return instance_set

    @classmethod
    def load(
        cls,
        path: str | Path = DEFAULT_INSTANCE_CATALOG_PATH,
    ) -> "InstanceSet":
        """Load a saved instance set. Only load pickle files from a trusted source."""
        with Path(path).open("rb") as catalog_file:
            catalog = pickle.load(catalog_file)
        return cls(catalog)

    def save(
        self,
        path: str | Path = DEFAULT_INSTANCE_CATALOG_PATH,
        overwrite: bool = False,
    ) -> None:
        """Save this set without replacing an existing set unless requested."""
        catalog_path = Path(path)
        if catalog_path.exists() and not overwrite:
            raise FileExistsError(
                f"Le jeu d'instances existe déjà : {catalog_path}"
            )
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        with catalog_path.open("wb") as catalog_file:
            pickle.dump(self.specs, catalog_file, protocol=pickle.HIGHEST_PROTOCOL)

    def select_specs(
        self,
        size: str,
        b_range: tuple[float, float] = (0.0, 1.0),
    ) -> list[InstanceSpec]:
        """Select specifications by size and inclusive b-factor range."""
        if size not in self.specs:
            raise ValueError(
                f"Taille inconnue {size!r}. Tailles disponibles : "
                f"{', '.join(self.specs)}."
            )
        b_min, b_max = b_range
        if not 0 <= b_min <= b_max <= 1:
            raise ValueError("b_range doit être compris dans [0, 1].")
        return [
            spec
            for spec in self.specs[size]
            if b_min <= spec.b_factor <= b_max
        ]

    def iter_instances(
        self,
        size: str,
        b_range: tuple[float, float] = (0.0, 1.0),
    ) -> Iterator["Instance"]:
        """Lazily build only instances matching the requested size and b range."""
        for spec in self.select_specs(size, b_range):
            yield Instance(
                rack_shape=spec.rack_shape,
                nb_waves=10,
                k_waves=1,
                nb_aisles=INSTANCE_SET_AISLES,
                seed=spec.seed,
            )

# A FAIRE IMPORTANT
#comment inclure cela dans les vagues ! Contrairement au séquencement on a pas de requêtes de stockage
#faut-il l'inclure tout court ? on fait déjà un shuffle dans HSLP
# et de plus le tier de chaque tote est choisit par la sol du SLAP
def _shuffle_storage_totes(totes: list[Tote]) -> list[Tote]:
    """Shuffle storage totes while limiting each SP1 batch to two per tier.

    SP1 dispatches totes by aisle before forming batches, so the constraint is
    applied independently to each aisle's tote order. The aisle sequences are
    then interleaved without changing their internal order.
    """
    totes_by_aisle = defaultdict(list)
    for tote in totes:
        totes_by_aisle[tote.destination_loc.aisle].append(tote)

    aisle_sequences = []
    for aisle_id, aisle_totes in totes_by_aisle.items():
        totes_by_tier = defaultdict(list)
        for tote in aisle_totes:
            totes_by_tier[tote.destination_loc.tier].append(tote)
        for tier_totes in totes_by_tier.values():
            random.shuffle(tier_totes)

        tier_order = list(totes_by_tier)
        random.shuffle(tier_order)
        tier_counts = {
            tier: len(tier_totes)
            for tier, tier_totes in totes_by_tier.items()
        }
        aisle_order = []
        totes_remaining = len(aisle_totes)

        while totes_remaining:
            batch_size = min(SP1_BATCH_SIZE, totes_remaining)
            future_size = totes_remaining - batch_size
            future_batches, final_batch_size = divmod(
                future_size,
                SP1_BATCH_SIZE,
            )
            future_capacity_per_tier = (
                MAX_STORAGE_TOTES_PER_TIER_BATCH * future_batches
                + min(MAX_STORAGE_TOTES_PER_TIER_BATCH, final_batch_size)
            )
            minimums = {
                tier: max(0, count - future_capacity_per_tier)
                for tier, count in tier_counts.items()
            }
            maximums = {
                tier: min(MAX_STORAGE_TOTES_PER_TIER_BATCH, count)
                for tier, count in tier_counts.items()
            }
            if (
                sum(minimums.values()) > batch_size
                or sum(maximums.values()) < batch_size
            ):
                raise ValueError(
                    "Cannot order storage totes into SP1 batches with at most "
                    f"{MAX_STORAGE_TOTES_PER_TIER_BATCH} totes per tier "
                    f"(aisle {aisle_id}, tier counts {tier_counts})."
                )

            batch_counts = minimums.copy()
            unassigned_slots = batch_size - sum(batch_counts.values())
            while unassigned_slots:
                eligible_tiers = [
                    tier
                    for tier in tier_order
                    if batch_counts[tier] < maximums[tier]
                ]
                tier = random.choice(eligible_tiers)
                batch_counts[tier] += 1
                unassigned_slots -= 1

            batch = []
            for tier in tier_order:
                for _ in range(batch_counts[tier]):
                    batch.append(totes_by_tier[tier].pop())
                    tier_counts[tier] -= 1
            random.shuffle(batch)
            aisle_order.extend(batch)
            totes_remaining -= batch_size

        aisle_sequences.append(aisle_order)

    interleaved = []
    positions = [0] * len(aisle_sequences)
    while True:
        active_aisles = [
            index
            for index, sequence in enumerate(aisle_sequences)
            if positions[index] < len(sequence)
        ]
        if not active_aisles:
            return interleaved
        aisle_index = random.choice(active_aisles)
        interleaved.append(aisle_sequences[aisle_index][positions[aisle_index]])
        positions[aisle_index] += 1



class EtatEntrepot:
    """Gère l'ensemble des positions d'un entrepôt et les indexe par produit, allée et étage.

    Cette structure maintient un accès rapide dans les deux sens :
    - retrouver une position à partir de sa clé (allée, rack, emplacement)
    - retrouver la position d'un produit donné
    - filtrer les espaces libres ou occupés par allée / étage
    """

    def __init__(self,positions: Optional[list[Position]] = None):
        """Initialise l'état de l'entrepôt.

        Args:
            positions: Liste optionnelle de positions à ajouter initialement.
        """
        self._positions: dict[tuple, Position] = {}       # (aisle, rack, loc) -> Position
        self._index_produit: dict[str, tuple] = {}         # produit -> cle position
        self._index_tier: dict[tuple[int, int], list[Position]] = defaultdict(list) # (aisle, tier) -> positions
        self._index_aisle: dict[int, list[Position]] = defaultdict(list) # aisle -> positions
        if positions is not None:
            for pos in positions:
                #init with empty positions
                self.ajouter_position(pos.aisle,
                                    pos.rack,
                                    pos.tier,
                                    pos.loc)
                
        

    def ajouter_position(self, aisle, rack,tier, loc, produit=None):
        """Ajoute une position dans l'entrepôt et l'enregistre dans les index.

        Args:
            aisle: Numéro de l'allée.
            rack: Côté ou support du rack.
            tier: Niveau du rack.
            loc: Position dans le rack.
            produit: Produit éventuellement associé à la position.

        Returns:
            Position créée.
        """
        pos = Position(aisle, rack,tier, loc, produit)
        self._positions[pos.cle] = pos
        self._index_tier[(aisle, tier)].append(pos)
        self._index_aisle[aisle].append(pos)
        if produit:
            self._index_produit[produit] = pos.cle
        return pos

    def occuper(self, aisle, rack, loc, produit):
        """Occupe une position existante avec un produit donné."""
        pos = self._positions[(aisle, rack, loc)]
        pos.occuper(produit)
        self._index_produit[produit] = pos.cle

    def liberer(self, aisle, rack, loc):
        """Libère une position et enlève le produit de l'index."""
        pos = self._positions[(aisle, rack, loc)]
        if pos.product:
            del self._index_produit[pos.product]
        pos.liberer()

    def product_position(self, produit) -> Optional[Position]:
        """Retourne la position occupée par un produit donné."""
        cle = self._index_produit.get(produit)
        return self._positions[cle] if cle else None

    def open_positions(self) -> list[Position]:
        """Retourne la liste des positions actuellement libres."""
        return [p for p in self._positions.values() if p.statut == StatutPosition.OUVERTE]

    def positions_in_aisle(self, aisle:int) -> list[Position]:
        """Retourne les positions appartenant à une allée donnée."""
        return [p for p in self._positions.values() if p.aisle == aisle]
    
    def positions_in_tier(self, aisle: int, tier: int) -> list[Position]:
        """Return all positions in a given aisle and tier."""
        return list(self._index_tier.get((aisle, tier), []))
        
    def products_in_tier(self, aisle: int, tier: int) -> list[str]:
        """Return the products in a given aisle and tier."""
        return [
            position.product
            for position in self._index_tier.get((aisle, tier), [])
            if position.product is not None
        ]
    
    def products_in_aisle(self,aisle:int) -> list[str]:
        """Retourne la liste des produits présents dans une allée donnée."""
        return [p.product for p in self._index_aisle.get(aisle,[]) if p.product is not None]
    
    def open_positions_in_aisle(self, aisle: int) -> list[Position]:
        """Retourne les positions libres (non occupées) dans l'allée donnée. Les positions
        tampons ne sont pas comptabilisées comme libres."""
        return [p for p in self._index_aisle.get(aisle, []) if (p.statut == StatutPosition.OUVERTE) and (not p.is_buffer)]

    def open_positions_in_tier(self, aisle: int, tier: int) -> list[Position]:
        """Return open, non-buffer positions in a given aisle and tier."""
        return [
            position
            for position in self._index_tier.get((aisle, tier), [])
            if position.statut == StatutPosition.OUVERTE
            and not position.is_buffer
        ]

class Instance:
    """Représente une instance complète d'entrepôt générée pour simulation.

    Une instance contient les produits, les vagues de demande, les totes de
    stockage/retrieval, les positions de rack et l'état courant du warehouse.
    Elle est le point d'entrée principal pour lancer des scénarios d'optimisation
    ou d'ordonnancement.
    """
    
    df = pd.DataFrame(columns=["Rack shape", "Weights", 
                               "Nb storages", "Nb retrievals", 
                               "Nb aisles","Nb locs","Nb totes"])#a dataframe to hold the instance attributes and export them in different formats if needed
    PRODUCT_CLASS_COLORS = {
        "A": (0, 158, 115),
        "B": (230, 159, 0),
        "C": (86, 180, 233),
        "D": (204, 121, 167),
    }
    
    def __init__(
        self,
        rack_shape: Tuple[int, int],
        nb_waves: int,
        k_waves: int,
        nb_aisles: int = 1,
        due_date_scale: float = 1000,
        due_dates: list[float] | None = None,
        seed: int = 1,
        fill_rate: float = 0.92,
        weight_range: Tuple[int, int] = (10, 32),
        buffer_limit: int = 2,
        totes_in_waves: int = 30,
        turnovers: list[float] | None = None,
        placement_strategy: str = "random",
    ):
        """Create a warehouse instance for simulation.

        Args:
            rack_shape: Rack dimensions as ``(number_of_tiers, number_of_columns)``.
                The same dimensions are used for every rack.
            nb_waves: Number of demand waves to generate.
            k_waves: Minimum number of waves before a product may appear again
                in a demand wave.
            nb_aisles: Number of warehouse aisles.
            due_date_scale: Scale applied to randomly generated retrieval due dates.
            due_dates: Optional due dates, in retrieval order.
            seed: Seed for Python and NumPy random number generators.
            fill_rate: Fraction of non-buffer locations to fill with totes.
            weight_range: Inclusive minimum and maximum tote weights.
            buffer_limit: Maximum number of totes assigned to a buffer.
            totes_in_waves: Number of products to sample in each wave.
            turnovers: Optional turnover values assigned to products in order.
            placement_strategy: Initial tote placement strategy. Must be
                ``"random"`` or ``"savoye"``.

        Raises:
            ValueError: If ``placement_strategy`` is not ``"random"`` or
                ``"savoye"``.
        """
        if placement_strategy not in {"random", "savoye"}:
            raise ValueError(
                "placement_strategy doit être 'random' ou 'savoye'."
            )

        self.placement_strategy = placement_strategy
        self.nb_waves = nb_waves
        self.k_waves = k_waves
        self.nb_aisles = nb_aisles
        self.due_date_scale = due_date_scale
        self.due_dates = due_dates
        self.seed = seed
        self.fill_rate = fill_rate
        self.weight_range = weight_range
        self.buffer_limit = buffer_limit
        self.totes_in_waves = totes_in_waves
        self.turnovers = turnovers
        
        #define seed 
        random.seed(self.seed)
        np.random.seed(self.seed)

        #define physical layout and datas
        self.aisles = list(range(1, self.nb_aisles + 1))
        self.rack_shape = rack_shape
        self.nb_tiers, self.nb_cols = self.rack_shape
        self.tiers = list(range(1,self.nb_tiers+1))
        self.nb_locs = self.nb_tiers * self.nb_cols
        #the number of totes to store in the warehouse, based on the fill rate and the number of locations
        self.nb_totes = int(
            self.fill_rate
            * (self.nb_locs - self.nb_tiers)
            * self.nb_aisles
            * 2
        )

        self.coordinates = self._compute_coordinates()
        self.distances = all_distances(self.coordinates)
        self.products_and_turnovers = self._create_products_and_turnovers()
        self.classes_to_products,self.products_to_classes = self._compute_product_classes()
        _,counts = np.unique(list(self.products_to_classes.values()),return_counts=True)
        self.nbA,self.nbB,self.nbC,self.nbD = counts
        
        self.positions = [Position(aisle,rack,tier,position) for aisle in self.aisles 
                          for rack in ['right','left'] for tier in self.tiers for position in range(tier,tier+(self.nb_cols-1)*self.nb_tiers+1,self.nb_tiers)]
    
        
        #current state of the system
        self.etat = EtatEntrepot(positions = self.positions)
        self.totes = self._generate_totes()
        self.product_waves, self.totes_waves = self._compute_waves()
        
        self._initial_state = copy.deepcopy({k: v for k, v in self.__dict__.items() if k != "_initial_state"})

    def _create_products_and_turnovers(self) -> list[tuple[str, float | None]]:
        """Create the instance's products and assign their turnover values.

        Turnovers are assigned to products in the order provided. If fewer
        turnovers than products are given, the remaining products receive
        ``None``. Extra turnovers are ignored. If ``turnovers`` is ``None``,
        every product receives a ``None`` turnover.

        Returns:
            A list of ``(product_name, turnover_value)`` pairs.
        """
        if self.nb_totes <= 0:
            return []

        assigned_turnovers = (
            list(self.turnovers[:self.nb_totes]) if self.turnovers is not None else []
        )
        assigned_turnovers.extend(
            [None] * (self.nb_totes - len(assigned_turnovers))
        )

        return [
            (f"p{i}", turnover)
            for i, turnover in enumerate(assigned_turnovers)
        ]

    def _compute_coordinates(self) -> dict:
        """Return coordinates for each rack position and the lift start point."""
        coords = compute_coordinates(nrows=self.nb_tiers, ncols=self.nb_cols)
        dummy_coord = {-1: (-1, 1)}
        return coords | dummy_coord
    
    def _generate_tote_locations(self):
        """Crée les objets de localisation physiques pour les totes."""
        locs = self._draw_positions()
        selected_locations = []
        slots = self._generate_locations_slots(locs)
        for loc in set(locs):
            for slot in slots[loc]:
                aisle, rack = slot
                tier = self.coordinates[loc][0] 
                selected_locations.append(Position(aisle=aisle, rack=rack, tier=tier, loc=loc))
            
        return selected_locations
            
    def _generate_totes(self):
        
        if self.placement_strategy == "random":
            locations = self._generate_tote_locations()

        weights = self._generate_weights()
        products = [product for product, _ in self.products_and_turnovers]

        if self.placement_strategy == "savoye":
            class_order = {"A": 0, "B": 1, "C": 2, "D": 3}
            products_by_class = sorted(
                products,
                key=lambda product: class_order[self.products_to_classes[product]],
            )
            available_positions = sorted(
                (
                    position
                    for position in self.positions
                    if not position.tier == position.loc
                ),
                key=lambda position: (
                    position.loc,
                    position.aisle,
                    0 if position.rack == "right" else 1,
                ),
            )
            if len(available_positions) < len(products_by_class):
                raise ValueError(
                    "Le nombre d'emplacements de stockage disponibles est "
                    "insuffisant pour placer tous les bacs."
                )

            locations_by_product = {
                product: Position(
                    aisle=position.aisle,
                    rack=position.rack,
                    tier=position.tier,
                    loc=position.loc,
                )
                for product, position in zip(products_by_class, available_positions)
            }
            locations = [locations_by_product[product] for product in products]

        self.tote_locs = locations
        self.weights = weights
        totes = []
        
        for i in range(self.nb_totes):
            
            tote = Tote(
                    id='X',
                    weight=weights[i],
                    product=products[i],
                    initial_location=locations[i],
                    destination_location=copy.deepcopy(locations[i]),
                    due_date=np.inf
                )
            
            totes.append(tote)
            self.etat.occuper(tote.initial_loc.aisle,
                                tote.initial_loc.rack,  
                                tote.initial_loc.loc, tote.product)
            
            
        return totes


    def reset(self):
        """Réinitialise l'instance dans l'état exact de sa création.

        Cette méthode restaure les attributs internes à leur version initiale,
        sauvegardée lors de la création de l'instance.

        Raises:
            RuntimeError: Si l'état initial n'a pas été mémorisé.
        """
        if not hasattr(self, "_initial_state"):
            raise RuntimeError("Aucun état initial n'a été capturé pour cette instance.")

        state = copy.deepcopy(self._initial_state)
        self.__dict__.clear()
        self.__dict__.update(state)
        self._initial_state = copy.deepcopy(state)
        for tote in self.totes:
            tote.current_loc = copy.copy(tote.initial_loc)
            tote.destination_loc = copy.copy(tote.initial_loc)
            
            
    def current_savoye_rank(self) -> dict[tuple[int, str, int, int], int]:
        """Rank positions using the current per-tier product class counts.

        For ranks 1, 2, and 3, positions are ordered by the increasing number
        of class A, B, or C products in their tier, respectively, and then by
        ``loc``. All remaining positions receive rank 4.
        """
        quotas = [self.nbA,self.nbB,self.nbC,self.nbD]
        positions = self.etat.positions_in_aisle(aisle=1)
        products_per_tier = defaultdict(lambda: defaultdict(int))
        for tier in self.tiers:
            for product in self.etat.products_in_tier(aisle=1,tier=tier):
                classe = self.products_to_classes[product]
                products_per_tier[tier][classe] += 1

        remaining = positions.copy()
        ranks: dict[tuple[int, str, int, int], int] = {}
        for rank, (classe, quota) in enumerate(
            zip(("A", "B", "C"), quotas[:3]),
            start=1,
        ):
            #sort positions according the number of class X products in it
            #then in increasing order of loc
            ranked_positions = sorted(
                remaining,
                key=lambda position: (
                    products_per_tier[position.tier][classe],
                    position.loc,
                ),
            )
            #select enough positions for class X
            selected = ranked_positions[:quota]
            #then, attribute the same rank for each position
            for position in selected:
                ranks[
                    (position.aisle, position.rack, position.tier, position.loc)
                ] = rank
            selected_ids = {id(position) for position in selected}
            remaining = [
                position
                for position in remaining
                if id(position) not in selected_ids
            ]
        #remaining positions are rank 4 positions
        for position in remaining:
            ranks[
                (position.aisle, position.rack, position.tier, position.loc)
            ] = 4
        return ranks

    def savoye_rank(self) -> dict[tuple[int, str, int, int], int]:
        """Assign ranks by ascending local position.

        The first ``nbA`` positions receive rank 1, the next ``nbB`` rank 2,
        and the next ``nbC`` rank 3. All remaining positions receive rank 4.
        """
        positions = sorted(self.positions, key=lambda position: position.loc)
        quotas = self._validate_rank_quotas(positions)
        rank_values = (
            [1] * quotas[0]
            + [2] * quotas[1]
            + [3] * quotas[2]
            + [4] * (len(positions) - sum(quotas[:3]))
        )
        return {
            (position.aisle, position.rack, position.tier, position.loc): rank
            for position, rank in zip(positions, rank_values)
        }

    def time_rank(self) -> dict[tuple[int, str, int, int], int]:
        """Assign ranks by ascending access time from the buffer.

        The fastest ``nbA`` positions receive rank 1, the next ``nbB`` rank 2,
        and the next ``nbC`` rank 3. All remaining positions receive rank 4.
        """
        positions = self.positions
        quotas = self._validate_rank_quotas(positions)

        times = InstanceMatrix.compute_time_matrix(self)
        ranked_positions = sorted(
            positions,
            key=lambda position: (
                times[
                    position.tier - 1,
                    (position.loc - position.tier) // self.nb_tiers,
                ],
                position.aisle,
                position.rack,
                position.tier,
                position.loc,
            ),
        )
        rank_values = (
            [1] * quotas[0]
            + [2] * quotas[1]
            + [3] * quotas[2]
            + [4] * (len(ranked_positions) - sum(quotas[:3]))
        )
        return {
            (position.aisle, position.rack, position.tier, position.loc): rank
            for position, rank in zip(ranked_positions, rank_values)
        }

    def _compute_product_classes(self)->tuple[dict,dict]:
        """Assign products to turnover classes.

        If all turnovers are ``None``, products are assigned in their existing
        order to classes A, B, C, and D using target shares of 20%, 40%, 30%,
        and 10%, respectively. Integer class boundaries are rounded to the
        nearest product count. Otherwise, products are sorted by descending
        turnover, treating ``None`` turnovers as ``0.0``, and assigned
        according to cumulative turnover thresholds of 80%, 90%, 95%, and
        100% for classes A, B, C, and D, respectively.

        Returns:
            A tuple containing a mapping from class names to product lists
            and a mapping from product names to their class.
        """
        if not self.products_and_turnovers:
            vide = {'A': [], 'B': [], 'C': [], 'D': []}
            return vide, {}
        
        classes_to_products = {'A': [], 'B': [], 'C': [], 'D': []}
        products_to_classes = {}
        total_turnover = sum(
            0.0 if turnover is None else turnover
            for _, turnover in self.products_and_turnovers
        )

        if (
            all(turnover is None for _, turnover in self.products_and_turnovers)
            or total_turnover == 0
        ):
            #20% of products are A products 
            nb_products = len(self.products_and_turnovers)
            a_end = round(nb_products * 0.20)
            #40% of products are B products
            b_end = round(nb_products * 0.60)
            #30% of products are C products
            c_end = round(nb_products * 0.90)
            #10% of products are D products
            for index, (product, _) in enumerate(self.products_and_turnovers):
                if index < a_end:
                    classe = "A"
                elif index < b_end:
                    classe = "B"
                elif index < c_end:
                    classe = "C"
                else:
                    classe = "D"
                classes_to_products[classe].append(product)
                products_to_classes[product] = classe
        
        else : 
            # sort by decreasing turnover values
            produits_tries = sorted(
                self.products_and_turnovers,
                key=lambda x: 0.0 if x[1] is None else x[1],
                reverse=True,
            )
            total = total_turnover

            #class A products represent 80% of the demand 
            #class B products represent the next 10% ... 
            seuils = [('A', 0.80), ('B', 0.90), ('C', 0.95), ('D', 1.0)]

            cumul = 0
            for nom, valeur in produits_tries:
                cumul += 0.0 if valeur is None else valeur
                pct_cumul = cumul / total
                for classe, seuil in seuils:
                    if pct_cumul <= seuil + 1e-9:
                        classes_to_products[classe].append(nom)
                        products_to_classes[nom] = classe
                        break

        return classes_to_products, products_to_classes
    
    def _compute_waves(
        self
    ) -> tuple[list[list[str]], list[list[Tote]]]:
        """Generate product waves and their corresponding tote waves.

        Returns:
            A pair containing the product waves and the corresponding tote
            waves. Each product's turnover is used as its sampling weight
            when available; otherwise, its class weight is used (A: 8, B: 4,
            C: 2, D: 1). Products are sampled without replacement within each
            wave. This method also initializes the retrieval and storage
            product lists and generates the instance's totes so the tote waves
            can reference them.
        """

        if self.totes_in_waves > len(self.products_and_turnovers):
            raise ValueError(
                f"The requested wave size ({self.totes_in_waves}) "
                f"exceeds the total number of products "
                f"({len(self.products_and_turnovers)})."
            )

        def _weighted_sample_without_replacement(
            population: list[str], weights: list[float], k: int
        ) -> list[str]:
            """Sample up to ``k`` items without replacement using weights."""
            if any(weight < 0 for weight in weights):
                raise ValueError("Sampling weights must be non-negative.")
            keys = [
                (True, random.random() ** (1.0 / weight), random.random())
                if weight > 0
                else (False, 0.0, random.random())
                for weight in weights
            ]
            order = sorted(
                range(len(population)),
                key=lambda index: keys[index],
                reverse=True,
            )
            return [population[index] for index in order[:k]]

        class_weights = {"A": 8.0, "B": 4.0, "C": 2.0, "D": 1.0}
        product_waves = []
        last_wave = {}
        
        for wave_index in range(self.nb_waves):
            available_products = []
            available_weights = []
            for product, turnover in self.products_and_turnovers:
                if (
                    product not in last_wave
                    or wave_index > last_wave[product] + self.k_waves
                ):
                    available_products.append(product)
                    product_class = self.products_to_classes[product]
                    available_weights.append(
                        turnover
                        if turnover is not None
                        else class_weights[product_class]
                    )

            if len(available_products) < self.totes_in_waves:
                raise ValueError(
                    f"Wave {wave_index + 1} requests {self.totes_in_waves} "
                    f"products, but only {len(available_products)} are "
                    "available after applying the wave cooldown."
                )
            products_sampled = _weighted_sample_without_replacement(
                available_products,
                available_weights,
                self.totes_in_waves,
            )
            for product in products_sampled:
                last_wave[product] = wave_index
                
            product_waves.append(products_sampled)

        totes_by_product = {tote.product: tote for tote in self.totes}
        tote_waves = [
            [totes_by_product[product] for product in wave]
            for wave in product_waves
        ]

        return product_waves, tote_waves
        
    def _generate_weights(self):
        return [random.randint(self.weight_range[0], self.weight_range[1]) for _ in range(self.nb_totes)]

    def _draw_positions(self)->list:
        """Draw tote locations from non-buffer slots across every rack face."""
        if self.nb_cols <= 1:
            raise ValueError("Le nombre de colonnes doit être supérieur à 1.")

        available_locs = list(range(self.nb_tiers + 1, self.nb_locs + 1))
        available_slots = len(available_locs) * self.nb_aisles * 2
        if self.nb_totes > available_slots:
            raise ValueError(
                f"Le nombre de positions disponibles ({available_slots}) est "
                f"inferieur au nombre de bacs requis ({self.nb_totes})."
            )
        return random.sample(
            available_locs * (self.nb_aisles * 2),
            self.nb_totes,
        )
            
            
    def _generate_locations_slots(self, tote_locs: list[int]):
        
        sides = ['right', 'left']
    
        ordered_slots = [
            (aisle, side)
            for aisle in self.aisles
            for side in sides
        ]
        
        loc_slots = defaultdict(list)

        for loc in set(tote_locs):
            nb = tote_locs.count(loc)
            slot_cycle = cycle(ordered_slots)
           
            for _ in range(nb):
                aisle, side = next(slot_cycle)
                loc_slots[loc].append((aisle, side))

        return loc_slots
    
    def _generate_locations(self,tote_locs: list[int]):
        slots = self._generate_locations_slots(tote_locs)
        for i,loc in enumerate(set(tote_locs)):
            for slot in slots[loc]:
                aisle, side = slot
                tier = self.coordinates[loc][0] 
                self.selected_locations.append(Position(aisle=aisle, side=side, tier=tier, position=loc))
          
            

class InstanceMatrix(Instance):
    """Classe représentant une instance de l'entrepôt avec des matrices de poids et de classes.

    Cette classe hérite de la classe `Instance` et ajoute des fonctionnalités
    pour générer et manipuler des matrices représentant diverses caractéristiques de l'entrepôt.
    """
    def __init__(self, instance: Instance):
        self.instance = instance

    def compute_time_matrix(self) -> np.ndarray:
        """Compute access times from the buffer to every rack location.

        For each location, the elevator travels from its start position to the
        location's tier, then the shuttle travels from its start position to
        the location's horizontal coordinate. The two travel times are
        calculated with :func:`compute_energy_elevator_numba` and
        :func:`compute_energy_shuttle`, respectively, and added together.
        Both equipment models are evaluated with zero payload, so tote weight
        does not affect the result.

        The returned matrix has shape ``(self.nb_tiers, self.nb_cols)``.
        Rows correspond to tiers in ascending order, and columns correspond to
        rack positions in ascending order. Values are expressed in seconds.

        Returns:
            np.ndarray: A two-dimensional matrix containing the total access
            time for each tier and rack position.
        """
        time_matrix = np.empty((self.nb_tiers, self.nb_cols), dtype=float)
        for column in range(1, self.nb_cols + 1):
            for tier in range(1, self.nb_tiers + 1):
                location_id = (column - 1) * self.nb_tiers + tier
                move = [(-1, location_id)]
                _, elevator_time = compute_energy_elevator(
                    move,
                    self.distances,
                    get_time=True,
                )
                _, shuttle_time = compute_energy_shuttle(
                    move,
                    self.distances,
                    get_time=True,
                )
                time_matrix[tier - 1, column - 1] = (
                    elevator_time + shuttle_time
                )
                
        #normalize the time matrix to a range of 0 to 1
        min_time = np.min(time_matrix)
        max_time = np.max(time_matrix)
        if max_time > min_time:
            time_matrix = (time_matrix - min_time) / (max_time - min_time)

        return time_matrix


    def print_time_matrix(time_matrix: np.ndarray, title: str = "Temps de trajet (s)"):
        """Print a time matrix as a heatmap."""
        matrix = np.asarray(time_matrix, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("The time matrix must be a 2D array.")

        fig, ax = plt.subplots()
        image = ax.imshow(matrix, cmap="viridis", origin="lower", aspect="auto")
        ax.set_title(title)
        column_ticks = np.arange(0, matrix.shape[1], 3)
        tier_ticks = np.arange(0, matrix.shape[0], 3)
        ax.set_xlabel("column")
        ax.set_ylabel("tier")
        ax.set_xticks(column_ticks, column_ticks + 1)
        ax.set_yticks(tier_ticks, tier_ticks + 1)
        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label("Temps (s)")

        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                ax.text(
                    column,
                    row,
                    f"{matrix[row, column]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if image.norm(matrix[row, column]) < 0.55 else "black",
                )

        fig.tight_layout()
        plt.show()
        return fig, ax
    
    def open_matrices(self, aisle: int) -> tuple[np.ndarray, np.ndarray]:
        """Return separate open-location matrices for the left and right racks.

        Each matrix has shape ``(nb_rows, nb_cols)``. Rows represent tiers in
        ascending order, and columns represent rack positions in ascending
        order. An open location is marked with ``0``; every other cell is
        marked with ``-1``. Buffer locations are excluded, matching
        :meth:`EtatEntrepot.open_positions_in_aisle`.

        Args:
            aisle: Aisle whose open locations are represented.

        Returns:
            tuple[np.ndarray, np.ndarray]: The left-rack matrix followed by
            the right-rack matrix. Both arrays have dtype ``int8``.
        """
        nb_rows = self.instance.nb_rows
        nb_cols = self.instance.nb_cols
        left_matrix = np.full((nb_rows, nb_cols), -1, dtype=np.int8)
        right_matrix = np.full((nb_rows, nb_cols), -1, dtype=np.int8)
        open_positions = self.instance.etat.open_positions_in_aisle(aisle)

        for rack, matrix in (
            ("left", left_matrix),
            ("right", right_matrix),
        ):
            rack_positions = [
                position for position in open_positions if position.rack == rack
            ]
            rows = np.fromiter(
                (position.tier - 1 for position in rack_positions),
                dtype=int,
                count=len(rack_positions),
            )
            cols = np.fromiter(
                (
                    (position.loc - position.tier) // self.instance.nb_rows
                    for position in rack_positions
                ),
                dtype=int,
                count=len(rack_positions),
            )
            matrix[rows, cols] = 0

        return left_matrix, right_matrix
    
    def plot_open_matrix(
        self,
        aisle: int,
        save_dir: str,
        file: str,
        show: bool = False,
        rack: str = "both",
    ):
        """Save and optionally display open-location matrices for selected racks.

        Args:
            aisle: Aisle whose open locations are plotted.
            save_dir: Directory in which the image is saved.
            file: File-name prefix for the saved image.
            show: If true, display the plot before closing it.
            rack: ``"left"``, ``"right"``, or ``"both"``.
        """
        import matplotlib.pyplot as plt

        if rack not in {"left", "right", "both"}:
            raise ValueError("rack must be 'left', 'right', or 'both'.")

        left_matrix, right_matrix = self.open_matrices(aisle)
        matrices_by_rack = {"left": left_matrix, "right": right_matrix}
        rack_names = ("left", "right") if rack == "both" else (rack,)
        nb_rows = self.instance.nb_rows
        nb_cols = self.instance.nb_cols
        fig, axes = plt.subplots(
            1,
            len(rack_names),
            figsize=(max(8, nb_cols * 0.5) * len(rack_names), 5),
            squeeze=False,
        )
        column_ticks = np.arange(0, nb_cols, 3)
        tier_ticks = np.arange(0, nb_rows, 3)
        for ax, rack_name in zip(axes.flat, rack_names):
            ax.imshow(
                matrices_by_rack[rack_name],
                cmap="gray",
                interpolation="nearest",
                aspect="auto",
                origin="lower",
            )
            ax.set_title(f"Rack {rack_name}")
            ax.set_xlabel("column")
            ax.set_ylabel("tier")
            ax.set_xticks(column_ticks, column_ticks + 1)
            ax.set_yticks(tier_ticks, tier_ticks + 1)
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, f"{file}_open_matrix_aisle_{aisle}.png"))
        if show:
            plt.show()
        plt.close(fig)
    
    def weight_matrices(
        self, aisle: int
    ) -> Tuple[
        list[list[Optional[Tuple[int, int, int]]]],
        list[list[Optional[Tuple[int, int, int]]]],
    ]:
        """Retourne les grilles de couleurs des racks droit et gauche d'une allée.

        Chaque case contient une couleur RGB (0-255), interpolée du bleu pour
        le poids minimal configuré au rouge pour le poids maximal. Les cases
        vides contiennent ``None``.

        Args:
            aisle: Numéro de l'allée à représenter.

        Raises:
            ValueError: Si l'allée n'existe pas dans cette instance.

        Returns:
            Deux grilles 2D, dans l'ordre des racks ``right``, puis ``left``.
            Les lignes correspondent aux niveaux et les colonnes aux positions
            horizontales du rack.
        """
        if aisle not in self.instance.aisles:
            raise ValueError(f"L'allée {aisle} n'existe pas dans cette instance.")

        min_weight, max_weight = self.instance.weight_range
        weight_span = max_weight - min_weight
        tote_weights = {tote.product: tote.weight for tote in self.instance.totes}
        products_by_position = {
            (int(position.aisle), position.rack, int(position.loc)): position.product
            for position in self.instance.etat._positions.values()
        }

        matrices = []
        for rack in ("right", "left"):
            heat_map = [
                [None for _ in range(self.instance.nb_cols)]
                for _ in range(self.instance.nb_tiers)
            ]
            rack_positions = [
                position
                for position in self.instance.positions
                if position.aisle == aisle and position.rack == rack
            ]
            for position in rack_positions:
                product = products_by_position[(aisle, rack, position.loc)]
                if product is not None:
                    weight = tote_weights[product]
                    ratio = (
                        0.5
                        if weight_span == 0
                        else min(max((weight - min_weight) / weight_span, 0), 1)
                    )
                    color = (round(255 * ratio), 0, round(255 * (1 - ratio)))
                    column = (position.loc - position.tier) // self.instance.nb_tiers
                    heat_map[position.tier - 1][column] = color
            matrices.append(heat_map)

        return matrices[0], matrices[1]

    def product_matrices(
        self, aisle: int
    ) -> Tuple[
        list[list[Optional[Tuple[int, int, int]]]],
        list[list[Optional[Tuple[int, int, int]]]],
    ]:
        """Retourne les grilles de couleurs des classes de produits d'une allée.

        Les classes A, B, C et D ont chacune une couleur fixe distincte.
        Les cases vides contiennent ``None``. L'ordre des grilles retournées
        est celui des racks ``right``, puis ``left``.
        """
        if aisle not in self.instance.aisles:
            raise ValueError(f"L'allée {aisle} n'existe pas dans cette instance.")

        products_by_position = {
            (int(position.aisle), position.rack, int(position.loc)): position.product
            for position in self.instance.etat._positions.values()
        }

        matrices = []
        for rack in ("right", "left"):
            heat_map = [
                [None for _ in range(self.instance.nb_cols)]
                for _ in range(self.instance.nb_tiers)
            ]
            rack_positions = [
                position
                for position in self.instance.positions
                if position.aisle == aisle and position.rack == rack
            ]
            for position in rack_positions:
                product = products_by_position[(aisle, rack, position.loc)]
                if product is not None:
                    product_class = self.instance.products_to_classes[product]
                    color = self.instance.PRODUCT_CLASS_COLORS[product_class]
                    column = (position.loc - position.tier) // self.instance.nb_tiers
                    heat_map[position.tier - 1][column] = color
            matrices.append(heat_map)

        return matrices[0], matrices[1]

    def plot_product_matrices(
        self,
        aisle: int,
        save:bool = False,
        save_dir: str="",
        file: str="",
        show: bool = True,
        rack: str = "both",
    ):
        """Sauvegarde les matrices des classes de produits des deux racks.
        Les dessine si show = True

        Les cases vides apparaissent en gris. Une légende associe chaque
        couleur à sa classe. Les deux racks sont empilés verticalement dans
        une figure de largeur fixe.

        Args:
            aisle: Numéro de l'allée à représenter.
            save_dir: Répertoire où sauvegarder la figure.
            file: Nom du fichier de sortie.
            show: Si vrai, affiche la figure avant de la fermer.
            rack: Rack à afficher : ``"left"``, ``"right"`` ou ``"both"``.
        """
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        if rack not in {"left", "right", "both"}:
            raise ValueError("rack must be 'left', 'right', or 'both'.")

        matrices = self.product_matrices(aisle)
        matrices_by_rack = {"right": matrices[0], "left": matrices[1]}
        rack_names = ("left", "right") if rack == "both" else (rack,)
        fig, axes = plt.subplots(
            len(rack_names),
            1,
            figsize=(14, 4 * len(rack_names)),
            squeeze=False,
        )
        column_ticks = np.arange(0, self.instance.nb_cols, 3)
        tier_ticks = np.arange(0, self.instance.nb_tiers, 3)

        for axis, rack_name in zip(axes.flat, rack_names):
            heat_map = matrices_by_rack[rack_name]
            colors = np.array(
                [
                    [
                        (0.85, 0.85, 0.85)
                        if color is None
                        else tuple(channel / 255 for channel in color)
                        for color in row
                    ]
                    for row in heat_map
                ]
            )
            axis.imshow(
                colors, interpolation="nearest", aspect="equal", origin="lower"
            )
            axis.set_title(f"Rack {rack_name}")
            axis.set_xlabel("column")
            axis.set_ylabel("tier")
            axis.set_xticks(column_ticks, column_ticks + 1)
            axis.set_yticks(tier_ticks, tier_ticks + 1)
            axis.set_xticks(np.arange(-0.5, self.instance.nb_cols, 1), minor=True)
            axis.set_yticks(np.arange(-0.5, self.instance.nb_tiers, 1), minor=True)
            axis.grid(which="minor", color="white", linewidth=1)
            axis.tick_params(which="minor", bottom=False, left=False)

        legend_handles = [
            Patch(
                facecolor=tuple(channel / 255 for channel in color),
                label=f"Classe {product_class}",
            )
            for product_class, color in self.instance.PRODUCT_CLASS_COLORS.items()
        ]
        legend_handles.append(
            Patch(facecolor=(0.85, 0.85, 0.85), label="Emplacement vide")
        )
        fig.legend(handles=legend_handles, loc="upper center", ncol=5)
        fig.tight_layout(rect=(0, 0, 1, 0.9) if rack == "both" else (0, 0, 1, 0.85))
        if save:
            fig.savefig(os.path.join(save_dir, file))
        if show:
            plt.show()
        plt.close(fig)
            
        

    def plot_weight_matrices(
        self,
        aisle: int,
        save:bool = False,
        save_dir: str="",
        file: str="",
        show: bool = True,
        rack: str = "both",
    ) -> None:
        """Dessine les heat maps des deux racks d'une allée.

        Les positions vides apparaissent en gris. Une barre de couleurs indique
        l'interpolation entre les poids minimal et maximal configurés. Les deux
        racks sont empilés verticalement dans une figure de largeur fixe.

        Args:
            aisle: Numéro de l'allée à représenter.
            save_dir: Répertoire où sauvegarder la figure.
            file: Nom du fichier de sortie.
            show: Si vrai, affiche la figure avant de la fermer.
            rack: Rack à afficher : ``"left"``, ``"right"`` ou ``"both"``.
        """
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        from matplotlib.cm import ScalarMappable

        if rack not in {"left", "right", "both"}:
            raise ValueError("rack must be 'left', 'right', or 'both'.")

        matrices = self.weight_matrices(aisle)
        matrices_by_rack = {"right": matrices[0], "left": matrices[1]}
        rack_names = ("left", "right") if rack == "both" else (rack,)
        min_weight, max_weight = self.instance.weight_range
        cmap = LinearSegmentedColormap.from_list(
            "weight_blue_to_red", ("blue", "red")
        )
        norm = Normalize(vmin=min_weight, vmax=max_weight)
        fig, axes = plt.subplots(
            len(rack_names),
            1,
            figsize=(14, 4 * len(rack_names)),
            constrained_layout=True,
            squeeze=False,
        )
        column_ticks = np.arange(0, self.instance.nb_cols, 3)
        tier_ticks = np.arange(0, self.instance.nb_tiers, 3)

        for axis, rack_name in zip(axes.flat, rack_names):
            heat_map = matrices_by_rack[rack_name]
            colors = np.array(
                [
                    [
                        (0.85, 0.85, 0.85)
                        if color is None
                        else tuple(channel / 255 for channel in color)
                        for color in row
                    ]
                    for row in heat_map
                ]
            )
            axis.imshow(
                colors, interpolation="nearest", aspect="equal", origin="lower"
            )
            axis.set_title(f"Rack {rack_name}")
            axis.set_xlabel("column")
            axis.set_ylabel("tier")
            axis.set_xticks(column_ticks, column_ticks + 1)
            axis.set_yticks(tier_ticks, tier_ticks + 1)
            axis.set_xticks(np.arange(0.5, self.instance.nb_cols - 0.5, 1), minor=True)
            axis.set_yticks(np.arange(0.5, self.instance.nb_tiers - 0.5, 1), minor=True)
            axis.grid(which="minor", color="black", alpha=0.5, linewidth=0.6)
            axis.tick_params(which="minor", bottom=False, left=False)
            for spine in axis.spines.values():
                spine.set_linewidth(1.8)

        colorbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap),
            ax=list(axes.flat),
            ticks=[min_weight, max_weight] if min_weight != max_weight else [min_weight],
        )
        colorbar.set_label("Poids")
        fig.savefig(os.path.join(save_dir,file))
        if show:
            plt.show()
        plt.close(fig)