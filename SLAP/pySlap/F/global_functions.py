"""Utility functions for distance computation, energy estimation, and sequencing metrics.

This module centralizes the operations used to:
- compute travel distances between rack locations,
- convert move lists into commands,
- estimate the energy and time required by the elevator or shuttle,
- evaluate completion and lateness indicators for tote flows.
"""
import numpy as np 
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING
from pySlap.E.shuttle import NavetteSegment as Navette
from pySlap.E.elevator import ElevatorFast as Elevator_numba
from itertools import groupby, permutations
from .objects import Tote

if TYPE_CHECKING:
    from pySlap.F.create_instances import Instance

INTER_STEP = 0.2
LOC_DIM = (0.820, 0.620, 1)


#COMPUTE DISTANCE AND ENERGY
def distance_positions(pos_coord:tuple,inter_step:float=0.2,loc_dim:tuple=(0.820,0.620,1))->tuple:
    """Return horizontal and vertical travel distances between two coordinates.

    Coordinates are ``(tier, position)`` pairs. The special coordinate
    ``(-1, 1)`` represents the lift's starting position.

    Args:
        pos_coord: Pair of source and destination coordinates.
        inter_step: Additional spacing between adjacent rack locations, in meters.
        loc_dim: Rack location dimensions ``(width, height, depth)`` in meters.

    Returns:
        tuple[float, float]: Horizontal and vertical distances in meters.
    """
    width, height, _ = loc_dim
    (i_x,i_y),(j_x,j_y) = pos_coord

    d_h = (width + inter_step) * np.abs(j_y - i_y)

    if (i_x, i_y) == (-1, 1) or (j_x, j_y) == (-1, 1):
        if (i_x, i_y) == (-1, 1) and (j_x, j_y) == (-1, 1):
            d_v = 0.0
        elif (i_x, i_y) == (-1, 1):
            target = (j_x, j_y)
            if target[0] == 1:
                d_v = 0.05
            else:
                base_vertical = (height + inter_step) * np.abs(target[0] - 1)
                d_v = 0.05 + base_vertical
        else:
            source = (i_x, i_y)
            if source[0] == 1:
                d_v = 0.05
            else:
                base_vertical = (height + inter_step) * np.abs(source[0] - 1)
                d_v = 0.05 + base_vertical
    else:
        d_v = (height + inter_step) * np.abs(j_x - i_x)

    return (d_h, d_v)
    
def associate_weight(move:tuple)->float:
    """Return the total payload weight carried during one move.

    Args:
        move: A move tuple ``(source, destination)`` or
            ``(source, destination, tote_or_totes)``.

    Returns:
        float: Total tote weight, or zero for an unloaded move.
    """
    if len(move) == 3: 
        _,_,totes = move
        weight = 0
        if isinstance(totes,list):
            for tote in totes: 
                weight += tote.weight
        else : 
            weight = totes.weight
  
        return weight
    else : 
        return 0
    
def all_distances(coordinates, inter_step: float = 0.2, loc_dim: tuple = (0.820, 0.620, 1)):
    """Build a symmetric matrix of pairwise rack travel distances.

    The matrix follows the insertion order of ``coordinates`` and stores the
    sum of horizontal and vertical distances returned by
    :func:`distance_positions`. If the special start coordinate ``(-1, 1)``
    is present, its row and column follow the regular locations.

    Args:
        coordinates: Mapping of location IDs to ``(tier, position)`` pairs.
        inter_step: Additional spacing between adjacent rack locations, in meters.
        loc_dim: Rack location dimensions ``(width, height, depth)`` in meters.

    Returns:
        numpy.ndarray: Symmetric ``(n, n)`` matrix of distances in meters.
    """
    width, height, _ = loc_dim
    coords = np.asarray(list(coordinates.values()), dtype=float)
    if coords.size == 0:
        return np.empty((0, 0), dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("Each coordinate must contain exactly a tier and position.")
    n = coords.shape[0]
    x, y = coords[:, 0], coords[:, 1]

    # indices du triangle supérieur (i <= j), diagonale incluse
    iu, ju = np.triu_indices(n, k=0)
    xi, yi = x[iu], y[iu]
    xj, yj = x[ju], y[ju]

    # ---- d_h : dépend uniquement de y ----
    d_h_u = (width + inter_step) * np.abs(yj - yi)

    # ---- d_v : cas par défaut (basé sur x) ----
    d_v_u = (height + inter_step) * np.abs(xj - xi)

    # ---- masques pour le point sentinelle (-1, 1) ----
    is_special_i = (xi == -1) & (yi == 1)
    is_special_j = (xj == -1) & (yj == 1)

    both = is_special_i & is_special_j
    only_i = is_special_i & ~is_special_j   # i spécial -> se baser sur j
    only_j = is_special_j & ~is_special_i   # j spécial -> se baser sur i

    base_target = 0.05 + (height + inter_step) * np.abs(xj - 1)
    d_v_from_target = np.where(xj == 1, 0.05, base_target)

    base_source = 0.05 + (height + inter_step) * np.abs(xi - 1)
    d_v_from_source = np.where(xi == 1, 0.05, base_source)

    d_v_u = np.where(both, 0.0, d_v_u)
    d_v_u = np.where(only_i, d_v_from_target, d_v_u)
    d_v_u = np.where(only_j, d_v_from_source, d_v_u)

    # ---- distance totale = horizontale + verticale ----
    d_u = d_h_u + d_v_u

    # ---- reconstruction de la matrice pleine par symétrie ----
    dist = np.empty((n, n))
    dist[iu, ju] = d_u
    dist[ju, iu] = d_u   # miroir

    return dist
 
 
def compute_coordinates(
    nrows: int,
    ncols: int,
    locs: list[int] = None,
    return_type: str = 'dict',
) -> dict | list:
    """Map numbered rack locations to tier/position coordinates.

    Locations are numbered from 1, proceeding through all tiers in one
    position before moving to the next position.

    Args:
        nrows: Number of tiers.
        ncols: Number of positions.
        locs: Optional location IDs to include. If omitted, include all locations.
        return_type: Return ``"dict"`` for an ID-to-coordinate mapping or
            ``"list"`` for coordinates in the same order.

    Returns:
        dict | list: The requested coordinates.

    Raises:
        ValueError: If dimensions, location IDs, or ``return_type`` are invalid.
    """
    if nrows <= 0 or ncols <= 0:
        raise ValueError("nrows and ncols must be positive integers.")
    if return_type not in ("dict", "list"):
        raise ValueError("return_type must be either 'dict' or 'list'.")

    all_coordinates = [
        (tier, position)
        for position in range(1, ncols + 1)
        for tier in range(1, nrows + 1)
    ]
        
    if locs is not None:
        if not isinstance(locs, list) or any(
            not isinstance(loc, (int, np.integer)) or loc < 1 or loc > nrows * ncols
            for loc in locs
        ):
            raise ValueError("locs must be a list of valid positive location IDs.")
        #keep only the coordinates of locs passed in parameter
        coordinates = {loc : (r,c) for loc, (r,c) in enumerate(all_coordinates,start=1) if loc in locs}
    else:
        #keep all coordinates
        coordinates = {loc : (r,c) for loc, (r,c) in enumerate(all_coordinates,start=1)}
    return coordinates if return_type == 'dict' else list(coordinates.values())

    
       
def _distance_components(source, destination, distances)->tuple[float, float]:
    """Look up horizontal and vertical distances for a pair of move endpoints.

    NumPy distance matrices use one-based location IDs and store the special
    start endpoint ``-1`` at the final matrix index. Legacy distance mappings
    use ``(source, destination)`` keys and return ``(horizontal, vertical)``.

    Args:
        source: Source location ID.
        destination: Destination location ID.
        distances: Pairwise distance matrix or endpoint-to-component mapping.

    Returns:
        tuple[float, float]: Horizontal and vertical distances in meters.

    Raises:
        IndexError: If an endpoint is outside a NumPy distance matrix.
        KeyError: If a legacy mapping has neither endpoint order.
        TypeError: If a mapping entry is not a two-component pair.
        ValueError: If a mapping entry does not contain two components.
    """
    if isinstance(distances, np.ndarray):
        def matrix_index(location):
            if not isinstance(location, (int, np.integer)):
                raise TypeError("Move endpoints must be integer location IDs.")
            if location == -1:
                return distances.shape[0] - 1
            if location < 1 or location > distances.shape[0]:
                raise IndexError(f"Location ID {location} is outside the distance matrix.")
            return location - 1

        source_index = matrix_index(source)
        destination_index = matrix_index(destination)
        distance = float(distances[source_index, destination_index])
        return distance, distance

    try:
        components = distances[(source, destination)]
    except KeyError:
        components = distances[(destination, source)]
    if np.isscalar(components):
        raise TypeError(
            "Distance mappings must store (horizontal, vertical) distance pairs."
        )
    if len(components) != 2:
        raise ValueError("Each distance entry must contain horizontal and vertical values.")
    return float(components[0]), float(components[1])


def compute_moves_distance(moves:list,distances:np.ndarray|dict)->float:
    """Sum the traveled distance for a sequence of equipment moves.

    Args:
        moves: Move tuples whose first two fields are source and destination IDs.
        distances: A total-distance NumPy matrix or a mapping of endpoint pairs
            to ``(horizontal, vertical)`` distances.

    Returns:
        float: Total distance in meters.
    """
    total_x_dist = 0
    total_y_dist = 0
    for move in moves:
        i,j = move[0],move[1]
        if isinstance(distances, np.ndarray):
            total_x_dist += distances[
                -1 if i == -1 else i - 1,
                -1 if j == -1 else j - 1,
            ]
            continue
        d_h,d_v = _distance_components(i, j, distances)
        total_x_dist += d_h
        total_y_dist += d_v

    #for a shuttle total_y_dist = 0
    #for an elevator total_x_dist = 0
    return total_x_dist + total_y_dist
 

def convert_moves(moves:list,distances:np.ndarray|dict,equipment:str)->tuple:
    """Convert move records into the command and payload arrays for a machine.

    Elevator moves use vertical distances; shuttle moves use horizontal
    distances. A NumPy matrix stores total pairwise distances, which is valid
    here because each machine moves along only its own axis. Legacy mappings
    must store ``(horizontal, vertical)`` pairs.

    Args:
        moves: Tuples of source and destination IDs, optionally followed by
            the tote or totes carried during that move.
        distances: Pairwise distance matrix or endpoint-to-component mapping.
        equipment: Either ``"elevator"`` or ``"shuttle"``.

    Returns:
        tuple: Command array and corresponding payload-mass array.

    Raises:
        ValueError: If ``equipment`` is unsupported.
    """
    if equipment not in ("elevator", "shuttle"):
        raise ValueError("equipment must be either 'elevator' or 'shuttle'.")

    if not moves:
        if equipment == "elevator":
            return np.array([0.0]), np.array([0.0])
        return np.zeros((1, 4), dtype=float), np.zeros(0, dtype=float)

    components = [
        _distance_components(move[0], move[1], distances)
        for move in moves
    ]
    move_ids = np.asarray([(move[0], move[1]) for move in moves], dtype=int)
    i_arr, j_arr = move_ids[:, 0], move_ids[:, 1]
    signs = np.where(i_arr <= j_arr, 1, -1)

    if equipment == 'elevator':
        vertical_distances = np.asarray([component[1] for component in components])
        commandes = np.concatenate([[0.0], np.cumsum(signs * vertical_distances)])
        masses = np.array([associate_weight(m) for m in moves])

    elif equipment == 'shuttle':
        horizontal_distances = np.asarray([component[0] for component in components])
        weights = np.array([associate_weight(m) for m in moves])
        x_positions = np.concatenate([[0.0], np.cumsum(signs * horizontal_distances)])
        zeros = np.zeros(len(moves) + 1)
        commandes = np.column_stack([x_positions, zeros, zeros, zeros])
        masses = weights

    return commandes,masses


def compute_energy_elevator(moves:list,distances:np.ndarray,get_time:bool,
                                  return_elev:bool=False,availability_times = None,
                                  start_time:float = 0):
    """Compute elevator energy with the vectorized simulator.

    Args:
        moves: Elevator move records.
        distances: Pairwise distance matrix or endpoint-to-component mapping.
        get_time: Include total travel time in the result when true.
        return_elev: Include the simulated elevator object in the result.
        availability_times: Optional resource availability constraints.
        start_time: Simulation start time in seconds.

    Returns:
        float | tuple: Energy in kWh, optionally followed by elapsed time in
        seconds and/or the simulator object. Empty moves return zero energy and
        time, with ``None`` as the simulator object when requested.
    """
    if not moves:
        if get_time and return_elev:
            return 0.0, 0.0, None
        if get_time:
            return 0.0, 0.0
        if return_elev:
            return 0.0, None
        return 0.0

    commandes, masses = convert_moves(moves,distances,'elevator')
    if len(masses) != 0 and len(commandes) != 1:
        elev=Elevator_numba(commandes,masses,num_elev=1,availability_times=availability_times,start_time=start_time)
        E_seg_J,T_seg,E_total_kWh,T_total_s,compute_time,wait_times,initial_wait = elev.compute_energy_segments()
       
        if get_time : 
            return (E_total_kWh,T_total_s,elev) if return_elev else (E_total_kWh,T_total_s)
        else :
            return (E_total_kWh,elev) if return_elev else (E_total_kWh)
    return 0.0
    
def compute_energy_shuttle(moves:list,distances:np.ndarray,get_time:bool,
                           start_time:float=0.0,availability_times:list[float]=None):
    """Compute shuttle energy and optionally travel time for a move sequence.

    The ``fast`` parameter is retained for compatibility and does not change
    this implementation.

    Args:
        moves: Shuttle move records.
        distances: Pairwise distance matrix or endpoint-to-component mapping.
        get_time: Include total travel time in the result when true.
        fast: Legacy compatibility parameter; currently unused.

    Returns:
        float | tuple: Energy in kWh, optionally paired with time in seconds.
        An empty sequence returns zero energy and, when requested, zero time.
    """
    if not moves:
        return (0.0, 0.0) if get_time else 0.0

    commandes, masses = convert_moves(moves,distances,'shuttle')
    shuttle = Navette(commandes, masses, 1,start_time,availability_times) 
    res = shuttle.compute_energy_segments(dedup=True,verbose=False)
    
    if get_time : 
        return res.E_total_kWh, res.T_total_s
    else :
        return res.E_total_kWh


def compute_shuttle_round_trip_time(aisle_length: float) -> float:
    """Return the time for an empty shuttle to travel across and back its tier.

    Args:
        aisle_length: One-way horizontal distance in meters.

    Returns:
        float: Total travel time in seconds.

    Raises:
        ValueError: If ``aisle_length`` is negative or not finite.
    """
    if not np.isfinite(aisle_length) or aisle_length < 0:
        raise ValueError("aisle_length must be finite and non-negative.")

    commands = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [aisle_length, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    shuttle = Navette(commands, np.zeros(2), num_nav=0)
    result = shuttle.compute_energy_segments(verbose=False)
    return float(result.T_tr_s)

        
def compute_finish_time(totes:list[Tote])->float:
    """Return the latest SP3 drop-off time among the supplied totes.

    Args:
        totes: Totes whose ``temp['drop_SP3']`` values define completion.

    Returns:
        float: Latest drop-off time in seconds.

    Raises:
        ValueError: If no totes are supplied or any SP3 drop-off time is missing
            or not finite.
    """
    if not totes:
        raise ValueError("Cannot compute a finish time without totes.")
    drop_times = []
    for tote in totes:
        try:
            drop_time = float(tote.temp['drop_SP3'])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError("Every tote must have a valid SP3 drop-off time.") from error
        if not np.isfinite(drop_time):
            raise ValueError("Every tote must have a finite SP3 drop-off time.")
        drop_times.append(drop_time)
    return max(drop_times)

def nb_late_totes(totes:list[Tote])->int:
    """Count totes delivered after their due dates.

    Args:
        totes: Totes with due dates and SP3 drop-off times.

    Raises:
        ValueError: If a tote has no due date, a NaN due date, or a missing or
            non-finite SP3 drop-off time.

    Returns:
        int: Number of totes whose drop-off time is later than their due date.
    """
    nb_tardy = 0
    for tote in totes:
        try:
            due_date = float(tote.due_date)
            drop_time = float(tote.temp['drop_SP3'])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError("Each tote must have a due date and SP3 drop-off time.") from error
        if np.isnan(due_date) or not np.isfinite(drop_time):
            raise ValueError("Due dates cannot be NaN and SP3 drop-off times must be finite.")
        if due_date < drop_time:
                nb_tardy +=1    
            
    return nb_tardy

def total_lateness(totes:list[Tote])->float:
    """Sum each tote's positive delay beyond its due date.

    Args:
        totes: Totes with due dates and SP3 drop-off times.

    Returns:
        float: Sum of positive lateness in seconds.

    Raises:
        ValueError: If a tote has a NaN due date or missing/non-finite SP3
            drop-off time.
    """
    lateness = 0.0
    for tote in totes:
        try:
            due_date = float(tote.due_date)
            drop_time = float(tote.temp['drop_SP3'])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError("Each tote must have a due date and SP3 drop-off time.") from error
        if np.isnan(due_date) or not np.isfinite(drop_time):
            raise ValueError("Due dates cannot be NaN and SP3 drop-off times must be finite.")
        lateness += max(0.0, drop_time - due_date)
            
    return lateness


def total_lateness_cartons(totes:list[Tote])->float:
    """Return the final truck delay after sequential carton completion.

    Totes sharing a due date belong to the same carton, which is ready when its
    last tote arrives. Cartons are processed in due-date order and cannot finish
    before the preceding carton. With no separate carton-processing duration,
    each completion time is the later of its tote-arrival time and the previous
    carton's completion time. The returned lateness is the positive difference
    between the final carton completion and its due date.

    Args:
        totes: Totes with due dates and SP3 drop-off times.

    Returns:
        float: Final truck delay in seconds.

    Raises:
        ValueError: If a due date is NaN or a drop-off time is missing or
            non-finite.
    """
    totes_by_due_date = defaultdict(list)
    for tote in totes:
        try:
            due_date = float(tote.due_date)
            drop_time = float(tote.temp['drop_SP3'])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError("Each tote must have a due date and SP3 drop-off time.") from error
        if np.isnan(due_date) or not np.isfinite(drop_time):
            raise ValueError("Due dates cannot be NaN and SP3 drop-off times must be finite.")
        totes_by_due_date[due_date].append(drop_time)

    if not totes_by_due_date:
        return 0.0

    previous_completion_time = 0.0
    final_due_date = 0.0
    for due_date in sorted(totes_by_due_date):
        group_delivery_time = max(totes_by_due_date[due_date])
        previous_completion_time = max(
            previous_completion_time,
            group_delivery_time,
        )
        final_due_date = due_date

    return max(0.0, previous_completion_time - final_due_date)

def total_completion_time_cartons(totes: list[Tote]) -> float:
    """Return the completion time of the last carton.

    Totes sharing a due date belong to the same carton, which is ready when its
    last tote arrives. Cartons are processed in due-date order and cannot finish
    before the preceding carton. With no separate carton-processing duration,
    each completion time is the later of its tote-arrival time and the previous
    carton's completion time.

    Args:
        totes: Totes with due dates and SP3 drop-off times.

    Returns:
        float: Completion time of the last carton.

    Raises:
        ValueError: If a due date is NaN or a drop-off time is missing or
            non-finite.
    """
    totes_by_due_date = defaultdict(list)

    for tote in totes:
        try:
            due_date = float(tote.due_date)
            drop_time = float(tote.temp['drop_SP3'])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Each tote must have a due date and SP3 drop-off time."
            ) from error

        if np.isnan(due_date) or not np.isfinite(drop_time):
            raise ValueError(
                "Due dates cannot be NaN and SP3 drop-off times must be finite."
            )

        totes_by_due_date[due_date].append(drop_time)

    if not totes_by_due_date:
        return 0.0

    previous_completion_time = 0.0

    for due_date in sorted(totes_by_due_date):
        group_delivery_time = max(totes_by_due_date[due_date])
        previous_completion_time = max(
            previous_completion_time,
            group_delivery_time,
        )

    return previous_completion_time

def total_lateness_SP2(subsets:list[list[Tote]])->float:
    """Sum the maximum SP2-to-SP3 timing difference for each subset.

    Args:
        subsets: Groups of totes with recorded SP2 drop and SP3 pick times.

    Returns:
        float: Sum, in seconds, of each non-empty subset's maximum
            ``drop_SP2 - pick_SP3`` difference.

    Raises:
        ValueError: If a tote is missing either required finite timestamp.
    """
    lateness = 0.0
    for subset in subsets:
        if not subset:
            continue
        differences = []
        for tote in subset:
            try:
                drop_time = float(tote.temp['drop_SP2'])
                pick_time = float(tote.temp['pick_SP3'])
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError("Each tote must have SP2 drop and SP3 pick times.") from error
            if not np.isfinite(drop_time) or not np.isfinite(pick_time):
                raise ValueError("SP2 drop and SP3 pick times must be finite.")
            differences.append(drop_time - pick_time)
        subset_lateness = max(differences)
        lateness += subset_lateness
    
    return lateness
    

def full_buffer_percentage(
    totes: list[Tote],
    pickup_key: str,
    drop_key: str,
    buffer_capacity: int = 2,
) -> tuple[float, float]:
    """Return the propagated overflow-window percentage and mean wait estimate.

    Totes are ordered by their drop time into the buffer. For each consecutive
    group of ``buffer_capacity + 1``, the buffer is considered full when the
    first tote is picked up after the last tote in the group is scheduled to be
    dropped. Any resulting SP1 wait delays that drop and all subsequent drops
    in this buffer. Planned pickup times remain unchanged.

    Args:
        totes: Totes assigned to a single buffer.
        pickup_key: Timestamp key for pickup from the buffer.
        drop_key: Timestamp key for drop into the buffer.
        buffer_capacity: Maximum number of totes the buffer can hold.

    Returns:
        Percentage of candidate windows for which the buffer would overflow,
        and mean wait estimate in seconds per candidate window.

    Raises:
        ValueError: If a tote is missing either timestamp or a timestamp is not
            finite, or the capacity is invalid.
    """
    if buffer_capacity < 1:
        raise ValueError("buffer_capacity must be positive.")

    timed_totes = []
    for tote in totes:
        try:
            drop_time = float(tote.temp[drop_key])
            pickup_time = float(tote.temp[pickup_key])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Each tote must have {drop_key} and {pickup_key} timestamps."
            ) from error
        if not np.isfinite(drop_time) or not np.isfinite(pickup_time):
            raise ValueError(
                f"{drop_key} and {pickup_key} timestamps must be finite."
            )
        timed_totes.append((drop_time, pickup_time))
    #sort totes with drop times in the buffer
    #test first if the order is the same ! 
    if not(sorted(timed_totes,key=lambda times: times[1]) == sorted(timed_totes,key=lambda times: times[0])):
        raise ValueError(f"Order of totes in buffer {totes[0].initial_loc.tier} is incoherent with pickup and drop times")
    timed_totes.sort(key=lambda times: times[0])
    window_count = len(timed_totes) - buffer_capacity
    if window_count <= 0:
        return 0.0,0.0
    
    nb_full_buffers = 0
    total_wait_time = 0.0
    cumulative_drop_delay = 0.0
    for index in range(window_count):
        candidate_drop_time = (
            timed_totes[index + buffer_capacity][0] + cumulative_drop_delay
        )
        wait = max(0.0, timed_totes[index][1] - candidate_drop_time)
        if wait > 0.0:
            nb_full_buffers += 1
            total_wait_time += wait
            cumulative_drop_delay += wait
            
    return (
        100.0 * nb_full_buffers / window_count,
        total_wait_time / window_count,
    )
    
class BufferScheduleConvergenceError(RuntimeError):
    """Raised when buffer-induced SP2/SP3 delays fail to reach a fixed point."""


@dataclass(frozen=True)
class BufferCapacityMetrics:
    """Capacity-blocking statistics for one SP2-to-SP3 buffer."""

    blocked_deposits: int
    window_count: int
    total_wait_s: float


def compute_sp3_buffer_metrics(
    totes: list[Tote],
    buffer_capacity: int = 2,
) -> tuple[dict[tuple[int, int], BufferCapacityMetrics], float]:
    """Compute propagated SP2 buffer blocks and the resulting final SP3 delay.

    Pass all storage and retrieval totes for one aisle. SP2 requests are
    processed in their shuttle's ``pick_SP2`` order, separately for each tier.
    When a retrieval tote cannot be dropped into a full buffer, its shuttle and
    all subsequent requests on that tier are delayed until a tote is picked.
    SP3 retrievals are processed in ``pick_SP3`` order, with delays propagated
    to subsequent retrievals handled by the same aisle lift.

    Args:
        totes: Storage and retrieval totes for a single aisle, with SP2 and SP3
            timestamps recorded.
        buffer_capacity: Maximum number of retrieval totes held in each buffer.

    Returns:
        A mapping from ``(aisle, tier)`` to blocking statistics, and the maximum
        delay of a planned SP3 pickup, in seconds. ``window_count`` counts
        retrieval deposits beyond the buffer's initial capacity; ``blocked_deposits``
        counts those delayed by capacity, and ``total_wait_s`` sums their waits.

    Raises:
        ValueError: If the capacity is invalid, totes span multiple aisles, or
            required timestamps are missing or non-finite.
        RuntimeError: If the resource schedules do not converge.
    """
    if buffer_capacity < 1:
        raise ValueError("buffer_capacity must be positive.")
    if not totes:
        return {}, 0.0

    requests_by_tier = defaultdict(list)
    retrievals = []
    planned_drops = {}
    planned_picks = {}
    aisle_ids = set()

    for order, tote in enumerate(totes):
        try:
            aisle = tote.initial_loc.aisle
            tier = tote.initial_loc.tier
            drop_time = float(tote.temp["drop_SP2"])
            pick_time = float(tote.temp["pick_SP2"])
            sp3_pick_time = float(tote.temp["pick_SP3"])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Each tote must have SP2 timestamps and an initial aisle/tier."
            ) from error

        if aisle is None or tier is None:
            raise ValueError("Each tote must have an initial aisle and tier.")
        if not np.isfinite(drop_time) or not np.isfinite(pick_time):
            raise ValueError("SP2 pickup and drop timestamps must be finite.")

        aisle_ids.add(aisle)
        planned_drops[tote] = drop_time
        requests_by_tier[(aisle, tier)].append(
            (pick_time, order, tote)
        )

        if np.isfinite(sp3_pick_time):
            retrievals.append((sp3_pick_time, order, tote))
            planned_picks[tote] = sp3_pick_time
        elif not np.isnan(sp3_pick_time):
            raise ValueError("SP3 pickup timestamps must be finite or NaN.")

    if len(aisle_ids) != 1:
        raise ValueError(
            "Pass totes from one aisle at a time; each aisle has its own SP3 lift."
        )
    if not retrievals:
        empty_metrics = {
            key: BufferCapacityMetrics(0, 0, 0.0)
            for key in requests_by_tier
        }
        return empty_metrics, 0.0

    actual_drops = dict(planned_drops)
    actual_picks = dict(planned_picks)
    max_iterations = max(10, 4 * len(totes))

    for _ in range(max_iterations):
        next_drops = {}
        next_buffer_metrics = {}
        for buffer_key, requests in requests_by_tier.items():
            shuttle_delay = 0.0
            buffer_contents = []
            blocked_deposits = 0
            total_wait_s = 0.0
            ordered_requests = sorted(requests)
            retrieval_count = sum(
                tote in planned_picks for _, _, tote in ordered_requests
            )
            for _, _, tote in ordered_requests:
                actual_drop = planned_drops[tote] + shuttle_delay
                if tote not in planned_picks:
                    next_drops[tote] = actual_drop
                    continue

                deposit_blocked = False
                buffer_contents = [
                    waiting_tote
                    for waiting_tote in buffer_contents
                    if actual_picks[waiting_tote] > actual_drop
                ]
                while len(buffer_contents) >= buffer_capacity:
                    next_pickup = min(
                        actual_picks[waiting_tote]
                        for waiting_tote in buffer_contents
                    )
                    wait = max(0.0, next_pickup - actual_drop)
                    if wait == 0.0:
                        buffer_contents = [
                            waiting_tote
                            for waiting_tote in buffer_contents
                            if actual_picks[waiting_tote] > actual_drop
                        ]
                        continue
                    if not deposit_blocked:
                        blocked_deposits += 1
                        deposit_blocked = True
                    total_wait_s += wait
                    shuttle_delay += wait
                    actual_drop += wait
                    buffer_contents = [
                        waiting_tote
                        for waiting_tote in buffer_contents
                        if actual_picks[waiting_tote] > actual_drop
                    ]

                next_drops[tote] = actual_drop
                buffer_contents.append(tote)
            next_buffer_metrics[buffer_key] = BufferCapacityMetrics(
                blocked_deposits=blocked_deposits,
                window_count=max(0, retrieval_count - buffer_capacity),
                total_wait_s=total_wait_s,
            )

        next_picks = {}
        final_delay = 0.0
        for scheduled_pick, group in groupby(
            sorted(retrievals, key=lambda request: request[0]),
            key=lambda request: request[0],
        ):
            request_group = [request for request in group]
            actual_pick = max(
                scheduled_pick + final_delay,
                max(next_drops[request[2]] for request in request_group),
            )
            final_delay = actual_pick - scheduled_pick
            for _, _, tote in request_group:
                next_picks[tote] = actual_pick

        converged = all(
            np.isclose(next_drops[tote], actual_drops[tote], rtol=0.0, atol=1e-9)
            for tote in next_drops
        ) and all(
            np.isclose(next_picks[tote], actual_picks[tote], rtol=0.0, atol=1e-9)
            for tote in next_picks
        )
        actual_drops = next_drops
        actual_picks = next_picks
        if converged:
            final_delay = max(
                actual_picks[tote] - planned_picks[tote]
                for _, _, tote in retrievals
            )
            return next_buffer_metrics, final_delay

    raise BufferScheduleConvergenceError(
        "The SP2/SP3 delay calculation did not converge; the planned order may "
        "deadlock with the configured buffer capacity."
    )


def compute_sp3_final_delay(
    totes: list[Tote],
    buffer_capacity: int = 2,
) -> float:
    """Return the maximum SP3 pickup delay after propagating buffer blocks."""
    _, final_delay = compute_sp3_buffer_metrics(totes, buffer_capacity)
    return final_delay


def compute_optimal_energy(totes:list[Tote], distances:dict)->float:
    """Compute the minimum energy to retrieve a batch by testing all permutations."""
    best_energy = float("inf")
    best_order = None

    from pySlap.F.objects import Lift
    for perm in permutations(totes):
        L = Lift(aisle_id=1000, side="left", position=-1)
        while len(perm) > 0:
            totes = perm[:4]
            perm = perm[len(totes):]
            L.retrieve(totes,drop_to=1)
            
        energy, _ = compute_energy_elevator(L.moves, distances, get_time=True)
        if energy < best_energy:
            best_energy = energy
            best_order = perm

    return best_energy 


def verify_sp3_routes(R_totes,file_name="dropSP2_pickSP3.txt"):
    #sort by increasing pick_SP3
    L = sorted(R_totes,key = lambda tote:tote.temp['pick_SP3'])
    #look to drop SP2 compared to pick SP3
    lines = [f"Tote {tote.id} of tier {tote.initial_loc.tier} dropped at {tote.temp['drop_SP2']}--> picked at {tote.temp['pick_SP3']}" for tote in L]
    dir_name = "results\\without_DES\\with_due_dates\\buffer_limit"
    write_lines_to_file(dir_name+file_name,lines)
    
def write_lines_to_file(filename, lines):
    """
    Écrit une liste de lignes dans un fichier texte.
    Chaque élément de 'lines' est écrit sur une nouvelle ligne.
    """
    try:
        # 'w' = écriture (écrase le contenu existant)
        # encoding='utf-8' pour gérer les caractères spéciaux
        with open(filename, 'w', encoding='utf-8') as file:
            for line in lines:
                # Vérification que la ligne est bien une chaîne
                if not isinstance(line, str):
                    raise ValueError(f"Ligne invalide : {line} (type {type(line)})")
                file.write(line + '\n')  # Ajoute un retour à la ligne
        print(f"Fichier '{filename}' écrit avec succès.")
    except (OSError, ValueError) as e:
        print(f"Erreur lors de l'écriture : {e}")
   
   
#these two functions are useful to prevent having some unwanted subsets in DMH     
        
        
def percentile(x: Tote, L: list[Tote]) -> float:
    """Return x's percentile from its position in the ordered tote list."""
    if not isinstance(x, Tote):
        raise TypeError("x must be a Tote.")
    if any(not isinstance(tote, Tote) for tote in L):
        raise TypeError("L must contain only Tote instances.")
    if not L:
        return 0.0

    try:
        position = L.index(x)
    except ValueError as error:
        raise ValueError("x must be present in L.") from error

    if len(L) == 1:
        return 0.0
    return 100.0 * position / (len(L) - 1)


def detect_outliers_percentile(
    valeurs: list[Tote],
    sous_listes: list[list[Tote]],
    perc_diff: float = 25,
) -> list[Tote]:
    if len(valeurs) != len(sous_listes):
        raise ValueError("Les deux listes doivent avoir la même longueur.")

    if not valeurs:
        return []

    # Calcul du percentile de chaque valeur dans sa sous-liste
    percentiles = [
        percentile(x, L)
        for x, L in zip(valeurs, sous_listes)
    ]

    # Calcul du percentile moyen
    moyenne = sum(percentiles) / len(percentiles)

    # Identification des valeurs trop éloignées de la moyenne
    outliers = [
        valeurs[i]
        for i, p in enumerate(percentiles)
        if abs(p - moyenne) > perc_diff
    ]

    return outliers

#FUNCTIONS TO MEASURE SOME PERFORMANCE CRITERIA

def _tote_dispersion(instance: "Instance") -> float:
    """Measure how evenly the totes are distributed over the warehouse tiers.

    The normalized Gini-Simpson index is 0 when all totes occupy one tier and
    1 when tote counts are equal across all tiers. If equal counts are
    impossible, the score remains below 1 for the most balanced distribution.
    """
    tiers = list(instance.tiers)
    if len(tiers) <= 1 or not instance.totes:
        return 0.0

    totes_per_tier = {tier: 0 for tier in tiers}
    for tote in instance.totes:
        tier = tote.current_loc.tier
        if tier not in totes_per_tier:
            raise ValueError(
                f"Le bac {tote.id!r} est associé à un étage inconnu : {tier!r}."
            )
        totes_per_tier[tier] += 1

    tote_count = len(instance.totes)
    diversity = 1.0 - sum(
        (count / tote_count) ** 2 for count in totes_per_tier.values()
    )
    maximum_diversity = 1.0 - 1.0 / len(tiers)
    return max(0.0, min(1.0, diversity / maximum_diversity))


def _class_dispersion(instance: "Instance") -> dict[str, object]:
    """Measure how evenly each product class is distributed across tiers.

    The score is in ``[0, 1]``. A score of ``1`` represents the most even
    distribution possible (tier counts differ by at most one), while ``0``
    means all products of the class are on a single tier. Buffer positions
    are excluded. Classes with no products have no score.

    Args:
        instance: Warehouse instance whose current inventory is measured.

    Returns:
        A mapping from each product class to its product count, tier counts,
        and normalized balance score.
    """
    occupied_positions = [
        position
        for position in instance.etat._positions.values()
        if not position.is_buffer and position.product is not None
    ]
    tiers = list(instance.tiers)
    class_distributions: dict[str, object] = {}
    for product_class in ("A", "B", "C", "D"):
        products_per_tier = {
            tier: sum(
                1
                for position in occupied_positions
                if position.tier == tier
                and instance.products_to_classes.get(position.product)
                == product_class
            )
            for tier in tiers
        }
        product_count = sum(products_per_tier.values())

        if product_count == 0:
            balance_score = None
        elif len(tiers) <= 1:
            balance_score = 1.0
        else:
            mean_count = product_count / len(tiers)
            observed_dispersion = sum(
                (count - mean_count) ** 2 for count in products_per_tier.values()
            )
            quotient, remainder = divmod(product_count, len(tiers))
            minimum_dispersion = sum(
                (count - mean_count) ** 2
                for count in (
                    [quotient + 1] * remainder
                    + [quotient] * (len(tiers) - remainder)
                )
            )
            maximum_dispersion = (
                (product_count - mean_count) ** 2
                + (len(tiers) - 1) * mean_count**2
            )
            if maximum_dispersion == minimum_dispersion:
                balance_score = 1.0
            else:
                balance_score = max(
                    0.0,
                    min(
                        1.0,
                        (maximum_dispersion - observed_dispersion)
                        / (maximum_dispersion - minimum_dispersion),
                    ),
                )

        class_distributions[product_class] = {
            "product_count": product_count,
            "products_per_tier": products_per_tier,
            "balance_score": balance_score,
        }

    return class_distributions


def _mean_cycle_time(
    command_durations: dict[str, float],
    totes: list[Tote],
) -> tuple[float | None, float | None, float | None]:
    """Return mean storage time, mean retrieval time, and requests per hour.

    The planning duration is the latest finite ``drop_SP1`` or ``drop_SP3``
    timestamp among the totes. The hourly request rate counts the supplied
    storage and retrieval requests over that elapsed planning time.

    Args:
        command_durations: Tote request IDs mapped to their individual
            durations in seconds.
        totes: Totes whose SP1/SP3 drop-off times determine the planning
            duration.

    Returns:
        A tuple of mean storage duration in seconds, mean retrieval duration
        in seconds, and requests per hour. A mean or rate is ``None`` if it
        cannot be computed.

    Raises:
        ValueError: If an ID does not identify a storage or retrieval request,
            a duration is non-numeric or negative, or a tote lacks drop-off
            timestamps.
    """
    durations_by_type: dict[str, list[float]] = {
        "storage": [],
        "retrieval": [],
    }
    request_count = 0

    for request_id, raw_duration in command_durations.items():
        if request_id.startswith("S_"):
            request_type = "storage"
        elif request_id.startswith("R_"):
            request_type = "retrieval"
        else:
            raise ValueError(
                f"Request ID {request_id!r} must start with 'S_' or 'R_'."
            )
        request_count += 1

        try:
            duration = float(raw_duration)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Duration for request {request_id!r} must be numeric."
            ) from error
        if not np.isfinite(duration):
            continue
        if duration < 0:
            raise ValueError(
                f"Duration for request {request_id!r} cannot be negative."
            )
        durations_by_type[request_type].append(duration)

    drop_times = []
    for tote in totes:
        for event in ("drop_SP1", "drop_SP3"):
            try:
                drop_time = float(tote.temp[event])
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Every tote must have a valid {event} timestamp."
                ) from error
            if np.isfinite(drop_time):
                drop_times.append(drop_time)

    planning_duration = max(drop_times, default=None)
    requests_per_hour = (
        request_count * 3600 / planning_duration
        if planning_duration is not None and planning_duration > 0
        else None
    )
    mean_storage_time = (
        sum(durations_by_type["storage"]) / len(durations_by_type["storage"])
        if durations_by_type["storage"]
        else None
    )
    mean_retrieval_time = (
        sum(durations_by_type["retrieval"])
        / len(durations_by_type["retrieval"])
        if durations_by_type["retrieval"]
        else None
    )
    return mean_storage_time, mean_retrieval_time, requests_per_hour


def stats(
    instance: "Instance",
    command_durations: dict[str, float],
) -> dict[str, object]:
    """Combine class-distribution and tote-cycle statistics.

    Args:
        instance: Warehouse instance whose current inventory is measured.
        command_durations: Per-request durations returned by ``HSLP``.

    Returns:
        A dictionary containing class-dispersion scores and a tuple with mean
        storage time, mean retrieval time, and requests per hour.
    """
    return {
        "class_dispersion": _class_dispersion(instance),
        "mean_cycle_time": _mean_cycle_time(command_durations, instance.totes),
    }
    