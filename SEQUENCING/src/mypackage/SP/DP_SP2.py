from typing import List
from matplotlib.figure import Figure
import numpy as np
from ..Energy_computation.navette import NavetteSegment as navette
from ..utils.global_functions import compute_moves_distance
from ..utils.objects import Tote
import math
import os

PARETO_CHOICE_STYLES = {
    "energy_min": {
        "label": "Minimum energy",
        "color": "#333333",
        "marker": "o",
        "size": 260,
    },
    "drop_time_min": {
        "label": "Minimum retrieval drop-time sum",
        "color": "#8A8A8A",
        "marker": "s",
        "size": 160,
    },
    "knee_point": {
        "label": "Knee point",
        "color": "#D9D9D9",
        "marker": "^",
        "size": 90,
    },
}

class State:

    def __init__(self,position, finish_time, 
                 energy, prev, tote,cumulative_drop_time,pdt):
        
        self.position = position
        self.finish_time = finish_time
        self.energy = energy
        self.prev = prev      # pointeur vers état précédent
        self.tote = tote  
        self.cumulative_drop_time = cumulative_drop_time
        self.pickup_drop_times = pdt
        
        
def add_candidate(front: List[State], candidate: State):
    """Keep nondominated states with compatible positions in the DP front."""
    def dominates(existing: State, other: State) -> bool:
        if existing.position != other.position:
            return False
        no_worse = (
            existing.energy <= other.energy
            and existing.cumulative_drop_time <= other.cumulative_drop_time
            and existing.finish_time <= other.finish_time
        )
        strictly_better = (
            existing.energy < other.energy
            or existing.cumulative_drop_time < other.cumulative_drop_time
            or existing.finish_time < other.finish_time
        )
        return no_worse and strictly_better

    for s in front:
        if dominates(s, candidate):
            return
    front[:] = [s for s in front if not dominates(candidate, s)]
    front.append(candidate)
    front.sort(key=lambda s: s.finish_time)
    
    

def compute_costs(
    distances: np.ndarray,
    pos: int,
    tote: Tote,
) -> tuple[float, float, float]:
    """Return energy and the execution durations of the two commands.

    The first duration is travel from the current position to the tote; the
    second is travel from the tote to its destination. Durations exclude
    cumulative finish times and waits.

    Returns:
        A tuple of total energy in kWh and the first and second command
        durations in seconds.
    """

    dx1 = compute_moves_distance(
        [(pos, tote.initial_loc.position)],
        distances,
    )
    dx2 = compute_moves_distance(
        [(tote.initial_loc.position, tote.destination_loc.position)],
        distances,
    )
    travels = [[0.0,0,0,0],[dx1, 0, 0, 0],[dx1+dx2,0,tote.weight,0]]
    masses = [0,tote.weight]#no load
    
    shuttle = navette(travels, masses, num_nav=1) 
    res = shuttle.compute_energy_segments(verbose=False)
    command_durations = np.asarray(res.T_tr_seg + res.T_pr_seg, dtype=float)
    if command_durations.shape != (2,):
        raise RuntimeError(
            "A tote route must produce exactly two command durations."
        )

    return (
        float(res.E_total_kWh),
        float(command_durations[0]),
        float(command_durations[1]),
    )

def pareto_front(states: List[State]) -> List[State]:
    """Return nondominated solutions for energy and retrieval drop-time sum.

    Intermediate DP states at different positions cannot be compared safely:
    their remaining route costs depend on their respective positions. Once
    all requests are completed, position no longer affects either objective,
    so terminal states can be filtered globally.
    """
    if not states:
        return []

    for state in states:
        if (
            not np.isfinite(state.energy)
            or not np.isfinite(state.cumulative_drop_time)
            or not np.isfinite(state.finish_time)
        ):
            raise ValueError(
                "Pareto objectives and finish times must be finite."
            )

    nondominated: List[State] = []
    for candidate_index, candidate in enumerate(states):
        is_dominated = False
        for other_index, other in enumerate(states):
            if other_index == candidate_index:
                continue
            no_worse = (
                other.energy <= candidate.energy
                and other.cumulative_drop_time
                <= candidate.cumulative_drop_time
            )
            strictly_better = (
                other.energy < candidate.energy
                or other.cumulative_drop_time
                < candidate.cumulative_drop_time
            )
            same_objectives_but_faster = (
                other.energy == candidate.energy
                and other.cumulative_drop_time
                == candidate.cumulative_drop_time
                and (
                    other.finish_time < candidate.finish_time
                    or (
                        other.finish_time == candidate.finish_time
                        and other_index < candidate_index
                    )
                )
            )
            if no_worse and (strictly_better or same_objectives_but_faster):
                is_dominated = True
                break
        if not is_dominated:
            nondominated.append(candidate)

    return sorted(nondominated, key=lambda s: (s.energy, s.cumulative_drop_time, s.finish_time))


def find_knee_point(states: List[State]) -> State:
    """Return the Pareto solution farthest from the normalized extreme chord.

    Both objectives are minimized: energy and the sum of retrieval drop times.
    The solutions are normalized independently before computing their
    perpendicular distance to the segment joining the energy-minimum and
    drop-time-minimum extremes.

    Args:
        states: Completed candidate solutions.

    Returns:
        The knee solution. If the front has one point or its two extreme
        objective points coincide, returns the fastest solution among them.

    Raises:
        ValueError: If the input contains no states or non-finite objectives.
    """
    front = pareto_front(states)
    if not front:
        raise ValueError("Cannot find a knee point on an empty Pareto front.")

    s_energy = min(
        front,
        key=lambda state: (
            state.energy,
            state.cumulative_drop_time,
            state.finish_time,
        ),
    )
    s_drop_time = min(
        front,
        key=lambda state: (
            state.cumulative_drop_time,
            state.energy,
            state.finish_time,
        ),
    )
    if (
        s_energy.energy == s_drop_time.energy
        and s_energy.cumulative_drop_time == s_drop_time.cumulative_drop_time
    ):
        return min(front, key=lambda state: state.finish_time)

    energy_range = max(state.energy for state in front) - min(
        state.energy for state in front
    )
    drop_time_range = max(
        state.cumulative_drop_time for state in front
    ) - min(
        state.cumulative_drop_time for state in front
    )
    if energy_range == 0 or drop_time_range == 0:
        return min(
            front,
            key=lambda state: (
                state.energy,
                state.cumulative_drop_time,
                state.finish_time,
            ),
        )

    energy_min = min(state.energy for state in front)
    drop_time_min = min(state.cumulative_drop_time for state in front)

    def normalized(state: State) -> tuple[float, float]:
        return (
            (state.energy - energy_min) / energy_range,
            (state.cumulative_drop_time - drop_time_min) / drop_time_range,
        )

    x1, y1 = normalized(s_energy)
    x2, y2 = normalized(s_drop_time)
    dx, dy = x2 - x1, y2 - y1
    chord_length = math.hypot(dx, dy)
    if chord_length == 0:
        return min(front, key=lambda state: state.finish_time)

    def knee_key(state: State) -> tuple[float, float, float, float]:
        x, y = normalized(state)
        distance = abs(dx * (y - y1) - dy * (x - x1)) / chord_length
        return (
            distance,
            -state.energy,
            -state.cumulative_drop_time,
            -state.finish_time,
        )

    return max(front, key=knee_key)


def select_state(states: list[State], pareto_choice: str, alpha: float = 0.5) -> State:
    """Select by energy, retrieval drop-time sum, or the Pareto knee."""
    choices = {"energy_min", "drop_time_min", "knee_point", "weighted_sum"}
    if pareto_choice not in choices:
        raise ValueError(
            f"pareto_choice must be one of {sorted(choices)}, "
            f"got {pareto_choice!r}."
        )
    front = pareto_front(states)
    if not front:
        raise ValueError("Cannot select a solution from an empty Pareto front.")
    if pareto_choice == "energy_min":
        return min(front, key=lambda state: (
            state.energy, state.cumulative_drop_time, state.finish_time
        )),front
    if pareto_choice == "drop_time_min":
        return min(front, key=lambda state: (
            state.cumulative_drop_time, state.energy, state.finish_time
        )),front
        
    if pareto_choice == "weighted_sum":
        return find_weighted_point(front,alpha),front
        
    return find_knee_point(front),front

def find_weighted_point(states:list[State],alpha=0.5):
    #find the weighted solution between minimum energy and drop-time sum
    #when they are normalized
    #alpha = 0 chooses the minimum drop-time sum
    #alpha = 1 choose the best E
    E_min = min(s.energy for s in states)
    E_max = max(s.energy for s in states)
    drop_time_min = min(s.cumulative_drop_time for s in states)
    drop_time_max = max(s.cumulative_drop_time for s in states)
    
    if drop_time_min == drop_time_max:
        return min(states, key=lambda state: state.energy)
    if E_min - E_max == 0:
        return min(states, key=lambda state: state.cumulative_drop_time)

    return min(states, key=lambda s:
        alpha * (s.energy - E_min) / (E_max - E_min)
        + (1 - alpha) * (s.cumulative_drop_time - drop_time_min)
        / (drop_time_max - drop_time_min))
    
    
def plot_pareto_front(
    front: List[State],
    output_dir: str,
    filename: str = "pareto_front.png",
    title: str | None = None,
    selected_choice: str | None = None,
) -> str:
    """Plot a Pareto front (grey scale) and highlight each selectable choice.

    The x axis is the sum of retrieval drop times and the y axis is the
    energy; both are minimized. Every front solution is drawn as a small
    open circle. ``energy_min``, ``drop_time_min`` and ``knee_point`` are then
    drawn on top, each with its own grey shade and marker.

    Args:
        front: Completed nondominated states (as returned by ``select_state``).
        output_dir: Folder where the figure is saved (created if missing).
        filename: Name of the image file.
        title: Optional figure title.
        selected_choice: Choice actually used by the solver; its legend entry
            is tagged "(selected)".

    Returns:
        The path of the saved figure.
    """
    if not front:
        raise ValueError("Cannot plot an empty Pareto front.")

    points = sorted((s.cumulative_drop_time, s.energy) for s in front)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    fig = Figure(figsize=(7.5, 5.5))
    ax = fig.subplots()

    # all the solutions of the front
    if len(points) > 1:
        ax.plot(xs, ys, color="#B0B0B0", linewidth=1, zorder=1)
    ax.scatter(
        xs,
        ys,
        s=30,
        facecolor="white",
        edgecolor="#7F7F7F",
        linewidth=1,
        label=f"Pareto front ({len(points)} solutions)",
        zorder=2,
    )

    # the three possible choices, highlighted on the front
    for zorder, (choice, style) in enumerate(
        PARETO_CHOICE_STYLES.items(), start=3
    ):
        state, _ = select_state(front, choice)
        label = style["label"]
        if choice == selected_choice:
            label += " (selected)"
        ax.scatter(
            state.cumulative_drop_time,
            state.energy,
            s=style["size"],
            marker=style["marker"],
            facecolor=style["color"],
            edgecolor="black",
            linewidth=1.3,
            label=label,
            zorder=zorder,
        )

    ax.set_xlabel("Sum of retrieval drop times (s)")
    ax.set_ylabel("Energy (kWh)")
    if title:
        ax.set_title(title)
    ax.grid(True, color="#E0E0E0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, framealpha=1.0)
    fig.tight_layout()

    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=200)
    return path

def _on_the_fly_FCFS(
    S_intervals: list[tuple[float, float]],
    distances: dict,
    S_totes: list,
    R_totes: list,
    tier: int,
):
    
    n = len(S_totes)
    m = len(R_totes)
    if len(S_intervals) != n:
        raise ValueError("Each storage tote must have one time interval.")
    
    if n == 0 and m == 0:
        return []

    storage_available_times = [interval[0] for interval in S_intervals]
    t = 0.0
    i = 0
    j = 0
    position = tier
    plan = []

    while i < n or j < m:
        # a storage request is ready and should be performed first
        if i < n and t >= storage_available_times[i]:
            # perform storage
            _, travel_to_tote, travel_to_destination = compute_costs(
                distances, position, S_totes[i]
            )
            pickup = t + travel_to_tote
            drop = pickup + travel_to_destination
            t = drop
            plan.append((S_totes[i], (pickup, drop)))
            position = S_totes[i].destination_loc.position
            i += 1
            

        # if there are still retrieval requests, perform the next retrieval
        if j < m:
            _, travel_to_tote, travel_to_destination = compute_costs(
                distances, position, R_totes[j]
            )
            pickup = t + travel_to_tote
            drop = pickup + travel_to_destination
            t = drop
            plan.append((R_totes[j], (pickup, drop)))
            position = R_totes[j].destination_loc.position
            j += 1
            continue

        # no retrieval requests left, wait for the next storage availability
        if i < n:
            t = max(t, storage_available_times[i])
            continue
        
    return plan,[]
                
            
    
def solve_on_the_fly(
    S_intervals: list[tuple[float, float]],
    distances: np.ndarray,
    S_totes: list,
    R_totes: list,
    tier: int,
    FCFS: bool = False,
    pareto_choice: str = "knee_point",
    alpha: float = 0.5,
    *,
    able_S_lateness: bool = False,
    save_pareto: bool = False,
    output_dir: str | None = None,
    pareto_filename: str | None = None,
):
    """Build an SP2 plan without retrieval-time intervals.
For the DP solution,
    ``drop_time_min`` minimizes the sum of retrieval drop times.
    With ``able_S_lateness=True``, each storage pickup deadline is extended
    by 100,000 seconds.
    """
    choices = {"energy_min", "drop_time_min", "knee_point", "weighted_sum"}
    if pareto_choice not in choices:
        raise ValueError(
            "pareto_choice must be 'energy_min', 'drop_time_min', 'weighted_sum', or "
            "'knee_point'."
        )

    n = len(S_totes)
    m = len(R_totes)
    if len(S_intervals) != n:
        raise ValueError("Each storage tote must have one time interval.")
    
    if n == 0 and m == 0:
        return  [], []

    storage_available_times = [interval[0] for interval in S_intervals]
    storage_latest_times = [interval[1] for interval in S_intervals]
    if any(
        np.isnan(earliest) or np.isnan(latest) or earliest > latest
        for earliest, latest in S_intervals
    ):
        raise ValueError(
            "Storage intervals must have ordered, non-NaN bounds."
        )
    if able_S_lateness:
        storage_latest_times = [
            latest + 1e5 for latest in storage_latest_times
        ]
    

    if FCFS:
        return _on_the_fly_FCFS(
            S_intervals, distances, S_totes, R_totes, tier
        )
    
    DP = [[[] for _ in range(m + 1)] for _ in range(n + 1)]

    start_state = State(tier,0,0,None,None,0.0,(0,0))
    DP[0][0] = [start_state]

    for i in range(n + 1):
        for j in range(m + 1):
            
            for state in DP[i][j]:
                 
                t = state.finish_time
                E = state.energy
                drop_time_cumul = state.cumulative_drop_time

                # 1) S
                if i < n:
                    e, travel_to_tote, travel_to_destination = compute_costs(
                        distances, state.position, S_totes[i]
                    )
                    wait = max(
                        0.0,
                        storage_available_times[i] - (t + travel_to_tote),
                    )
                    pickup = t + travel_to_tote + wait
                    drop = pickup + travel_to_destination
                    if pickup <= storage_latest_times[i]:
                        new_state = State(
                            S_totes[i].destination_loc.position,
                            drop,
                            E + e,
                            state,
                            S_totes[i],
                            drop_time_cumul,
                            (pickup, drop),
                        )
                        add_candidate(DP[i + 1][j], new_state)

                # 2) R
                if j < m:
                    e, travel_to_tote, travel_to_destination = compute_costs(
                        distances, state.position, R_totes[j]
                    )
                    pickup = t + travel_to_tote
                    drop = pickup + travel_to_destination
                    new_state = State(
                        R_totes[j].destination_loc.position,
                        drop,
                        E + e,
                        state,
                        R_totes[j],
                        drop_time_cumul + drop,
                        (pickup, drop),
                    )
                    add_candidate(DP[i][j+1], new_state)

    if not DP[n][m]:
        raise ValueError(
            "No feasible SP2 schedule satisfies the storage pickup intervals."
        )
    best, front = select_state(DP[n][m], pareto_choice, alpha)
     
    if save_pareto:
        plot_pareto_front(
            front,
            output_dir,
            filename=pareto_filename or f"pareto_front_tier_{tier}.png",
            title=f"SP2 Pareto front - tier {tier} ({n} storages, {m} retrievals)",
            selected_choice=pareto_choice,
        )
    
    # compute the plan of the best solution
    best_plan = []
    best_current = best

    while best_current.prev is not None:
        best_plan.append((best_current.tote,best_current.pickup_drop_times))
        best_current = best_current.prev

    best_plan.reverse()
    
    #compute the plan for all solution of the front
    plans = []
    for sol in front:
        plan = []
        current = sol
        while current.prev is not None:
                plan.append((current.tote,current.pickup_drop_times))
                current = current.prev
        
        plan.reverse()
        plans.append(plan)

    return best_plan,plans