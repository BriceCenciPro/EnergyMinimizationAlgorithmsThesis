import numpy as np
import time
from docplex.mp.model import Model
from collections import defaultdict
from typing import TYPE_CHECKING, Sequence

from mypackage.utils.simulation import Simul
from ..Energy_computation.navette import NavetteSegment as navette
import copy
from ..utils.objects import Shuttle,Tote
from ..utils.global_functions import (
    compute_energy_shuttle,
    compute_moves_distance,
    total_completion_time_cartons,
    total_lateness_cartons,
)
from mypackage.utils.create_instances import Instance

if TYPE_CHECKING:
    from .SP3 import SP3Sol

SAFE_MAX = 1e10 #to simulate infinite values


def _apply_availability_to_previous_move(
    availability_times: list[float],
    availability_time: float,
    start_time: float,
) -> float:
    if np.isnan(availability_time):
        return start_time
    if availability_times:
        previous_availability = availability_times[-1]
        availability_times[-1] = (
            availability_time
            if np.isnan(previous_availability)
            else max(previous_availability, availability_time)
        )
    else:
        start_time = max(start_time, availability_time)
    return start_time


def _move_with_availability(
    shuttle: Shuttle,
    destination: int,
    availability_times: list[float],
    availability_time: float,
    start_time: float,
) -> float:
    previous_move_count = len(shuttle.moves)
    shuttle.move(to=destination)
    if len(shuttle.moves) > previous_move_count:
        availability_times.append(availability_time)
    else:
        start_time = _apply_availability_to_previous_move(
            availability_times,
            availability_time,
            start_time,
        )
    return start_time


class SP2Sol():
    
    def __init__(self,sol:defaultdict):
        self.aisles = list(range(1,len(sol.keys())+1))
        self.tiers = list(range(1,len(sol[1].keys())+1))
        self.availability_times = {aisle : {tier : sol[aisle][tier]['Availability times'] for tier in self.tiers} for aisle in self.aisles}
        self.start_time = {aisle : {tier : sol[aisle][tier]['Start time'] for tier in self.tiers} for aisle in self.aisles}
        self.sol = sol
        self.exec_times = {aisle : {tier : sol[aisle][tier]['Execution time'] for tier in self.tiers} for aisle in self.aisles}
        self.shuttles = {aisle : {tier : sol[aisle][tier]['Shuttle'] for tier in self.tiers} for aisle in self.aisles}
        self.exec_time = sum(self.exec_times[aisle][tier] for aisle in self.aisles for tier in self.tiers)
        try :
            self.constructed_plans = {aisle : {tier : sol[aisle][tier]['Constructed plans'] for tier in self.tiers} for aisle in self.aisles}
        except:
            pass
      

def post_process_SP2(
    instance: Instance,
    sp2_solution: SP2Sol,
    sp3_solution: "SP3Sol",
    max_delay_seconds: float = 30.0,
    due_date_sets: Sequence[Sequence[float]] | None = None,
) -> tuple[SP2Sol, "SP3Sol"]:
    """Advance the latest tote in each SP3 subset through its SP2 shuttle route.

    SP2 and SP3 timestamps are recomputed for each earlier insertion position.
    The best position is retained only if it does not increase carton lateness
    for any supplied due-date set. Totes from completed subsets are kept ahead
    of subsequent insertions so their simulated SP2 times are not shifted
    afterward.
    """
    from ..utils.simulation import Simul

    if not np.isfinite(max_delay_seconds) or max_delay_seconds < 0:
        raise ValueError("max_delay_seconds must be finite and non-negative.")

    objective_due_date_sets = (
        [list(due_dates) for due_dates in due_date_sets]
        if due_date_sets is not None
        else [[tote.due_date for tote in instance.R_totes]]
    )
    if not objective_due_date_sets:
        raise ValueError("At least one due-date set is required.")
    if any(
        len(due_dates) != len(instance.R_totes)
        for due_dates in objective_due_date_sets
    ):
        raise ValueError("Each due-date set must match the retrieval tote count.")

    def carton_lateness_scores() -> list[float]:
        original_due_dates = [tote.due_date for tote in instance.R_totes]
        try:
            scores = []
            for due_dates in objective_due_date_sets:
                for tote, due_date in zip(instance.R_totes, due_dates):
                    tote.due_date = due_date
                scores.append(total_lateness_cartons(instance.R_totes))
            return scores
        finally:
            for tote, due_date in zip(instance.R_totes, original_due_dates):
                tote.due_date = due_date


    subsets_to_process = sp3_solution.subsets
    if not subsets_to_process:
        raise ValueError("The SP3 solution must contain at least one subset.")

    storage_ids = {tote.id for tote in instance.S_totes}
    shuttle_simulator = Simul(None, instance.distances)

    def install_order(aisle: int, tier: int, tote_order: list[Tote]) -> None:
        shuttle = sp2_solution.shuttles[aisle][tier]
        shuttle.reset()
        availability_times = []
        start_time = 0.0

        def apply_availability(availability_time: float) -> None:
            nonlocal start_time
            if np.isnan(availability_time):
                return
            if availability_times:
                previous = availability_times[-1]
                availability_times[-1] = (
                    availability_time
                    if np.isnan(previous)
                    else max(previous, availability_time)
                )
            else:
                start_time = max(start_time, availability_time)

        for tote in tote_order:
            if tote.id in storage_ids:
                availability_time = float(tote.temp["drop_SP1"])
                if not np.isfinite(availability_time):
                    raise ValueError(
                        f"Storage tote {tote.id!r} has no finite SP1 drop time."
                    )
            else:
                availability_time = np.nan

            previous_move_count = len(shuttle.moves)
            shuttle.move(to=tote.initial_loc.position)
            if len(shuttle.moves) > previous_move_count:
                availability_times.append(availability_time)
            else:
                apply_availability(availability_time)

            shuttle.load_tote(tote)
            previous_move_count = len(shuttle.moves)
            shuttle.move(to=tote.destination_loc.position)
            if len(shuttle.moves) > previous_move_count:
                availability_times.append(np.nan)
            shuttle.drop_tote()

        sp2_solution.availability_times[aisle][tier] = availability_times
        sp2_solution.start_time[aisle][tier] = start_time
        sp2_solution.sol[aisle][tier]["Availability times"] = availability_times
        sp2_solution.sol[aisle][tier]["Start time"] = start_time

    def simulate_shuttle(aisle: int, tier: int) -> None:
        shuttle_simulator._shuttle(
            sp2_solution.shuttles[aisle][tier],
            start_time=sp2_solution.start_time[aisle][tier],
            availability_times=sp2_solution.availability_times[aisle][tier],
        )

    def refresh_sp3_times() -> None:
        sp3_solution._update_availability_times()
        Simul(sp3_solution, instance.distances).process()

    def subset_spread(subset: list[Tote]) -> float:
        drop_times = np.asarray(
            [tote.temp["drop_SP2"] for tote in subset],
            dtype=float,
        )
        if not np.all(np.isfinite(drop_times)):
            raise ValueError("Every tote in an SP3 subset needs a finite SP2 drop time.")
        return float(np.max(drop_times) - np.min(drop_times))

    Simul(sp2_solution, instance.distances).process()
    refresh_sp3_times()
    accepted_lateness_scores = carton_lateness_scores()

    processed_tote_ids = set()
    for subset in subsets_to_process:
        if len(subset) < 2 or subset_spread(subset) <= max_delay_seconds:
            processed_tote_ids.update(tote.id for tote in subset)
            continue

        late_tote = max(subset, key=lambda tote: tote.temp["drop_SP2"])
        aisle = late_tote.initial_loc.aisle
        tier = late_tote.initial_loc.tier
        if (
            aisle not in sp2_solution.shuttles
            or tier not in sp2_solution.shuttles[aisle]
        ):
            raise ValueError(
                f"No SP2 shuttle is available for tote {late_tote.id!r}."
            )

        shuttle = sp2_solution.shuttles[aisle][tier]
        original_shuttle_moves = shuttle.moves
        original_shuttle_position = shuttle.current_position
        original_shuttle_content = shuttle.content
        original_availability_times = sp2_solution.availability_times[aisle][tier]
        original_start_time = sp2_solution.start_time[aisle][tier]
        original_order = [
            move[2] for move in shuttle.moves if len(move) == 3
        ]
        tote_position = next(
            (
                index
                for index, tote in enumerate(original_order)
                if tote.id == late_tote.id
            ),
            None,
        )
        if tote_position is None:
            raise ValueError(
                f"Tote {late_tote.id!r} is missing from its SP2 shuttle route."
            )

        protected_positions = [
            index
            for index, tote in enumerate(original_order)
            if tote.id in processed_tote_ids
        ]
        earliest_position = (
            max(protected_positions) + 1 if protected_positions else 0
        )

        current_spread = subset_spread(subset)
        current_late_drop = float(late_tote.temp["drop_SP2"])
        current_rank = (
            sum(accepted_lateness_scores),
            max(accepted_lateness_scores),
            current_spread > max_delay_seconds,
            current_spread,
            current_late_drop,
        )
        best_order = original_order
        best_rank = current_rank
        best_position = tote_position

        for candidate_position in range(earliest_position, tote_position):
            candidate_order = list(original_order)
            candidate_order.insert(
                candidate_position,
                candidate_order.pop(tote_position),
            )
            install_order(aisle, tier, candidate_order)
            simulate_shuttle(aisle, tier)
            refresh_sp3_times()
            candidate_lateness_scores = carton_lateness_scores()
            if any(
                candidate > accepted + 1e-9
                for candidate, accepted in zip(
                    candidate_lateness_scores, accepted_lateness_scores
                )
            ):
                continue

            candidate_spread = subset_spread(subset)
            candidate_rank = (
                sum(candidate_lateness_scores),
                max(candidate_lateness_scores),
                candidate_spread > max_delay_seconds,
                candidate_spread,
                float(late_tote.temp["drop_SP2"]),
            )
            if candidate_rank < best_rank:
                best_order = candidate_order
                best_rank = candidate_rank
                best_position = candidate_position

        if best_position != tote_position:
            install_order(aisle, tier, best_order)
        else:
            shuttle.moves = original_shuttle_moves
            shuttle.current_position = original_shuttle_position
            shuttle.content = original_shuttle_content
            sp2_solution.availability_times[aisle][tier] = (
                original_availability_times
            )
            sp2_solution.start_time[aisle][tier] = original_start_time
            sp2_solution.sol[aisle][tier]["Availability times"] = (
                original_availability_times
            )
            sp2_solution.sol[aisle][tier]["Start time"] = original_start_time
        simulate_shuttle(aisle, tier)
        refresh_sp3_times()
        accepted_lateness_scores = carton_lateness_scores()

        processed_tote_ids.update(tote.id for tote in subset)

    return sp2_solution, sp3_solution
        
    
        

def solve_SP2_with_completion_time(instance, SP2_sol, SP3_sol, completion_time):
    """Return a target-meeting schedule, or the best completion found."""
    if not np.isfinite(completion_time) or completion_time < 0:
        raise ValueError("completion_time must be finite and non-negative.")

    constructed_plans = {
        aisle: {
            tier: SP2_sol.constructed_plans[aisle][tier][1:]
            for tier in SP2_sol.tiers
        }
        for aisle in SP2_sol.aisles
    }

    def snapshot_schedule():
        return {
            (aisle, tier): (
                SP2_sol.shuttles[aisle][tier],
                SP2_sol.availability_times[aisle][tier],
                SP2_sol.start_time[aisle][tier],
            )
            for aisle in SP2_sol.aisles
            for tier in SP2_sol.tiers
        }

    def install_plan(aisle, tier, plan):
        shuttle, availability_times, start_time = plan
        SP2_sol.shuttles[aisle][tier] = shuttle
        SP2_sol.availability_times[aisle][tier] = availability_times
        SP2_sol.start_time[aisle][tier] = start_time
        SP2_sol.sol[aisle][tier]["Shuttle"] = shuttle
        SP2_sol.sol[aisle][tier]["Availability times"] = availability_times
        SP2_sol.sol[aisle][tier]["Start time"] = start_time

    def restore_schedule(schedule):
        for (aisle, tier), plan in schedule.items():
            install_plan(aisle, tier, plan)

    def simulate_schedule() -> float:
        Simul.reset_pickup_drop_times(instance.R_totes)
        Simul(SP3_sol, instance.distances).process()
        Simul(SP2_sol, instance.distances).process()
        SP3_sol._update_availability_times()
        Simul(SP3_sol, instance.distances).process()
        return total_completion_time_cartons(instance.R_totes)

    completion = simulate_schedule()
    best_completion = completion
    best_schedule = snapshot_schedule()
    while completion > completion_time:
        selected_tier = None
        max_difference = -float("inf")
        for subset in SP3_sol.subsets:
            if not subset:
                continue
            last_tote = max(
                subset,
                key=lambda tote: tote.temp["drop_SP2"]
            )

            first_tote = min(
                subset,
                key=lambda tote: tote.temp["drop_SP2"]
            )

            difference = (
                last_tote.temp["drop_SP2"]
                - first_tote.temp["drop_SP2"]
            )
            aisle = last_tote.initial_loc.aisle
            tier = last_tote.initial_loc.tier
            if (
                constructed_plans.get(aisle, {}).get(tier)
                and difference > max_difference
            ):
                max_difference = difference
                selected_tier = (aisle, tier)

        if selected_tier is None:
            selected_tier = next(
                (
                    (aisle, tier)
                    for aisle in SP2_sol.aisles
                    for tier in SP2_sol.tiers
                    if constructed_plans[aisle][tier]
                ),
                None,
            )
        if selected_tier is None:
            restore_schedule(best_schedule)
            simulate_schedule()
            return SP2_sol

        aisle, tier = selected_tier
        plan = constructed_plans[aisle][tier].pop(0)
        install_plan(aisle, tier, plan)

        completion = simulate_schedule()
        if completion < best_completion:
            best_completion = completion
            best_schedule = snapshot_schedule()

    return SP2_sol
        
        
def solve_with_completion_time_improved(
    instance: Instance,
    sp2_solution: SP2Sol,
    sp3_solution: "SP3Sol",
    completion_time: float,
) -> SP2Sol:
    """Reduce SP2 energy while respecting the carton completion-time target.

    The function evaluates every one-tier Pareto-plan replacement using the
    full SP2/SP3 simulation. If the current schedule is infeasible, it chooses
    the lowest-energy feasible neighbor, or otherwise the neighbor with the
    earliest completion time. Once feasible, it accepts only feasible
    replacements that improve the energy/completion-time pair. This produces
    a one-tier local optimum; it does not guarantee a global optimum across
    combinations of multiple tiers.
    """
    if not np.isfinite(completion_time) or completion_time < 0:
        raise ValueError("completion_time must be finite and non-negative.")
    if not hasattr(sp2_solution, "constructed_plans"):
        raise ValueError("SP2 solution must contain its constructed plans.")

    plan_options = {}
    for aisle in sp2_solution.aisles:
        for tier in sp2_solution.tiers:
            plans = sp2_solution.constructed_plans[aisle][tier]
            for plan in plans:
                if len(plan) != 3:
                    raise ValueError(
                        "Each constructed SP2 plan must contain a shuttle, "
                        "availability times, and a start time."
                    )
            plan_options[(aisle, tier)] = plans

    def move_payload_signature(payload):
        if hasattr(payload, "id"):
            return ("tote", payload.id)
        if isinstance(payload, (list, tuple)):
            return tuple(
                move_payload_signature(item) for item in payload
            )
        return payload

    def plan_signature(shuttle, availability_times, start_time):
        moves = tuple(
            (
                move[0],
                move[1],
                move_payload_signature(move[2]) if len(move) > 2 else None,
            )
            for move in shuttle.moves
        )
        availability = tuple(
            None if np.isnan(float(value)) else float(value)
            for value in (availability_times or [])
        )
        return moves, availability, float(start_time)

    def current_signature(aisle, tier):
        return plan_signature(
            sp2_solution.shuttles[aisle][tier],
            sp2_solution.availability_times[aisle][tier],
            sp2_solution.start_time[aisle][tier],
        )

    def install_plan(aisle, tier, plan):
        shuttle, availability_times, start_time = plan
        sp2_solution.shuttles[aisle][tier] = shuttle
        sp2_solution.availability_times[aisle][tier] = availability_times
        sp2_solution.start_time[aisle][tier] = start_time
        sp2_solution.sol[aisle][tier]["Shuttle"] = shuttle
        sp2_solution.sol[aisle][tier]["Availability times"] = (
            availability_times
        )
        sp2_solution.sol[aisle][tier]["Start time"] = start_time

    def simulate_schedule() -> tuple[float, float]:
        Simul.reset_pickup_drop_times(instance.R_totes)
        Simul(sp3_solution, instance.distances).process()
        sp2_energy, _, _ = Simul(
            sp2_solution,
            instance.distances,
        ).process()
        sp3_solution._update_availability_times()
        Simul(sp3_solution, instance.distances).process()
        carton_completion = total_completion_time_cartons(instance.R_totes)
        if not np.isfinite(sp2_energy) or not np.isfinite(carton_completion):
            raise ValueError(
                "The simulated SP2 energy and carton completion time "
                "must be finite."
            )
        return float(sp2_energy), float(carton_completion)

    energy, completion = simulate_schedule()
    best_completion = completion
    tolerance = 1e-9

    while True:
        candidates = []
        for (aisle, tier), plans in plan_options.items():
            active_signature = current_signature(aisle, tier)
            considered_signatures = {active_signature}
            current_plan = (
                sp2_solution.shuttles[aisle][tier],
                sp2_solution.availability_times[aisle][tier],
                sp2_solution.start_time[aisle][tier],
            )
            for plan in plans:
                signature = plan_signature(*plan)
                if signature in considered_signatures:
                    continue
                considered_signatures.add(signature)

                install_plan(aisle, tier, plan)
                try:
                    candidate_energy, candidate_completion = (
                        simulate_schedule()
                    )
                finally:
                    install_plan(aisle, tier, current_plan)

                best_completion = min(best_completion, candidate_completion)
                candidates.append(
                    (
                        candidate_energy,
                        candidate_completion,
                        aisle,
                        tier,
                        plan,
                    )
                )

        if completion <= completion_time + tolerance:
            improving_candidates = [
                candidate
                for candidate in candidates
                if candidate[1] <= completion_time + tolerance
                and (
                    candidate[0] < energy - tolerance
                    or (
                        abs(candidate[0] - energy) <= tolerance
                        and candidate[1] < completion - tolerance
                    )
                )
            ]
            if not improving_candidates:
                break
            selected = min(
                improving_candidates,
                key=lambda candidate: (candidate[0], candidate[1]),
            )
        else:
            feasible_candidates = [
                candidate
                for candidate in candidates
                if candidate[1] <= completion_time + tolerance
            ]
            if feasible_candidates:
                selected = min(
                    feasible_candidates,
                    key=lambda candidate: (candidate[0], candidate[1]),
                )
            else:
                improving_candidates = [
                    candidate
                    for candidate in candidates
                    if candidate[1] < completion - tolerance
                ]
                if not improving_candidates:
                    raise ValueError(
                        "The completion-time target was not reached: no "
                        "one-tier Pareto-plan replacement improves the "
                        f"schedule (target={completion_time:.2f}, "
                        f"best observed={best_completion:.2f})."
                    )
                selected = min(
                    improving_candidates,
                    key=lambda candidate: (candidate[1], candidate[0]),
                )

        energy, completion, aisle, tier, selected_plan = selected
        install_plan(aisle, tier, selected_plan)

    energy, completion = simulate_schedule()
    if completion > completion_time + tolerance:
        raise RuntimeError(
            "The final SP2 schedule no longer satisfies the completion-time "
            f"target (target={completion_time:.2f}, "
            f"completion={completion:.2f})."
        )
    return sp2_solution


class TransportProblem():
    
    def __init__(
        self,
        S_totes: list[Tote],
        R_totes: list[Tote],
        locs: list[int],
        tier: int,
        distances: np.ndarray,
        coordinates: dict,
    ):
        
        #LOCS AND DISTANCES
        self.locs = locs #the locs of the current tier 
        self.tier = tier #the int num of the tier 
        self.coordinates = coordinates
        self.distances = distances
        
        #NODES,ARCS AND PARAMETERS
        self.V1 = None #the first set of nodes in the bipartite graph (storages)
        self.V2 = None #the second set of nodes in the bipartite graph (retrievals)
        self.supply = None #supply available for v1 in V1
        self.demand = None #demand needed for v2 in V2
        self.S_totes = S_totes #the totes to store in the tier
        self.R_totes = R_totes #the totes to retrieve from the tier
        self.arcs = None #the arcs (v1,v2) in the bipartite graph
        self.arcs_id = None #the arcs (i,j) with i being the ith v1 in V1
        #COSTS
        self.D = None #distance costs for arcs
        self.E = None #energy costs for arcs
        self.T = None #time costs for arcs
        
        self._init_parameters()
        
    #PRIVATE METHODS    
    def _define_nodes(self):
        """
        This function defines the set of nodes V1 and V2 in the bipartite graph according to
        the storage/retrieval totes and compute the supply and demand for each of them.
        Directly modify attributes of the instance.
        
        :param self: instance of SP2
        
        """
        #VS is the virtual location where the shuttle starts, b't is the virtual location where totes are dropped after retrieval and before being stored, bn is the virtual location where totes are dropped after retrieval and when there is no more storage to do
        self.V1 = ["VS"] + [s.id for s in self.S_totes] + ["b't"] + ["bn"]
        self.V2 = [r.id for r in self.R_totes] + ["bt"] + ["VE"]
        
        self.supply = [1]*(len(self.S_totes)+1) + [len(self.R_totes)-1] + [1]#set the nb of departures from VS =1, S_i =1, b'_t =len(R)-1 (because of b_n) , b_n = 1
        self.demand = [1]*len(self.R_totes) + [len(self.S_totes)] + [1]# set the nb of arrivals from R_j = 1, b_t = S, VE=1
        
    def _define_arcs(self,pretreat:bool =True):
        """
        Defines the arcs (labels and int id) in the bipartite graph according to V1
        and V2. If pretreat is set to True, some arcs are removed according to 
        infeasibility (cost = infty). Directly modify the attributes of instance.
        
        :param self: instance of SP2
        :param pretreat: can be True or False, if True some arcs are removed due to infeasibility
        :type pretreat: bool
        
        """
    
        self.arcs = []
        self.arcs_id = []
        for i,v1 in enumerate(self.V1):
            for j,v2 in enumerate(self.V2):
                if pretreat:
                    if self.E[i,j] != SAFE_MAX:#ON PEUT RAJOUTER DU PRETRAITEMENT ET MEME AVEC UNE FONCTION TIERCE
                        self.arcs_id.append((i,j))
                        self.arcs.append((v1,v2))
                    else :
                        continue 
                else :
                    self.arcs_id.append((i,j))
                    self.arcs.append((v1,v2))

    def _define_TP_distances(self):
        """
        Defines the distance of each arc (i,j) in the form of a numpy.array where
        np.array[i,j] = distance. 
        Costs are floats and the attribute D of the instance is directly modify.
        To avoid infty costs for certain arcs, SAFE_MAX is used to set prohibitive
        large distances.
        
        :param self: instance of SP2
        """
        #distances costs are : VS --> R_j = d ; VS --> b_t = 0 ; VS --> VE = infty
        #S_i --> R_j = d ; S_i --> b_t = d ; S_i --> VE = infty, except for the last S_i
        #b'_t --> R_j = d ; b'_t --> b_t = 0 ; b'_t --> VE = infty ; b_n --> R_j = infty  
        #b_n --> b_t = 0 ; b_n --> VE = 0
        
       
        self.D = np.empty(shape=(len(self.S_totes)+3,len(self.R_totes)+2))

        def distance(source, destination):
            return compute_moves_distance(
                [(source, destination)],
                self.distances,
            )

        #VS
        self.D[0,:] = [
            distance(self.tier, r.initial_loc.position)
            for r in self.R_totes
        ] + [0, SAFE_MAX]
        #S_i
        for i,s in enumerate(self.S_totes):
            if s == self.S_totes[-1]:
                #last storage request can be linked to VE
                l1 = [
                    distance(s.destination_loc.position, r.initial_loc.position)
                    for r in self.R_totes
                ]
                l2 = [distance(s.destination_loc.position, self.tier)]#-->b_t
                l3 = [0]#-->VE we want to allow S_m to VE
                self.D[i+1,:] = l1+l2+l3
            else : 
                l1 = [
                    distance(s.destination_loc.position, r.initial_loc.position)
                    for r in self.R_totes
                ]#-->R_j
                l2 = [distance(s.destination_loc.position, self.tier)]#-->b_t
                l3 = [SAFE_MAX]#-->VE
                self.D[i+1,:] = l1+l2+l3
    
        #b'_t
        self.D[len(self.S_totes)+1,:] = [
            distance(self.tier, r.initial_loc.position)
            for r in self.R_totes
        ] + [0, SAFE_MAX]
        #b_n
        self.D[len(self.S_totes)+2,:] = [SAFE_MAX]*len(self.R_totes) + [0] + [0]
                        
    def _define_TP_costs(self):
        """
        Define the energy and time cost for each arc (i,j) in a numpy array. 
        The costs are in the form np.array[i,j] = cost where i and j are vertices indices.
        The corresponding attributes of the instance are directly modified.
        All feasible, non-zero arc distances are simulated as successive shuttle
        commands, then each command's segment energy and duration are mapped back
        to their corresponding arc.
        
        :param self: instance of SP2
        """
        self.E,self.T = copy.deepcopy(self.D),copy.deepcopy(self.D)
        valid_arcs = (self.D != SAFE_MAX) & (self.D != 0)
        if not np.any(valid_arcs):
            return

        arc_distances = self.D[valid_arcs]
        travel = np.zeros((arc_distances.size + 1, 4), dtype=float)
        travel[1:, 0] = np.cumsum(arc_distances)
        masses = np.zeros(arc_distances.size, dtype=float)

        shuttle = navette(travel, masses, num_nav=1)
        result = shuttle.compute_energy_segments(verbose=False)
        self.E[valid_arcs] = result.E_tr_seg * shuttle.Joule_kWh
        self.T[valid_arcs] = result.T_tr_seg

    def _transform_TP_sol(self,sol:dict|np.ndarray,sol_format:str)->list:
        """
        Given a TP solution, the solution format depends on the method used to solve the TP. 
        This function returns the arcs taken in the TP solution (empty travels) in the 
        form of a list of edges [(v1,v2),...,(vn,vm)]. The aim is to have a formated 
        list of arcs to use in _construct_route(), independant from the TP solution format.
        
        :param sol: the TP solution obtained by using any method implemented. dict[(i,j)] = 0 or 1 if solved via docplex, np.array X[i,j] = q if solved via NSGA2
        :type sol: Union[dict,np.array]
        :param sol_format: The method used to solve TP. Should be one of the following method
        NSGA2, DOCPLEX
        :type sol_format: str
        :return: The list of edges (v1,v2) in chosen in the TP solution
        :rtype: list
        """
        edges = []
        if sol_format == 'NSGA2':
            #sol is a np.array with sol[i,j] the number of products sent from i to j 
            #where i and j are indices of v1 and v2
            
            for i in range(sol.shape[0]):
                for j in range(sol.shape[1]):
                    if sol[i,j] > 0:
                        edges += [(i,j)]*int(sol[i,j])#if X[i,j] > 1, meaning that the edge is taken several times, we have to add several times the edge (i,j)

            #convert indices to node names
            edges = [(self.V1[edge[0]],self.V2[edge[1]]) for edge in edges]
        elif sol_format == 'DOCPLEX':
            for x,val in sol.items():
                if val > 0.5:#if the arc (v1,v2) is chosen
                    name_list = x.name.split('-')#variable is of the form x_v1_v2
                    edge_name = (name_list[1],name_list[2])# (v1,v2)
                    edge_list = [edge_name]*int(val)# add (v1,v2) int(x.solution_value) times
                    edges.extend(edge_list)
            
        return edges   
    
    def _construct_route(self, edges:list,shuttle:Shuttle):
        
        """
        From a TP solution formated with _transform_sol, constructs the whole shuttle's route
        based on the construction proof in VandenBerg, the function modifies the shuttle 
        object directly by performing moves, loads and drops. 
        
        :param self: instance of SP2
        :param edges: The list of edges (formated with _transform_TP_sol)
        :type edges: list
        :param shuttle: An instance of Shuttle to perform moves
        :type shuttle: Shuttle
        """
        
        current_node = 'VS'#shuttle starts at the virtual location VS
        S_not_visited = [s.id for s in self.S_totes] #keep track of requests not yet served
        R_not_visited = [r.id for r in self.R_totes]
        availability_times = []#keep track of the time when each tote is available for the next operation (either storage or retrieval)
        start_time = 0.0
        #we iteratively choose an empty edge (and next perform the corresponding loaded move) from edges until all edges have been used
        while len(edges) > 0 :
            #the edges with current_node as start or end point
            L = [edge for edge in edges if (edge[0] == current_node) or (edge[1] == current_node)]
            
            if current_node == 'VS' or current_node[0] == 'S':
                start,arrival = L[0]#we take the only edge available
                if current_node[0] == 'S' and arrival == 'VE':
                    current_node = arrival
                    edges.remove(L[0])
                    continue
                #we get the current location of the arrival which can be bt or R_j or VE
                if arrival in ['bt','VE']:
                    j = self.tier
                elif arrival[0] == 'R':    
                    j = [tote.initial_loc.position for tote in self.R_totes if (tote.id == arrival)][0]
                
                #move and update current position, remove traversed edge
                start_time = _move_with_availability(
                    shuttle, j, availability_times, np.nan, start_time
                )
                current_node = arrival
                edges.remove(L[0])
            
            elif current_node[0] == 'R':
                #load the tote to retrieve at current position R_j and bring it back to b'_t
                tote = [tote for tote in self.R_totes if (tote.id == current_node)][0]
                shuttle.load_tote(tote)
                start_time = _move_with_availability(
                    shuttle, self.tier, availability_times, np.nan, start_time
                )
                _ = shuttle.drop_tote()
                R_not_visited.remove(current_node)#update the list of retrievals not yet done
                if len(R_not_visited) > 0:
                    current_node = "b't"
                else :
                    current_node = 'bn'
                    
            elif current_node == "b't": 
                #we select the first empty travel to R_j if there are still retrievals to do
                #otherwise we go to bt to continue storages
                start,arrival = L[0]
                #we get the current location of the arrival which can be bt or R_j
                j = self.tier if arrival == 'bt' else [tote.initial_loc.position for tote in self.R_totes if (tote.id == arrival)][0]
                start_time = _move_with_availability(
                    shuttle, j, availability_times, np.nan, start_time
                )
                current_node = arrival
                edges.remove(L[0])
            
            elif current_node == "bt":
                s = S_not_visited[0]#we take the first storage not done yet
                tote = [tote for tote in self.S_totes if (tote.id == s)][0]
                j = tote.destination_loc.position#get the location where the tote s must be stored
                start_time = _apply_availability_to_previous_move(
                    availability_times,
                    tote.temp['drop_SP1'],
                    start_time,
                )
                shuttle.load_tote(tote)#load it from bt
                start_time = _move_with_availability(
                    shuttle, j, availability_times, np.nan, start_time
                )#move to its final location
                current_node = s
                _ = shuttle.drop_tote()
                S_not_visited.remove(s)
                
            elif current_node == "bn":
                #bn goes only to VE or to bt to continue storing
                edge = L[0]
                start_time = _move_with_availability(
                    shuttle, self.tier, availability_times, np.nan, start_time
                )
                current_node = edge[1]
                edges.remove(edge)
                
        return shuttle,availability_times,start_time

    def _TP_model(self,obj:str='Energy',eps:float=None,priorities:list=None):
        """
        Set the docplex model of the transportation problem with the given objective.
        
        :param self: Description
        :param obj: A string that is either Energy, Makespan or Both
        :type obj: str
        :param eps: A float representing the epsilon value to put into constraint one of 
        the objective (Makespan here)
        :type eps: float
        :param priorities: Describe the priorities if both objectives are solved
        (see docplex doc)
        :type priorities: list
        """
        
        mdl = Model('TP')
        #variables
        x = mdl.integer_var_dict([(i,j) for i in self.V1 for j in self.V2], name=lambda k: f"x-{k[0]}-{k[1]}")
        #supply constraints
        mdl.add_constraints(mdl.sum(x[i,j] for j in self.V2) <= self.supply[self.V1.index(i)] for i in self.V1)
        #demand constraints
        mdl.add_constraints(mdl.sum(x[i,j] for i in self.V1) == self.demand[self.V2.index(j)] for j in self.V2)
        if eps != None :
            mdl.add_constraint(mdl.sum(self.T[self.V1.index(i),self.V2.index(j)]*x[i,j] for i in self.V1 for j in self.V2)<= eps, ctname='epsilon')
        
        if obj == 'Energy':
            f = mdl.sum(self.E[self.V1.index(i),self.V2.index(j)]*x[i,j] for i in self.V1 for j in self.V2)
            mdl.set_objective("min", f) 
        elif obj == 'Makespan':
            f = mdl.sum(self.T[self.V1.index(i),self.V2.index(j)]*x[i,j] for i in self.V1 for j in self.V2)
            mdl.set_objective("min", f) 
        elif obj == 'Both':
            #need priorities if both objectives are set
            f1 = mdl.sum(self.E[self.V1.index(i),self.V2.index(j)]*x[i,j] for i in self.V1 for j in self.V2)
            f2 = mdl.sum(self.T[self.V1.index(i),self.V2.index(j)]*x[i,j] for i in self.V1 for j in self.V2)
            mdl.set_multi_objective('min',[f1,f2],priorities)
        else : 
            print('not a valid objective function')
            
        
        return mdl

    #PUBLIC METHODS
    def _init_parameters(self,pretreat:bool=True):
        """
        Method used to define all nodes, arcs and costs of the transport problem 
        associated with the SP2 instance. Should be called once at the beginning before
        any solve and since no attribute is modified during any solve, it is not necessary
        to init parameters between different solve with different methods.
        
        :param self: instance of SP2
        :param preatreat: set to True if one want to remove some (well-chosen) arcs to reduce 
        computational effort 
        :type preatreat: bool
        """
        
        self._define_nodes()
        self._define_TP_distances()
        self._define_TP_costs()
        self._define_arcs(pretreat)
        

class SingleObjTP(TransportProblem):
    def __init__(self, S_totes:list[Tote], R_totes:list[Tote], locs:list[int],
                 aisle:int,tier:int,distances:np.ndarray,coordinates:dict):
        self.shuttle = Shuttle(aisle_id=aisle,tier=tier,position=tier)
        self.trivial_sol = self._trivial_solve(S_totes,R_totes) 
        if self.trivial_sol is None :
            #create and initialize all parameters for TP
            super().__init__(S_totes, R_totes, locs, tier,distances,coordinates)
            self.model = super()._TP_model(obj='Energy')
        
    def _trivial_solve(self,S_totes,R_totes):
        """To solve the SP2 problem in the tier if there are either : no 
        storages/retrievals or both."""  
        availability_times = []
        start_time = 0.0
        st_time = time.process_time()
        if (len(S_totes)==0 or len(R_totes)==0) and (len(S_totes + R_totes) > 0) : 
            for tote in S_totes+R_totes:
                start_time = _move_with_availability(
                    self.shuttle,
                    tote.initial_loc.position,
                    availability_times,
                    tote.temp['drop_SP1'],
                    start_time,
                )
                self.shuttle.load_tote(tote)
                start_time = _move_with_availability(
                    self.shuttle,
                    tote.destination_loc.position,
                    availability_times,
                    np.nan,
                    start_time,
                )
                self.shuttle.drop_tote()
            
            exec_time = time.process_time() - st_time
            return dict(
                zip(
                    ("Shuttle", "Availability times", "Start time", "Execution time"),
                    (self.shuttle, availability_times, start_time, exec_time),
                )
            )
        elif len(S_totes) == 0 and len(R_totes) == 0 :
            return {
                "Shuttle": self.shuttle,
                "Availability times": None,
                "Start time": 0.0,
                "Execution time": 0.0,
            }
        else:
            return None
            
    def _FCFS(self,cycle:str = 'DC'):
        """Solve the single objective TP with First Come First Serve method. 
        Storages are done in order of the given list. Retrievals are first sorted by increasing
        due dates and then, whenever it is possible, the shuttle performs the first storage with 
        the first retrieval of the list in DC. If SC is passed in parameter, 
        the shuttle first perform a storage, then a retrieval and so on until no requests remain.
        """
        
        try : 
            S = sorted(self.S_totes, key = lambda t:t.temp['drop_SP1'])# store back the totes according arrival times
        except :
            S = self.S_totes#store back the totes according to the given order
        R = sorted(self.R_totes,key= lambda t:t.due_date)#retrieve the totes according due dates
        N = len(S)
        M = len(R)  
        availability_times = []
        start_time = 0.0
        route_sol = []
        if cycle == 'DC' :
            for i,s_tote in enumerate(S):
                
                start_time = _move_with_availability(
                    self.shuttle,
                    self.tier,
                    availability_times,
                    s_tote.temp['drop_SP1'],
                    start_time,
                )
                self.shuttle.load_tote(s_tote)
                start_time = _move_with_availability(
                    self.shuttle,
                    s_tote.destination_loc.position,
                    availability_times,
                    np.nan,
                    start_time,
                )
                _ = self.shuttle.drop_tote()
                route_sol.append((s_tote.id,None))
                
                try : 
                    r_tote = R[i]
                    start_time = _move_with_availability(
                        self.shuttle,
                        r_tote.initial_loc.position,
                        availability_times,
                        np.nan,
                        start_time,
                    )
                    self.shuttle.load_tote(r_tote)
                    start_time = _move_with_availability(
                        self.shuttle,
                        r_tote.destination_loc.position,
                        availability_times,
                        np.nan,
                        start_time,
                    )
                    _ = self.shuttle.drop_tote()
                    route_sol.append((s_tote.id,r_tote.id))
                    
                except :
                    pass
                
            #if there are more retrievals than storages we continue in SC 
            if M > N :
                for j in range(N,M):
                    r_tote = R[j]
                    start_time = _move_with_availability(
                        self.shuttle,
                        r_tote.initial_loc.position,
                        availability_times,
                        np.nan,
                        start_time,
                    )
                    self.shuttle.load_tote(r_tote)
                    start_time = _move_with_availability(
                        self.shuttle,
                        r_tote.destination_loc.position,
                        availability_times,
                        np.nan,
                        start_time,
                    )
                    _ = self.shuttle.drop_tote()
                    route_sol.append((None,r_tote.id))
            
        elif cycle == 'SC' :
            i,j = 0,0
            while i < N or j < M :
                if i < N :
                    s_tote = S[i]
                    start_time = _move_with_availability(
                        self.shuttle,
                        self.tier,
                        availability_times,
                        s_tote.temp['drop_SP1'],
                        start_time,
                    )
                    self.shuttle.load_tote(s_tote)
                    start_time = _move_with_availability(
                        self.shuttle,
                        s_tote.destination_loc.position,
                        availability_times,
                        np.nan,
                        start_time,
                    )
                    _ = self.shuttle.drop_tote()
                    start_time = _move_with_availability(
                        self.shuttle,
                        self.tier,
                        availability_times,
                        np.nan,
                        start_time,
                    )
                    route_sol.append((s_tote.id,None))
                    i+=1
                if j < M :
                    r_tote = R[j]
                    start_time = _move_with_availability(
                        self.shuttle,
                        r_tote.initial_loc.position,
                        availability_times,
                        np.nan,
                        start_time,
                    )
                    self.shuttle.load_tote(r_tote)
                    start_time = _move_with_availability(
                        self.shuttle,
                        r_tote.destination_loc.position,
                        availability_times,
                        np.nan,
                        start_time,
                    )
                    _ = self.shuttle.drop_tote()
                    route_sol.append((None,r_tote.id))
                    j+=1
                    
            
        else : 
            raise ValueError("Wrong cycle, please choose among DC or SC to solve single objective TP with FCFS method")
        
        return self.shuttle,availability_times,start_time
     
                
    def solve(self,method='MILP',cycle:str='DC')->dict:
        """
        Method used to solve the single objective transportation model with 
        the docplex implementation. Returns a docplex solution object.
        
        :param self: SingleObjTP instance
        :param method: The method to solve the TP problem. Should be either MILP or FCFS
        :type method: str
        :param cycle: The cycle to use for the FCFS method. Should be either 'DC' or 'SC'
        :type cycle: str
        """
        st_time = time.process_time()
        if self.trivial_sol is not None : 
            return self.trivial_sol
        
        elif method == 'MILP':
            sol = self.model.solve()
            edges = self._transform_TP_sol(sol.as_dict(),sol_format='DOCPLEX')
            shuttle,availability_times,start_time = self._construct_route(
                edges,self.shuttle
            )#modify directly the shuttle in place
            
        elif method == 'FCFS':
            shuttle,availability_times,start_time = self._FCFS(cycle=cycle)
        else: 
            raise ValueError("Wrong method, please choose among MILP or FCFS to solve single objective TP")
        exec_time = time.process_time() - st_time
        return dict(
            zip(
                ("Shuttle", "Availability times", "Start time", "Execution time"),
                (shuttle, availability_times, start_time, exec_time),
            )
        )
class ConstrainedPDPWTW():
    def __init__(self,locs:list[int],aisle:int,tier:int,coordinates:dict,S_totes:list[Tote],
                 R_totes:list[Tote],distances:np.ndarray):
        """
        The class to solve the constrained PDPWTW for one shuttle/tier
        Note that if no intervals are given, there are computed according
        to each pickup and drop times (for SP1 and SP3). If no such pickup and drop times
        are known an error message is raised. If no permutation is given, the retrieval order
        is assumed to be the one of R_totes. Otherwise, totes are sorted according to permutation
        Note that S_totes are stored according to the first in first out principles. 
        
        :param self: Description
        :param locs: Description
        :type locs: list[int]
        :param tier: Description
        :type tier: int
        :param S_totes: Description
        :type S_totes: list[Tote]
        :param R_totes: Description
        :type R_totes: list[Tote]
        :param kwargs: Description
        """
        self.aisle = aisle
        self.locs = locs#the locs in the current tier
        self.tier = tier #the current tier
        self.coordinates = coordinates
        self.distances = distances
        self.S_totes = S_totes
        self.R_totes = R_totes
        self.shuttle = Shuttle(aisle_id=100,tier=self.tier,position=self.tier)
        
    def _compute_S_intervals(self) -> list[tuple[float, float]]:
        S_intervals = []
        for i,tote in enumerate(self.S_totes):
            #for the two last totes, no upper bound
            if i<(len(self.S_totes)-2):
                S_intervals.append((tote.temp['drop_SP1'],self.S_totes[i+2].temp['drop_SP1'])) 
            else : 
                S_intervals.append((tote.temp['drop_SP1'],SAFE_MAX)) 
        return S_intervals   
    
    def _sort_retrievals(self,R_totes:list[Tote],FCFS:bool=False)->list:
        """
        Sort the retrieval totes in R according to a perm list.
        
        :param self: instance of SP2
        :param perm: A list indicating the order they should be retrieved. perm is a list of indices.
        :type perm: list
        :return: A list of tote ids sorted by the perm list
        :rtype: list
        """
        try:
            return sorted(R_totes, key= lambda tote: tote.temp['pick_SP3'])
        except:
            if FCFS :
                return sorted(R_totes, key= lambda tote: tote.due_date)
            else:
                raise ValueError('No pick for SP3 !')
    
    def _sort_storages(self,S_totes:list[Tote]):
        
        return sorted(S_totes, key= lambda tote: tote.temp['drop_SP1'])
  
    def _construct(self,plan):
        self.shuttle = Shuttle(
            aisle_id=100,
            tier=self.tier,
            position=self.tier,
        )
        availability_times = []
        start_time = 0.0

        def apply_availability_to_previous_move(availability_time):
            nonlocal start_time
            if np.isnan(availability_time):
                return

            if availability_times:
                previous_availability = availability_times[-1]
                availability_times[-1] = (
                    availability_time
                    if np.isnan(previous_availability)
                    else max(previous_availability, availability_time)
                )
            else:
                start_time = max(start_time, availability_time)

        storage_ids = {storage.id for storage in self.S_totes}
        for tote, _ in plan:
            availability_time = (
                tote.temp['drop_SP1'] if tote.id in storage_ids else np.nan
            )
            previous_move_count = len(self.shuttle.moves)
            self.shuttle.move(to = tote.initial_loc.position)
            if len(self.shuttle.moves) > previous_move_count:
                availability_times.append(availability_time)
            else:
                apply_availability_to_previous_move(availability_time)

            self.shuttle.load_tote(tote=tote)
            previous_move_count = len(self.shuttle.moves)
            self.shuttle.move(to=tote.destination_loc.position)
            if len(self.shuttle.moves) > previous_move_count:
                availability_times.append(np.nan)
            _ = self.shuttle.drop_tote()

        return self.shuttle,availability_times,start_time
        
    def _DP(
        self,
        FCFS: bool = False,
        pareto_choice: str = "knee_point",
        able_S_lateness: bool = False,
        save_pareto: bool = False,
        output_dir: str | None = None,
        pareto_filename: str | None = None,
        alpha: float = 0.5,
    ):
        from .DP_SP2 import solve_on_the_fly
        st_time = time.process_time()
        self.S_totes = self._sort_storages(self.S_totes)
        self.R_totes = self._sort_retrievals(self.R_totes,FCFS)
        self.S_intervals = self._compute_S_intervals()
        
        best_plan,plans = solve_on_the_fly(
            self.S_intervals,
            self.distances,
            self.S_totes,
            self.R_totes,
            self.tier,
            FCFS,
            pareto_choice,
            alpha=alpha,
            able_S_lateness=able_S_lateness,
            save_pareto=save_pareto,
            output_dir=output_dir,
            pareto_filename=pareto_filename
        )
        constructed_plans = []
        for plan in plans:
            shuttle, availability_times, start_time = self._construct(plan)
            constructed_plans.append((shuttle, availability_times, start_time))

        exec_time = time.process_time() - st_time
        if best_plan != None :   
            shuttle, availability_times, start_time = self._construct(best_plan)
            return dict(zip(["Shuttle","Availability times",
                             "Start time", "Constructed plans", "Execution time"],
                            [shuttle, availability_times,start_time,constructed_plans,exec_time]))
             
        else :
            return {"Shuttle" : self.shuttle,"Availability times" : None,
                    "Start time": 0.0, "Execution time": 0.0}
           
    
    def solve(
        self,
        method: str = 'FCFS',
        pareto_choice: str = "knee_point",
        able_S_lateness: bool = False,
        save_pareto: bool = False,
        alpha: float = 0.5,
        output_dir: str | None = None,
        pareto_filename: str | None = None,
    ) -> dict:
        """Method used to solve the constrained PDPWTW
        with the chosen method. 

        Args:
            method: ``'FCFS'`` to use the fixed order, or another value to
                optimize over feasible request orders.
            pareto_choice: Terminal Pareto-front selection criterion:
                ``'energy_min'``, ``'drop_time_min'``, or ``'knee_point'``.
            ordered_pairing: If true, serve each storage followed by the
                retrieval with the same index, then serve any surplus requests.
            able_S_lateness: If true, extend each storage pickup deadline by
                100,000 seconds.
            alpha: The weight for the weighted sum criterion.

        Returns:
            The shuttle route, availability times, start time, and execution
            time.

        Raises:
            ValueError: If ``pareto_choice`` is not supported.
        """
        if pareto_choice not in {
            "energy_min",
            "drop_time_min",
            "knee_point",
            "weighted_sum",
        }:
            raise ValueError(
                "pareto_choice must be 'energy_min', 'drop_time_min', 'weighted_sum', or "
                "'knee_point'."
            )
        return self._DP(
            FCFS= (method == 'FCFS'),
            pareto_choice=pareto_choice,
            able_S_lateness=able_S_lateness,
            save_pareto=save_pareto,
            output_dir=output_dir,
            pareto_filename=pareto_filename,
            alpha=float(alpha),
        )
        


    
class SP2():
    
    def __init__(self,instance:Instance,method:str,wave:int=None):
        """
        Class used to solve SP2 problem (for one shuttle). Using a formulation as a Transport Problem
        or the Constrained PDPWTW.
        
        :param self: Description
        :param instance: Description
        :type instance: Instance
        :param method: Must be either PDPWTW or TP
        :type method: str
        
        :Optional parameters (**kwargs): 
            S_intervals : list=None
            permutation: list=None
            
            
        """
        
        self.instance = instance
        #LOCS AND DISTANCES
        self.nb_aisles = self.instance.nb_aisles
        self.locs = self.instance.locs #the locs of the current tier 
        self.locations = self.instance.locations#the locations as objects ImmutableLocation
        self.tiers = self.instance.tiers #the int num of the tiers 
        self.coordinates = self.instance.coordinates 
        self.distances = self.instance.distances
    
        self.S_totes = self.instance.S_totes if wave is None else self.instance.S_waves[wave] #the totes to store in the tier
        self.R_totes = self.instance.R_totes if wave is None else self.instance.R_waves[wave] #the totes to retrieve from the tier
        self.method = method
        self.dispatched_locs = self._dispatch_locs_among_aisles_and_tiers()
        self.dispatched_Stotes,self.dispatched_Rtotes = self._dispatch_totes_among_aisles_and_tiers()
        self.SP2_sol = None
        #For each aisle, and each tier of each aisle, we formulate the problem as a TP or
        #PDPWTW
        self.models = dict()
        for aisle in range(1,self.nb_aisles+1):
            self.models[aisle] = dict()
            for tier in self.tiers:
                if self.method == 'TP':
                    self.models[aisle][tier] = SingleObjTP(self.dispatched_Stotes[aisle][tier],self.dispatched_Rtotes[aisle][tier],
                                                      self.dispatched_locs[aisle][tier],aisle,tier,self.distances,self.coordinates)
               
                elif self.method == 'PDPWTW':
                    self.models[aisle][tier] = ConstrainedPDPWTW(self.dispatched_locs[aisle][tier],aisle,tier,
                                                                 self.coordinates,self.dispatched_Stotes[aisle][tier],
                                                                 self.dispatched_Rtotes[aisle][tier],
                                                                 self.distances)

                else : 
                    raise ValueError("The number of objectives and/or the methods called are incompatibles")
    
    def _dispatch_locs_among_aisles_and_tiers(self):
        """Method to assign each location of the instance to an aisle and a tier.
        """
        dispatched_locs = dict()
        for aisle in range(1,self.nb_aisles+1):
            dispatched_locs[aisle] = dict()
            for tier in self.tiers:
                dispatched_locs[aisle][tier] = [loc.position for loc in self.locations if (loc.tier == tier) and (loc.aisle == aisle) and (loc.side == 'right')]
                
        return dispatched_locs
    
    def _dispatch_totes_among_aisles_and_tiers(self):
        """Method to assign each tote to an aisle and a tier
        """
        dispatched_Stotes = dict()
        dispatched_Rtotes = dict()
        for aisle in range(1,self.nb_aisles+1):
            dispatched_Stotes[aisle] = dict()
            dispatched_Rtotes[aisle] = dict()
            for tier in self.tiers:
                dispatched_Stotes[aisle][tier] = [tote for tote in self.S_totes if (tote.initial_loc.aisle == aisle) and (tote.initial_loc.tier == tier)]
                dispatched_Rtotes[aisle][tier] = [tote for tote in self.R_totes if (tote.initial_loc.aisle == aisle) and (tote.initial_loc.tier == tier)]
    
        return dispatched_Stotes,dispatched_Rtotes
    
    def solve(
        self,
        method: str,
        cycle: str = 'DC',
        pareto_choice: str = "knee_point",
        alpha: float = 0.5,
        able_S_lateness: bool = False,
        save_pareto: bool = False,
        output_dir: str | None = None,
        pareto_filename: str | None = None,
    ) -> SP2Sol:
        """
        Method used to solve SP2 problem. If aisles and tiers are given, solely
        solved the corresponding aisles and tiers in the entire system. 

        For the PDPWTW method, ``ordered_pairing=True`` executes each storage
        followed by the retrieval at the same sorted-list index, then executes
        any surplus requests as single commands.
        ``able_S_lateness=True`` extends each storage pickup deadline by
        100,000 seconds for the DP method.
        """

        SP2_sol = defaultdict(lambda: defaultdict(list))
        for aisle in range(1,self.nb_aisles+1):
            for tier in self.tiers:
                if self.method == "TP":
                    sol = self.models[aisle][tier].solve(method=method,cycle=cycle)
                elif self.method == "PDPWTW" :
                    sol = self.models[aisle][tier].solve(
                        method=method,
                        pareto_choice=pareto_choice,
                        able_S_lateness=able_S_lateness,
                        save_pareto=save_pareto,
                        output_dir=output_dir,
                        pareto_filename=pareto_filename,
                        alpha=float(alpha),
                    )
                
                SP2_sol[aisle][tier] = sol
                
        
        self.SP2_sol = SP2Sol(SP2_sol)
        return self.SP2_sol
 