# import numpy as np 
# import os
# from docplex.mp.model import Model
# from .profil_pos_navette import NavetteComplete
# from .profil_pos_elevator import Elevator
# from itertools import combinations
import copy
import time 
from collections import defaultdict
from ..utils.objects import Conveyor, Lift,Tote
from mypackage.utils.create_instances import Instance
from ..utils.global_functions import compute_energy_elevator

class SP1Sol():
    """Store the lift routes and execution times for an SP1 solution.

    Attributes:
        lifts: Mapping of aisle IDs to the corresponding lift objects.
        exec_times: Mapping of aisle IDs to their solver execution times in seconds.
        exec_time: Sum of the execution times for all aisles in seconds.
    """

    def __init__(self,sol:dict):
        """Build a solution from the per-aisle solver results.

        Args:
            sol: Mapping of aisle IDs to dictionaries containing a ``"Lift"``
                object and its ``"Execution time"`` in seconds.
        """
        self.lifts = {}
        self.exec_times = {}
        for aisle_id in sol.keys():
            self.lifts[aisle_id] = sol[aisle_id]["Lift"]
            self.exec_times[aisle_id] = sol[aisle_id]["Execution time"]
        self.availability_times = {
            aisle_id: sol[aisle_id].get("Availability times")
            for aisle_id in sol
        }
        self.start_time = {
            aisle_id: sol[aisle_id].get("Start time", 0.0)
            for aisle_id in sol
        }
        
        self.exec_time = sum(self.exec_times.values())
            
class SP1():
    """Build storage tote retrieval routes for the lift in each aisle.

    Totes are processed in batches of up to four, matching the lift capacity.
    The ``Optimal`` method selects the lowest-energy route among the configured
    loading configurations and candidate routes; ``FCFS`` uses a fixed order.
    """

    def __init__(
        self,
        instance: Instance,
        wave: int = None,
        conveyor: Conveyor | None = None,
        equilibrate: list[float]|None = None
    ):
        """Initialize SP1 for an instance or one of its storage waves.

        Args:
            instance: Warehouse instance providing totes, aisle count, and distances.
            wave: Optional index of the storage wave to solve. When omitted, all
                storage totes are considered.
        """
        self.instance = instance
        self.nb_aisles = self.instance.nb_aisles#the number of aisles in the system
        self.distances = self.instance.distances#the distances between all locations i and j in an aisle (same for all aisles)
        
        #totes are dispatched between aisles according to their destination loc
        self.S_totes = self.instance.S_totes if wave is None else self.instance.S_waves[wave]
        self.conveyor = conveyor
        self.equilibrate = equilibrate
        if self.conveyor is not None:
            arrival_times = self.conveyor.solve(self.S_totes)
        elif self.equilibrate is not None:
            arrival_times = self.equilibrate
        self._arrival_by_tote_identity = {
            id(tote): arrival_time
            for tote, arrival_time in zip(self.S_totes, arrival_times)
        }
        self.dispatched_S_totes = self._dispatch_totes_among_aisles()
        
       
        #The different loading configurations and their corresponding routes
        self.configs = {1:['up','up','down','down'],2:['up','down','up','down'],
                   3:['down','up','up','down']}
        self.possible_routes = {1:[[0,2,1,3],[0,1,2,3],[2,0,1,3],[2,3,0,1],[0,2,3,1],[2,0,3,1]],#first config routes
                        2:[[0,1,3,2],[1,0,2,3],[1,0,3,2],[1,3,0,2]],#second config routes
                        3:[[0,3,1,2],[1,2,0,3]]}#third config routes
        
    def _dispatch_totes_among_aisles(self)->dict:
        """Group storage totes by the aisle of their destination.

        Returns:
            dict: Mapping of aisle IDs to lists of destination totes.
        """
        dispatched_S_totes = dict()
        for aisle_id in range(1,self.nb_aisles+1):
            dispatched_S_totes[aisle_id] = [tote for tote in self.S_totes if tote.destination_loc.aisle == aisle_id]   
        
        return dispatched_S_totes
        
    def _load_totes_config(self,totes:list[Tote],config:list[str],lift:Lift)->None:
        """Load a tote batch onto the lift according to a platform configuration.

        Args:
            totes: Totes to load, in the order associated with the configuration.
            config: Platform assignment for each tote (``"up"`` or ``"down"``).
            lift: Lift to modify.
        """
        
        for i,platform in enumerate(config):
            #if there are less than 4 totes we stop loading when we have loaded all totes
            if i <= len(totes)-1:
                lift.load_tote(totes[i],platform)
                
    def _follow_route(self,route:list[int],totes:list[Tote],lift:Lift)->None:
        """Move the lift to each tote destination in route order and unload it.

        Routes are defined for four totes. Indices greater than or equal to the
        batch size are ignored to support a final batch containing fewer totes.
        Every tote in the batch must otherwise appear exactly once.

        Args:
            route: Tote indices in drop-off order.
            totes: Tote batch loaded on the lift.
            lift: Lift to move and unload.

        Raises:
            ValueError: If the route repeats, omits, or negatively indexes a
                tote in the batch, or if the lift cannot drop a tote as requested.

        """
        active_route = []
        for index in route:
            if index < 0:
                raise ValueError(f"Route indices must be non-negative; got {index}.")
            if index < len(totes):
                active_route.append(index)

        expected_indices = set(range(len(totes)))
        if len(active_route) != len(set(active_route)) or set(active_route) != expected_indices:
            raise ValueError(
                "The route must contain each tote in the batch exactly once."
            )

        for index in active_route:
            tote = totes[index]
            lift.move(to=tote.destination_loc.tier)
            lift.drop_tote(tote=tote)
        lift.move(to = -1)

            
    def _compute_config_and_route(self,totes:list[Tote])->tuple:
        """Select the lowest-energy configured route for a tote batch.

        Args:
            totes: Batch of up to four totes to evaluate.

        Returns:
            tuple: The selected platform configuration and drop-off route.
        """

        best_cost = float('inf')
        best_config = None
        best_route = None
        
        for id,c in self.configs.items():
            for route in self.possible_routes[id]:
                L = Lift(aisle_id=1001,side='right',position=-1)
                self._load_totes_config(totes,c,L)
                self._follow_route(route,totes,L)
                
                energy = compute_energy_elevator(
                    L.moves, self.distances, get_time=False
                )
                if energy is None:
                    raise RuntimeError("Could not compute energy for an SP1 route.")
                if energy < best_cost:
                    best_cost = energy
                    best_config = c
                    best_route = route
                
        if best_config is None or best_route is None:
            raise RuntimeError("No feasible SP1 configuration and route were found.")
        return best_config, best_route
    
    
    def _FCFS(self,totes:list[Tote],L:Lift)->None:
        """Load and unload a tote batch using the fixed FCFS order.

        Args:
            totes: Batch of up to four totes.
            L: Lift to modify.
        """
        
        config = ['up','up','down','down']
        route = [0,1,2,3]
        self._load_totes_config(totes,config,L)
        self._follow_route(route,totes,L)
        
    
    def _optimal(self,totes:list[Tote],L:Lift)->None:
        """Load and unload a tote batch using the minimum-energy candidate route.

        Args:
            totes: Batch of up to four totes.
            L: Lift to modify.
        """
        best_config, best_route = self._compute_config_and_route(totes)
        self._load_totes_config(totes,best_config,L)
        self._follow_route(best_route,totes,L)

    def solve(self,method:str='Optimal')->SP1Sol:
        """Solve SP1 for every aisle and assemble the resulting lift routes.

        Args:
            method: Route selection strategy, either ``"Optimal"`` or ``"FCFS"``.

        Raises:
            ValueError: If ``method`` is not supported.

        Returns:
            SP1Sol: Solution containing one lift route and execution time per aisle.
        """
       
        sol = defaultdict(list)
        
        for aisle_id in range(1,self.nb_aisles+1):
            aisle_start = time.process_time()
            L = Lift(aisle_id=aisle_id,side='right',position=-1)
            sol[aisle_id] = {
                "Lift": None,
                "Execution time": 0.0,
                "Availability times": None,
                "Start time": 0.0,
            }
            totes = copy.copy(self.dispatched_S_totes[aisle_id])
            batch_arrivals = []
            batch_start_move_indices = []
            while len(totes) > 0 :
                S = totes[0:4]#take first 4 totes (or less if not enough)
                totes = totes[4:]#remove these totes from the list
                batch_start_move_indices.append(len(L.moves))
                batch_arrivals.append(
                    max(
                        self._arrival_by_tote_identity[id(tote)]
                        for tote in S
                    )
                )
                if method == 'Optimal':
                    self._optimal(S,L)
                elif method == 'FCFS': 
                    self._FCFS(S,L)
                else : 
                    raise ValueError("Wrong method, should be Optimal or FCFS")
            if batch_arrivals:
                availability_times = [float("nan")] * len(L.moves)
                for batch_index in range(1, len(batch_arrivals)):
                    preceding_move_index = (
                        batch_start_move_indices[batch_index] - 1
                    )
                    availability_times[preceding_move_index] = (
                        batch_arrivals[batch_index]
                    )
                sol[aisle_id]["Availability times"] = availability_times
                sol[aisle_id]["Start time"] = batch_arrivals[0]
            exec_time = time.process_time() - aisle_start
            sol[aisle_id]["Lift"] = L
            sol[aisle_id]["Execution time"] = exec_time

        self.SP1_sol = SP1Sol(sol)
        
        return self.SP1_sol#returns a SP1Sol object
    
                
