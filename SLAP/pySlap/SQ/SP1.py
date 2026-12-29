# import numpy as np 
# import os
# from docplex.mp.model import Model
# from .profil_pos_navette import NavetteComplete
# from .profil_pos_elevator import Elevator
# from itertools import combinations
import copy
import time 
from collections import defaultdict
from pySlap.F.objects import Lift,Tote
from pySlap.F.create_instances import Instance
from pySlap.F.global_functions import compute_energy_elevator

class SP1Sol():
    """A SP1 solution that is, a dict containing the order in which each tote is loaded
    and dropped for each lift (of each aisle) and methods to compute 
    total energy and time spent by lifts in sol and to construct the solution
    A dict with keys as aisle IDs and values as tuples of (best_config, best_route, travel_time) 
    :param self: A SP1Sol
    """
    def __init__(self,sol:dict):
        """
        A SP1 solution that is, a dict containing the order in which each tote is loaded
        and dropped for each lift (of each aisle) and methods to compute 
        total energy and time spent by lifts in sol and to construct the solution
        A dict with keys as aisle IDs and values as tuples of (best_config, best_route, travel_time) 
        
        :param self: A SP1Sol
        """
        self.lifts = {}
        self.exec_times = {}
        for aisle_id in sol.keys():
            self.lifts[aisle_id] = sol[aisle_id]["Lift"]
            self.exec_times[aisle_id] = sol[aisle_id]["Execution time"]
        
        self.exec_time = sum(self.exec_times.values())
            
class SP1():

    P_FIRST_CONFIGS = {
        1: ['up', 'up', 'down', 'down'],
        2: ['up', 'down', 'up', 'down'],
        3: ['down', 'up', 'up', 'down'],
    }
    P_FIRST_ROUTES = {
        1: [[0, 2, 1, 3], [0, 1, 2, 3], [2, 0, 1, 3],
            [2, 3, 0, 1], [0, 2, 3, 1], [2, 0, 3, 1]],
        2: [[0, 1, 3, 2], [1, 0, 2, 3], [1, 0, 3, 2],
            [1, 3, 0, 2]],
        3: [[0, 3, 1, 2], [1, 2, 0, 3]],
    }
   
    def __init__(self,instance:Instance,S_totes:list[Tote]):
        """Class to solve the SP1 problem.
        """
        
        self.instance = instance
        self.aisles = self.instance.aisles#the number of aisles in the system
        self.distances = self.instance.distances#the distances between all locations i and j in an aisle (same for all aisles)
        
        #totes are dispatched between aisles according to their destination loc
        self.S_totes = S_totes
        self.dispatched_S_totes = self._dispatch_totes_among_aisles()
        
        #The different loading configurations and their corresponding routes
        self.configs = copy.deepcopy(self.P_FIRST_CONFIGS)
        self.possible_routes = copy.deepcopy(self.P_FIRST_ROUTES)
        
    def _dispatch_totes_among_aisles(self):
        dispatched_S_totes = dict()
        for aisle_id in self.aisles:
            dispatched_S_totes[aisle_id] = [tote for tote in self.S_totes if tote.destination_loc.aisle == aisle_id]   
        
        return dispatched_S_totes
        
    def _load_totes_config(self,totes:list[Tote],config:list[str],lift:Lift)->Lift:
        """
        Load the totes on lift in the given order by config
        """
        
        for i,platform in enumerate(config):
            #if there are less than 4 totes we stop loading when we have loaded all totes
            if i <= len(totes)-1:
                lift.load_tote(totes[i],platform)
                
        return lift
                
    def _follow_route(self,route:list[int],totes:list[Tote],lift:Lift)->Lift:
        """
        Compute the movements to follow the given route.
        """
        for r in route:
            try :
                tote = totes[r]
                lift.move(to = tote.destination_loc.tier)
                _ = lift.drop_tote(tote=tote)
            except : 
                continue
        lift.move(to = -1)
        return lift
            
    def _compute_config_and_route(self,totes:list[Tote])->tuple:

        best_cost = float('inf')
        best_config = None
        best_route = None
        
        for id,c in self.configs.items():
            for route in self.possible_routes[id]:
                L = Lift(aisle_id=1001, rack='right', loc=-1)
                L = self._load_totes_config(totes,c,L)
                L = self._follow_route(route,totes,L)
                
                E,T = compute_energy_elevator(L.moves,self.distances,get_time=True)
                if E < best_cost:
                    best_cost = E
                    best_config = c
                    best_route = route
                    travel_time = T
                
        return best_config, best_route

    def _solve_with_config_route(self,totes:list[Tote], config:list[str], route:list[int], return_positions:dict[Tote,tuple[int,int]]=None, lift:Lift=None)->Lift:
        """Compute the lift moves for a batch of totes using a 
        specific loading configuration and route as well as returned position of totes."""
        
        if config is None or route is None:
            raise ValueError("Both config and route must be provided.")

        if lift is None:
            lift = Lift(aisle_id=1000,rack='right',loc=-1)

        if return_positions is not None:
            allocated_positions = set()
            for tote in totes:
                
                aisle,side,tier, loc = return_positions[tote]
                if (tier,side, loc) in allocated_positions:
                    raise ValueError(f"Position ({tier}, {side}, {loc}) is assigned to multiple totes.")
                allocated_positions.add((tier, side, loc))


                # if hasattr(self.instance, 'etat') and self.instance.etat is not None:
                #     self.instance.etat.occuper(
                #         str(lift.aisle_id),
                #         lift.rack,
                #         loc,
                #         tote.product,
                #     )

        lift = self._load_totes_config(totes, config, lift)
        lift = self._follow_route(route, totes, lift)
        return lift
    
    
    def _FCFS(self,totes:list[Tote]):
        
        config = ['up','up','down','down']
        route = [0,1,2,3]
        L = Lift(aisle_id=1000,rack='right',loc=-1)
        L = self._load_totes_config(totes,config,L)
        L = self._follow_route(route,totes,L)
        
        return L
    
    def _P_first(self,totes:list[Tote]):
        """Return the loading configuration and route prioritizing low tiers.

        Among the configurations and routes allowed by SP1, choose the route
        that visits the totes in the lexicographically lowest tier order.
        For a partial batch, totes absent from the batch are ignored.
        """
        tiers = [tote.destination_loc.tier for tote in totes]
        return self._select_p_first_route(
            tiers,
            self.configs,
            self.possible_routes,
        )

    @staticmethod
    def _select_p_first_route(
        tiers: list[int],
        configs: dict[int, list[str]],
        possible_routes: dict[int, list[list[int]]],
    ) -> tuple[list[str], list[int]]:
        """Select the SP1 route with the lexicographically lowest tier order."""
        if not tiers:
            raise ValueError("At least one tote is required.")
        if len(tiers) > 4:
            raise ValueError("A lift configuration can contain at most four totes.")

        best_tier_order = None
        best_config = None
        best_route = None

        for config_id, config in configs.items():
            for route in possible_routes[config_id]:
                tier_order = tuple(
                    tiers[tote_index]
                    for tote_index in route
                    if tote_index < len(tiers)
                )
                if best_tier_order is None or tier_order < best_tier_order:
                    best_tier_order = tier_order
                    best_config = config
                    best_route = route

        return best_config, best_route


    def solve(self,method:str='Optimal', configs:list[str]=None, routes:list[int]=None, return_positions:dict[Tote]=None)->SP1Sol:
        """
        Solve SP1 for all aisles and return the solution as a dictionary.
        
        :param self: Description
        :param method: The method Optimal, FCFS, or P_first. P_first prioritizes
        totes with the lowest destination tier, subject to the available
        loading configurations and routes. FCFS loads totes in input order.
        :param configs: Optional list of loading configurations to use instead of the optimal search.
        :param routes: Optional list of routes to use together with configs.
        :return: An instance of SP1Sol containing methods and informations
        :rtype: SP1Sol
        """
        if (configs is None) ^ (routes is None):
            raise ValueError("Both configs and routes must be given together.")

        start = time.process_time()#to reset the time counter
        sol = defaultdict(list)
        
        for aisle_id in self.aisles:
            L = Lift(aisle_id=aisle_id,rack='right',loc=-1)
            sol[aisle_id] = {"Lift":None,"Execution time":0.0}
            totes = copy.copy(self.dispatched_S_totes[aisle_id])
            idx = 0
            while len(totes) > 0 :
                S = totes[0:4]#take first 4 totes (or less if not enough)
                totes = totes[4:]#remove these totes from the list
                if configs is not None and routes is not None and return_positions is not None:
                    L = self._solve_with_config_route(S, configs[aisle_id][idx], routes[aisle_id][idx],
                                                      return_positions, lift=L)
                    idx += 1                                    
                elif method == 'Optimal':
                    best_config, best_route = self._compute_config_and_route(S)
                    L = self._solve_with_config_route(S, best_config, best_route, lift=L)
                elif method == 'FCFS': 
                    L += self._FCFS(S)
                elif method == 'P_first':
                    best_config, best_route = self._P_first(S)
                    L = self._solve_with_config_route(S, best_config, best_route, lift=L)
                else : 
                    raise ValueError("Wrong method, should be Optimal, FCFS, or P_first")
            exec_time = time.process_time() - start    
            sol[aisle_id]["Lift"] = L
            sol[aisle_id]["Execution time"] = exec_time

        self.SP1_sol = SP1Sol(sol)
        
        return self.SP1_sol#returns a SP1Sol object
    
                
