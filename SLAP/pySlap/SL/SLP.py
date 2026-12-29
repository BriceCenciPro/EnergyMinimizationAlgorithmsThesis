from pySlap.F.create_instances import Instance, InstanceMatrix
from pySlap.F.objects import Tote, Lift,Position
from pySlap.F.global_functions import (
    compute_energy_elevator,compute_energy_shuttle,
    distance_positions)
from pySlap.SL.affinity_criteria import (
    class_criterion,
    prob_criterion,
    E_criterion,
)
import numpy as np 
import time 
import copy 
from collections import defaultdict,Counter
from scipy.optimize import linear_sum_assignment


class SLP1_2():
    
   
    def __init__(self,instance:Instance,storages:list[Tote],heuristic:str='min',retrievals:list[Tote]=None):
        """Class to solve determine the returned storage positions of totes assigned to 
        each aisle of the instance. The returned positions are determined based on the
        current state of the instance, the Savoye rules and the chosen energy heuristic. 
        
        Args:
            instance (Instance): The instance to be solved.
            storages_to_aisles (dict[int, list[Tote]]): A dictionary mapping each aisle to the list of totes assigned to it.
            heuristic (str): The energy heuristic to be used for determining the returned storage positions.
            retrievals (list[Tote]): The list of totes to be retrieved during the same wave
        """
        self.allowed_methods = ['MES', 'CNR', 'RIL','AMES','Savoye']
        if heuristic not in self.allowed_methods:
            raise ValueError(f"Invalid heuristic. Should be one of {self.allowed_methods}. Got {heuristic} instead.")
        self.heuristic = heuristic

        #Instance informations
        self.instance = instance
        self.aisles = instance.aisles
        self.tiers = instance.tiers
        self.distances = instance.distances#the distances between all positions i and j in an aisle (same for all aisles)
        
        self.storages = storages
        self.retrievals = retrievals 
        
        #All the available tiers and their open positions
        self.opens_in_tiers = self._initialize_open_positions()
        self.possible_tiers = self._compute_possible_tiers()
    
        #The different loading configurations and their corresponding routes
        self.configs = {1:['up','up','down','down'],2:['up','down','up','down'],
                   3:['down','up','up','down']}
        
        self.possible_routes = {1:[[0,2,1,3],[0,1,2,3],[2,0,1,3],[2,3,0,1],[0,2,3,1],[2,0,3,1]],
                        2:[[0,1,3,2],[1,0,2,3],[1,0,3,2],[1,3,0,2]],
                        3:[[0,3,1,2],[1,2,0,3]]}
        
    def dispatch_among_aisles(self):
        """
            Dispatch the list of totes among aisles according to Savoye rules and current state
            of the instance. If the dedicated strategy is used, totes are dispatched amon aisles according
            their initial position.
            
            Savoye rules are the following : 
            Among all aisles with at least one open position, choose the aisle with the least number of 
            product references of the same class with a tolerance threshold. If tied, choose the aisle
            with the least number of totes of the same product reference. If tied, choose the aisle with 
            the least number of totes.

        Args:
            instance (Instance): an instance of the warehouse
            storages (list[Tote]): the list of totes to be stored back in the warehouse

        Returns:
            dict: A dictionary containing the energy and time results for each stage.
        """
        storages_to_aisles = defaultdict(list)
        aisles = []
        #for each aisle, compute the nb of open positions, the number of each product class etc
        for aisle in self.instance.aisles:
            opens = self.instance.etat.open_positions_in_aisle(aisle)
            if not opens:#don't add a full aisle
                continue
            nb = len(self.instance.etat.positions_in_aisle(aisle))
            products = self.instance.etat.products_in_aisle(aisle)
            occ = Counter([self.instance.products_to_classes[p] for p in products])
            aisles.append([aisle, occ['A'], occ['B'], occ['C'], occ['D'], 
                        nb, len(opens)])
            
        #for each storage, find the best aisle according Savoye rules
        for s in self.storages:
            #for dedicated strategy, totes are stored back in their initial aisle
            if self.heuristic == 'RIL':
                storages_to_aisles[s.initial_loc.aisle].append(s)
                continue
                
            if s.product in self.instance.classes_to_products['A']:
                aisles.sort(key=lambda tup: (tup[1],tup[-2]))
                k = 1
                
            elif s.product in self.instance.classes_to_products['B']:
                aisles.sort(key=lambda tup: (tup[2],tup[-2]))
                k = 2
                        
            elif s.product in self.instance.classes_to_products['C']:
                aisles.sort(key=lambda tup: (tup[3],tup[-2]))
                k = 3
            
            elif s.product in self.instance.classes_to_products['D']:
                aisles.sort(key=lambda tup: (tup[4],tup[-2]))
                k = 4
            #select the chosen aisle and update its stats by adding the storage characteristics
            aisle = aisles[0][0]
            storages_to_aisles[aisle].append(s)
            aisles[0][k] += 1#increase nb of same class products
            aisles[0][-2] += 1#increase nb of products
            aisles[0][-1] -= 1#decrease nb of open positions
            if aisles[0][-1] == 0:#remove aisle if full
                aisles.pop(0)  
                
        return storages_to_aisles   

    def _load_totes_config(self,totes:list[Tote],config:list[str],lift:Lift)->Lift:
        """Load the totes on lift in the given order by config
                

        Args:
            totes (list[Tote]): The list of totes to be loaded onto the lift.
            config (list[str]): The loading configuration specifying the order of loading ('up' or 'down').
            lift (Lift): The lift object to which the totes will be loaded.

        Returns:
            Lift: the lift object after loading the totes according to the specified configuration.
        """
        
        for i,platform in enumerate(config):
            #if there are less than 4 totes we stop loading when we have loaded all totes
            if i <= len(totes)-1:
                lift.load_tote(totes[i],platform)
                
        return lift
                
    def _follow_route(self,totes:list[Tote],route:list[int],positions:dict[Tote, tuple],lift:Lift)->Lift:
        """Compute the movements of the lift to follow the given route.

        Args:
            totes (list[Tote]): The list of totes to be moved.
            route (list[int]): The route to follow.
            positions (dict[Tote, tuple]): A dictionary mapping each tote to its position.
            lift (Lift): The lift object to move.

        Returns:
            Lift: The lift object after following the route.
        """
        for r in route:
            try :
                tote = totes[r]
                lift.move(to = positions[tote][0])
                _ = lift.drop_tote(tote=tote)
            except : 
                continue
        lift.move(to = -1)
        return lift
    
    def _initialize_open_positions(self)->dict[tuple[int, int],list[Position]]:
        """Return open positions indexed by aisle and tier.

        Returns:
            A mapping from ``(aisle, tier)`` to open positions.
        """
        opens_in_tiers = {}
        for aisle in self.aisles:
            for tier in self.tiers:
                opens = self.instance.etat.open_positions_in_tier(aisle, tier)
                if opens:
                    opens_in_tiers[(aisle, tier)] = opens
        return opens_in_tiers
    
    def _compute_possible_tiers(self)->list[tuple]:
        """Based on the current state of the instance, returns a list of tuples 
        containing the tier, number of products of each class, total number of products, 
        and number of open positions for each tier.

        Returns:
            list[tuple]: A list of tuples containing the tier, number of products of each class, total number of products, and number of open positions for each tier.
        """
        possible_tiers = []
        for aisle in self.aisles:
            for tier in self.tiers:
                opens = self.opens_in_tiers.get((aisle, tier), [])
                if not opens:
                    continue

                tier_positions = self.instance.etat.positions_in_tier(aisle, tier)
                products = self.instance.etat.products_in_tier(aisle, tier)
                occ = Counter(
                    self.instance.classes_to_products.get(product, "D")
                    for product in products
                )
                possible_tiers.append(
                    (
                        aisle,
                        tier,
                        occ.get("A", 0),
                        occ.get("B", 0),
                        occ.get("C", 0),
                        occ.get("D", 0),
                        len(tier_positions),
                        len(opens),
                    )
                )

        return possible_tiers
    
    def _update_possible_tiers_after_assignment(
        self, aisle: int, tier: int, tote: Tote
    ) -> None:
        """Given a tier and a tote, update the possible_tiers list to reflect 
        the new state after reserving a position for the tote in that tier. Remove 
        the tier from possible_tiers if there are no more open positions."""
        for idx, tier_info in enumerate(self.possible_tiers):
            if tier_info[:2] != (aisle, tier):
                continue

            tier_values = list(tier_info)
            tier_values[6] += 1#update total number of products
            class_rank = {'A': 2, 'B': 3, 'C': 4, 'D': 5}
            product_class = self.instance.products_to_classes[tote.product]
            tier_values[class_rank[product_class]] += 1#update number of products of that class
            tier_values[-1] = max(0, tier_values[-1] - 1)#update number of open positions
            self.possible_tiers[idx] = tuple(tier_values)
            if tier_values[-1] == 0:
                self.possible_tiers.pop(idx)
            return

    def _reserve_position(self,aisle:int, side:str, tier:int, position:int)-> None:
        """Given a tier and a position, pop the position from the opens_in_tiers dictionary.
        The position is now reserved for a tote and cannot be chosen again
        ."""
        aisle_tier = (aisle, tier)
        if aisle_tier not in self.opens_in_tiers:
            return

        for pos in self.opens_in_tiers[aisle_tier]:
            if getattr(pos, 'loc', None) == position and getattr(pos, 'rack', None) == side and getattr(pos, 'aisle', None) == aisle:
                self.opens_in_tiers[aisle_tier].remove(pos)
                break
        else:
            raise ValueError(f"Position {position} not available in tier {tier} on {side} rack.")

    def _compute_k_first_possible_positions(self,totes:list[Tote],k:int=4,aisle:int|None=None)->dict[Tote,list[tuple[int,str,int,int]]]:
        """Given a list of totes, computes the k first tiers and positions ((tier,position)=loc)
        in which they can be stored according to Savoye rules and current state of
        the instance. Returns a dictionnary with totes as keys.

        Args:
            totes (list[Tote]): A list of totes.
            k (int, optional): Number of possible positions to consider for each tote. Defaults to 4
            because 4 can be stored simultaneously and then, with one open position
            per tier, 4 tiers are needed.

        Returns:
            dict[Tote,list[tuple[int,int]]]: A dictionary with totes as keys and lists of possible positions as values.
        """
        tote_locs = defaultdict(list)
        if not totes:
            return tote_locs
        selected_aisle = aisle if aisle is not None else totes[0].current_loc.aisle
        local_possible_tiers = [
            tier_info for tier_info in self.possible_tiers
            if tier_info[0] == selected_aisle
        ]

        for s in totes:
            #for each tote, sort the possible tiers based on the nb of products of same classes
            #and the total number of products in the tier. The idea is to fill tiers if 
            #the minimum number of products of the same class.
            if s.product in self.instance.classes_to_products['A']:
                local_possible_tiers = sorted(local_possible_tiers, key=lambda tup: (tup[2], tup[-2]))
            elif s.product in self.instance.classes_to_products['B']:
                local_possible_tiers = sorted(local_possible_tiers, key=lambda tup: (tup[3], tup[-2]))
            elif s.product in self.instance.classes_to_products['C']:
                local_possible_tiers = sorted(local_possible_tiers, key=lambda tup: (tup[4], tup[-2]))
            elif s.product in self.instance.classes_to_products['D']:
                local_possible_tiers = sorted(local_possible_tiers, key=lambda tup: (tup[5], tup[-2]))
            else:
                local_possible_tiers = sorted(local_possible_tiers, key=lambda tup: (tup[6], tup[-2]))

            #for the first k best tiers
            for tier_info in local_possible_tiers[:k]:
                aisle, tier = tier_info[:2]
                open_positions = self.opens_in_tiers.get((aisle, tier), [])
                #add each open position (from left and right) to the list of possible positions for the tote
                for pos in open_positions:
                    tote_locs[s].append((pos.aisle,pos.rack,tier, pos.loc))

        return tote_locs

    def _MES(
        self, totes: list[Tote], aisle: int
    ) -> dict[Tote, tuple[int, str, int, int]]:
        """Greedily assign totes to low-tier, low-location open positions.

        For each tote, candidate locations are collected from the three
        highest-priority tiers returned by
        :meth:`_compute_k_first_possible_positions`. Candidates are considered
        in ascending tier and location order. The first candidate not already
        assigned to another tote in this call is selected.

        After the assignments are chosen, each position is reserved and the
        possible-tier counts are updated to account for the stored tote.

        Args:
            totes: Totes to assign in input order.

        Returns:
            A mapping from each tote with candidate positions to its assigned
            ``(aisle, rack, tier, location)`` tuple.

        Raises:
            ValueError: If a tote has candidate positions but none can be
                uniquely assigned because all of them were selected for
                earlier totes.

        Note:
            Totes for which no candidate positions are generated are
            currently omitted from the returned mapping.
        """
        tote_locs = self._compute_k_first_possible_positions(
            totes, k=4, aisle=aisle
        )
        chosen_locs = {}
        #for each tote, choose a unique position
        for tote, positions in tote_locs.items():
            #sort positions to have the lowest first and closest
            #to the buffer positions
            positions.sort(key=lambda x: (x[2], x[3]))
            element_trouve = None
            for elem in positions:
                if elem not in list(chosen_locs.values()):
                    element_trouve = elem
                    break
            if element_trouve is None:
                raise ValueError(f"Aucune assignation unique disponible pour ces bacs.")
            
            chosen_locs[tote] = element_trouve
            
        #once assigned to totes, open positions are occupied and cannot be used again
        #self.possible tiers is updated to reflect the new state of the instance
        for tote, (aisle,side,tier, loc) in chosen_locs.items():
            self._reserve_position(aisle,side,tier, loc)
            self._update_possible_tiers_after_assignment(aisle, tier, tote)
        
        return chosen_locs
    
    def _RIL(
        self, totes: list[Tote]
    ) -> dict[Tote, tuple[int, str, int, int]]:
        """Assign each tote to its initial storage position.

        This dedicated-storage heuristic preserves both the original aisle
        and the exact initial rack location. Each selected position is
        reserved, and the tier occupancy counts are updated for subsequent
        assignments.

        Args:
            totes: Totes to return to their initial positions.

        Returns:
            A mapping from each tote to its ``(aisle, rack, tier, location)``
            tuple.
        """
        chosen_locs = {}
        for tote in totes:
            chosen_locs[tote] = (tote.initial_loc.aisle,tote.initial_loc.rack,
                                 tote.initial_loc.tier,tote.initial_loc.loc)
            
            self._reserve_position(tote.initial_loc.aisle,tote.initial_loc.rack,tote.initial_loc.tier, tote.initial_loc.loc)
            self._update_possible_tiers_after_assignment(
                tote.initial_loc.aisle, tote.initial_loc.tier, tote
            )
                
        return chosen_locs
    
    def _CNR(
        self, totes: list[Tote], aisle: int
    ) -> dict[Tote, tuple[int, str, int, int]]:
        
        tote_locs = self._compute_k_first_possible_positions(
            totes, k=4, aisle=aisle
        )
        tier_retrievals = defaultdict(list)
        
        for tote in self.retrievals:
            tier_retrievals[tote.current_loc.tier].append(tote)
            
        def dist_from_loc(loc:tuple,tier_retrievals:dict):
            aisle,side,tier,pos = loc
            x1,y1 = self.instance.coordinates[pos]
            if tier in list(tier_retrievals.keys()):
                pos2 = tier_retrievals[tier][0].current_loc.loc
                x2,y2 = self.instance.coordinates[pos2]
                dh,dv = distance_positions(pos_coord=((x1,y1),(x2,y2)))
                return dh if dv == 0 else np.inf
            else :
                return np.inf
            
        
        chosen_locs = {}
        idx = 0
        for tote, positions in tote_locs.items():
            #sort positions to have the lowest tiers and the closest positions
            #from the next retrievals in tiers
            positions.sort(key= lambda x: dist_from_loc(x,tier_retrievals) )
            element_trouve = None
            for elem in positions:
                if elem not in list(chosen_locs.values()):
                    element_trouve = elem
                    _,_,tier,_ = element_trouve
                    #if the chosen tier holds some retrievals
                    if tier in list(tier_retrievals.keys()):
                        tier_retrievals[tier].pop(0)#the first retrieval of the tier has been associated
                        if not tier_retrievals[tier]: del tier_retrievals[tier]
                    
                    #with the position chosen for this storage, no other storage should be placed close to
                    #that retrieval position
                    break
            if element_trouve is None:
                raise ValueError(f"Aucune assignation unique disponible pour ces bacs.")
            
            chosen_locs[tote] = element_trouve
            idx += 1
            
        #once assigned to totes, open positions are occupied and cannot be used again
        #self.possible tiers is updated to reflect the new state of the instance
        for tote, (aisle,side,tier, loc) in chosen_locs.items():
            self._reserve_position(aisle,side,tier, loc)
            self._update_possible_tiers_after_assignment(aisle, tier, tote)
            
        return chosen_locs
    
    
    def _Savoye(
        self, totes: list[Tote], aisle: int
    ) -> dict[Tote, tuple[int, str, int, int]]:
        """Assign each tote to the best position according Savoye rules"""
        chosen_locs = {}

        for tote in totes:
            possible_positions = self._compute_k_first_possible_positions(
                [tote], aisle=aisle
            )
            candidates = possible_positions.get(tote, [])
            if not candidates:
                raise ValueError(
                    f"No available Savoye position for tote {tote.product!r}."
                )

            aisle, side, tier, loc = candidates[0]
            self._reserve_position(aisle, side, tier, loc)
            self._update_possible_tiers_after_assignment(aisle, tier, tote)
            chosen_locs[tote] = (aisle, side, tier, loc)

        return chosen_locs
    
    def _aff_measure(
        self,
        totes: list[Tote],
        ordered_positions:list[Position],
        probs: str | np.ndarray | None,
        method: str,
        weights: np.ndarray,
        grad: int = 0
    ) -> np.ndarray:
        """Compute the weighted affinity cost matrix.

        Args:
            totes: Totes represented by the matrix rows.
            probs: Probability for each tote, or ``None`` to omit that criterion.
            method: Rank strategy: ``"Savoye current state"``, ``"Savoye"``,
                or ``"Time"``.
            weights: One weight per criterion, in class, weight, then optional
                probability order.
            grad: Number of linear decrements toward the next rank's score. A high value increases
                subdivision's precision.
            ordered_positions: Candidate positions in matrix-column order. If
                omitted, positions are ordered left rack first, then right
                rack, with ascending local location within each rack.

        Returns:
            A matrix whose rows are totes and columns are candidate positions.

        Raises:
            ValueError: If ``method`` is unsupported or ``weights`` does not
                contain one value per included criterion.
        """
        
        classes = [self.instance.products_to_classes[tote.product] for tote in totes]

        if method == 'Savoye current state':
            ranks = self.instance.current_savoye_rank()
        elif method == 'Savoye':
            ranks = self.instance.savoye_rank()
        elif method == 'Time':
            ranks = self.instance.time_rank()
        candidate_ranks = {
            (position.aisle, position.rack, position.tier, position.loc): ranks[
                (position.aisle, position.rack, position.tier, position.loc)
            ]
            for position in ordered_positions
        }

        C = [class_criterion(classes,candidate_ranks,grad),
             E_criterion(totes,ordered_positions)
             ]
        if probs is not None:
            C.append(prob_criterion(probs,candidate_ranks))
        V = np.array([])#attractiveness criterions distance à la prochaine requête
        
        return sum(weights[i]*C[i] for i in range(len(C)))


    def _AMES(
        self,
        totes: list[Tote],
        probs: str | np.ndarray | None,
        aisle: int,
        method: str = "Savoye",
        weights: np.ndarray | None = None,
        grad: int = 0
    ) -> dict[Tote, tuple[int, str, int, int]]:
        """Assign totes to positions using a minimum-cost affinity assignment.

        The affinity cost combines the class and weight criteria, and includes
        the probability criterion when ``probs`` is provided. ``method``
        selects how positions are ranked. If ``weights`` is omitted, all
        included criteria receive equal weights.

        Args:
            totes: Totes to assign.
            probs: Probability associated with each tote, or ``None`` to omit
                the probability criterion.
            aisle: Aisle whose open positions are candidate storage locations.
            method: Position-ranking strategy: ``"Savoye current state"``,
                ``"Savoye"``, or ``"Time"``. Defaults to ``"Savoye"``.
            weights: One weight per included criterion, ordered as class,
                weight, then probability when included. Defaults to an array
                of ones with the appropriate length.
            grad: Number of linear decrements toward the next rank's score. A high value increases
                subdivision's precision. Defaults to 0.

        Returns:
            A mapping from each tote to its assigned position.

        Raises:
            ValueError: If the method or weights are invalid, if the aisle has
                fewer open positions than totes, or if a candidate position has
                no rank.
        """
        if not totes:
            return {}

        if method not in {"Savoye current state", "Savoye", "Time"}:
            raise ValueError(
                "method must be 'Savoye current state', 'Savoye', or 'Time'."
            )
            
        if isinstance(probs,str):
            raise NotImplementedError(
                "String-based probability modes require the missing "
                "set_return_probs helper."
            )
        if isinstance(probs,np.ndarray):
            if (len(probs) != len(totes)) or (probs.ndim != 1):
                raise ValueError("Probs should be a 1-dimensional array-like with one value per tote !")   
        if weights is None:
            if probs is not None:
                weights = np.ones(3)/3
            else : 
                weights = np.ones(2)/2
        else : 
            expected_weight_count = 3 if probs is not None else 2
            if weights.ndim != 1 or weights.size != expected_weight_count:
                raise ValueError(
                    f"weights must contain {expected_weight_count} values."
                )
            if sum(weights)!=1.0:
                raise ValueError("sum of weights should be 1 !")
                
        if aisle not in self.instance.aisles:
            raise ValueError(f"Aisle {aisle} is not part of this instance.")
        #get available open positions in which storing totes
        #sort them to have a unique position order for summing matrices in _aff_measure
        open_positions = self.instance.etat.open_positions_in_aisle(aisle)
        ordered_positions = sorted(
            open_positions,
            key=lambda position: (
                0 if position.rack == "left" else 1,
                position.loc,
                position.aisle,
                position.tier,
            ),
        )
        if len(ordered_positions) < len(totes):
            raise ValueError(
                f"Cannot assign {len(totes)} totes to only "
                f"{len(ordered_positions)} open positions in aisle {aisle}."
            )

        cost_matrix = self._aff_measure(
            totes,
            ordered_positions,
            probs,
            method,
            weights,
            grad
        )
        #solve the maximum weight (max affinity) matching in the bipartite graph tote--position
        row_ind, col_ind = linear_sum_assignment(cost_matrix,maximize = True)

        chosen_locs = {
            totes[row]: (
                ordered_positions[column].aisle,
                ordered_positions[column].rack,
                ordered_positions[column].tier,
                ordered_positions[column].loc,
            )
            for row, column in zip(row_ind, col_ind)
        }
        return chosen_locs

    def _compute_config_and_route(self,totes:list[Tote],positions:dict[Tote,list[tuple[int,int]]])->tuple:
        """Given a list of totes and a list of positions, computes the best configuration 
        and route for storing the totes in the given positions based on energy consumption. 

        Args:
            totes (list[Tote]): A list of totes. 
            positions (dict[Tote, list[tuple[int,int]]]): A dictionary mapping each tote to a list of possible positions.

        Returns:
            tuple: the best configuration, the best route, and a dictionary mapping each tote to its assigned (tier, position).
        """
     
        
        if not totes:
            return None, None, {}

        best_cost = float('inf')
        best_config = None
        best_route = None
        

        for id_config,config in self.configs.items():
            for route in self.possible_routes[id_config]:
            
                #compute the lift energy to drop each tote in its assigned tier
                L = Lift(aisle_id=1001,rack='right',loc=-1)
                L = self._load_totes_config(totes,config,L)
                L = self._follow_route(totes,route,positions,L)
                lift_energy, _ = compute_energy_elevator(L.moves,self.distances,get_time=True)
                #compute the shuttle energies to move each tote to its assigned position
                shuttle_energy = 0.0
                for tote, (aisle,side,tier, loc) in positions.items():
                    shuttle = self._build_shuttle_for_position(tier=tier, loc=loc, tote=tote)
                    shuttle_energy += compute_energy_shuttle(shuttle.moves, self.distances, get_time=False)
                
                    total_cost = lift_energy + shuttle_energy
                    if total_cost < best_cost:
                        best_cost = total_cost
                        best_config = config
                        best_route = route
                    

        return best_config, best_route

    def _build_shuttle_for_position(self, tier:int, loc:int, tote:Tote):
        """given a tier and a position, build a shuttle object that will move 
        the tote to that position."""
        from pySlap.F.objects import Shuttle

        shuttle = Shuttle(aisle_id=1, tier=tier, loc=tier)
        shuttle.load_tote(tote)
        shuttle.move(to=loc)
        shuttle.drop_tote()
        return shuttle

    def solve(
        self,
        probs: str | np.ndarray | None = None,
        method: str = "Savoye",
        weights: np.ndarray | None = None,
        grad: int = 0
    ) -> dict:
        """Solve the tote storage assignment problem.

        For the AMES heuristic, ``probs``, ``method``, and ``weights`` are
        forwarded to the affinity-based assignment method. Other heuristics
        continue to use their existing assignment strategies.

        Args:
            probs: Probability for each tote, or ``None`` to omit the
                probability criterion in AMES.
            method: Rank strategy used by AMES: ``"Savoye"``,
                ``"Savoye current state"``, or ``"Time"``.
            weights: Optional weights for the AMES criteria, ordered as class,
                weight, then probability when ``probs`` is provided. If
                omitted, AMES assigns equal weights to the active criteria.
            grad: Number of linear decrements toward the next rank's score. A high value increases
                subdivision's precision. Defaults to 0.

        Returns:
            A dictionary containing the selected positions, configurations,
            routes, and execution-time information.
        """
        start = time.process_time()#to reset the time counter
        sol = {"Best positions": dict(), "Best configs": defaultdict(list), 
               "Best routes": defaultdict(list), "Execution time": 0.0} 
        storages_to_aisles = self.dispatch_among_aisles()
        for aisle in self.aisles:
            #totes of the aisle to be stored
            totes = copy.copy(storages_to_aisles[aisle])
            if self.heuristic == 'AMES':
                chosen_locs = self._AMES(
                    totes,
                    probs,
                    aisle=aisle,
                    method=method,
                    weights=weights,
                    grad=grad
                )
            
            while len(totes) > 0 :
                S = totes[0:4]#take first 4 totes (or less if not enough)
                totes = totes[4:]#remove these totes from the list
                if self.heuristic == 'MES':
                    chosen_locs = self._MES(S, aisle)
                elif self.heuristic == 'CNR':
                    chosen_locs = self._CNR(S, aisle)
                elif self.heuristic == 'RIL':
                    chosen_locs = self._RIL(S)
                elif self.heuristic == 'AMES':
                    pass
                elif self.heuristic == 'Savoye':
                    chosen_locs = self._Savoye(S, aisle)
                else : 
                    raise ValueError(f"Wrong method, should be {self.allowed_methods}. Got {self.heuristic} instead.")
                best_config, best_route = self._compute_config_and_route(S,{tote:chosen_locs[tote] for tote in S})
                sol["Best configs"][aisle].append(best_config)
                sol["Best routes"][aisle].append(best_route)
                sol["Best positions"].update(chosen_locs)
        sol["Execution time"] = time.process_time() - start   

        return sol