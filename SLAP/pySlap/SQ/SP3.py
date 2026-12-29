#Python
import numpy as np 
import time
from collections import defaultdict,Counter
from itertools import combinations,permutations
from typing import List, Tuple
#my objects and functions
from pySlap.F.global_functions import compute_energy_elevator
from pySlap.F.create_instances import Instance
from pySlap.F.objects import Tote,Lift
#import cplex
from docplex.mp.model import Model
from Blossom import PerfectMatching

SAFE_MAX = 10**6

class FCFS():
    """A class to solve the SP3 problem with First Come First Served principle meaning
    that, given the list of totes the solution first sort all totes according to their arrival time
    (the moment when SP2 drop the tote into the buffer column) and retrieve them in this order if possible,
    otherwise retrieve them in the given order by the list.
    """
    def __init__(self,totes:list,distances:dict):
        """
        Args:
            totes (list): a list of instance of Tote
            distances (dict): a dict of distances between each locations of the column
            start_time (float, optional): A float representing the departure time of the lift. Defaults to 0.
        """
        self.totes = totes 
        self.distances = distances
        
    def _fifo_with_double_depth(self)->list[Tote]:
        """Sort the totes according to their arrival time in the buffer column 
                and retrieve them in this order, insert the tote in second depth immediately 
                after the tote in first depth if they are in the same location, without considering 
                the arrival time of the tote in second depth.

        Returns:
            list[Tote]: a list of totes sorted according 
            to the FCFS principle with double depth retrieval.
        """

        # 1. Trier FIFO
        sorted_totes = sorted(
            self.totes,
            key=lambda t: t.temp['drop_SP2']
        )

        # 2. Grouper par tier
        by_tier = defaultdict(list)

        for tote in sorted_totes:
            by_tier[tote.destination_loc.tier].append(tote)

        # 3. Dans chaque tier :
        # depth 1 = premier arrivé
        # depth 2 = second arrivé
        front_back = {}

        for _, tier_totes in by_tier.items():

            tier_sorted = sorted(
                tier_totes,
                key=lambda t: t.temp['drop_SP2']
            )

            front = tier_sorted[0]

            back = tier_sorted[1] if len(tier_sorted) > 1 else None

            front_back[id(front)] = back

        # 4. Construction finale
        result = []
        added = set()

        for tote in sorted_totes:

            if id(tote) in added:
                continue

            result.append(tote)
            added.add(id(tote))

            # ajouter immédiatement le depth 2
            back = front_back.get(id(tote))

            if back is not None and id(back) not in added:
                result.append(back)
                added.add(id(back))

        return result
        
    def double_load_solve(self):
        """Retrieve FCFS requests, opportunistically pairing same-tier totes.

        The lift visits requests in SP2 arrival order. On arrival at a tote's
        buffer, it also picks at most one other remaining tote from that tier
        if that tote has already arrived. Otherwise it continues its route
        without waiting for the second tote. Each trip is limited to the lift's
        four-tote capacity.
        """
        start = time.process_time()
        try:
            remaining_totes = sorted(
                self.totes,
                key=lambda tote: float(tote.temp["drop_SP2"]),
            )
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Every tote must have a valid SP2 drop time."
            ) from error

        if any(
            not np.isfinite(float(tote.temp["drop_SP2"]))
            for tote in remaining_totes
        ):
            raise ValueError("SP2 drop times must be finite.")

        lift = Lift(aisle_id=100, side="left", position=-1)
        availability_times: list[float] = []
        current_time = 0.0
        lift_capacity = sum(
            platform.limit for platform in lift.platforms.values()
        )

        if remaining_totes:
            # A zero-distance initial segment lets the elevator model delay
            # its first travel command until the first tote is available.
            lift.move(to=-1)
            availability_times.append(np.nan)

        while remaining_totes:
            trip_tote_count = 0

            while remaining_totes and trip_tote_count < lift_capacity:
                tote = remaining_totes.pop(0)
                previous_time = current_time
                previous_move_count = len(lift.moves)
                lift.move(to=tote.destination_loc.loc)
                availability_times.append(np.nan)

                _, travel_time = compute_energy_elevator(
                    [lift.moves[-1]],
                    self.distances,
                    get_time=True,
                )
                previous_move_index = previous_move_count - 1
                ready_time = float(tote.temp["drop_SP2"])
                earliest_departure = max(
                    previous_time,
                    ready_time - travel_time,
                )
                while earliest_departure + travel_time < ready_time:
                    earliest_departure = np.nextafter(
                        earliest_departure, np.inf
                    )
                if ready_time - travel_time >= previous_time:
                    # Keep floating-point accumulation from placing pickup just
                    # before the tote's SP2 drop time.
                    earliest_departure += 1e-9
                availability_times[previous_move_index] = earliest_departure
                current_time = earliest_departure + travel_time

                lift.load_tote(tote)
                trip_tote_count += 1

                companion_index = next(
                    (
                        index
                        for index, candidate in enumerate(remaining_totes)
                        if (
                            candidate.destination_loc.tier
                            == tote.destination_loc.tier
                            and float(candidate.temp["drop_SP2"]) <= current_time
                        )
                    ),
                    None,
                )
                if (
                    companion_index is not None
                    and trip_tote_count < lift_capacity
                ):
                    companion = remaining_totes.pop(companion_index)
                    lift.load_tote(companion)
                    trip_tote_count += 1

            lift.move(to=-1)
            availability_times.append(np.nan)
            lift.drop_all_totes()

            _, return_time = compute_energy_elevator(
                [lift.moves[-1]],
                self.distances,
                get_time=True,
            )
            current_time += return_time

        execution_time = time.process_time() - start
        return {
            "Lift": lift,
            "Execution time": execution_time,
            "Availability times": dict(enumerate(availability_times)),
        }
    
    def single_load_solve(self)->dict:
        """This method returns the solution of FCFS to retrieve totes in the buffer column
        The solution is of the form seq_sol[start_time] = (ontime_idx, late_idx,E,T)
        where ontime_idx/late_idx is a list of subset idx and E and T are total energy/time. 
        Totes are retrieved in the order of their drop time by SP2 and, if a tote is retrieved in 
        a buffer loc i that contains another tote in second depth, it is retrieved too regardless
        the due date.

        Args:
            double_load (bool): If set to True, the totes are retrieved in 
            the order of their drop time by SP2 and, if a tote is retrieved in a buffer loc i 
            that contains another tote in second depth, it is retrieved too regardless arrival time
            . If set to False, only the first depth totes are retrieved and the second depth totes are ignored.

        Raises:
            ValueError: If the tote list is empty or if the tote objects 
            do not have the attribute 'temp' with key 'drop_SP2'.

        Returns:
            dict: A dictionary containing the solution details.
        """
        start = time.process_time()
        
        try : 
            sorted_totes = sorted(self.totes,key=lambda tote: tote.temp['drop_SP2'])
        except:
            raise ValueError
        
        lift = Lift(aisle_id=100,rack='left',loc=-1)      
        availability_times = {}
        i = 0
        while len(sorted_totes)>0:
            subset = sorted_totes[:4]
            sorted_totes = sorted_totes[len(subset):]
            lift.retrieve(subset,drop_to=-1)
            availability_times.update({tote : tote.temp['drop_SP2'] for tote in subset})
            availability_times[i] = np.nan
            i += 1
            
        exec_time = time.process_time() - start   
        
        return {"Lift": lift,"Execution time" : exec_time,"Availability times": availability_times}
    
    def solve(self,double_load:bool)->dict:
        if double_load == True:
            return self.double_load_solve()
            
        else:
            return self.single_load_solve()            

class SPP():
    """This class aims to solve the Set Partitioning phase of SP3 problem using docplex
    """
    __slots__ = ("totes", "distances","routes") #allocate memory more efficiently for specific attributes

    def __init__(self, totes:list[Tote], distances:dict,routes:str='All'):
        """
        Args:
            totes (list): a list of instance of Tote
            distances (dict): a dict of distances between each locations of the column
            routes (str, optional): If set to 'All', all routes are considered 
            meaning that batches of 1,2,3 and 4 totes can be retrieved, 
            otherwise only batches of k totes can be retrieved if set to 'k'. Defaults to 'All'.
        """
        self.totes = totes
        self.distances = distances
        self.routes = routes 
    # ------------------------------------------------------------
    # cost of a subset is computed with LISPEN code
    # ------------------------------------------------------------
    
    def _group_totes_by_arrival(totes:list):
            """Group totes by their arrival order in their buffer location
            """
            # 1. Regrouper par tier
            totes_by_tier = defaultdict(list)
            for tote in totes:
                totes_by_tier[tote.destination_loc.loc].append(tote)
    
            # 2. Trier chaque tier par temps d'arrivée
            for tier in totes_by_tier:
                totes_by_tier[tier].sort(key=lambda t: t.temp['drop_SP2'])
    
            batches = []
            i = 0
    
            while True:
                batch = []
    
                # 3. Prendre les "i -> i+wave_size" de chaque tier
                for tier, tier_totes in totes_by_tier.items():
                    chunk = tier_totes[i:i+2]
                    batch.extend(chunk)
    
                if not batch:
                    break
    
                batches.append(batch)
                i += 2
    
            return batches
    
    def _sort_subset(self,subset:list[Tote],method:str='FCFS')->list[Tote]:
        allowed = ['FCFS','Descent','Optimal']
        match method :
            case 'FCFS': return sorted(subset,key = lambda t : t.temp['drop_SP2'] )
            case 'Descent': return sorted(subset,key = lambda t : t.destination_loc.tier,reverse=True)
            case 'Optimal': return self._best_order(subset)
            case _: raise ValueError(f"Wrong method to retrieve a subset of totes choose among {allowed}")
    
    def _best_order(self,subset:list[Tote])->list[Tote]:
        best_energy = float('inf')
        best_order = subset
        L = Lift(aisle_id=1,rack='left',position=-1)
        for perm in permutations(subset):
            L.retrieve(perm)
            E,T = compute_energy_elevator(L.moves,self.distances,get_time=True)
            if E < best_energy:
                best_energy = E
                best_order = list(perm)
            L.reset()
        return best_order

    def _cost(self, subset:list[Tote],method='FCFS'):
        L = Lift(aisle_id=1000,rack='left',position=-1)
        sorted_subset = self._sort_subset(subset,method)
        L.retrieve(sorted_subset,drop_to=-1)
        E,T = compute_energy_elevator(L.moves,self.distances,get_time= True)
        return E,T
    
    def _create_subsets_and_costs(self, totes:list[Tote],cost_method:str='FCFS'):
        
        if self.routes == 'All' :
            # Generate all routes of 1,2,3,4 totes
            for card in range(1,4+1):
                for comb in combinations(totes, card):
                    subset = list(comb) 
                    positions = [tote.destination_loc.tier for tote in comb]
                    counts = Counter(positions)#a Counter object which is dict-like {loc : nb_occrence}
                    if not all([c <= 2 for c in counts.values()]):
                        continue
                    E,P = self._cost(subset,method=cost_method)
                    yield subset,E,P
        else :
            k = int(self.routes) if self.routes in ['1','2','3','4'] else 4
            # Generate routes of k totes
            for comb in combinations(totes, k):
                subset = list(comb) 
                locations = [tote.destination_loc.loc for tote in comb]
                counts = Counter(locations)#a Counter object which is dict-like {loc : nb_occrence}
                if not all([c <= 2 for c in counts.values()]): 
                    continue
                E,P = self._cost(subset,method=cost_method)
                yield subset,E,P
                
 
                   
class CplexSP3(SPP):
    """A class to solve the Set Partitioning phase of SP3 problem using docplex"""
    def __init__(self, totes:list[Tote], distances:dict,routes:str='All'):
        super().__init__(totes,distances,routes)     
           
    def _solve(self,totes:list[Tote],cost_method:str='FCFS'):
        start = time.process_time()
        n = len(totes)
        mdl = Model(name="SPP")
        subset_of_var = []
        variables = []
        processing_times = []
        energies = []

        # Cover constraints
        coverage = [[] for _ in range(n)]

        for idx, (subset, E, P) in enumerate(self._create_subsets_and_costs(totes,cost_method)):
            x = mdl.binary_var(name=f"x{idx}")
            variables.append(x)
            subset_of_var.append(subset)
            processing_times.append(P)
            energies.append(E)
            indices = [totes.index(tote) for tote in subset]
            for i in indices:
                coverage[i].append(x)

        # Minimize energy
        mdl.minimize(mdl.dot(variables, energies))

        # Each tote is covered
        for i in range(n):
            mdl.add_constraint(mdl.sum(coverage[i]) == 1, ctname=f"cover_{i}")

        solution = mdl.solve()

        if solution is None:
            raise RuntimeError("CPLEX hasn't found a solution !")

        selected = [i for i, x in enumerate(variables) if solution.get_value(x) > 0.5]
        selected_subsets = [subset_of_var[i] for i in selected]
        execution_time = time.process_time() - start
        
        return {
                "Subsets": selected_subsets,
                "Processing times": processing_times}

        
    def solve(self,buffer_limit:bool=False,batch_cost:str='FCFS')->dict:
        """Method to solve the set partitioning problem with given totes and distances. 
        Different methods are available to compute the time and energy to retrieve a subset.

        Args:
            method (str, optional): The method to solve the set partitioning problem. Could be 'Cplex' or 'DMH'. Defaults to 'Cplex'.
            buffer_limit (bool, optional): If set to true, the SPP is solved considering first totes (max depth is 2 per loc) in the buffer column and so on. Defaults to False, all totes are considered  and can be retrieved from their buffer location without considering depth contraints.
            cost_method (str, optional): The method to retrieve the totes of a given subset. Could be FCFS, Optimal, Mechanic or Descent. Defaults to 'FCFS'.

        Returns:
            dict: A dict solution with 
    
            - Processing times a list of time to retrieve each batch
            - Subsets the list of batches
        """
        if not buffer_limit:
            return self._solve(self.totes,batch_cost)
            
        else :
            dispatched_totes = self._group_totes_by_arrival()
            result_dict = {
            "Subsets": [],
            "Processing times": [],
            }
            
            for totes in dispatched_totes:
                temp_dict = self._solve(totes,batch_cost)
                result_dict = {k: result_dict[k] + temp_dict[k] for k in result_dict.keys()}
        
            return result_dict
        
            
class SP3Sol():
    """A class representing a solution of SP3
    """
    def __init__(self,sol:dict):
        """Initialize a SP3 solution

        Args:
            sol (dict): A dict containing informations provided by the SP3 class
            exec_time (float): the execution time of solve process provided by SP3
        """
        self.sol = sol
        self.aisles = range(1,len(sol.keys())+1)  
        self._exec_times = {aisle: sol[aisle]["Execution time"] for aisle in self.aisles}
        self.exec_time = sum(self._exec_times.values())
        self._availability_times = {aisle: self.sol[aisle]["Availability times"] for aisle in self.aisles}
        self.availability_times = {aisle: list(self._availability_times[aisle].values()) for aisle in self.aisles}
        self.lifts = {aisle: sol[aisle]["Lift"] for aisle in sol.keys()}
        
    
    
    def _update_availability_times(self):
        for aisle in self.aisles:
            for tote in self._availability_times[aisle].keys():
                if isinstance(tote,int):
                    continue 
                else :
                    self._availability_times[aisle][tote] = tote.temp['drop_SP2']
        self.availability_times = {aisle: list(self._availability_times[aisle].values()) for aisle in self.aisles}
 
 
class DMH(SPP):
    """
        A class to implement the Double Matching Heuristic (DMH) solving the Set Partitioning phase
        of SP3 very fast and efficiently.
    """
    
    def __init__(self,totes:list[Tote],distances:dict,routes:str='All'):
        super().__init__(totes,distances,routes)
        self.totes_idx = {tote : idx for idx,tote in enumerate(self.totes)}

    
    def _minweight_maxcard_matching(self, nodes, edges):
        
        nb_nodes = len(nodes)
        nb_edges = len(edges)
        node_map = {node: i for i, node in enumerate(nodes)}
        reverse_node_map = {i: node for i, node in enumerate(nodes)}
        graph = PerfectMatching(nb_nodes*2, nb_edges*2+nb_nodes)
        offset = max(edges, key=lambda edge: edge[2])[2] +1
        
        for (u, v, w) in edges:
            u_idx = node_map[u]
            v_idx = node_map[v]
        
            graph.add_edge(u_idx, v_idx, w - offset)
            graph.add_edge(u_idx + nb_nodes,
                        v_idx + nb_nodes,
                        w - offset)
        
        # 2. Ajouter les arêtes de liaison virtuelles (coût 0)
        for i in range(nb_nodes):
            graph.add_edge(i, i + nb_nodes, 0)

        graph.solve(True)
        all_nodes = set(nodes)
        matched = set()
        matching = set()
        
        for i in range(nb_nodes):
            partner = graph.get_match(i)
            
            if partner < nb_nodes and i < partner:
                matching.add((reverse_node_map[i], reverse_node_map[partner]))
                matched.update([reverse_node_map[i], reverse_node_map[partner]])

        unmatched = all_nodes.difference(matched)
        
        return matching,unmatched
       
    def _std_control(self,subset:list[Tote],alpha:float):
        
        if not subset: return True
        min_due_date = min(tote.due_date for tote in subset) 
        return (sum(tote.due_date - min_due_date for tote in subset)/(min_due_date*len(subset))) < alpha
    
    def _solve(self,totes:list[Tote],batch_cost:str,alpha:float):
        """The objective of this heuristic is to compute all subset to retrieve the totes
            with a lift by matching in optimal pairs and then in optimal quadruplets. 
            one can say that we can consider directly the second matching in G2 
            by allowing all possible pairs of totes, but this suppose to compute
            all quadruplet costs, which is prohibitive with many totes because the LISPEN code
            is relatively slow if called many times
        
            Args:
                totes (list[Tote]): _description_
                batch_cost (str): _description_
                alpha (float): The maximum dispersion (in %) allowed around the min
                due date of each subset, should be strictly greater than 0 but can be 
                sufficiently small to does not allow dispersion.
    
            Returns:
                _type_: _description_
        """
            
        pair_names,pair_names_inv,pair_weights,pair_times = {},{},{},{}
        edges = []
        nodes = set()
        i = 0
        for subset, E, P in self._create_subsets_and_costs(totes,batch_cost):
            if not self._std_control(subset,alpha): 
                continue
            u = self.totes_idx[subset[0]]# u and v are the idx of totes
            v = self.totes_idx[subset[1]]
            nodes.update([u,v])
            edges.append((u, v, int(round(E*100000))))
            pair_names[(u, v)] = i#each pair has an integer name (independant from order)
            pair_names[(v, u)] = i
            pair_names_inv[i] = (u,v)
            pair_weights[i] = E
            pair_times[i] = P
            i += 1

        P_matching,unmatched_totes = self._minweight_maxcard_matching(nodes,edges)
        
        quadruplet_totes,quadruplet_weights,quadruplet_times,quadruplet_names = {},{},{},{}
        j = 0
    
        #since pymatching holds only nodes with consecutive indices starting from 0
        #we remap the integer name of each pair
        # pair_names_remap = {}
        nodes_G2 = set()
        Q_edges = []
        for P1, P2 in combinations(P_matching, 2):
            subset = list(P1) + list(P2)#the indices of totes in the quadruplet
            subset_totes = [totes[i] for i in subset]#get the corresponding totes of subset
            
            u, v = pair_names[tuple(P1)], pair_names[tuple(P2)]#get the names of the two pairs
            nodes_G2.update([u,v])
            if not self._std_control(subset_totes,alpha):
                continue
            # attribue un indice consécutif seulement si le nœud n'a jamais été vu
            # if u not in pair_names_remap:
            #     pair_names_remap[u] = len(pair_names_remap)
            # if v not in pair_names_remap:
            #     pair_names_remap[v] = len(pair_names_remap)
            
            quadruplet_names[(u, v)] = j#the name of the quadruplet is an integer
            quadruplet_names[(v, u)] = j
            E, P = self._cost(subset_totes,batch_cost)#compute the costs to retrieve the subset
            quadruplet_totes[j] = subset_totes
            quadruplet_weights[j] = E
            quadruplet_times[j] = P
            Q_edges.append((u,v, int(round(E*100000))))
            j += 1  
        
            
            
        Q_matching,unmatched_pairs = self._minweight_maxcard_matching(nodes_G2,Q_edges)
        

        # Compute energy and time for each selected quadruplet
        selected_subsets,energies, processing_times = [],[],[]
        obj = 0

        for P1, P2 in Q_matching:
            Q = quadruplet_names[(P1, P2)]
            obj += quadruplet_weights[Q]
            selected_subsets.append(self._sort_subset(quadruplet_totes[Q], batch_cost))
            energies.append(quadruplet_weights[Q])
            processing_times.append(quadruplet_times[Q])

        # Compute energy and time to retrieve each unmatched totes or pairs in a subset
        residual_subset = []
        for x in unmatched_totes:
            tote_indices = list(self.totes_idx.values())
            idx = tote_indices.index(x)
            tote = list(self.totes_idx.keys())[idx]
            residual_subset.append(tote)
            
        for x in unmatched_pairs:
            idx_totes = {idx : tote for tote,idx in self.totes_idx.items()}
            u,v = pair_names_inv[x]
            pair_totes = [idx_totes[u],idx_totes[v]]
            residual_subset.extend(pair_totes)
            
        for k in range(0,len(residual_subset),4):
            tots = residual_subset[k:k+4]
            e,t = self._cost(tots,batch_cost)
            obj += e
            selected_subsets.append(self._sort_subset(tots, batch_cost))
            energies.append(e)
            processing_times.append(t)
        
        #print(unmatched)
        #security check to ensure that the solution is a partition
        all_totes_out = [t for subset in selected_subsets for t in subset]
        assert len(all_totes_out) == len(set(all_totes_out)) == len(totes), \
            "Doublon ou tote manquant détecté dans la solution DMH"
            
        return {"Subsets": selected_subsets,
            "Processing times": processing_times}
        
    def solve(self,buffer_limit:bool,batch_cost:str,alpha:float)->dict:
            """Method to solve the set partitioning problem with given totes and distances. 
            Different methods are available to compute the time and energy to retrieve a subset.
    
            Args:
                method (str, optional): The method to solve the set partitioning problem. Could be 'Cplex' or 'DMH'. Defaults to 'Cplex'.
                buffer_limit (bool, optional): If set to true, the SPP is solved considering first totes (max depth is 2 per loc) in the buffer column and so on. Defaults to False, all totes are considered  and can be retrieved from their buffer location without considering depth contraints.
                cost_method (str, optional): The method to retrieve the totes of a given subset. Could be FCFS, Optimal, Mechanic or Descent. Defaults to 'FCFS'.
    
            Returns:
                dict: A dict solution with 
                
                - Objective value (energy)
                - Processing times a list of time to retrieve each batch
                - Subsets the list of batches
                - Execution time of algorithm
                - Detected cycles the number of cycles among batches
            """
            if not buffer_limit:
                return self._solve(self.totes,batch_cost,alpha)
            else :
                dispatched_totes = self._group_totes_by_arrival()
                result_dict = {
                "Subsets": [],
                "Processing times": []}
                for totes in dispatched_totes:
                    temp_dict = self._solve(totes,batch_cost,alpha)
                    result_dict = {k: result_dict[k] + temp_dict[k] for k in result_dict.keys()}
            
                return result_dict 
 
        
class SPPS():
    """This class implements the heuristic SPPS (Set Partitioning Problem + Scheduling)
    by solving first the set partitioning problem as the first phase of SP3 and then, by scheduling the
    different batches to minimize the number of late totes. 
    """
    def __init__(self,totes:list,distances:dict,routes:str='All'):
        """
    
        :param totes: The list of totes 
        :type totes: list
        :param distances: The dict of all pairwise distances of locations in the buffer column
        :type distances: dict
        :param routes: The routes to consider for the scheduling
        :type routes: str       
        """
        
        self.totes = totes
        self.distances = distances
        self.routes = routes

        # Initialize methods to solve the SPP
        self.DMH = DMH(self.totes,self.distances,self.routes)
        self.CPLEX = CplexSP3(self.totes,self.distances,self.routes)
    
    def _carton_sort(self,subsets:list[list[Tote]])->list[list[Tote]]:
            """Sort subsets according due dates of totes in each subset. 
            Each subset is equivalent to a tuple of four due dates (d1,d2,d3,d4)
            and the function operates a lexicographic order on these tuples.
    
            Args:
                subsets (list[list[Tote]]): a list of subset
    
            Returns:
                list[list[Tote]]: The sorted list
            """
            return sorted(subsets,
                          key=lambda subset: sorted(subset, key= lambda tote: tote.due_date))
            
        
    def solve(self,SPP_method:str,buffer_limit:bool,
                batch_cost:str,alpha:float)->dict:
        
        st_time = time.process_time()
        if SPP_method == 'DMH':
            SPP_sol = self.DMH.solve(buffer_limit,batch_cost,alpha) 
        elif SPP_method == 'Cplex':  
            SPP_sol = self.CPLEX.solve(buffer_limit,batch_cost)
        else : 
            raise ValueError("Method not recognized, please choose among DMH or Cplex to solve SPP phase of SPPS")
        
        subsets = self._carton_sort(SPP_sol['Subsets'])
        lift = Lift(aisle_id=1,rack='left',position=-1)
        availability_times = {}#availability times are all np.nan when using SPPS
        #but there are needed to respect the form of the returned dict of all other classes
        for i,subset in enumerate(subsets):
            lift.retrieve(subset,drop_to=-1)#order of retrieving depends on DMH
            availability_times.update({tote : tote.temp['drop_SP2'] for tote in subset})
            availability_times[i] = np.nan

        exec_time = time.process_time() - st_time   
        return {"Lift" : lift,
                "Availability times" : availability_times,
                "Execution time" : exec_time,
                "Subsets":SPP_sol['Subsets']}      
    


class SP3():
    """The main class to solve the SP3 problem with various methods.
    """
    def __init__(self,instance:Instance,R_totes:list):
        """
        
        :param instance: An object Instance containing all necessary informations on the instance
        :type instance: Instance
        :param R_totes: The list of retrieval totes to consider for the scheduling
        :type R_totes: list
        
        """
    
        self.instance = instance
        self.aisles = self.instance.aisles
        self.nb_locs = self.instance.nb_locs
        self.R_totes = R_totes
        self.dispatched_Rtotes = self._dispatch_totes_among_aisles()
        self.distances = self.instance.distances


    
    def _dispatch_totes_among_aisles(self):
        """Method to assign each tote to an aisle
        """
        dispatched_Rtotes = dict()
        for aisle in self.aisles:
            dispatched_Rtotes[aisle] = [tote for tote in self.R_totes if (tote.current_loc.aisle == aisle)]
    
        return dispatched_Rtotes
    
    def solve(self, method:str = 'FCFS', SPPS_method:str = 'DMH',buffer_limit:bool=False,
              double_load = True,batch_cost:str='FCFS',routes:str='All',alpha:float=1):
        """
        Method to solve the SP3 problem.

        Args:
            method (str, optional): The method to solve the SP3 problem. Should be either 'MILP', 'SPPS', 'Heuristic' or 'FCFS'. Defaults to 'FCFS'.
            SPPS_method (str, optional): The method to solve the first phase of SP3, the SPP. Should be either 'DMH' or 'Cplex'. Defaults to 'DMH'.
            Heuristic_method (str, optional): _description_. Defaults to 'Descent'.
            buffer_limit (bool, optional): _description_. Defaults to False.
            iter (bool, optional): _description_. Defaults to True.
            double_load (bool, optional): _description_. Defaults to True.
            batch_cost (str, optional): The method to retrieve a specific batch of totes, inducing a cost. Should be FCFS, Mechanic, Optimal, Descent. Defaults to FCFS.

        Returns:
            dict: A dictionary containing the solution details.
        """
       
        dict_sols = defaultdict(lambda : defaultdict())
  
        if method == 'SPPS':
            for aisle in self.aisles:
                model= SPPS(totes=self.dispatched_Rtotes[aisle],
                            distances=self.distances,routes=routes)
                dict_sols[aisle] = model.solve(SPPS_method,buffer_limit,batch_cost,alpha)
                      
        elif method == 'FCFS':
            for aisle in self.aisles:
                model = FCFS(self.dispatched_Rtotes[aisle],self.distances)
                dict_sols[aisle] = model.solve(double_load=double_load)
        else : 
            raise ValueError("Wrong SP3 method, choose among SPPS, Optimal, FCFS or Heuristic !")
                   
        return SP3Sol(dict_sols)   
        
