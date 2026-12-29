from pySlap.F.create_instances import Instance,InstanceMatrix
from pySlap.F.simulation import Simul
from pySlap.F.global_functions import (
    total_completion_time_cartons,
    _mean_cycle_time,
    _class_dispersion,
    _tote_dispersion
    )
from pySlap.SQ.SP1 import SP1
from pySlap.SQ.SP2 import SP2
from pySlap.SQ.SP3 import SP3
from pySlap.SL.SLP import SLP1_2
import copy
import random
import time

#At each planning boundary, solve the SLAP for all retrieved cohorts scheduled
#during the next k_waves, then apply their stored assignments one cohort at a time.


def HSLP(
    instance: Instance,
    slap_method: str = "MES",
    seq_method: str = "FCFS",
    randomstate: int | None = None,
    **kwargs,
) -> dict:
    
    """Store retrieved totes using SLAP plans refreshed every ``k_waves``.

    At each planning boundary, the pending retrieved cohorts are assigned
    together. Their destinations are cached by product, but only the current
    cohort is applied to the live instance and physically stored. SP1 routes
    are optimized separately for each executing cohort using its fixed
    destinations.

    Args:
        instance (Instance): an instance of the warehouse
        slap_method (str, optional): the method to use for solving the slap. Could be MES CNR RIL
        Defaults to 'min'.
        seq_method (str, optional): the method to use to sequence retrievals.
        Can be either 'FCFS' for First Come First Serve or 'Backpropagation'.
        randomstate (int, optional): seed for reproducible storage shuffling.
            When omitted, the module-level random generator is used.
        Defaults to 'FCFS'.
        **kwargs: additional arguments to pass to the method to tune solving methods.

    Returns:
        dict: A dictionary containing the energy and time results for each stage.
    """
    makespan = 0.0
    E1,E2,E3 = 0.0,0.0,0.0#total energy spent by SP1, SP2, SP3
    T1,T2,T3 = 0.0,0.0,0.0#total time spent by SP1, SP2, SP3
    i = 1 ; j = 1#indices of storages and retrievals
    retrieved = []#totes retrieved during the process
    command_durations = {}
    rng = random.Random(randomstate) if randomstate is not None else None
    start = time.process_time()
    for k in range(instance.k_waves):
        
        totes = instance.totes_waves[k]
        
        for tote in totes:
            #retrieved totes must be dropped into the buffer location of their current tier
            tote.destination_loc.loc = tote.current_loc.tier
            tote.id = f'R_{j}'
            j += 1
        
        if seq_method == 'Backpropagation':
            #SP3   
            #first determine the best retrieval sequence. 
            sp3 = SP3(instance,R_totes=totes,routes = 2)
            sp3_sol = sp3.solve(method='SPPS',SPPS_iter=False,batch_cost='Optimal',double_load=False)
            e3,t3 = Simul(sp3_sol,instance.distances).process()
            #sort the retrievals according to the best sequence found by SP3
            
            #follow the route with shuttles
            sp2 = SP2(instance,method="PDPWTW",S_totes=[],R_totes=totes)
            sp2_sol = sp2.solve(method = 'FCFS',cycle = 'DC')
            e2,t2 = Simul(sp2_sol,instance.distances).process()
            
            #Do simulation of SP3 again to have pickup and drop times
    
        elif seq_method == 'FCFS':
            #retrieve the totes wuth shuttles and exit lift with FCFS rule
            sp2 = SP2(instance,method="PDPWTW",S_totes=[],R_totes=totes)
            sp2_sol = sp2.solve(method = 'FCFS',cycle = 'DC')
            e2,t2 = Simul(sp2_sol,instance.distances).process()
            E2 += e2
            T2 += t2
            #SP3   
            sp3 = SP3(instance,R_totes=totes)
            sp3_sol = sp3.solve(method='FCFS',batch_cost='FCFS',double_load=False)
            e3,t3 = Simul(sp3_sol,instance.distances).process()
            E3 += e3
            T3 += t3
        else:
            raise ValueError("Method must be either 'FCFS' or 'Backpropagation'")
        
        #The instance.etat is updated
        for tote in totes:
            instance.etat.liberer(tote.current_loc.aisle, tote.current_loc.rack, tote.current_loc.loc)
            #change current loc accordingly 
            tote.current_loc = type(tote.destination_loc)(aisle=tote.destination_loc.aisle,
                                                            rack=tote.destination_loc.rack,
                                                            tier=tote.destination_loc.tier,
                                                            loc=tote.destination_loc.loc)           
        
        retrieved.append(copy.copy(totes))#retrieved contains the lists of retrieved totes
        #tote objects are not copied 
            
     
    next_retrieval_index = instance.k_waves
    planned_positions_by_product: dict[
        str, tuple[int, str, int, int]
    ] = {}
    planned_groups_remaining = 0

    while retrieved:
        try:
            upcoming_retrievals = instance.totes_waves[next_retrieval_index]
        except IndexError:
            upcoming_retrievals = []

        if planned_groups_remaining == 0:
            groups_to_plan = list(retrieved)
            for group in groups_to_plan:
                if rng is None:
                    random.shuffle(group)
                else:
                    rng.shuffle(group)
            planned_storages = [
                tote for group in groups_to_plan for tote in group
            ]
            if len({tote.product for tote in planned_storages}) != len(
                planned_storages
            ):
                raise RuntimeError(
                    "Un produit apparaît dans plusieurs vagues du même plan SLAP."
                )

            slap_solution = SLP1_2(
                instance,
                storages=planned_storages,
                retrievals=upcoming_retrievals,
                heuristic=slap_method,
            ).solve(**kwargs)
            best_positions = slap_solution["Best positions"]
            missing_products = [
                tote.product
                for tote in planned_storages
                if tote not in best_positions
            ]
            if missing_products:
                raise RuntimeError(
                    "Le solveur SLAP n'a pas retourné de position pour les "
                    f"produits : {missing_products}."
                )
            planned_positions_by_product = {
                tote.product: best_positions[tote]
                for tote in planned_storages
            }
            if len(set(planned_positions_by_product.values())) != len(
                planned_positions_by_product
            ):
                raise RuntimeError(
                    "Le solveur SLAP a affecté plusieurs bacs à une même position."
                )
            planned_groups_remaining = len(groups_to_plan)

        #InstanceMatrix(instance).plot_product_matrices(aisle=1,show = True)
        #storages of wave i are retrievals of wave (i-k_waves) and are 
        # shuffled during the preparation of cartons
        storages = retrieved.pop(0)
        retrievals = upcoming_retrievals
        if retrievals:
            retrieved.append(copy.copy(retrievals))
        
        for tote in storages:
            tote.id = f'S_{i}'
            i+=1
            
        for tote in retrievals:
            tote.destination_loc.loc = tote.current_loc.tier
            tote.id = f'R_{j}'
            j += 1
    
        for tote in storages:
            try:
                destination = planned_positions_by_product.pop(tote.product)
            except KeyError as error:
                raise RuntimeError(
                    f"Aucune position SLAP planifiée pour {tote.product!r}."
                ) from error
            tote.destination_loc = type(tote.destination_loc)(
                aisle=destination[0],
                rack=destination[1],
                tier=destination[2],
                loc=destination[3],
            )
            #since SP1 does not use the current loc we update it before really storing totes 
            #without any impact
            tote.current_loc = type(tote.destination_loc)(
                aisle=destination[0],
                rack=destination[1],
                tier=destination[2],
                loc=destination[2],#current position is the buffer 
            )
        #SP1
        sp1 = SP1(instance,S_totes=storages)
        sp1_sol = sp1.solve(method="Optimal")
        e1,t1 = Simul(sp1_sol,instance.distances).process()
        E1 += e1
        T1 += t1      
    
        #SP2
        sp2 = SP2(instance,method="PDPWTW",S_totes=storages,
                  R_totes=retrievals)
        sp2_sol = sp2.solve(method = 'FCFS',cycle = 'DC')
        e2,t2 = Simul(sp2_sol,instance.distances).process()
        E2 += e2
        T2 += t2
        #current and destination locations of totes are updated in SP2

        #The instance.etat is updated
        for tote in retrievals:
            instance.etat.liberer(tote.current_loc.aisle, tote.current_loc.rack, tote.current_loc.loc)
            #change current loc accordingly 
            tote.current_loc = type(tote.destination_loc)(aisle=tote.destination_loc.aisle,
                                                            rack=tote.destination_loc.rack,
                                                            tier=tote.destination_loc.tier,
                                                            loc=tote.destination_loc.loc)    
        for tote in storages:
            instance.etat.occuper(tote.destination_loc.aisle, tote.destination_loc.rack, 
                                    tote.destination_loc.loc, tote.product)
            tote.current_loc = type(tote.destination_loc)(aisle=tote.destination_loc.aisle,
                                                            rack=tote.destination_loc.rack,
                                                            tier=tote.destination_loc.tier,
                                                            loc=tote.destination_loc.loc)
                    
        #SP3   
        if retrievals:
            sp3 = SP3(instance,R_totes=retrievals)
            sp3_sol = sp3.solve(method='FCFS',batch_cost='FCFS',double_load=False)
            e3,t3 = Simul(sp3_sol,instance.distances).process()
            E3 += e3
            T3 += t3
            
        #next wave 
        next_retrieval_index += 1
        planned_groups_remaining -= 1
        
        #get all command durations to further evaluate cycle times and more
        command_durations.update({
            tote.id: tote.temp['drop_SP2'] - tote.temp['pick_SP1']
            for tote in storages
        })
        command_durations.update({
            tote.id: tote.temp['drop_SP3'] - tote.temp['pick_SP2']
            for tote in retrievals
        })
        
    end = time.process_time() - start    
    sol = {"SP1_energy":E1,"SP1_time":T1,
           "SP2_energy":E2,"SP2_time":T2,
           "SP3_energy":E3,"SP3_time":T3,
           "Command_durations":command_durations,
           "Execution time":end,
           "Makespan": makespan,
           "Tote dispersion": _tote_dispersion(instance),
           "Class dispersion": _class_dispersion(instance)}

    return sol

