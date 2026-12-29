from .objects import Shuttle,Lift,Tote
from pySlap.SQ.SP1 import SP1Sol
from pySlap.SQ.SP2 import SP2Sol
from pySlap.SQ.SP3 import SP3Sol
from pySlap.F.global_functions import convert_moves
from pySlap.E.shuttle import NavetteSegment as Navette
from pySlap.E.elevator import ElevatorFast as Elevator
import numpy as np 
from typing import Dict, List, Optional, Sequence, Tuple, Union
    
class Simul():
    """
    A class to compute the pickup and drop times of each totes (directly modified) of a SP1,SP2 and SP3 solution
    passed in parameter, in addition with total time and energy spent. 
    """
    def __init__(
        self,
        sol: Optional[Union[SP1Sol, SP2Sol, SP3Sol]],
        distances: Union[
            np.ndarray, Dict[Tuple[int, int], Sequence[float]]
        ],
    ) -> None:
        self.sol = sol
        self.distances = distances
            
    def _lift(self,lift:Lift,side:str,availability_times:list=None):
         
        #at move k, we look at move k-1
        #if same totes, we do nothing
        #if we have new totes at move k, we note their pickup time at the end of the previous move
        #if we have less totes at move k, we note their drop time at the end of the previous move
        commandes, masses = convert_moves(lift.moves,self.distances,'elevator')
        elevator = Elevator(commandes, masses, availability_times, num_elev=1)
        E_seg_J,T_seg,E_total_kWh,T_total_s,compute_time,wait_times,initial_wait = elevator.compute_energy_segments()
        T_seg_cumsum = initial_wait+np.cumsum(T_seg+wait_times)
        #the start_time of the lift is when the energy is no more zero
        for k,move in enumerate(lift.moves):
            totes_k = move[2] if len(move) == 3 else []#the totes moved during k
            if k > 0:
                #the totes moved during k-1
                totes_k_minus_1 = lift.moves[k-1][2] if len(lift.moves[k-1])==3 else []
                
                # Find new totes (in totes_k but not in totes_k_minus_1)
                new_totes = [tote for tote in totes_k if tote not in totes_k_minus_1]
                # Find removed totes (in totes_k_minus_1 but not in totes_k)
                removed_totes = [tote for tote in totes_k_minus_1 if tote not in totes_k]
                
                # Update pickup times for new totes
                for tote in new_totes:
                    if side == 'left':
                        tote.temp['pick_SP3'] =  T_seg_cumsum[k-1]
                    
                    if side == 'right':
                        tote.temp['pick_SP1'] = T_seg_cumsum[k-1]
                
                # Update drop times for removed totes
                for tote in removed_totes:
                    if side == 'left':
                        tote.temp['drop_SP3'] = T_seg_cumsum[k-1]
                    elif side == 'right':
                        tote.temp['drop_SP1'] = T_seg_cumsum[k-1]
                    else:
                        continue
                    
                if k == len(lift.moves)-1:
                    #all the totes in the last move are dropped at the end of the last move
                    #for SP3
                    for tote in totes_k:
                        tote.temp['drop_SP3'] = T_seg_cumsum[k]
                    
            else:   
                if totes_k:#if totes_k is not empty (if the lift begins its first move with a tote in location 1)
                    if side == 'left':
                        for tote in totes_k:
                            tote.temp['pick_SP3'] =  T_seg_cumsum[k]
                    elif side == 'right':
                        for tote in totes_k:
                            tote.temp['pick_SP1'] = T_seg_cumsum[k]
                continue
            
        return E_total_kWh,T_total_s
           
    def _shuttle(
            self,
            shuttle: Shuttle,
            start_time: float = 0.0,
            availability_times: Optional[Sequence[float]] = None,
        ) -> Tuple[float, float]:
        """Simulate a shuttle route and record SP2 pickup and drop times.

        A pickup is recorded at the start of its command and a drop at its end.
        The absolute times include the initial offset and waits before commands.

        Args:
            shuttle: Shuttle and its ordered movement records.
            start_time: Absolute time in seconds when the first command starts.
            availability_times: Optional absolute start-time constraints for
                commands, in seconds.

        Returns:
            Total energy in kWh and total elapsed time in seconds, including
            the start-time offset and waits.
        """
        if not shuttle.moves :
            return 0.0,0.0 
        commandes, masses = convert_moves(shuttle.moves, self.distances, 'shuttle')
        navette = Navette(commandes, masses, 1,start_time,availability_times)
        result = navette.compute_energy_segments(dedup=True,verbose=False)
        command_durations = result.T_tr_seg + result.T_pr_seg
        waits_before = np.concatenate(
            ([0.0], np.cumsum(result.wait_times[:-1]))
        )
        durations_before = np.concatenate(
            ([0.0], np.cumsum(command_durations[:-1]))
        )
        move_start_times_tr = (
            result.initial_wait + waits_before + durations_before
        )
        move_end_times_tr = move_start_times_tr + command_durations
        move_end_times = move_end_times_tr

        for i, move in enumerate(shuttle.moves):
            if len(move) == 3:
                tote = move[2]
                tote.temp['pick_SP2'] = move_start_times_tr[i]
                tote.temp['drop_SP2'] = move_end_times[i]
            
        return result.E_total_kWh, result.T_total_s
    
    def process(self):
    
        if self.sol.__class__ == SP1Sol:
            E,T = [],[]
            for lift in self.sol.lifts.values():
                e, t = self._lift(lift, side='right')
                E.append(e)
                T.append(t)
            return sum(E), sum(T)

        if self.sol.__class__ == SP2Sol:
            E,T = [],[]
            for aisle in self.sol.aisles:
                for tier in self.sol.tiers:
                    shuttle = self.sol.shuttles[aisle][tier]
                    availability_times = self.sol.availability_times[aisle][tier]
                    start_time = self.sol.start_time[aisle][tier]
                    e,t = self._shuttle(shuttle, 
                                        availability_times=availability_times,
                                        start_time=start_time)
                    E.append(e);T.append(t)
                    
            return sum(E),sum(T)

        if self.sol.__class__ == SP3Sol:
            E,T = [],[]
            for lift, availability_times in zip(self.sol.lifts.values(),self.sol.availability_times.values()):
                e, t = self._lift(lift, side='left',availability_times=availability_times)
                E.append(e)
                T.append(t)
            return sum(E), sum(T)

        raise ValueError("Equipment type not recognized. Must be Shuttle or Lift or a supported solution class.")
        

    @staticmethod
    def has_pickup_drop_times(totes:list,temp:str)->bool:
        """Test if all totes in a list have given temp pickup and drop times
        

        Args:
            totes (list): a list of totes
            temp (str): a string among 'SP1', 'SP2', 'SP3'

        Returns:
            bool: True if all totes have temp pickup drop times, False otherwise
        """
        for tote in totes:
            if tote.temp[f'pick_{temp}'] is None or tote.temp[f'drop_{temp}'] is None:
                return False
        return True
    
    @staticmethod
    def one_has_pickup_drop_times(totes:list,temp:str)->bool:
        """Test if at least one tote in a list have given temp pickup and drop times
    
        Args:
            totes (list): a list of totes
            temp (str): a string among 'SP1', 'SP2', 'SP3'

        Returns:
            bool: True if at least one tote have temp pickup drop times, False otherwise
        """
        for tote in totes:
            if tote.temp[f'pick_{temp}'] is None or tote.temp[f'drop_{temp}'] is None:
                continue
            else : 
                return True
        return False
    
    @staticmethod
    def reset_pickup_drop_times(totes:list[Tote]):
        """Function to reset (inplace) all the pickup and drop times 
        of all totes passed in the list. 

        Args:
            totes (list): A list of Tote
        """
        for tote in totes: 
            tote.temp = {'pick_SP1' : np.nan,'drop_SP1' : np.nan,
                        'pick_SP2' : np.nan,'drop_SP2' : np.nan, 
                        'pick_SP3' : np.nan,'drop_SP3' : np.nan}
            
    @staticmethod
    def are_pickup_drop_times_coherent(totes:list[Tote]):
        for tote in totes:
            for i in [1,2,3]:
                if tote.temp[f'drop_SP{i}'] < tote.temp[f'pick_SP{i}']:
                    raise ValueError(f'drop de SP{i} inférieur à pick de SP{i}')
                if i > 1:
                    if tote.temp[f'pick_SP{i}']+0.0001 < tote.temp[f'drop_SP{i-1}']:
                        raise ValueError(f'pick de SP{i} inférieur à drop de SP{i-1}')
        return True