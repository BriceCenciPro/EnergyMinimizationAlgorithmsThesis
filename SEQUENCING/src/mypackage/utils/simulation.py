from .objects import Shuttle,Lift,Tote
from .global_functions import convert_moves
from ..Energy_computation.navette import NavetteSegment as Navette
from ..Energy_computation.elevator import ElevatorFast as Elevator
import numpy as np
from typing import Dict, List, Optional, Sequence, Tuple, Union
    
class Simul():
    """
    Simulate warehouse equipment and record tote handling timestamps.

    The simulation supports SP1, SP2, and SP3 solutions. Pickup and drop
    timestamps are written directly to each tote's ``temp`` mapping.
    """
    def __init__(
        self,
        sol,
        distances: Union[
            np.ndarray, Dict[Tuple[int, int], Sequence[float]]
        ],
    ) -> None:
        """Initialize the simulator.

        Args:
            sol: SP1, SP2, or SP3 solution to process. ``None`` is accepted
                when the instance is used only to call an equipment helper.
            distances: Pairwise distance matrix or a mapping from location
                pairs to horizontal and vertical distance pairs, in meters.
        """
        self.sol = sol
        self.distances = distances
 
            
    def _lift(
        self,
        lift: Lift,
        side: str,
        availability_times: Optional[Sequence[float]] = None,
        start_time: float = 0.0,
    ) -> Tuple[float, float]:
        """Simulate a lift route and record tote handling times.

        For later moves, changes in the carried tote set are timestamped at the
        end of the preceding move. Initial SP1 totes are picked when the first
        command starts; initial SP3 totes are timestamped at the end of that
        command. Totes carried on the final move are dropped at its end.

        Args:
            lift: Lift and its ordered movement records.
            side: ``"left"`` for SP3 timestamps or ``"right"`` for SP1.
            availability_times: Optional start-time constraints for successive
                lift commands, in seconds.
            start_time: Earliest time the first lift command can start.

        Returns:
            Total energy in kWh and total movement time in seconds.
        """
        commandes, masses = convert_moves(lift.moves,self.distances,'elevator')
        elevator = Elevator(
            commandes,
            masses,
            availability_times,
            start_time=start_time,
            num_elev=1,
        )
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
                            tote.temp['pick_SP1'] = initial_wait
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
    
    def process(self) -> Tuple[float, float]:
        """Simulate the configured solution and aggregate equipment results.

        Returns:
            Summed energy in kWh and summed times in seconds as returned by the
            equipment helpers. Lift time is movement duration; shuttle time is
            elapsed time including its start-time offset and waits.

        Raises:
            ValueError: If the configured solution is not an SP1, SP2, or SP3
                solution.
        """
        from ..SP.SP1 import SP1Sol
        from ..SP.SP2 import SP2Sol
        from ..SP.SP3 import SP3Sol

        if isinstance(self.sol, SP1Sol):
            E,T = [],[]
            availability_times = getattr(self.sol, "availability_times", {})
            start_times = getattr(self.sol, "start_time", {})
            for aisle_id, lift in self.sol.lifts.items():
                e, t = self._lift(
                    lift,
                    side='right',
                    availability_times=availability_times.get(aisle_id),
                    start_time=start_times.get(aisle_id, 0.0),
                )
                E.append(e)
                T.append(t)
            return sum(E), sum(T)

        if isinstance(self.sol, SP2Sol):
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
                    
            return sum(E),sum(T),np.max(T)

        if isinstance(self.sol, SP3Sol):
            E,T = [],[]
            for lift, availability_times in zip(self.sol.lifts.values(),self.sol.availability_times.values()):
                e, t = self._lift(lift, side='left',availability_times=availability_times)
                E.append(e)
                T.append(t)
            return sum(E), sum(T)

        raise ValueError("Equipment type not recognized. Must be Shuttle or Lift or a supported solution class.")
        

    @staticmethod
    def has_pickup_drop_times(totes: List[Tote], temp: str) -> bool:
        """Check whether every tote has pickup and drop entries for a stage.
        

        Args:
            totes: Totes to inspect.
            temp: Stage identifier, one of ``"SP1"``, ``"SP2"``, or ``"SP3"``.

        Returns:
            ``True`` if neither timestamp is ``None`` for every tote;
            otherwise ``False``. A ``NaN`` timestamp is considered present.

        Raises:
            KeyError: If a tote is missing either timestamp entry for ``temp``.
        """
        for tote in totes:
            if tote.temp[f'pick_{temp}'] is None or tote.temp[f'drop_{temp}'] is None:
                return False
        return True
    
    @staticmethod
    def one_has_pickup_drop_times(totes: List[Tote], temp: str) -> bool:
        """Check whether at least one tote has pickup and drop entries.
    
        Args:
            totes: Totes to inspect.
            temp: Stage identifier, one of ``"SP1"``, ``"SP2"``, or ``"SP3"``.

        Returns:
            ``True`` if neither timestamp is ``None`` for at least one tote;
            otherwise ``False``. A ``NaN`` timestamp is considered present.

        Raises:
            KeyError: If a tote is missing either timestamp entry for ``temp``.
        """
        for tote in totes:
            if tote.temp[f'pick_{temp}'] is None or tote.temp[f'drop_{temp}'] is None:
                continue
            else : 
                return True
        return False
    
    @staticmethod
    def reset_pickup_drop_times(totes: List[Tote]) -> None:
        """Reset all SP1, SP2, and SP3 timestamps on the supplied totes.

        Args:
            totes: Totes whose timestamp entries will be reset to ``NaN``.
        """
        for tote in totes: 
            tote.temp = {'pick_SP1' : np.nan,'drop_SP1' : np.nan,
                        'pick_SP2' : np.nan,'drop_SP2' : np.nan, 
                        'pick_SP3' : np.nan,'drop_SP3' : np.nan}
            
    @staticmethod
    def are_pickup_drop_times_coherent(totes: List[Tote]) -> bool:
        """Validate timestamp ordering across the three processing stages.

        For every tote, a drop must not precede its pickup. A pickup in SP2
        or SP3 must not precede the previous stage's drop, allowing a tolerance
        of 0.0001 seconds.

        Args:
            totes: Totes whose timestamps will be checked.

        Returns:
            ``True`` if all totes satisfy the ordering constraints.

        Raises:
            ValueError: If a drop precedes its pickup, or a later-stage pickup
                precedes the preceding stage's drop beyond the tolerance.
            KeyError: If a tote is missing any SP1, SP2, or SP3 timestamp entry.
        """
        for tote in totes:
            for i in [1,2,3]:
                if tote.temp[f'drop_SP{i}'] < tote.temp[f'pick_SP{i}']:
                    raise ValueError(f'drop de SP{i} inférieur à pick de SP{i}')
                if i > 1:
                    if tote.temp[f'pick_SP{i}']+0.0001 < tote.temp[f'drop_SP{i-1}']:
                        raise ValueError(f'pick de SP{i} inférieur à drop de SP{i-1}')
        return True