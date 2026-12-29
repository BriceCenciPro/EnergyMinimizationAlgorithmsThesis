from itertools import cycle

import copy
import pandas as pd
import numpy as np 
import random
from collections import defaultdict
from mypackage.utils.objects import Tote, Location
from mypackage.utils.global_functions import all_distances,compute_coordinates
from typing import Tuple
from dataclasses import dataclass

SP1_BATCH_SIZE = 4
MAX_STORAGE_TOTES_PER_TIER_BATCH = 2


def _shuffle_storage_totes(totes: list[Tote]) -> list[Tote]:
    """Shuffle storage totes while limiting each SP1 batch to two per tier.

    SP1 dispatches totes by aisle before forming batches, so the constraint is
    applied independently to each aisle's tote order. The aisle sequences are
    then interleaved without changing their internal order.
    """
    totes_by_aisle = defaultdict(list)
    for tote in totes:
        totes_by_aisle[tote.destination_loc.aisle].append(tote)

    aisle_sequences = []
    for aisle_id, aisle_totes in totes_by_aisle.items():
        totes_by_tier = defaultdict(list)
        for tote in aisle_totes:
            totes_by_tier[tote.destination_loc.tier].append(tote)
        for tier_totes in totes_by_tier.values():
            random.shuffle(tier_totes)

        tier_order = list(totes_by_tier)
        random.shuffle(tier_order)
        tier_counts = {
            tier: len(tier_totes)
            for tier, tier_totes in totes_by_tier.items()
        }
        aisle_order = []
        totes_remaining = len(aisle_totes)

        while totes_remaining:
            batch_size = min(SP1_BATCH_SIZE, totes_remaining)
            future_size = totes_remaining - batch_size
            future_batches, final_batch_size = divmod(
                future_size,
                SP1_BATCH_SIZE,
            )
            future_capacity_per_tier = (
                MAX_STORAGE_TOTES_PER_TIER_BATCH * future_batches
                + min(MAX_STORAGE_TOTES_PER_TIER_BATCH, final_batch_size)
            )
            minimums = {
                tier: max(0, count - future_capacity_per_tier)
                for tier, count in tier_counts.items()
            }
            maximums = {
                tier: min(MAX_STORAGE_TOTES_PER_TIER_BATCH, count)
                for tier, count in tier_counts.items()
            }
            if (
                sum(minimums.values()) > batch_size
                or sum(maximums.values()) < batch_size
            ):
                raise ValueError(
                    "Cannot order storage totes into SP1 batches with at most "
                    f"{MAX_STORAGE_TOTES_PER_TIER_BATCH} totes per tier "
                    f"(aisle {aisle_id}, tier counts {tier_counts})."
                )

            batch_counts = minimums.copy()
            unassigned_slots = batch_size - sum(batch_counts.values())
            while unassigned_slots:
                eligible_tiers = [
                    tier
                    for tier in tier_order
                    if batch_counts[tier] < maximums[tier]
                ]
                tier = random.choice(eligible_tiers)
                batch_counts[tier] += 1
                unassigned_slots -= 1

            batch = []
            for tier in tier_order:
                for _ in range(batch_counts[tier]):
                    batch.append(totes_by_tier[tier].pop())
                    tier_counts[tier] -= 1
            random.shuffle(batch)
            aisle_order.extend(batch)
            totes_remaining -= batch_size

        aisle_sequences.append(aisle_order)

    interleaved = []
    positions = [0] * len(aisle_sequences)
    while True:
        active_aisles = [
            index
            for index, sequence in enumerate(aisle_sequences)
            if positions[index] < len(sequence)
        ]
        if not active_aisles:
            return interleaved
        aisle_index = random.choice(active_aisles)
        interleaved.append(aisle_sequences[aisle_index][positions[aisle_index]])
        positions[aisle_index] += 1


#A CLASS TO TUNE THE CONFIGURATION OF THE INSTANCES TO CREATE
@dataclass
class InstanceConfig:

    nb_aisles:int = 1
    due_date_scale: float = 1000
    due_dates: list = None
    seed: int = 1
    fill_rate:float = 0.9 #nb totes/nb locs
    weight_range: Tuple[int, int] = (10, 32) 
    buffer_limit:int = 2 
    equilibrate_requests:bool = False


class Instance:
    
    
    df = pd.DataFrame(columns=["Rack shape", "Weights", 
                               "Nb storages", "Nb retrievals", 
                               "Nb aisles","Nb locs","Nb totes"])#a dataframe to hold the instance attributes and export them in different formats if needed
    
    def __init__(self, rack_shape: Tuple[int, int], nb_storages:int=0,nb_retrievals:int=0, config: InstanceConfig = None):
       
        self.config = config if config != None else InstanceConfig()#use default config if none provided
        
        #define seed 
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)

        self.nb_aisles = self.config.nb_aisles
        self.rack_shape = rack_shape
        self.buffer_limit = self.config.buffer_limit
        self.nb_rows, self.nb_cols = self.rack_shape
        self.tiers = [i for i in range(1,self.nb_rows+1)]
        self.nb_locs = self.nb_rows * self.nb_cols
        self.locs = list(range(1, self.nb_locs + 1))

        if (nb_retrievals == 0 and nb_storages == 0):
            raise ValueError("Need to define at least a number of storages or retrievals")
        else :
            self.N, self.M = (nb_storages,nb_retrievals)
            
        self.coordinates = self._compute_coordinates()
        self.distances = all_distances(self.coordinates)
        
        self.locations = [Location(aisle,side,tier,position) for aisle in range(1,self.nb_aisles+1) 
                          for side in ['right','left'] for tier in self.tiers for position in range(tier,tier+(self.nb_cols-1)*self.nb_rows+1,self.nb_rows)]

        
        # Generated attributes
        self.tote_ids = []
        self.weights = []
        self.products = []
        self.initial_locations = []
        self.final_locations = []
        self.due_dates = []
        self.S_totes = []
        self.R_totes = []
        self.totes = []
        self.selected_locations = [] #locations selected to be initial and or final locations of the totes
        self.equilibrated = self.config.equilibrate_requests
        self._generate_instance()#call the method to generate the instance datas at the instance creation

        self.instance_df = pd.DataFrame({
            "Rack shape": f"{self.nb_rows}x{self.nb_cols}",
            "Weights": f"{self.config.weight_range[0]}-{self.config.weight_range[1]}",
            "Nb storages": self.N,
            "Nb retrievals": self.M,
            "Nb aisles": self.nb_aisles,
            "Nb locs": self.nb_locs*2*self.config.nb_aisles,
            "Nb totes": self.N + self.M,
        }, index=[0])
        
        self._add_to_df()


    def _compute_coordinates(self) -> dict:
        coords = compute_coordinates(nrows=self.nb_rows,ncols=self.nb_cols)
        dummy_coord = {-1: (-1,1)}#start position of the lifts
    
        return coords | dummy_coord
        
    def _generate_ids(self):
        parts = [f"S_{i+1}" for i in range(self.N)] + [f"R_{j+1}" for j in range(self.M)]
        if not parts:
            raise ValueError("No retrievals nor storages !")
        self.tote_ids = parts
        

    def _generate_weights(self):
        self.weights = (
            [random.randint(self.config.weight_range[0], self.config.weight_range[1]) for _ in range(self.N)] +
            [random.randint(self.config.weight_range[0], self.config.weight_range[1]) for _ in range(self.M)]
        )

    def _generate_products(self):
        self.products = [f"p{i}" for i in range(1, self.N + self.M + 1)]
        

    def _draw_positions(self)->list:
        """
        Draw positions for the totes, we have two times nb_locs (left and right rack) 
        and we avoid positions of the first column which are buffer positions (if there are)
        """
        try :
            if self.nb_cols > 1 and not self.equilibrated: 
                return random.sample(list(range(self.nb_rows+1, self.nb_locs + 1))* 2 * self.config.nb_aisles, self.N + self.M)
            elif self.nb_cols > 1 and self.equilibrated:
                locs = []
                tier = 1
                for _ in range(self.N):
                    if tier > self.nb_rows:
                        tier = 1
                    locs_in_tier = [loc for loc in self.locs if self.coordinates[loc][0] == tier]
                    locs.append(random.choice(locs_in_tier * 2 * self.config.nb_aisles))
                    tier += 1
                tier = 1
                for _ in range(self.M):
                    if tier > self.nb_rows:
                        tier = 1
                    locs_in_tier = [loc for loc in self.locs if self.coordinates[loc][0] == tier]
                    locs.append(random.choice(locs_in_tier * 2 * self.config.nb_aisles))
                    tier += 1
                return locs
            else : 
                raise ValueError(f"The number of columns should be at least 2 !")
        except ValueError as e:
            raise ValueError(f"The number of locations {self.nb_locs} is too low for the number of required requests {self.N+self.M}") from e
            
            
    def _generate_locations_slots(self, tote_locs: list[int]):
        
        sides = ['right', 'left']
    
        ordered_slots = [(a, s) for a in range(1, self.config.nb_aisles + 1) for s in sides]
        
        loc_slots = defaultdict(list)

        for loc in set(tote_locs):
            nb = tote_locs.count(loc)
            slot_cycle = cycle(ordered_slots)
           
            for _ in range(nb):
                aisle, side = next(slot_cycle)
                loc_slots[loc].append((aisle, side))

        return loc_slots
    
    def _generate_locations(self,tote_locs: list[int]):
        slots = self._generate_locations_slots(tote_locs)
        for i,loc in enumerate(set(tote_locs)):
            for slot in slots[loc]:
                aisle, side = slot
                tier = self.coordinates[loc][0] 
                self.selected_locations.append(Location(aisle=aisle, side=side, tier=tier, position=loc))
                  
                
    def _generate_totes(self):
        """
       Generate storage totes first and then retrieval totes
       """
       
        for i in range(self.N + self.M):
            if i < self.N:
            
                tote = Tote(
                    id=self.tote_ids[i],
                    weight=self.weights[i],
                    product=self.products[i],
                    destination_location=self.selected_locations[i],
                    due_date=np.inf
                )
                #modify the initial location 
                copy_loc = copy.deepcopy(self.selected_locations[i])
                copy_loc.position = copy_loc.tier
                tote.initial_loc=copy_loc
                self.S_totes.append(tote)
            else: 
                
                tote = Tote(
                    id=self.tote_ids[i],
                    weight=self.weights[i],
                    product=self.products[i],
                    initial_location=self.selected_locations[i],
                    due_date=self.due_dates[i]
                )
                #modify the final location 
                copy_loc = copy.deepcopy(self.selected_locations[i])
                copy_loc.position = copy_loc.tier
                tote.destination_loc=copy_loc
                self.R_totes.append(tote)

        self.S_totes = _shuffle_storage_totes(self.S_totes)
        random.shuffle(self.R_totes)
        self.totes = self.S_totes + self.R_totes
    
        
    def _generate_due_dates(self,due_dates:list = None):
        """This method generates due dates for the retrievals 
        if no due dates are provided in a list. If a list of due dates is given, 
        the due dates are applied in the order R1,R2,...,RM.
        """
        if self.config.due_dates is not None:
            if len(self.config.due_dates) != self.M:
                raise ValueError(f"The length of the provided due_dates list ({len(self.config.due_dates)}) does not match the number of retrievals ({self.M}).")
            self.due_dates = (
                [np.inf] * self.N +  # no due dates for storage requests
                self.config.due_dates  # provided due dates for retrieval requests
            )
        else :
            self.due_dates = (
                [np.inf] * self.N +#no due dates for storage requests
                list(np.random.rand(self.M) * self.config.due_date_scale)#due dates for retrieval requests, scaled by the due_date_scale parameter
            )

    def _generate_instance(self):
        
        self._generate_ids()
        self._generate_weights()
        self._generate_products()
        self.tote_locs = self._draw_positions()
        self._generate_locations(tote_locs=self.tote_locs)
        self._generate_due_dates()
        self._generate_totes()
        #generate waves
        self.S_waves = [self.S_totes[k:k+30] for k in range(0, len(self.S_totes), 30)]
        self.R_waves = [self.R_totes[k:k+30] for k in range(0, len(self.R_totes), 30)]
      
     
    def _add_to_df(self):
        """add informations of this Instance into the df class attribute 
        """
        Instance.df.loc[len(Instance.df)] = [
            f"{self.nb_rows}x{self.nb_cols}",
            f"{self.config.weight_range[0]}-{self.config.weight_range[1]}",
            self.N,
            self.M,
            self.nb_aisles,
            self.nb_locs*2*self.config.nb_aisles,
            self.N + self.M,
        ]
            
