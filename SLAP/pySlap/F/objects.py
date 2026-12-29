import copy 
import numpy as np
from dataclasses import dataclass
from typing import Optional
from enum import Enum

class StatutPosition(Enum):
    """Statut possible d'une location de stockage dans l'entrepôt."""

    OUVERTE = "ouverte"
    OCCUPEE = "occupee"
 
@dataclass
class Position:
    """Représente une cellule de stockage dans un rack.

    Chaque location est identifiée par son allée, son côté, son niveau et sa
    location locale. Elle peut être occupée par un produit ou rester libre.
    """

    aisle: int
    rack: str
    tier: int
    loc: int
    product: Optional[str] = None
    


    @property
    def statut(self) -> StatutPosition:
        """Retourne l'état courant de la location : libre ou occupée."""
        return StatutPosition.OCCUPEE if self.product is not None else StatutPosition.OUVERTE

    @property
    def cle(self) -> tuple:
        """Clé de référence de la location, utilisée pour indexer l'entrepôt."""
        return (self.aisle, self.rack, self.loc)

    @property
    def position(self) -> int:
        """Compatibility alias for the rack-local location identifier."""
        return self.loc

    @position.setter
    def position(self, value: int) -> None:
        self.loc = value
    
    @property
    def is_buffer(self) -> bool:
        """
        Indique si la location est un emplacement tampon (buffer) dans le rack.
        """
        
        return self.loc == self.tier

    def occuper(self, produit: str):
        """Occupe la location avec un produit donné.

        Args:
            produit: Identifiant du produit à placer.

        Raises:
            ValueError: Si la location est déjà occupée.
        """
        if self.product is not None:
            raise ValueError(f"Position {self.cle} déjà occupée par {self.product}")
        self.product = produit

    def liberer(self):
        """Libère la location en supprimant le produit associé."""
        self.product = None   

class FIFO:
    def __init__(self, elements:list, limit:int=None):
        if len(elements) == 0 :
            self.stack = []
        else : 
            self.stack = elements
           
        self.limit = limit #maximum number of elements in the FIFO stack
        
    def is_empty(self):
        return len(self.stack) == 0
    
    def is_full(self):
        return len(self.stack) == self.limit 

    def push(self, item):
        if (self.limit is not None) and (len(self.stack) >= self.limit):
            raise Exception("Stack overflow: cannot push item onto full stack")
        else : 
            self.stack.append(item)
            
    def see(self,location:int=None):
        """Return a copy of the element in a specified location if not None, otherwise the 
        first element to be poped according to LIFO or FIFO rule

        Args:
            location (int, optional): element's location we want to see. Defaults to None.
        """
        if len(self.stack)>0: 
            if location == None :
                return copy.deepcopy(self.stack[0])
            else : 
                return copy.deepcopy(self.stack[location])
        else :
            return None
        

    def pop(self):
        if not self.is_empty():
            return self.stack.pop(0)#the first in, the first out (in a python list the first in is the 0 index element)
        else:
            raise Exception("Stack is empty")
        
    #FIFO has to be iterable in case we want to use a for loop on it
    def __iter__(self):
        return iter(self.stack)
    
    def __len__(self):
        return len(self.stack)
        
class LIFO:
    def __init__(self, elements:list, limit:int=None):
        if len(elements) == 0 :
            self.stack = []
        else : 
            self.stack = elements
        
        self.limit = limit #maximum number of elements in the LIFO stack
        
    def is_empty(self):
        return len(self.stack) == 0
    
    def is_full(self):
        return len(self.stack) == self.limit 

    def push(self, item):
        if (self.limit is not None) and (len(self.stack) >= self.limit):
            raise Exception("Stack overflow: cannot push item onto full stack")
        else : 
            self.stack.append(item)
            
    def see(self,location:int=None):
        """Return a copy of the element in a specified location if not None, otherwise the 
        first element to be poped according to LIFO or FIFO rule

        Args:
            location (int, optional): element's location we want to see. Defaults to None.
        """
        if location == None :
            return copy.deepcopy(self.stack[-1])
        else : 
            return copy.deepcopy(self.stack[location])

    def pop(self):
        if not self.is_empty():
            return self.stack.pop(-1)#the last in is the first out (the last in a python list is the -1 index element)
        else:
            raise Exception("Stack is empty")
   
    #LIFO has to be iterable in case we want to use a for loop on it
    def __iter__(self):
        return iter(self.stack)
    
    def __len__(self):
        return len(self.stack)

class Tote:
    def __init__(self,id:str,product:str,weight:float,due_date:float = float('inf'),
                 initial_location:Position = None,destination_location:Position = None):
        self.id = id #a unique string to name the tote
        self.product = product #the tote contains a specific product pi
        self.weight = weight
        self.due_date = due_date #the due date of the tote (inf if storage request, random value if retrieval request)
        
        self.temp = {'pick_SP1' : np.nan,'drop_SP1' : np.nan,
                     'pick_SP2' : np.nan,'drop_SP2' : np.nan, 
                     'pick_SP3' : np.nan,'drop_SP3' : np.nan}
       
        self.initial_loc = initial_location if initial_location is not None else Position(aisle = None,rack = None,tier = None,loc = None,depth = None)
        self.destination_loc = destination_location if destination_location is not None else Position(aisle = None,rack = None,tier = None,loc = None,depth = None)
        self.current_loc = copy.deepcopy(initial_location) if initial_location is not None else Position(aisle = None,rack = None,tier = None,loc = None,depth = None)
    
    def __eq__(self,other):#def the == operator between totes    
        if isinstance(other, Tote):
            return (self.id == other.id) and (self.weight == other.weight) and (self.product == other.product) and (self.initial_loc == other.initial_loc)
        else :
            return False
        
    def __lt__(self, other):
        return self.due_date < other.due_date  # sort totes by due_date when sorted(list[Tote])
        
    #useful to use totes as key in dict
    def __hash__(self):
        return hash((self.id, self.weight))
        
   
class Shuttle():
    
    def __init__(self,aisle_id:int ,tier:int,loc:int):
        self.id = int(str(aisle_id)+str(tier)) #the aisle_id+tier the shuttle belongs to example : aisle_id =1, tier = 2 -> shuttle.aisle_id = 12
        self.aisle_id = aisle_id
        self.tier = tier #the tier the shuttle is assigned to
        self.moves = []# list that keeps track of all movements
        self.current_location = loc
        self.content = FIFO([],limit=1) #the shuttle contains 0 or 1 tote
        
    def load_tote(self,tote:Tote):
        """Load the tote passed in parameter in the shuttle

        Args:
            tote (Tote): A tote instance. 
        """
        if isinstance(tote, Tote):
            try :
                self.content.push(tote)
            except :
                print(f"Error : the shuttle in tier {self.tier} is already full with a tote !")
        else : 
            raise Exception("Error : the tote to be loaded is not an instance of Tote !")
            
        
    def drop_tote(self)->Tote:
        """Drop the tote from the shuttle
        
        Returns: 
            Tote: the tote that was in the shuttle, None if empty
        """
        try : 
            tote = self.content.pop()
            return tote
        except:
            print(f"Error : the shuttle in tier{self.tier} is empty !")
            return None
        
    def _content(self):
        for tote in self.content:
            return tote
    
    def move(self,to:int):
        """Move the shuttle to the location to.
        The function add an empty move if no tote is loaded in the shuttle
        and a loaded move otherwise. 

        Args:
            to (int): destination location 
        """
        if self.current_location != to:
            if len(self.content)!=0:
                tote = self._content()
                self.moves.append((self.current_location,to,tote))
                
            else :
                self.moves.append((self.current_location,to))
                
            self.current_location = to
        
    def retrieve(self, totes:list,end:int=None):
        
        if totes:
            for tote in totes :
                self.move(to=tote.initial_loc.location)
                self.load_tote(tote)
                self.move(to=tote.destination_loc.location)
                self.drop_tote()
            if end is not None:
                self.move(to=end)
        else:
            return
       
    
    def reset(self):
        #Reset the shuttle to its initial state (list of moves and content emptied)
        self.moves = []
        self.content = FIFO([],limit=1) 
        self.current_location = self.tier #the shuttle is reset to the first location of the aisle it belongs to
    

class Lift():
    def __init__(self,aisle_id:int,rack:str,loc:int):
        self.aisle_id = aisle_id
        self.rack = rack #left or right 
        match self.rack :
            case 'left' : self.id = int(f'{self.aisle_id}{0}') 
            case 'right' : self.id = int(f'{self.aisle_id}{1}') 
            case _ : raise Exception("Error : rack must be 'left' or 'right'")
            

        self.platforms = {'up' : FIFO([],limit = 2), 'down' : FIFO([],limit = 2)}
        #two items at most per platform
        #platform is first in first out
        
        self.current_location = loc
        self.moves = []# keeping track of all movements
        
    def load_tote(self,tote:Tote,platform:str=None)->int:
        """oad the tote on the coorespopnding platform, if no platform
        is chosen, the lift try to store the tote in the up platform 
        otherwise the lift try in the down platform 

        Args:
            platform (str): up or down
            tote (Tote): A tote instance. 

        Raises:
            BufferError: The lift is full and cannot load the tote.

        Returns:
            int: The number of totes in the lift after loading the tote
        """
        if platform != None:
            try :
                self.platforms[platform].push(tote)
            except : 
                raise BufferError('Trying to fill the lift which is full !')
                
        else: 
            if not(self.platforms['up'].is_full()):
                self.platforms['up'].push(tote)
                return len(self.content())
            
            elif not(self.platforms['down'].is_full()):
                self.platforms['down'].push(tote)
                return len(self.content())
            else :
                raise BufferError('Trying to fill the lift which is full !')
        
        
    def drop_tote(self,platform:str=None,tote:Tote=None):
        """Drop the first tote from the chosen platform at the current location
        of the lift or the given tote (if possible)

        Args:
            platform (str, optional): up or down. Defaults to None.
            tote (Tote, optional): an instance of Tote. Defaults to None.

        Raises:
            ValueError: _description_
            ValueError: _description_

        Returns:
            _type_: _description_
        """
        
        if platform != None :
            if self.platforms[platform].is_empty():
                raise ValueError(f"Error : the {platform} of the lift {self.rack} is empty !")
                
            else : 
                tote = self.platforms[platform].pop()
                return tote
            
        elif tote != None :
            for platform in ['up','down']:
                copy_tote = self.platforms[platform].see()
                if copy_tote == tote : #verify that the tote we want to drop is in the lift without any tote in front of it
                    t = self.platforms[platform].pop()
                    return t
                else : 
                    continue 
            
            raise ValueError('The requested tote is not available or placed behind another tote in the lift !')
    
        else : 
            return
        
    def drop_all_totes(self)->list[Tote]:
        """Drop all the totes in both platforms of the lift in the current location
        start with up platform, then down platform

        Returns:
            list[Tote]: the list of all totes that were in the lift
        """
        totes = []
        for platform in ['up','down']:
            for _ in range(len(self.platforms[platform])):
                totes.append(self.drop_tote(platform))
        return totes
        
    def content(self)->list[Tote]:
        """This function check if there are totes in the lift
        If this is the case, return the list of all totes

        Returns:
            list[Tote]: the list of all totes in the lift, empty list if no tote is present
        """
        content = []
        for platform in ['up','down']:
            for tote in self.platforms[platform]:
                content.append(tote)
        return content
        
    def move(self,to:int):
        """Move the lift to the location to.
        The function add an empty move if no tote is present on the lift and a loaded move
        otherwise. The user doesn't have to check which load is carried

        Args:
            to (int): destination location 
        """
        
        totes = self.content()
        if len(totes)!=0:
            self.moves.append((self.current_location,to,totes))
        else :
            self.moves.append((self.current_location,to))
        
        self.current_location = to
        
        
    def reset(self):
        """Reset the lift to its initial state
        """
        self.current_location = -1 
        self.platforms = {'up' : FIFO([],limit = 2), 'down' : FIFO([],limit = 2)}
        self.moves = []
        
    def retrieve(self,totes:list[Tote],drop_to:int=None):
        """
        Retrieve the totes, in the order given by the list. 
        
        :param self: Lift
        :param totes: A list of tote to retrieve. Should not exceed the lift capacity (4)
        :type totes: list[Tote]
        :param drop_to: Drop all totes into the passed location
        :type drop_to: int
        """
        for tote in totes:
            self.move(to=tote.destination_loc.loc)#tote to be retrieved with a lift are in the buffer column
            self.load_tote(tote)
            
        if isinstance(drop_to, int):
            self.move(to=drop_to)
            self.drop_all_totes()
        

    def __add__(self, other):
        """Overload the + operator to add two Lift (their moves) instances together.
        The addition is not commutative."""
        if not isinstance(other, Lift):
            print("Error : the other object is not a Lift instance !")
            return NotImplemented   
        L = Lift(aisle_id=self.aisle_id, rack=self.rack, loc=self.current_location)
        L.moves = self.moves + other.moves  
        return L