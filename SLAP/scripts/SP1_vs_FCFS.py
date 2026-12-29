"""
A script to compare energy savings with optimal solution of SP1 compared to 
FCFS method 
"""

from pySlap.SQ.SP1 import SP1
from pySlap.F.create_instances_old import Instance,InstanceConfig
from pySlap.F.simulation import Simul
import pandas as pd
import numpy as np

if __name__ == "__main__":
    
    #INSTANCES
    resultats = pd.DataFrame(columns=['Instance','Rack shape','Storages','Method',
                                      'Total energy','Total time',
                                      'Energy savings','Total time savings','Execution time'])
    nb_instances = 8
    rack_shapes = [(10,10),(15,15),(20,20),(24,24),(10,40),(15,60),(20,80),(24,96)]
    total_nb_totes = [int((((shape[0]*shape[1])-shape[0])*0.92)) for shape in rack_shapes]
    storages = [int(0.15 * nb_totes) for nb_totes in total_nb_totes]#15% of the totes in the aisle are stored back
    
    #generate random instance 
    for k in range(nb_instances):
      
        sols = {'FCFS':np.zeros((3,)),'SP1':np.zeros((3,))}
        
        for i in range(10):#10 replications per instance shape
            config = InstanceConfig(nb_aisles = 1,
                                weight_range=(10,32),seed=42+k+i,buffer_limit=100)
            instance = Instance(rack_shape = rack_shapes[k],nb_storages=storages[k],nb_retrievals=storages[k],
                            config = config)
            
            #SP1 optimal 
            sp1 = SP1(instance,instance.S_totes)
            opt_sol = sp1.solve(method='Optimal')
            opt_E, opt_T_sum = Simul(opt_sol,instance.distances).process()
            sols['SP1'] += np.array([opt_E,opt_T_sum,opt_sol.exec_time])
            
            #SP1 FCFS
            Simul.reset_pickup_drop_times(instance.S_totes)
            FCFS_sol = sp1.solve(method='FCFS')
            FCFS_E, FCFS_T_sum = Simul(FCFS_sol,instance.distances).process()
            sols['FCFS'] += np.array([FCFS_E,FCFS_T_sum,FCFS_sol.exec_time])
            
            print(f"Replication {i+1} of instance {k+1} solved.")
            
        for method in sols.keys():
            sols[method] = sols[method]/10#mean value of the 10 replications
        
            resultats.loc[len(resultats)] = [k+1,rack_shapes[k],storages[k],method,
                                        sols[method][0],sols[method][1],
                                        ((sols[method][0]-sols['FCFS'][0])/sols['FCFS'][0])*100,
                                        ((sols[method][1]-sols['FCFS'][1])/sols['FCFS'][1])*100,
                                        sols[method][2]]
   
        
        print(f"Instance {k+1} solved.")
   
    dir = "results\\"
    resultats.to_csv(dir+"SP1_vs_FCFS.csv")
    
        
    