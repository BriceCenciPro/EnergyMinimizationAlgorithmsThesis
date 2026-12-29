"""
A script to compare energy savings with optimal solution of SP1 compared to 
FCFS method 
"""

from pySlap.F.create_instances import Instance, InstanceMatrix
from pySlap.F.global_functions import _class_dispersion, _mean_cycle_time
from pySlap.SL.heuristics import HSLP
import pandas as pd
import numpy as np
import os 
import shutil
from types import MappingProxyType
from typing import Final

QUALITY_COLUMNS: Final = (
    "Balance score A",
    "Balance score B",
    "Balance score C",
    "Balance score D",
    "Mean S request time (s)",
    "Mean R request time (s)",
    "Requests per hour",
)


def _quality_metrics(instance: Instance, result: dict) -> dict[str, object]:
    class_scores = _class_dispersion(instance)
    mean_s_time, mean_r_time, requests_per_hour = _mean_cycle_time(
        result["Command_durations"], instance.totes
    )
    metrics = {
        f"Balance score {product_class}": class_scores[product_class][
            "balance_score"
        ]
        for product_class in ("A", "B", "C", "D")
    }
    metrics.update(
        {
            "Mean S request time (s)": mean_s_time,
            "Mean R request time (s)": mean_r_time,
            "Requests per hour": requests_per_hour,
        }
    )
    return metrics


def _mean_metric(values: list[object]) -> float | None:
    finite_values = [
        value for value in values
        if value is not None and np.isfinite(value)
    ]
    return float(np.mean(finite_values)) if finite_values else None


def prepare_output_dir(path):
    """Create an output directory and remove its previous contents."""
    os.makedirs(path, exist_ok=True)
    for entry in os.scandir(path):
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry.path)
        else:
            os.remove(entry.path)


# INSTANCE PARAMETERS
RACK_SHAPES: Final = ((10, 10),(15,15), (20, 20))
NB_REPLICATIONS: Final = 5
INITIAL_STORAGE: Final = "savoye"
RESULT_DIR_NAME: Final = "small_instances"
NB_WAVES: Final = 20
K_WAVES: Final = 4
SEQ_METHOD: Final = "FCFS"
AMES_KWARGS: Final = MappingProxyType({
    "probs": None,
    "method": "Savoye current state",
    "weights": None,
    "grad": 4,
})
heuristic_names = {'full names': ['minimum energy to store',
                                       'closest to next retrieval',
                                       'affinity based minimum energy to store',
                                       'return to initial location',
                                       'Savoye'],
'abreviated  names': ['MES','CNR','AMES','RIL','Savoye']}

resultats = pd.DataFrame(columns=['Instance','Method',
                                      'Total energy','SP1 energy','SP2 energy','SP3 energy',
                                      'Energy savings','SP1 savings','SP2 savings', 'SP3 savings',
                                      'Execution time', *QUALITY_COLUMNS])
all_results = pd.DataFrame(columns=['Instance', 'Replication', 'Method',
                                    'Total energy', 'SP1 energy', 'SP2 energy',
                                    'SP3 energy', 'Energy savings', 'SP1 savings',
                                    'SP2 savings', 'SP3 savings', 'Execution time',
                                    *QUALITY_COLUMNS])

if __name__ == "__main__":
    
    
    result_dir = f"results\\simple_heuristics\\{RESULT_DIR_NAME}\\"
    
    # Keep result_dir intact; only clear the instance-specific output folders.
    os.makedirs(result_dir, exist_ok=True)

    #generate random instance 
    for n in range(1, len(RACK_SHAPES) + 1):
        instance_dir = os.path.join(result_dir, f"Instance {n}")
        prepare_output_dir(instance_dir)
      
        sols = {heuristic_names['abreviated  names'][h]:np.zeros((7,)) 
                for h in range(len(heuristic_names['abreviated  names']))
                }
        quality_sols = {
            method: {metric: [] for metric in QUALITY_COLUMNS}
            for method in sols
        }
        
        for i in range(1, NB_REPLICATIONS + 1):
            replication_sols = {}
            replication_quality = {}
            instance = Instance(rack_shape=RACK_SHAPES[n - 1],
                                nb_waves=NB_WAVES, k_waves=K_WAVES,
                                nb_aisles=1, weight_range=(10, 32),
                                seed=42 + n + i, buffer_limit=2,
                                placement_strategy=INITIAL_STORAGE)
            
            IMatrix = InstanceMatrix(instance)
            
            replication_dir = (
                os.path.join(instance_dir, f"Replication {i}")
                if NB_REPLICATIONS > 1
                else instance_dir
            )
            prepare_output_dir(replication_dir)
            product_plots_dir = os.path.join(replication_dir, "product plots")
            weight_plots_dir = os.path.join(replication_dir, "weight plots")
            os.makedirs(product_plots_dir)
            os.makedirs(weight_plots_dir)

            # Save the initial state for this replication.
            IMatrix.plot_product_matrices(
                aisle=1,
                save = True,
                show= False,
                save_dir=product_plots_dir,
                file="initial",
            )
            IMatrix.plot_weight_matrices(
                aisle=1,
                save = True,
                show= False,
                save_dir=weight_plots_dir,
                file="initial",
            )
                        
            for method in sols.keys():
                
                sol = HSLP(instance, slap_method=method,
                           seq_method=SEQ_METHOD, randomstate=instance.seed, **AMES_KWARGS)
                quality = _quality_metrics(instance, sol)
                sols[method] += np.array([sol['SP1_energy'],sol['SP2_energy'],sol['SP3_energy'],
                                        sol['SP1_time'],sol['SP2_time'],sol['SP3_time'],sol['Execution time']])
                replication_quality[method] = quality
                for metric in QUALITY_COLUMNS:
                    quality_sols[method][metric].append(quality[metric])
                
                replication_sols[method] = np.array([
                    sol['SP1_energy'],
                    sol['SP2_energy'],
                    sol['SP3_energy'],
                    sol['SP1_time'],
                    sol['SP2_time'],
                    sol['SP3_time'],
                    sol['Execution time'],
                ])
                
            
                #save graphic results
                IMatrix.plot_product_matrices(aisle=1,
                                              save = True,
                                                show= False,
                                               save_dir=product_plots_dir,
                                               file=f'{method}_product_matrices')
                IMatrix.plot_weight_matrices(aisle=1,
                                             save = True,
                                            show= False,
                                              save_dir=weight_plots_dir,
                                              file=f'{method}_weight_matrices')
            
                #reset the instance to initial state 
                instance.reset()

            for method, values in replication_sols.items():
                total_energy = sum(values[:3])
                ril_values = replication_sols['RIL']
                savoye_values = replication_sols['Savoye']
                row = {
                    'Instance': n,
                    'Replication': i,
                    'Method': method,
                    'Total energy': total_energy,
                    'SP1 energy': values[0],
                    'SP2 energy': values[1],
                    'SP3 energy': values[2],
                    'Energy savings': (
                        (total_energy - sum(ril_values[:3]))
                        / sum(ril_values[:3])
                    ) * 100,
                    'SP1 savings': (
                        (values[0] - savoye_values[0]) / savoye_values[0]
                    ) * 100,
                    'SP2 savings': (
                        (values[1] - savoye_values[1]) / savoye_values[1]
                    ) * 100,
                    'SP3 savings': (
                        (values[2] - savoye_values[2]) / savoye_values[2]
                    ) * 100,
                    'Execution time': values[-1],
                }
                row.update(replication_quality[method])
                all_results.loc[len(all_results)] = [
                    row[column] for column in all_results.columns
                ]
            
            print(f"Replication {i} of instance {n} solved.")
            
        for method in sols.keys():
            sols[method] /= NB_REPLICATIONS  # mean value over all replications
            total_energy = sum(sols[method][:3])
            savoye_values = sols['Savoye']
            row = {
                'Instance': n,
                'Method': method,
                'Total energy': total_energy,
                'SP1 energy': sols[method][0],
                'SP2 energy': sols[method][1],
                'SP3 energy': sols[method][2],
                'Energy savings': (
                    (total_energy - sum(sols['RIL'][:3])) / sum(sols['RIL'][:3])
                ) * 100,
                'SP1 savings': (
                    (sols[method][0] - savoye_values[0]) / savoye_values[0]
                ) * 100,
                'SP2 savings': (
                    (sols[method][1] - savoye_values[1]) / savoye_values[1]
                ) * 100,
                'SP3 savings': (
                    (sols[method][2] - savoye_values[2]) / savoye_values[2]
                ) * 100,
                'Execution time': sols[method][-1],
            }
            row.update(
                {
                    metric: _mean_metric(quality_sols[method][metric])
                    for metric in QUALITY_COLUMNS
                }
            )
            resultats.loc[len(resultats)] = [
                row[column] for column in resultats.columns
            ]
   
        
        print(f"Instance {n} solved.")
   
    resultats.to_csv(result_dir+"mean_results.csv")
    all_results.to_csv(result_dir+"all_results.csv", index=False)
    
    