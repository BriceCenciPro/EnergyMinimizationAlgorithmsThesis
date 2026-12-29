"""Generate useful graphics to compare SPP and DMH solutions."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd 

PATH_FILE = 'results\\csv_script_results\\'
FILE = 'SPP_vs_SPP-4_vs_DMH.csv'

def plot_time_comparison(dmh_times, spp_times,spp_4_times):
    """Plot the three curves of the three algorithms."""
    plt.figure(figsize=(10, 6))
    plt.plot(dmh_times, label='DMH')
    plt.plot(spp_times, label='SPP')
    plt.plot(spp_4_times, label='SPP-4')
    plt.xlabel('Instance')
    plt.ylabel('Execution Time (s)')
    plt.title('Time Comparison between DMH and SPP')
    plt.legend()
    plt.savefig(PATH_FILE + 'time_comparison.png')

def plot_energy_comparison(dmh_energies, spp_energies,spp_4_energies):
    """Plot the three curves of the three algorithms."""
    plt.figure(figsize=(10, 6))
    plt.plot(dmh_energies, label='DMH', linewidth=2)
    plt.plot(spp_energies, label='SPP', linewidth=1)
    plt.plot(spp_4_energies, label='SPP-4', linewidth=1)
    # plt.scatter(range(len(dmh_energies)), dmh_energies, color='grey', alpha=0.5)
    plt.scatter(range(len(spp_energies)), spp_energies, color='grey', alpha=0.75)
    # plt.scatter(range(len(spp_4_energies)), spp_4_energies, color='grey', alpha=0.5)
    plt.xlabel('Instance')
    plt.xticks(np.arange(len(dmh_energies)))  # Set x-ticks to match the number of instances
    plt.ylabel('Energy Consumption (kWh)')
    plt.title('Energy Comparison between DMH and SPP')
    plt.legend()
    plt.text(14, 0.022, f'DMH mean gap : {np.mean((dmh_energies - spp_energies)/spp_energies):.2f} kWh',fontsize=10, color='black')
    plt.text(14, 0.02, f'SPP-4 mean gap : {np.mean((spp_4_energies - spp_energies)/spp_4_energies):.2f} kWh', fontsize=10, color='black')
    plt.savefig(PATH_FILE + 'energy_comparison.png')
    
if __name__ == "__main__":
    
    df = pd.read_csv(PATH_FILE + FILE)
    df.sort_values(by=['Number of totes','Method'], ascending=[True,True], inplace=True)
    # dmh_times = df['Execution Time'].tolist()
    # spp_times = df['Execution Time'].tolist()
    # spp_4_times = df['Execution Time'].tolist()
    
    dmh_energies = df.query("Method == 'DMH'")['Energy (kWh)'].to_numpy()
    spp_energies = df.query("Method == 'SPP'")['Energy (kWh)'].to_numpy()
    spp_4_energies = df.query("Method == 'SPP-4'")['Energy (kWh)'].to_numpy()

    # plot_time_comparison(dmh_times, spp_times,spp_4_times)
    plot_energy_comparison(dmh_energies, spp_energies,spp_4_energies)