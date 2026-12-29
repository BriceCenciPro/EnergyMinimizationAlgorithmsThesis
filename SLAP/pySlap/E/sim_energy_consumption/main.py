# -*- coding: utf-8 -*-
"""
Simulation de la consommation énergétique — Entrepôt automatisé SAVOYE
Composants : Élévateur, Séquenceur, Navette

Lancer avec : python main.py
"""

import os
import pickle
import numpy as np

from scripts import profil_pos_elevator  as elevator_class
from scripts import profil_pos_sequenceur as sequenceur_class
from scripts import profil_pos_navette    as navette_class

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
script_dir       = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

exemples_elev_dir = os.path.join(script_dir, 'exemples', 'elevateur')
exemples_nav_dir  = os.path.join(script_dir, 'exemples', 'navette')

for sub in ('data/elevateur', 'data/sequenceur', 'data/navette'):
    os.makedirs(os.path.join(script_dir, sub), exist_ok=True)

# ===========================================================================
# ÉLÉVATEUR
# ===========================================================================

# --- Import des entrées ---
# Option A : depuis les fichiers .pkl pré-traités (recommandé)
with open(os.path.join(exemples_elev_dir, 'commande.pkl'), 'rb') as f:
    commande_elev = pickle.load(f)
with open(os.path.join(exemples_elev_dir, 'masse.pkl'), 'rb') as f:
    masse_elev = pickle.load(f)

# Option B : depuis les fichiers source .mat / .xlsx (pour régénérer les .pkl)
# from scripts import import_simulation_elev as elevator_input
# elev_import  = elevator_input.Import_Missions_Elevateur(
#     os.path.join(exemples_elev_dir, 'Commande.mat'),
#     os.path.join(exemples_elev_dir, 'elevateur_test.xlsx'), 0)
# commande_elev, masse_elev = elev_import.generator_consignes()

# Option C : consignes manuelles
# commande_elev = [np.array([0, 10, 0])]
# masse_elev    = [np.array([100, 500])]

# --- Simulation ---
for ind in range(len(commande_elev)):
    elev = elevator_class.Elevator(commande_elev[ind], masse_elev[ind], ind)
    elev.get_kin_values(visu=True)
    elev.get_energ_values(visu=False)

# ===========================================================================
# SÉQUENCEUR
# ===========================================================================

# --- Import des entrées ---
# Consignes manuelles (pas de fichier source dédié)
commande_seq = np.array([0, 10, 3])   # consignes de position [m]
masse_seq    = np.array([32, 32])     # masses embarquées par segment [kg]
tempo_seq    = np.array([2, 4])       # attentes entre déplacements [s]

# --- Simulation ---
seq = sequenceur_class.Sequenceur(commande_seq, masse_seq, 0, tempo_seq)
seq.get_kin_values(visu=True)
seq.get_energ_values(visu=True)

# ===========================================================================
# NAVETTE
# ===========================================================================

# --- Import des entrées ---
# Option A : depuis travels.npy
travels = np.load(os.path.join(exemples_nav_dir, 'travels.npy'))
pose_data_nav = travels[:, :4].tolist()
masse_nav     = (np.zeros(travels.shape[0]) + 200).tolist()

# Option B : missions manuelles
# pose_data_nav = [
#     [0.0,  0,  0, 0],   # Parking
#     [12.5, 1,  0, 1],   # Prise niveau 1
#     [25.8, 0, 25, 0],   # Transport
#     [38.2, 2, 25, 2],   # Dépose niveau 2
#     [0.0,  0,  0, 0],   # Retour parking
# ]
# masse_nav = [0, 25, 25, 0]

# --- Simulation ---
navette = navette_class.NavetteComplete(pose_data_nav, masse_nav, num_nav=1)
navette.get_kin_values(visu=True)
navette.get_energ_values(visu=True)
