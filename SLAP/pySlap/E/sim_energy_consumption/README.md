# Simulation de la Consommation Énergétique — Entrepôt Automatisé SAVOYE

Ce projet simule le comportement cinématique et énergétique des trois composants mécaniques d'un entrepôt automatisé : l'**élévateur**, le **séquenceur** et la **navette**.

## Structure du projet

```
├── main.py                          # Script principal : Élévateur + Séquenceur + Navette
│
├── scripts/                         # Modules de simulation (cœur du projet)
│   ├── profil_pos_elevator.py       # Classe Elevator — profil 7 phases, énergie
│   ├── profil_pos_sequenceur.py     # Classe Sequenceur — variante sans contrepoids
│   ├── profil_pos_navette.py        # Classe NavetteComplete — translation + préhension
│   └── import_simulation_elev.py    # Classe Import_Missions_Elevateur — lecture .mat/.xlsx
│
├── exemples/                        # Données d'entrée pour les simulations
│   ├── elevateur/
│   │   ├── Commande.mat             # Fichier MATLAB — missions brutes
│   │   ├── elevateur_test.xlsx      # Fichier Excel — missions élévateur
│   │   ├── elevateur_test1.xlsx
│   │   ├── commande.pkl             # Consignes de position (pré-traitées)
│   │   ├── masse.pkl                # Masses embarquées (pré-traitées)
│   │   └── 202303012300_mission_elevateurV2.xlsx
│   └── navette/
│       ├── travels.npy              # Missions navette (positions + actions)
│       ├── masses.npy               # Masses associées aux missions
│       ├── HTM.npy                  # Matrice de transformation homogène
│       └── 202303012300_mission_navetteV2.xlsx
│
├── data/                            # Graphiques générés (sorties — ignorés par git)
│   ├── elevateur/
│   │   ├── test_elevator_kinematic_<n>.png
│   │   └── test_elevator_energ_<n>.png
│   ├── sequenceur/
│   │   ├── test_sequenceur_kinematic_<n>.png
│   │   └── test_sequenceur_energ_<n>.png
│   └── navette/
│       ├── navette_translation_kinematic_<n>.png
│       ├── navette_translation_energy_<n>.png
│       ├── navette_prehension_kinematic_<n>.png
│       └── navette_prehension_energy_<n>.png
│
├── documentation_IO_composants.md   # Schémas détaillés E/S de chaque composant
├── requirements.txt
└── README.md
```

## Script principal

`main.py` regroupe les trois composants dans des sections indépendantes. Chaque section suit la même structure : import des entrées, puis simulation.

```bash
python main.py
```

---

### Section ÉLÉVATEUR

**Option A — fichiers pré-traités (défaut) :**
- `exemples/elevateur/commande.pkl` — consignes de position [m]
- `exemples/elevateur/masse.pkl` — masses embarquées [kg] par segment

**Option B — fichiers source (pour régénérer les `.pkl`) :**
- `exemples/elevateur/Commande.mat` + `exemples/elevateur/elevateur_test.xlsx`
- décommenter le bloc `Import_Missions_Elevateur` dans `main.py`

**Option C — consignes manuelles :**
```python
commande_elev = [np.array([0, 10, 0])]
masse_elev    = [np.array([100, 500])]
```

Sorties : `data/elevateur/test_elevator_kinematic_N.png`, `test_elevator_energ_N.png`

---

### Section SÉQUENCEUR

Pas de fichier source dédié — consignes saisies directement dans `main.py` :

```python
commande_seq = np.array([0, 10, 3])   # consignes de position [m]
masse_seq    = np.array([32, 32])     # masses embarquées [kg]
tempo_seq    = np.array([2, 4])       # attentes entre déplacements [s]
```

Sorties : `data/sequenceur/test_sequenceur_kinematic_N.png`, `test_sequenceur_energ_N.png`

---

### Section NAVETTE

**Option A — fichier `.npy` (défaut) :**
- `exemples/navette/travels.npy` — tableau shape `(N, 4)` : `[position, action, masse, niveau]`
  - `action` : `0` = déplacement, `1` = prise, `2` = dépose
  - `niveau` : `1` → hauteur préhension 0.7 m / `2` → 1.1 m

**Option B — missions manuelles :**
```python
pose_data_nav = [
    [0.0,  0,  0, 0],   # Parking
    [12.5, 1,  0, 1],   # Prise niveau 1
    [25.8, 0, 25, 0],   # Transport
    [38.2, 2, 25, 2],   # Dépose niveau 2
    [0.0,  0,  0, 0],   # Retour parking
]
masse_nav = [0, 25, 25, 0]
```

Sorties : `data/navette/navette_*_kinematic_N.png`, `navette_*_energy_N.png`

---

## Composants simulés

| Composant     | Classe              | Axe        | Particularités                          |
|---------------|---------------------|------------|-----------------------------------------|
| Élévateur     | `Elevator`          | Vertical   | Contrepoids Mc=218.6 kg, profil 7 phases|
| Séquenceur    | `Sequenceur`        | Vertical   | Sans contrepoids, frottement sec Fr     |
| Navette       | `NavetteComplete`   | Horizontal | Translation + préhension, filtres FIR   |

Pour le détail des paramètres physiques (vitesses, accélérations, rapports de réduction…), voir [documentation_IO_composants.md](documentation_IO_composants.md).

---

## Installation

### Conda (recommandé)

```bash
conda create -n env_Savoye python=3.12
conda activate env_Savoye
pip install -r requirements.txt
```

### pip seul

```bash
pip install -r requirements.txt
```

**Dépendances :** `numpy`, `pandas`, `matplotlib`, `scipy`, `tqdm`, `openpyxl`
