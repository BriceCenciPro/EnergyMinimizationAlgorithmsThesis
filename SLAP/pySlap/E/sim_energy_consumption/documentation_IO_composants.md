# Documentation des Entrées / Sorties — Simulation Consommation Énergétique

## Vue d'ensemble du système

Le simulateur modélise trois composants mécaniques d'un entrepôt automatisé :

- **Navette** (`NavetteComplete`) — transport horizontal avec préhension de bacs
- **Élévateur** (`Elevator`) — déplacement vertical de charges
- **Séquenceur** (`Sequenceur`) — axe vertical de type convoyeur (similaire à l'élévateur, motorisation différente)

---

## SCHÉMA 1 — Architecture globale du simulateur

```
╔══════════════════════════════════════════════════════════════════════╗
║                    SIMULATEUR ÉNERGÉTIQUE                            ║
║                                                                      ║
║   ┌──────────────────────────────────────────────────────────────┐   ║
║   │                        main.py                               │   ║
║   │   ┌────────────┐   ┌────────────┐   ┌──────────────────────┐ │   ║
║   │   │  ÉLÉVATEUR │   │ SÉQUENCEUR │   │       NAVETTE        │ │   ║
║   │   │  section   │   │  section   │   │       section        │ │   ║
║   │   └─────┬──────┘   └─────┬──────┘   └──────────┬───────────┘ │   ║
║   └─────────┼────────────────┼─────────────────────┼─────────────┘   ║
║             │                │                     │                 ║
║             ▼                ▼                     ▼                 ║
║   ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐       ║
║   │  Elevator    │  │  Sequenceur  │  │   NavetteComplete    │       ║
║   │  (scripts/)  │  │  (scripts/)  │  │   (Translation +     │       ║
║   │              │  │              │  │    Préhension)       │       ║
║   └──────┬───────┘  └──────┬───────┘  └──────────┬───────────┘       ║
║          │                 │                     │                   ║
║          ▼                 ▼                     ▼                   ║
║   ┌────────────────┐  ┌─────────────────┐  ┌──────────────────────┐  ║
║   │ data/elevateur/│  │ data/sequenceur/│  │    data/navette/     │  ║
║   │  kinematic_N   │  │  kinematic_N    │  │  translation_*_N     │  ║
║   │  energ_N       │  │  energ_N        │  │  prehension_*_N      │  ║
║   └────────────────┘  └─────────────────┘  └──────────────────────┘  ║
╚══════════════════════════════════════════════════════════════════════╝
```

---

## SCHÉMA 2 — Composant NAVETTE (`NavetteComplete`)

```
╔═══════════════════════════════════════════════════════════════════════════╗
║                        NAVETTE  (NavetteComplete)                         ║
╠═══════════════╦═══════════════════════════════╦═══════════════════════════╣
║    ENTRÉES    ║      TRAITEMENT INTERNE       ║       SORTIES             ║
╠═══════════════╬═══════════════════════════════╬═══════════════════════════╣
║               ║                               ║                           ║
║  pose_data    ║  ┌─────────────────────────┐  ║  CINÉMATIQUE              ║
║  Liste de N   ║  │   get_kin_values()      │  ║  ─────────────            ║
║  points :     ║  │                         │  ║  Time_tr   [s]            ║
║  [pos, action,║  │  TRANSLATION            │  ║  a_tr      [m/s²]         ║
║   masse,      ║  │  jerk_fun_navette_      │  ║  v_tr      [m/s]          ║
║   niveau]     ║  │  translation()          │  ║  l_tr      [m]            ║
║               ║  │  • Profil à jerk limité │  ║                           ║
║  masses       ║  │  • Filtres FIR          │  ║  Time_pr   [s]            ║
║  Masse emb.   ║  │                         │  ║  a_pr      [m/s²]         ║
║  par segment  ║  │  PRÉHENSION             │  ║  v_pr      [m/s]          ║
║  [kg]         ║  │  jerk_fun_navette_      │  ║  l_pr      [m]            ║
║               ║  │  prehension()           │  ║                           ║
║  num_nav      ║  │  • Profil trapézoïdal   │  ║  ÉNERGÉTIQUE              ║
║  Indice       ║  │  • Aller + Retour       │  ║  ─────────────            ║
║  navette      ║  └───────────┬─────────────┘  ║  Omega_tr  [rad/s]        ║
║               ║              │                ║  Pm_tr     [W]            ║
║  tempo        ║  ┌───────────▼─────────────┐  ║  Cmoteur_tr[N.m]          ║
║  Attente opt. ║  │   get_energ_values()    │  ║  E_tr      [J → Wh]       ║
║  [s]          ║  │  • Couple moteur Cm1,Cm2│  ║                           ║
║               ║  │  • Puissance mécanique  │  ║  Omega_pr  [rad/s]        ║
║  PARAMS FIXES ║  │  • Énergie cumulée      │  ║  Pm_pr     [W]            ║
║  ──────────── ║  │    (uniquement Pm>0)    │  ║  Cmoteur_pr[N.m]          ║
║  Te=0.04 s    ║  └───────────┬─────────────┘  ║  E_pr      [J → Wh]       ║
║  vmax=3 m/s   ║              │                ║                           ║
║  amax=1.5m/s² ║              ▼                ║  GRAPHIQUES (.png)        ║
║  tj=1.2 s     ║        Graphiques             ║  ─────────────────        ║
║  rd=9.1       ║        + Console              ║  data/navette/            ║
║  Dr=0.15 m    ║                               ║  navette_translation_     ║
║               ║                               ║  kinematic_N.png          ║
║               ║                               ║  navette_prehension_      ║
║               ║                               ║  kinematic_N.png          ║
║               ║                               ║  navette_translation_     ║
║               ║                               ║  energy_N.png             ║
║               ║                               ║  navette_prehension_      ║
║               ║                               ║  energy_N.png             ║
╚═══════════════╩═══════════════════════════════╩═══════════════════════════╝

  TYPE ACTION dans pose_data[i][1] :
    1 = PRISE  (navette prend un bac)
    2 = DEPOSE (navette dépose un bac)
  
  NIVEAU dans pose_data[i][3] :
    1 → h_préhension = 0.7 m,  amax = 2.0 m/s²
    2 → h_préhension = 1.1 m,  amax = 1.5 m/s²
```

---

## SCHÉMA 3 — Composant ÉLÉVATEUR (`Elevator`)

```
╔═══════════════════════════════════════════════════════════════════════════╗
║                           ÉLÉVATEUR  (Elevator)                           ║
╠═══════════════╦═══════════════════════════════╦═══════════════════════════╣
║    ENTRÉES    ║      TRAITEMENT INTERNE       ║       SORTIES             ║
╠═══════════════╬═══════════════════════════════╬═══════════════════════════╣
║               ║                               ║                           ║
║  commande     ║  ┌─────────────────────────┐  ║  CINÉMATIQUE              ║
║  Tableau de   ║  │   get_kin_values()      │  ║  ─────────────            ║
║  N consignes  ║  │                         │  ║  Time      [s]            ║
║  de position  ║  │  jerk_lim_profil()      │  ║  a         [m/s²]         ║
║  [m]          ║  │  Profil à 7 phases      │  ║  v         [m/s]          ║
║               ║  │  (jerk asymétrique) :   │  ║  l         [m]            ║
║  masses       ║  │  t1: accél. jerk↑       │  ║  consigne  [m]            ║
║  Masse emb.   ║  │  t2: accél. constante   │  ║                           ║
║  par segment  ║  │  t3: accél. jerk↓       │  ║  ÉNERGÉTIQUE              ║
║  [kg]         ║  │  t4: vitesse constante  │  ║  ─────────────            ║
║               ║  │  t5: frein. jerk↑       │  ║  Omega     [rad/s]        ║
║  num_elev     ║  │  t6: frein. constante   │  ║  Pm        [W]            ║
║  Indice       ║  │  t7: frein. jerk↓       │  ║  Cmoteur   [N.m]          ║
║  élévateur    ║  └───────────┬─────────────┘  ║  E         [J → kWh]      ║
║               ║              │                ║                           ║
║  tempo        ║  ┌───────────▼─────────────┐  ║  GRAPHIQUES (.png)        ║
║  Attente opt. ║  │   get_energ_values()    │  ║  ─────────────────        ║
║  [s]          ║  │                         │  ║  data/elevateur/          ║
║               ║  │  • Masse équiv. Meq     │  ║  test_elevator_           ║
║  PARAMS FIXES ║  │    = Ma + M_emb - Mc    │  ║  kinematic_N.png          ║
║  ──────────── ║  │  • Couple charge Cm2    │  ║  test_elevator_           ║
║  Te=0.001 s   ║  │  • Couple inertie Cm1   │  ║  energ_N.png              ║
║  Vm=4.5 m/s   ║  │  • Puissance + énergie  │  ║                           ║
║  Am=4.2 m/s²  ║  │    (uniquement Pm>0)    │  ║  CONSOLE                  ║
║  Fm=6.2 m/s²  ║  └───────────┬─────────────┘  ║  ─────────────            ║
║  Tj=0.2 s     ║              │                ║  Temps total [s]          ║
║  rd=10.148    ║              ▼                ║  Énergie totale [kWh]     ║
║  Dp=0.2629 m  ║        Graphiques             ║                           ║
║  Ma=175 kg    ║        + Console              ║                           ║
║  Mc=218.6 kg  ║                               ║                           ║
╚═══════════════╩═══════════════════════════════╩═══════════════════════════╝

  MASSE ÉQUIVALENTE :  Meq = Ma + M_emb - Mc
    Ma  = 175 kg  (masse appareil)
    Mc  = 218.6 kg (contrepoids)
    M_emb = masse charge transportée [kg]

  STATUT par segment :
    h > 0 → MONTÉE   (Am=4.2, Fm=6.2, Vm=+4.5)
    h < 0 → DESCENTE (Ad=6.2, Fd=4.2, Vm=-4.5)
```

---

## SCHÉMA 4 — Composant SÉQUENCEUR (`Sequenceur`)

```
╔═══════════════════════════════════════════════════════════════════════════╗
║                         SÉQUENCEUR  (Sequenceur)                          ║
╠═══════════════╦═══════════════════════════════╦═══════════════════════════╣
║    ENTRÉES    ║      TRAITEMENT INTERNE       ║       SORTIES             ║
╠═══════════════╬═══════════════════════════════╬═══════════════════════════╣
║               ║                               ║                           ║
║  commande     ║  ┌─────────────────────────┐  ║  CINÉMATIQUE              ║
║  Tableau de   ║  │   get_kin_values()      │  ║  ─────────────            ║
║  N consignes  ║  │                         │  ║  Time      [s]            ║
║  de position  ║  │  Même profil 7 phases   │  ║  a         [m/s²]         ║
║  [m]          ║  │  que l'élévateur        │  ║  v         [m/s]          ║
║               ║  │  jerk_lim_profil()      │  ║  l         [m]            ║
║  masses       ║  └───────────┬─────────────┘  ║  consigne  [m]            ║
║  Masse emb.   ║              │                ║                           ║
║  par segment  ║  ┌───────────▼─────────────┐  ║  ÉNERGÉTIQUE              ║
║  [kg]         ║  │   get_energ_values()    │  ║  ─────────────            ║
║               ║  │                         │  ║  Omega     [rad/s]        ║
║  num_seq      ║  │  • Masse équiv. Meq     │  ║  Pm        [W]            ║
║  Indice       ║  │    = Ma + M_emb         │  ║  Cmoteur   [N.m]          ║
║  séquenceur   ║  │  • Frottement sec Fr    │  ║  E         [J → kWh]      ║
║               ║  │    inclus dans Crt      │  ║                           ║
║  tempo        ║  │  • Couple + Puissance   │  ║  GRAPHIQUES (.png)        ║
║  Tableau des  ║  │  • Énergie cumulée      │  ║  ─────────────────        ║
║  attentes     ║  └───────────┬─────────────┘  ║  data/sequenceur/         ║
║  [s]          ║              │                ║  test_sequenceur_         ║
║               ║              ▼                ║  kinematic_N.png          ║
║  PARAMS FIXES ║        Graphiques             ║  test_sequenceur_         ║
║  ──────────── ║        + Console              ║  energ_N.png              ║
║  Te=0.001 s   ║                               ║                           ║
║  Vm=2.3 m/s   ║                               ║  CONSOLE                  ║
║  Am=7 m/s²    ║                               ║  ─────────────            ║
║  Fm=7 m/s²    ║                               ║  Temps total [s]          ║
║  Tj=0.19 s    ║                               ║  Énergie totale [kWh]     ║
║  rd=3.267     ║                               ║                           ║
║  Dp=0.066 m   ║                               ║                           ║
║  Ma=40 kg     ║                               ║                           ║
║  Fr=125 N     ║                               ║                           ║
╚═══════════════╩═══════════════════════════════╩═══════════════════════════╝

  DIFFÉRENCE vs ÉLÉVATEUR :
    • Pas de contrepoids (Mc) → Meq = Ma + M_emb
    • Frottement sec Fr=125 N inclus dans le couple résistant
    • Motorisation plus rapide (Am=7 vs 4.2), course plus courte
    • Jm différent : 135e-4 vs 107e-4 kg.m²
```

---

## SCHÉMA 5 — Flux de données complet (séquence d'appel)

```
  FICHIERS D'ENTRÉE                      CLASSES                 FICHIERS DE SORTIE
  ─────────────────                      ───────                 ──────────────────

  exemples/elevateur/
  ├─ commande.pkl  ──┐
  └─ masse.pkl     ──┼──► commande_elev[N], masse_elev[N]
                     │
  [Option B]         │    ┌───────────────┐
  ├─ Commande.mat ───┤    │  Elevator(    │──► get_kin_values() ──► data/elevateur/
  └─ elevateur.xlsx──┴──► │   commande,   │                         test_elevator_kinematic_N.png
     via Import_Missions   │   masse, ind) │──► get_energ_values()──► test_elevator_energ_N.png
                           └───────────────┘                        Console: t[s], E[kWh]

  [Consignes manuelles]
  commande_seq ──────────► ┌───────────────┐
  masse_seq                │  Sequenceur(  │──► get_kin_values() ──► data/sequenceur/
  tempo_seq                │   commande,   │                         test_sequenceur_kinematic_N.png
                           │   masse, ind, │──► get_energ_values()──► test_sequenceur_energ_N.png
                           │   tempo)      │                        Console: t[s], E[kWh]
                           └───────────────┘

  exemples/navette/
  └─ travels.npy ────────► ┌───────────────────────┐
                           │  NavetteComplete(     │──► get_kin_values() ──► data/navette/
  [Option B]               │   pose_data,          │                         navette_translation_kinematic_N.png
  missions manuelles       │   masses, num_nav)    │                     ──► navette_prehension_kinematic_N.png
                           │                       │──► get_energ_values()──► navette_translation_energy_N.png
                           └───────────────────────┘                     ──► navette_prehension_energy_N.png
                                                                             Console: t_tr, t_pr, E_tr, E_pr [Wh]
```

---

## SCHÉMA 6 — Profil cinématique à 7 phases (Élévateur & Séquenceur)

```
  Accélération a(t)
       ▲
  Amax │      ┌────┐
       │     /│    │\
       │    / │    │ \
    ───┼───/──┼────┼──\──────────────────/────\───► t
       │  /   │    │   \                /  t6  \
 -Fmax │ /    │    │    \  a=0 (t4)    /        \──
       │t1│t2 │ t3 │     └────────────┘
       │  jerk│const│jerk           t5│  const  │t7
              ─────────────────────────────────────
  Vitesse v(t)                    Vmax atteinte ou non

       ▲       ┌──────────────┐
  Vmax │      /│              │\
       │     / │              │ \
       │    /  │              │  \
    ───┼───/───┼──────────────┼───\──► t
       │  /    │              │    \
       │ /     │              │     \
       │/      │              │      \
```

---

## Tableau récapitulatif des paramètres clés

| Paramètre        | Navette (Translation) | Navette (Préhension) | Élévateur   | Séquenceur  |
|------------------|-----------------------|----------------------|-------------|-------------|
| Te [s]           | 0.04                  | 0.04                 | 0.001       | 0.001       |
| Vmax [m/s]       | 3.0                   | 1.0                  | 4.5         | 2.3         |
| Amax [m/s²]      | 1.5                   | 1.5–2.0 (selon niv.) | 4.2 / 6.2   | 7.0         |
| Tj [s]           | 1.2                   | —                    | 0.2         | 0.19        |
| rd               | 9.101                 | 9.101                | 10.148      | 3.267       |
| D roue/poulie [m]| 0.15                  | 0.15                 | 0.2629      | 0.066       |
| η réducteur r2   | 0.95                  | 0.95                 | 0.94        | 1.0         |
| η moteur r3      | 0.898                 | 0.898                | 0.898       | 0.95        |
| Masse struct [kg]| —                     | —                    | Ma=175      | Ma=40       |
| Contrepoids [kg] | —                     | —                    | Mc=218.6    | —           |
| Frottement sec   | fr=0.825 N            | Fr=f(Memb)           | —           | Fr=125 N    |

---

## Notes pour l'utilisation en PowerPoint

> Les schémas 1 à 5 peuvent être reproduits avec les formes **SmartArt** ou des tableaux PowerPoint.
> Recommandation : utiliser le schéma 1 en slide d'intro, puis un slide par composant (schémas 2, 3, 4), et le schéma 5 en slide de synthèse du pipeline.
> Le schéma 6 (profil 7 phases) peut être remplacé par une figure matplotlib exportée depuis les graphiques de simulation.
