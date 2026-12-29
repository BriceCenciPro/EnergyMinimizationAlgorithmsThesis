# -*- coding: utf-8 -*-
"""
Classe Navette avec translation et préhension
@author: vincent-iori
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import lfilter
from tqdm import tqdm

def check_constraints_t(Tin):

    amax = 0.999999
    amin = 0.95
    Tout = Tin.copy()
    n = len(Tout)
    max_iterations = 1000
    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        changed = False

        for i in range(n - 2, -1, -1):
            if Tout[i] < sum(Tout[i + 1:]):
                sum_tail = sum(Tout[i + 2:])
                denom = 2 * Tout[i + 1]
                if denom == 0:
                    raise ValueError("Impossible de vérifier les contraintes : division par zéro dans check_constraints_t")

                a = -sum_tail / denom + ((sum_tail / denom) ** 2 + Tout[i] / Tout[i + 1]) ** 0.5
                a = min(max(a, amin), amax)

                new_i = Tout[i] / a
                new_ip1 = Tout[i + 1] * a

                if new_i == Tout[i] and new_ip1 == Tout[i + 1]:
                    continue

                Tout[i] = new_i
                Tout[i + 1] = new_ip1
                changed = True
                break

        if not changed:
            return Tout

    raise RecursionError("check_constraints_t n'a pas convergé après {} itérations".format(max_iterations))

def jerk_fun_navette_translation(a_max, d_max, v_abs_max, tj, h, h_init, Te, Dr, Jtot, rd, r2, r3, fr):

    if h == 0:
        # Cas spécial: pas de mouvement
        t = np.array([0])
        p = np.array([h_init])
        v = np.array([0])
        a = np.array([0])
        Omega = np.array([0])
        Pm = np.array([0])
        Cmoteur = np.array([0])
        E = np.array([0])
        return t, a, v, p, Omega, Pm, Cmoteur, E

    # Détermination du signe et des paramètres
    if h < 0:
        a_max = -a_max
        d_max = -d_max
        v_max = -v_abs_max
    else:
        v_max = v_abs_max

    ALPHA = np.sign(v_max)
    
    if tj == 0:
        Ja = np.inf
    else:
        Ja = a_max / tj

    delta_h = h
    q = np.array([abs(delta_h), abs(v_max), abs(a_max), abs(Ja)])
    
    # Calcul des temps de phase
    Tin = np.zeros(3)
    Tin[0] = q[0] / q[1] if q[1] != 0 else 0  # h / v_max
    Tin[1] = q[1] / q[2] if q[2] != 0 else 0  # v_max / a_max
    Tin[2] = q[2] / q[3] if q[3] != 0 else 0  # a_max / Ja
    
    # Vérification des contraintes
    c = 1
    for i in range(len(Tin) - 1):
        if Tin[i] < sum(Tin[i + 1:]):
            c = 0
            break
    
    if c == 0:
        Tin = check_constraints_t(Tin)

    # Application de la limitation de jerk avec filtres FIR
    total_time = sum(Tin)
    total_samples = round(total_time / Te)
    total_samples = int(np.ceil(total_time / Te))

    if total_samples == 0:
        total_samples = 1
    
    # Signal d'entrée échelon
    p = np.full(total_samples, abs(delta_h))
    
    # Application des filtres FIR pour limitation du jerk
    for i in range(3):
        filter_length = round(Tin[i] / Te)
        if filter_length > 0:
            b = np.ones(filter_length) / filter_length
            a = 1
            p = lfilter(b, a, p)

    # Calcul du temps
    t = np.arange(total_samples) * Te
    
    # Calcul des dérivées
    v = np.concatenate(([0], np.diff(p) / Te))
    a = np.concatenate(([0], np.diff(v) / Te))
    
    # Application du signe et offset
    p *= np.sign(delta_h)
    v *= np.sign(delta_h)
    a *= np.sign(delta_h)
    p += h_init

    # Calculs énergétiques
    Crt = fr
    Cm2 = Crt * ALPHA / r2 if ALPHA != 0 else 0
    
    Coeff_frottement = 0
    omega_acc_1 = a / (Dr / 2)
    omega_acc_m1 = omega_acc_1 * rd
    
    Cm1 = Jtot * omega_acc_m1 + Cm2
    
    # Calcul de la vitesse angulaire
    Omega = np.zeros(len(t))
    if len(Omega) > 0:
        Omega[0] = omega_acc_m1[0] * Te if len(omega_acc_m1) > 0 else 0
        if len(Omega) > 1:
            for i in range(1, len(Omega)):
                if i < len(omega_acc_m1):
                    Omega[i] = omega_acc_m1[i] * Te + Omega[i-1]
                else:
                    Omega[i] = Omega[i-1]
    
    # Puissance et couple moteur
    Pm = Cm1 * Omega + Coeff_frottement * Omega**2
    Cmoteur = Cm1 + Coeff_frottement * Omega
    
    # Énergie cumulée (uniquement si puissance > 0)
    E = np.zeros(len(t))
    for i in range(1, len(E)):
        if i < len(Pm):
            E[i] = max(Pm[i-1] / r3 * Te, 0) + E[i-1]
        else:
            E[i] = E[i-1]
       
    return t, a, v, p, Omega, Pm, Cmoteur, E


def approximate_shuttle_energy(distance: float, weight: float) -> float:
    """Approxime en joules l'énergie de translation d'une navette chargée.

    ``distance`` est la distance horizontale parcourue en mètres et ``weight``
    la masse transportée en kilogrammes. Le déplacement est supposé aller vers
    l'avant ; les paramètres physiques par défaut de ``NavetteComplete`` sont
    utilisés, sans inclure le cycle de préhension ni le retour à l'origine.
    """
    if not np.isfinite(distance) or not np.isfinite(weight):
        raise ValueError("La distance et le poids doivent être des valeurs finies.")
    if distance < 0:
        raise ValueError("La distance doit être positive ou nulle.")
    if weight < 0:
        raise ValueError("Le poids transporté doit être positif ou nul.")
    if distance == 0:
        return 0.0

    Te = 0.04
    Jm_tr = 3.7e-4
    J_app_tr = 0.799
    r2_tr = 0.95
    r3_tr = 0.898
    rd_tr = 9.1010
    Dr_tr = 0.15
    fr = 0.8252
    tj_tr = 1.2
    abs_max_v_tr = 3.0
    abs_max_a_tr = 1.5
    abs_max_d_tr = 1.5

    Jtot_tr = (
        Jm_tr
        + J_app_tr / rd_tr**2
        + weight * (Dr_tr / 2) ** 2 / rd_tr**2 / 2
    )
    results = jerk_fun_navette_translation(
        abs_max_a_tr,
        abs_max_d_tr,
        abs_max_v_tr,
        tj_tr,
        float(distance),
        0.0,
        Te,
        Dr_tr,
        Jtot_tr,
        rd_tr,
        r2_tr,
        r3_tr,
        fr,
    )
    return float(results[7][-1])


def jerk_fun_navette_prehension(a_max, d_max, v_abs_max, h, h_init, Te, Dr, Jtot, rd, r1, r2, r3, Fr):

    # Détermination du signe et des paramètres
    if h < 0:
        a_max = -a_max
        d_max = -d_max
        v_max = -v_abs_max
    else:
        v_max = v_abs_max

    ALPHA = np.sign(v_max)
    
    # Calcul des temps de phase (profil trapézoïdal)
    l2 = abs(h) - v_max**2 / (2 * abs(a_max)) - v_max**2 / (2 * abs(d_max))
    
    if l2 > 0:
        t1 = abs(v_max / a_max)
        t3 = abs(v_max / d_max)
        t2 = abs(l2 / v_max)
    else:
        v_max = np.sqrt(2 * abs(a_max * d_max * h) / (abs(d_max) + abs(a_max)))
        t1 = abs(v_max / a_max)
        t2 = 0
        t3 = abs(v_max / d_max)

    ttot = t1 + t2 + t3
    t = np.linspace(0, ttot, max(1, round(ttot / Te)))
    
    # Calcul des profils
    a = np.zeros(len(t))
    v = np.zeros(len(t))
    p = np.zeros(len(t))
    
    for i in range(len(t)):
        if t[i] < t1:
            a[i] = a_max
        elif t[i] >= t1 and t[i] < t1 + t2:
            a[i] = 0
        else:
            a[i] = d_max
            
        if i == 0:
            v[i] = a[i] * Te
            p[i] = h_init + Te * v[i]
        else:
            v[i] = v[i-1] + Te * a[i]
            p[i] = p[i-1] + Te * v[i]

    # Calculs énergétiques
    Crt = Fr * Dr / 2
    Cm2 = -(Crt * ALPHA) / (r1 * r2) if ALPHA != 0 else 0
    
    Coeff_frottement = 0.001
    Omega_acc_1 = -a / (Dr / 2)
    Omega_acc_m1 = Omega_acc_1 * rd
    
    Cm1 = Jtot / 2 * Omega_acc_m1 / (r1 * r2) + Cm2
    
    Omega = np.zeros(len(t))
    Pm = np.zeros(len(t))
    Cmoteur = np.zeros(len(t))
    E = np.zeros(len(t))
    
    for i in range(len(t)):
        if i == 0:
            Omega[i] = Omega_acc_m1[i] * Te if len(Omega_acc_m1) > i else 0
            Pm[i] = Cm1[i] * Omega[i] + Coeff_frottement * Omega[i]**2 if len(Cm1) > i else 0
            Cmoteur[i] = Cm1[i] if len(Cm1) > i else 0
            E[i] = 0
        else:
            Omega[i] = (Omega_acc_m1[i] * Te if len(Omega_acc_m1) > i else 0) + Omega[i-1]
            Pm[i] = (Cm1[i] if len(Cm1) > i else 0) * Omega[i] + Coeff_frottement * Omega[i]**2
            Cmoteur[i] = Cm1[i] if len(Cm1) > i else 0
            E[i] = max(Pm[i-1] / r3 * Te, 0) + E[i-1]
    
    return t, a, v, p, Omega, Pm, Cmoteur, E

class NavetteComplete:
    
    def __init__(self, pose_data, masses, num_nav, tempo=0):
        """
        Initialisation de la navette
        
        Args:
            pose_data: Données de positions et d'actions [position, type_action, masse, niveau]
            masses: Masses embarquées pour chaque mouvement
            num_nav: Numéro de la navette
            tempo: Temps d'attente entre mouvements
        """
        matplotlib.use('Agg')
        
        self.current_nav = num_nav
        self.pose_data = pose_data
        self.masses = masses
        self.tempo = tempo
        
        # Paramètres temporels
        self.Te = 0.04  # Temps d'échantillonnage (s) - comme dans le simulateur MATLAB
        self.Joule_kWh = 1 / (3.6 * 10**6)
        
        # Paramètres physiques translation (basés sur Init_tr dans simulateur)
        self.Ma_tr = 0      # Masse additionnelle translation
        self.Jm_tr = 3.7e-4  # Moment inertie moteur translation
        self.J_app_tr = 0.799  # Moment inertie appareil translation
        self.r1_tr = 1       # Rendement 1 translation
        self.r2_tr = 0.95    # Rendement réducteur translation
        self.r3_tr = 0.898   # Rendement moteur translation
        self.rd_tr = 9.1010  # Rapport réducteur translation
        self.Dr_tr = 0.15    # Diamètre roue translation
        self.fr = 0.8252     # Frottements secs translation
        
        # Paramètres cinématiques translation
        self.tj_tr = 1.2     # Temps de jerk translation
        self.abs_max_v_tr = 3.0    # Vitesse max translation
        self.abs_max_a_tr = 1.5    # Accélération max translation
        self.abs_max_d_tr = 1.5    # Décélération max translation
        
        # Paramètres physiques préhension (basés sur Init_pr dans simulateur)
        self.Ma_pr = 0       # Masse additionnelle préhension
        self.Jm_pr = 3.7e-4  # Moment inertie moteur préhension
        self.J_app_pr = 0.799  # Moment inertie appareil préhension
        self.r1_pr = 1       # Rendement 1 préhension
        self.r2_pr = 0.95    # Rendement réducteur préhension
        self.r3_pr = 0.898   # Rendement moteur préhension
        self.rd_pr = 9.1010  # Rapport réducteur préhension
        self.Dp_pr = 0.15    # Diamètre poulie préhension
        
        # Paramètres cinématiques préhension (variables selon niveau)
        self.tj_pr = 1.0     # Temps de jerk préhension
        self.abs_max_v_pr = 1.0    # Vitesse max préhension
        # Accélérations préhension dépendantes du type d'action et niveau
        self.abs_max_a_pr = {
            1: {1: 2.0, 2: 1.5},  # PRISE: niveau 1, niveau 2
            2: {1: 1.8, 2: 1.3}   # DEPOSE: niveau 1, niveau 2
        }
        self.abs_max_d_pr = {
            1: {1: 2.0, 2: 1.5},  # PRISE: niveau 1, niveau 2
            2: {1: 1.8, 2: 1.3}   # DEPOSE: niveau 1, niveau 2
        }
        
        # Hauteurs de préhension par niveau
        self.h_pr_base = {1: 0.7, 2: 1.1}
        
        # Variables de stockage des résultats
        self.nb_commande = len(pose_data) - 1
        
        # Résultats translation
        self.Time_tr = []
        self.a_tr = []
        self.v_tr = []
        self.l_tr = []
        self.consigne_tr = []
        self.Pm_tr = []
        self.Omega_tr = []
        self.Cmoteur_tr = []
        self.E_tr = []
        
        # Résultats préhension
        self.Time_pr = []
        self.a_pr = []
        self.v_pr = []
        self.l_pr = []
        self.consigne_pr = []
        self.Pm_pr = []
        self.Omega_pr = []
        self.Cmoteur_pr = []
        self.E_pr = []
        
        # Gestion des phases
        self.phase_tr = []
        self.phase_pr = []
        self.marche_tr = []
        self.marche_pr = []
        self.Jtot_tr = []
        self.Jtot_pr = []
        self.phase_inc_tr = [0]
        self.phase_inc_pr = [0]
        
        self.move_end_times_tr = []#to know the end time of each movement
        self.move_end_energies_tr = []#to know the energy of each movement
    
    def get_kin_values(self, visu=True):
        """
        Calcul des profils cinématiques pour translation et préhension
        """
        
        def get_concatenate_values_tr(self, Time_current, a_current, v_current, l_current, Jtot):
            """Concaténation des résultats translation"""
            if len(self.Time_tr) > 0:
                Time_current = Time_current + self.Time_tr[-1]
            
            self.Time_tr.extend(Time_current)
            self.a_tr.extend(a_current)
            self.v_tr.extend(v_current)
            self.l_tr.extend(l_current)
            self.marche_tr.append(1)
            self.Jtot_tr.append(Jtot)
            
        def get_concatenate_values_pr(self, Time_current, a_current, v_current, l_current, Jtot):
            """Concaténation des résultats préhension"""
            if len(self.Time_pr) > 0:
                Time_current = Time_current + self.Time_pr[-1]
            
            self.Time_pr.extend(Time_current)
            self.a_pr.extend(a_current)
            self.v_pr.extend(v_current)
            self.l_pr.extend(l_current)
            self.marche_pr.append(1)
            self.Jtot_pr.append(Jtot)
        
        # def visu_kinematics_tr(self, visu):
        #     """Visualisation translation"""
        #     if not self.Time_tr:
        #         return
                
        #     fig_number = self.current_nav * 10 + 1
        #     plt.figure(fig_number)
        #     plt.suptitle('Navette Translation Kinematics')
            
        #     ax1 = plt.subplot(311)
        #     plt.plot(self.Time_tr, self.l_tr, 'b-', label='Position')
        #     plt.ylabel("Position (m)")
        #     plt.legend()
            
        #     ax2 = plt.subplot(312)
        #     plt.plot(self.Time_tr, self.v_tr, 'g-', label='Vitesse')
        #     plt.ylabel("Velocity (m/s)")
        #     plt.legend()
            
        #     ax3 = plt.subplot(313)
        #     plt.plot(self.Time_tr, self.a_tr, 'r-', label='Accélération')
        #     plt.xlabel("Time (s)")
        #     plt.ylabel("Acceleration (m/s²)")
        #     plt.legend()
            
        #     plt.tight_layout()
        #     plt.savefig('./data/navette_translation_kinematic_{}.png'.format(self.current_nav + 1))
            
        #     if not visu:
        #         plt.close(fig_number)
        
        # def visu_kinematics_pr(self, visu):
        #     """Visualisation préhension"""
        #     if not self.Time_pr:
        #         return
                
        #     fig_number = self.current_nav * 10 + 3
        #     plt.figure(fig_number)
        #     plt.suptitle('Navette Préhension Kinematics')
            
        #     ax1 = plt.subplot(311)
        #     plt.plot(self.Time_pr, self.l_pr, 'b-', label='Position')
        #     plt.ylabel("Position (m)")
        #     plt.legend()
            
        #     ax2 = plt.subplot(312)
        #     plt.plot(self.Time_pr, self.v_pr, 'g-', label='Vitesse')
        #     plt.ylabel("Velocity (m/s)")
        #     plt.legend()
            
        #     ax3 = plt.subplot(313)
        #     plt.plot(self.Time_pr, self.a_pr, 'r-', label='Accélération')
        #     plt.xlabel("Time (s)")
        #     plt.ylabel("Acceleration (m/s²)")
        #     plt.legend()
            
        #     plt.tight_layout()
        #     plt.savefig('./data/navette_prehension_kinematic_{}.png'.format(self.current_nav + 1))
            
        #     if not visu:
        #         plt.close(fig_number)
        
        # Traitement de chaque mouvement
        for i in range(self.nb_commande):
            
            # Calcul de la masse embarquée
            if i < len(self.masses):
                Memb = self.masses[i]
            else:
                Memb = 0
            
            # === TRANSLATION ===
            # Calcul de l'inertie translation
            Jtot_tr = (self.Jm_tr + self.J_app_tr / self.rd_tr**2 + 
                      Memb * (self.Dr_tr / 2)**2 / self.rd_tr**2 / 2)
            
            # Position initiale et finale
            h_init = self.pose_data[i][0]
            h = self.pose_data[i + 1][0] - h_init
            
            # Si il y a un mouvement de translation
            if h != 0:
                results_tr = jerk_fun_navette_translation(
                    self.abs_max_a_tr, self.abs_max_d_tr, self.abs_max_v_tr, 
                    self.tj_tr, h, h_init, self.Te, 
                    self.Dr_tr, Jtot_tr, self.rd_tr, self.r2_tr, self.r3_tr, self.fr
                )
                
                Time_tr, a_tr, v_tr, l_tr = results_tr[0], results_tr[1], results_tr[2], results_tr[3]
                get_concatenate_values_tr(self, Time_tr, a_tr, v_tr, l_tr, Jtot_tr)
                self.phase_tr.append(len(Time_tr))
                
                if len(self.phase_tr) > 1:
                    self.phase_inc_tr.append(self.phase_tr[-2] + self.phase_inc_tr[-1])
                    
                self.move_end_times_tr.append(self.Time_tr[-1] if self.Time_tr else 0)  # fin du segment
                self.move_end_energies_tr.append(self.E_tr[-1] if self.E_tr else 0)  # énergie du segment
            
            # === PREHENSION ===
            # Vérification si préhension nécessaire
            if len(self.pose_data[i]) > 3 and self.pose_data[i][3] != 0:
                type_action = int(self.pose_data[i][1])  # 1=PRISE, 2=DEPOSE
                niveau = int(self.pose_data[i][3])
                
                if type_action in [1, 2] and niveau in [1, 2]:
                    
                    # Calcul de l'inertie préhension
                    mass_for_prehension = Memb if type_action == 2 else 0  # Masse pour DEPOSE
                    Jtot_pr = (self.Jm_pr + self.J_app_pr / self.rd_pr**2 + 
                              mass_for_prehension * (self.Dp_pr / 2)**2 / self.rd_pr**2)
                    
                    # Force de frottement basée sur la masse
                    Meq_pr = self.Ma_pr + mass_for_prehension
                    Fr = Meq_pr * 0.1
                    
                    # Mouvement aller (montée)
                    a_max_pr = self.abs_max_a_pr[type_action][niveau]
                    d_max_pr = self.abs_max_d_pr[type_action][niveau]
                    h_pr = self.h_pr_base[niveau]
                    
                    results_pr_aller = jerk_fun_navette_prehension(
                        a_max_pr, -d_max_pr, self.abs_max_v_pr, 
                        h_pr, 0, self.Te, self.Dp_pr, 
                        Jtot_pr, self.rd_pr, self.r1_pr, self.r2_pr, self.r3_pr, Fr
                    )
                    
                    Time_pr, a_pr, v_pr, l_pr = results_pr_aller[0], results_pr_aller[1], results_pr_aller[2], results_pr_aller[3]
                    get_concatenate_values_pr(self, Time_pr, a_pr, v_pr, l_pr, Jtot_pr)
                    self.phase_pr.append(len(Time_pr))
                    
                    if len(self.phase_pr) > 1:
                        self.phase_inc_pr.append(self.phase_pr[-2] + self.phase_inc_pr[-1])
                    
                    # Mouvement retour (descente) avec masse mise à jour
                    mass_for_return = Memb if type_action == 1 else 0  # Masse pour PRISE
                    Jtot_pr_retour = (self.Jm_pr + self.J_app_pr / self.rd_pr**2 + 
                                     mass_for_return * (self.Dp_pr / 2)**2 / self.rd_pr**2)
                    
                    Meq_pr_retour = self.Ma_pr + mass_for_return
                    Fr_retour = Meq_pr_retour * 0.1
                    
                    results_pr_retour = jerk_fun_navette_prehension(
                        a_max_pr, -d_max_pr, self.abs_max_v_pr, 
                        -h_pr, h_pr, self.Te, self.Dp_pr, 
                        Jtot_pr_retour, self.rd_pr, self.r1_pr, self.r2_pr, self.r3_pr, Fr_retour
                    )
                    
                    Time_pr, a_pr, v_pr, l_pr = results_pr_retour[0], results_pr_retour[1], results_pr_retour[2], results_pr_retour[3]
                    get_concatenate_values_pr(self, Time_pr, a_pr, v_pr, l_pr, Jtot_pr_retour)
                    self.phase_pr.append(len(Time_pr))
                    
                    if len(self.phase_pr) > 1:
                        self.phase_inc_pr.append(self.phase_pr[-2] + self.phase_inc_pr[-1])
        
        # Visualisation
        #visu_kinematics_tr(self, visu)
        #visu_kinematics_pr(self, visu)
    
    def get_energ_values(self, visu=True):
        """
        Calcul des consommations énergétiques pour translation et préhension
        """
        
        def calcul_couples_tr(self):
            """Recalcul et stockage des données énergétiques translation"""
            self.Pm_tr = []
            self.Omega_tr = []
            self.Cmoteur_tr = []
            self.E_tr = []
            
            # Recalcul avec stockage des données énergétiques
            for i in range(self.nb_commande):
                if i < len(self.masses):
                    Memb = self.masses[i]
                else:
                    Memb = 0
                
                # Calcul de l'inertie translation
                Jtot_tr = (self.Jm_tr + self.J_app_tr / self.rd_tr**2 + 
                          Memb * (self.Dr_tr / 2)**2 / self.rd_tr**2 / 2)
                
                # Position initiale et finale
                h_init = self.pose_data[i][0]
                h = self.pose_data[i + 1][0] - h_init
                
                # Si il y a un mouvement de translation
                if h != 0:
                    results_tr = jerk_fun_navette_translation(
                        self.abs_max_a_tr, self.abs_max_d_tr, self.abs_max_v_tr, 
                        self.tj_tr, h, h_init, self.Te, 
                        self.Dr_tr, Jtot_tr, self.rd_tr, self.r2_tr, self.r3_tr, self.fr
                    )
                    
                    # Récupération des données énergétiques
                    Omega_seg, Pm_seg, Cmoteur_seg, E_seg = results_tr[4], results_tr[5], results_tr[6], results_tr[7]
                    
                    # Ajustement de l'énergie cumulative
                    if len(self.E_tr) > 0:
                        E_seg = E_seg + self.E_tr[-1]
                    
                    self.Omega_tr.extend(Omega_seg)
                    self.Pm_tr.extend(Pm_seg)
                    self.Cmoteur_tr.extend(Cmoteur_seg)
                    self.E_tr.extend(E_seg)
        
        def calcul_couples_pr(self):
            """Recalcul et stockage des données énergétiques préhension"""
            self.Pm_pr = []
            self.Omega_pr = []
            self.Cmoteur_pr = []
            self.E_pr = []
            
            # Recalcul avec stockage des données énergétiques pour préhension
            for i in range(self.nb_commande):
                if i < len(self.masses):
                    Memb = self.masses[i]
                else:
                    Memb = 0
                
                # Vérification si préhension nécessaire
                if len(self.pose_data[i]) > 3 and self.pose_data[i][3] != 0:
                    type_action = int(self.pose_data[i][1])  # 1=PRISE, 2=DEPOSE
                    niveau = int(self.pose_data[i][3])
                    
                    if type_action in [1, 2] and niveau in [1, 2]:
                        
                        # Calcul de l'inertie préhension
                        mass_for_prehension = Memb if type_action == 2 else 0  # Masse pour DEPOSE
                        Jtot_pr = (self.Jm_pr + self.J_app_pr / self.rd_pr**2 + 
                                  mass_for_prehension * (self.Dp_pr / 2)**2 / self.rd_pr**2)
                        
                        # Force de frottement basée sur la masse
                        Meq_pr = self.Ma_pr + mass_for_prehension
                        Fr = Meq_pr * 0.1
                        
                        # Mouvement aller (montée)
                        a_max_pr = self.abs_max_a_pr[type_action][niveau]
                        d_max_pr = self.abs_max_d_pr[type_action][niveau]
                        h_pr = self.h_pr_base[niveau]
                        
                        results_pr_aller = jerk_fun_navette_prehension(
                            a_max_pr, -d_max_pr, self.abs_max_v_pr, 
                            h_pr, 0, self.Te, self.Dp_pr, 
                            Jtot_pr, self.rd_pr, self.r1_pr, self.r2_pr, self.r3_pr, Fr
                        )
                        
                        # Récupération des données énergétiques aller
                        Omega_seg, Pm_seg, Cmoteur_seg, E_seg = results_pr_aller[4], results_pr_aller[5], results_pr_aller[6], results_pr_aller[7]
                        
                        # Ajustement de l'énergie cumulative
                        if len(self.E_pr) > 0:
                            E_seg = E_seg + self.E_pr[-1]
                        
                        self.Omega_pr.extend(Omega_seg)
                        self.Pm_pr.extend(Pm_seg)
                        self.Cmoteur_pr.extend(Cmoteur_seg)
                        self.E_pr.extend(E_seg)
                        
                        # Mouvement retour (descente) avec masse mise à jour
                        mass_for_return = Memb if type_action == 1 else 0  # Masse pour PRISE
                        Jtot_pr_retour = (self.Jm_pr + self.J_app_pr / self.rd_pr**2 + 
                                         mass_for_return * (self.Dp_pr / 2)**2 / self.rd_pr**2)
                        
                        Meq_pr_retour = self.Ma_pr + mass_for_return
                        Fr_retour = Meq_pr_retour * 0.1
                        
                        results_pr_retour = jerk_fun_navette_prehension(
                            a_max_pr, -d_max_pr, self.abs_max_v_pr, 
                            -h_pr, h_pr, self.Te, self.Dp_pr, 
                            Jtot_pr_retour, self.rd_pr, self.r1_pr, self.r2_pr, self.r3_pr, Fr_retour
                        )
                        
                        # Récupération des données énergétiques retour
                        Omega_seg, Pm_seg, Cmoteur_seg, E_seg = results_pr_retour[4], results_pr_retour[5], results_pr_retour[6], results_pr_retour[7]
                        
                        # Ajustement de l'énergie cumulative
                        if len(self.E_pr) > 0:
                            E_seg = E_seg + self.E_pr[-1]
                        
                        self.Omega_pr.extend(Omega_seg)
                        self.Pm_pr.extend(Pm_seg)
                        self.Cmoteur_pr.extend(Cmoteur_seg)
                        self.E_pr.extend(E_seg)
        
        # def visu_energies(self, visu):
        #     """Visualisation des consommations énergétiques en fonction du temps"""
            
        #     # Calcul des métriques globales
        #     total_time_tr = self.Time_tr[-1] if self.Time_tr else 0
        #     total_time_pr = self.Time_pr[-1] if self.Time_pr else 0
        #     total_time = max(total_time_tr, total_time_pr)
            
        #     total_energy_tr = self.E_tr[-1] * self.Joule_kWh * 1000 if self.E_tr else 0  # En Wh
        #     total_energy_pr = self.E_pr[-1] * self.Joule_kWh * 1000 if self.E_pr else 0  # En Wh
            
        #     print(f"Navette {self.current_nav + 1}:")
        #     print(f"  Temps translation: {total_time_tr:.2f}s")
        #     print(f"  Temps préhension: {total_time_pr:.2f}s")
        #     print(f"  Temps total: {total_time:.2f}s")
        #     print(f"  Énergie translation: {total_energy_tr:.4f} Wh")
        #     print(f"  Énergie préhension: {total_energy_pr:.4f} Wh")
        #     print(f"  Énergie totale: {total_energy_tr + total_energy_pr:.4f} Wh")
                
        #         # === GRAPHIQUE 1: TRANSLATION ===
        #     if self.Time_tr and self.E_tr:
        #         fig_tr = self.current_nav * 10 + 5
        #         plt.figure(fig_tr, figsize=(12, 10))
        #         plt.suptitle('Navette Translation - Consommation Énergétique')
                
        #         # Conversion des énergies en Wh
        #         E_tr_Wh = np.array(self.E_tr) * self.Joule_kWh * 1000
        #         Pm_tr_W = np.array(self.Pm_tr)
                
        #         # Synchronisation des longueurs (prendre le minimum)
        #         min_len = min(len(self.Time_tr), len(self.Cmoteur_tr), len(Pm_tr_W), len(E_tr_Wh))
        #         Time_tr_sync = self.Time_tr[:min_len]
        #         Cmoteur_tr_sync = self.Cmoteur_tr[:min_len]
        #         Pm_tr_sync = Pm_tr_W[:min_len]
        #         E_tr_sync = E_tr_Wh[:min_len]
                
        #         ax1 = plt.subplot(311)
        #         plt.plot(Time_tr_sync, Cmoteur_tr_sync, 'b-', linewidth=2)
        #         plt.ylabel('Couple moteur (N.m)')
        #         plt.title('Couple moteur translation')
        #         plt.grid(True, alpha=0.3)
                
        #         ax2 = plt.subplot(312)
        #         plt.plot(Time_tr_sync, Pm_tr_sync / 1000, 'g-', linewidth=2)
        #         plt.ylabel('Puissance (kW)')
        #         plt.title('Puissance mécanique translation')
        #         plt.grid(True, alpha=0.3)
                
        #         ax3 = plt.subplot(313)
        #         plt.plot(Time_tr_sync, E_tr_sync, 'r-', linewidth=2)
        #         plt.xlabel('Temps (s)')
        #         plt.ylabel('Énergie cumulée (Wh)')
        #         plt.title(f'Énergie cumulée translation - Total: {total_energy_tr:.4f} Wh')
        #         plt.grid(True, alpha=0.3)
                
        #         plt.tight_layout()
        #         plt.savefig('./data/navette_translation_energy_{}.png'.format(self.current_nav + 1))
                    
        #     if visu:
        #         plt.close(fig_tr)
                
        #     # === GRAPHIQUE 2: PREHENSION ===
        #     if self.Time_pr and self.E_pr:
        #         fig_pr = self.current_nav * 10 + 6
        #         plt.figure(fig_pr, figsize=(12, 10))
        #         plt.suptitle('Navette Préhension - Consommation Énergétique')
                
        #         # Conversion des énergies en Wh
        #         E_pr_Wh = np.array(self.E_pr) * self.Joule_kWh * 1000
        #         Pm_pr_W = np.array(self.Pm_pr)
                
        #         # Synchronisation des longueurs (prendre le minimum)
        #         min_len_pr = min(len(self.Time_pr), len(self.Cmoteur_pr), len(Pm_pr_W), len(E_pr_Wh))
        #         Time_pr_sync = self.Time_pr[:min_len_pr]
        #         Cmoteur_pr_sync = self.Cmoteur_pr[:min_len_pr]
        #         Pm_pr_sync = Pm_pr_W[:min_len_pr]
        #         E_pr_sync = E_pr_Wh[:min_len_pr]
                
        #         ax1 = plt.subplot(311)
        #         plt.plot(Time_pr_sync, Cmoteur_pr_sync, 'b-', linewidth=2)
        #         plt.ylabel('Couple moteur (N.m)')
        #         plt.title('Couple moteur préhension')
        #         plt.grid(True, alpha=0.3)
                
        #         ax2 = plt.subplot(312)
        #         plt.plot(Time_pr_sync, Pm_pr_sync / 1000, 'g-', linewidth=2)
        #         plt.ylabel('Puissance (kW)')
        #         plt.title('Puissance mécanique préhension')
        #         plt.grid(True, alpha=0.3)
                
        #         ax3 = plt.subplot(313)
        #         plt.plot(Time_pr_sync, E_pr_sync, 'r-', linewidth=2)
        #         plt.xlabel('Temps (s)')
        #         plt.ylabel('Énergie cumulée (Wh)')
        #         plt.title(f'Énergie cumulée préhension - Total: {total_energy_pr:.4f} Wh')
        #         plt.grid(True, alpha=0.3)
                
        #         plt.tight_layout()
        #         plt.savefig('./data/navette_prehension_energy_{}.png'.format(self.current_nav + 1))
                
        #     if visu:
        #         plt.close(fig_pr)
                
        # # # Calcul des données énergétiques
        calcul_couples_tr(self)
        calcul_couples_pr(self)

        
        # # Visualisation des consommations énergétiques
        #visu_energies(self, visu)