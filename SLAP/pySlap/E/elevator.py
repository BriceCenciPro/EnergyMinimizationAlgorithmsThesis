# -*- coding: utf-8 -*-
"""
ElevatorFast — calcul d'énergie vectorisé pour de grandes séquences de consignes.
Dépendances : numpy, numba (optionnel mais fortement recommandé)
"""

import numpy as np
import warnings

try:
    import numba
    _NUMBA_OK = True
except ImportError:
    _NUMBA_OK = False
    warnings.warn(
        "Numba non disponible. compute_energy_segments() utilisera une boucle Python "
        "lente pour N > 10 000. Installer avec : pip install numba",
        stacklevel=2,
    )


# ---------------------------------------------------------------------------
# Kernel Numba (compilé à la première invocation, mis en cache ensuite)
# ---------------------------------------------------------------------------

def _build_numba_kernel():
    """Construit et retourne la fonction JIT. Appelé une seule fois."""

    @numba.njit(parallel=True, cache=True, fastmath=False)
    def _compute_energies(h_arr, Meq_arr, Jtot_arr,
                          Am, Fm, Ad, Fd, Vm, Tj, Te,
                          g, Dp, r1, r2, r3, rd):
        """
        Kernel Numba : calcule l'énergie électromécanique consommée pour chaque
        segment indépendamment, sans stocker le profil temporel.

        Paramètres
        ----------
        h_arr   : (N,) déplacements signés [m]
        Meq_arr : (N,) masse équivalente [kg]
        Jtot_arr: (N,) inertie totale ramenée moteur [kg·m²]
        Am..rd  : scalaires physiques identiques à la classe Elevator

        Retour
        ------
        E_arr   : (N,) énergie par segment [J]
        T_arr   : (N,) durée de mouvement par segment [s]
        """
        N = h_arr.shape[0]
        E_arr = np.zeros(N, dtype=np.float64)
        T_arr = np.zeros(N, dtype=np.float64)
        K_v = 2.0 * rd / Dp  # facteur vitesse linéaire → vitesse angulaire moteur

        for i in numba.prange(N):
            h = h_arr[i]
            if h == 0.0:
                continue

            Meq = Meq_arr[i]
            Jtot = Jtot_arr[i]

            # --- Paramètres de profil selon direction ---
            up = h > 0.0
            if up:
                Accel_max = Am
                Frein_max = -Fm
                Vit_max = Vm
            else:
                Accel_max = -Ad
                Frein_max = Fd
                Vit_max = -Vm

            Ja = Accel_max / Tj
            Jd = Frein_max / Tj
            t1 = Tj
            t3 = Tj
            t5 = Tj
            t7 = Tj

            # --- Calcul des temps de phase (identique à jerk_lim_profil) ---
            v1 = 0.5 * Ja * t1 * t1
            v2 = Vit_max - v1
            t2 = (v2 - v1) / Accel_max

            if t2 < 0.0:
                # Accélération max non atteinte
                t2 = 0.0
                Ja = Vit_max / (t1 * t1)
                Jd = -Vit_max / (t5 * t5)

            v6 = -0.5 * Jd * t1 * t1
            v5 = Vit_max - v6
            t6 = (v6 - v5) / Frein_max

            abs_Ja = abs(Ja)
            abs_Jd = abs(Jd)
            abs_A = abs(Accel_max)
            abs_F = abs(Frein_max)
            abs_V = abs(Vit_max)
            abs_v1 = abs(v1)
            abs_v6 = abs(v6)

            l1 = abs_Ja * t1 * t1 * t1 / 6.0
            l2 = 0.5 * abs_A * t2 * t2 + abs_v1 * t2
            l3 = abs_V * t3 - abs_Ja * t3 * t3 * t3 / 6.0
            l5 = abs_V * t5 - abs_Jd * t5 * t5 * t5 / 6.0
            l6 = 0.5 * abs_F * t6 * t6 + abs_v6 * t6
            l7 = abs_Jd * t7 * t7 * t7 / 6.0
            l4 = abs(h) - l1 - l2 - l3 - l5 - l6 - l7

            if l4 < 0.0:
                # Vitesse max non atteinte : résolution polynôme du 2e degré
                Ac = abs_A
                Dc = abs_F
                jA = abs_Ja
                jD = abs_Jd

                Ap = 1.0 / (2.0 * Ac) * Dc * Dc + 0.5 * Dc
                Bp = (Dc / (2.0 * Ac) * t1 * t1 * (2.0 * jD - jA)
                      + 2.0 * t1 * Dc
                      + 0.5 * jD * t1 * t1)
                Cp = ((-jA / 6.0 + 11.0 * jD / 6.0) * t1 ** 3
                      - abs(h) + l1 + l7
                      + 1.0 / (2.0 * Ac) * t1 ** 4 * (jD * (jD - jA)))

                disc = Bp * Bp - 4.0 * Ap * Cp
                if disc < 0.0:
                    continue
                sq = disc ** 0.5
                root_a = (-Bp + sq) / (2.0 * Ap)
                root_b = (-Bp - sq) / (2.0 * Ap)

                if root_a >= 0.0 and root_b >= 0.0:
                    t6 = root_a if root_a < root_b else root_b
                    # t2 recalculé pour la vitesse pic effectivement atteinte
                    t2 = (1.0 / Ac) * ((jD - jA) * t1 * t1 + Dc * t6)
                    t4 = 0.0
                elif root_a >= 0.0:
                    t6 = root_a
                    t2 = (1.0 / Ac) * ((jD - jA) * t1 * t1 + Dc * t6)
                    t4 = 0.0
                elif root_b >= 0.0:
                    t6 = root_b
                    t2 = (1.0 / Ac) * ((jD - jA) * t1 * t1 + Dc * t6)
                    t4 = 0.0
                else:
                    # Niveau 3 : Am non atteinte — τ_a (acc) et τ_d (dec) réduits
                    h_abs = abs(h)
                    tau_a = (h_abs * abs_F / (abs_A * (abs_A + abs_F))) ** 0.5
                    tau_d = (h_abs * abs_A / (abs_F * (abs_A + abs_F))) ** 0.5
                    t1 = tau_a;  t3 = tau_a
                    t5 = tau_d;  t7 = tau_d
                    t2 = 0.0;    t4 = 0.0;  t6 = 0.0
                    Ja = Accel_max / tau_a
                    Jd = Frein_max / tau_d
                    abs_V = abs_A * tau_a  # vitesse de pointe réduite
            else:
                t4 = l4 / abs_V

            ttot = t1 + t2 + t3 + t4 + t5 + t6 + t7
            n = int(round(ttot / Te))
            if n < 2:
                continue

            # --- Couple moteur pour la charge à vitesse constante (Cm2) ---
            Omega_t = 2.0 * abs_V / Dp
            Crt = Meq * g * Dp * 0.5
            Pa = Crt * Omega_t
            Pm2_v = Pa / (r1 * r2)
            Omega_m_max = Omega_t * rd
            Cm2 = Pm2_v / Omega_m_max if abs(Omega_m_max) > 1e-12 else 0.0

            # --- Bornes temporelles des phases ---
            T1 = t1
            T2 = T1 + t2
            T3 = T2 + t3
            T4 = T3 + t4
            T5 = T4 + t5
            T6 = T5 + t6

            # --- Intégration numérique (grille uniforme Te) ---
            # Formule continue par morceaux pour l'accélération.
            # Légère différence vs. le cumsum discret original (<< 1% sur l'énergie).
            omega_m = 0.0  # vitesse angulaire moteur [rad/s]
            E_seg = 0.0

            for j in range(n):
                t_j = j * Te

                if t_j < T1:
                    a_j = Ja * t_j
                elif t_j < T2:
                    a_j = Accel_max
                elif t_j < T3:
                    a_j = Accel_max - Ja * (t_j - T2)
                elif t_j < T4:
                    a_j = 0.0
                elif t_j < T5:
                    a_j = Jd * (t_j - T4)
                elif t_j < T6:
                    a_j = Frein_max
                else:
                    a_j = Frein_max - Jd * (t_j - T6)

                # Intégration de la vitesse angulaire moteur
                alpha_m = a_j * K_v
                omega_m += alpha_m * Te

                # Couple et puissance moteur
                Cm1 = Jtot * alpha_m + Cm2
                Pm_j = Cm1 * omega_m

                if Pm_j > 0.0:
                    E_seg += Pm_j / r3 * Te

            E_arr[i] = E_seg
            T_arr[i] = ttot

        return E_arr, T_arr

    return _compute_energies


if _NUMBA_OK:
    _numba_kernel = _build_numba_kernel()
else:
    _numba_kernel = None


# ---------------------------------------------------------------------------
# Classe principale
# ---------------------------------------------------------------------------

class ElevatorFast:
    """
    Calcul d'énergie optimisé pour des millions de consignes d'élévateur.

    Paramètres identiques à la classe Elevator de profil_pos_elevator.py,
    mais sans visualisation et sans stockage du profil temporel.

    Usage
    -----
        e = ElevatorFast(commande, masses)
        E_seg, E_total_J = e.compute_energy_segments()
        E_total_kWh = E_total_J * e.Joule_kWh
    """

    # Paramètres physiques (identiques à Elevator)
    Te = 0.001
    Joule_kWh = 1.0 / (3.6e6)
    Jm = 107e-4
    Jp = 0.183 + 0.222
    g = 9.81
    Ma = 175.0
    Mc = 218.6
    r1 = 0.95
    r2 = 0.94
    r3 = 0.8980
    rd = 10.148
    Dp = 0.2629
    Tj = 0.2
    Vm = 4.5
    Am = 4.2
    Fm = 6.2
    Ad = 6.2
    Fd = 4.2
    # Vm = Vm/3
    # Am = Am/3
    # Fm = Fm/3
    # Ad = Ad/3
    # Fd = 4.2

    def __init__(self, commande, masses, availability_times=None, start_time = 0.0, num_elev=0):
        self.commande = np.asarray(commande, dtype=np.float64)
        self.masses = np.asarray(masses, dtype=np.float64)
        self.nb_commande = self.commande.size - 1
        self.current_elev = num_elev
        
        if availability_times is not None :# if no availability times provided, not enter
            availability_times = np.asarray(availability_times, dtype=np.float64)
            if availability_times.size != self.nb_commande:
                raise ValueError(
                    f"target_times doit avoir {self.nb_commande} éléments "
                    f"(un par commande), reçu {availability_times.size}."
                )
        self.availability_times = availability_times
        self.start_time = float(start_time)
        # Timeline cumulée construite par compute_energy_segments()
        self.Time = [0.0]      # self.Time[-1] = temps courant
        self.Energy = [0.0]    # self.Energy[-1] = énergie cumulée correspondante
        self.wait_times = None  # temps d'attente inséré après chaque segment i
        self.initial_wait = 0.0  # attente avant la toute première commande

    # ------------------------------------------------------------------
    # Méthode principale
    # ------------------------------------------------------------------

    def compute_energy_segments(self):
        """
        Calcule l'énergie consommée et le temps de mouvement par segment,
        sans stocker le profil temporel complet.

        Retour
        ------
        E_seg_J      : np.ndarray (N,), énergie par segment [J]
        E_total_kWh  : float, énergie totale [kWh]
        T_total_s    : float, temps de mouvement total [s]
        compute_time : float, temps de calcul [s]

        Notes
        -----
        - Chaque segment est traité indépendamment (élévateur à l'arrêt entre deux
          consignes). L'énergie récupérée au freinage n'est pas comptabilisée
          (même hypothèse que le code classique : max(Pm, 0)).
        - Erreur vs. code classique : < 1 % (différence de discrétisation).
        """
        import time as _time

        h_arr = np.diff(self.commande)
        Meq_arr = self.Ma + self.masses - self.Mc
        Jtot_arr = (self.Jm
                    + self.Jp / self.rd ** 2
                    + (self.Mc + self.masses + self.Ma) * (self.Dp / 2) ** 2 / self.rd ** 2)

        t0 = _time.perf_counter()
        if _NUMBA_OK and _numba_kernel is not None:
            E_arr, T_arr = _numba_kernel(
                h_arr, Meq_arr, Jtot_arr,
                self.Am, self.Fm, self.Ad, self.Fd, self.Vm, self.Tj, self.Te,
                self.g, self.Dp, self.r1, self.r2, self.r3, self.rd,
            )
        else:
            E_arr, T_arr = self._python_fallback(h_arr, Meq_arr, Jtot_arr)
            
        # ------------------------------------------------------------------
        # Intégration séquentielle des temps cibles.
        # target_times[i] contraint le DÉBUT de la commande i+1, donc l'attente
        # est vérifiée juste après avoir terminé le segment i.
        # ------------------------------------------------------------------
        N = h_arr.shape[0]
        wait_arr = np.zeros(N, dtype=np.float64)

        self.Time = [0.0]
        self.Energy = [0.0]

        current_time = 0.0
        current_energy = 0.0
        
        initial_wait = 0.0
        if self.start_time is not None and current_time < self.start_time:
            initial_wait = self.start_time - current_time
            current_time += initial_wait
            self.Time.append(current_time)
            self.Energy.append(current_energy)
        self.initial_wait = initial_wait

        for i in range(N):
            # 1) Exécution du segment i (mouvement)
            current_time += T_arr[i]
            current_energy += E_arr[i]
            self.Time.append(current_time)
            self.Energy.append(current_energy)

            # 2) Vérification de la contrainte de temps pour démarrer i+1
            if self.availability_times is not None:
                target = self.availability_times[i]
                if not np.isnan(target) and current_time < target:
                    wait = target - current_time
                    wait_arr[i] = wait
                    current_time += wait
                    # Attente : pas de consommation, le temps avance seul
                    self.Time.append(current_time)
                    self.Energy.append(current_energy)   
                
        compute_time = _time.perf_counter() - t0
        self.wait_times = wait_arr
        E_total_kWh = float(np.sum(E_arr)) * self.Joule_kWh
        T_total_s = float(np.sum(T_arr))

        # print(f"Elevator {self.current_elev + 1}: "
        #       f"movement time = {T_total_s:.2f} s | "
        #       f"energy = {E_total_kWh:.4f} kWh | "
        #       f"computed in {compute_time:.3f} s")

        return E_arr, T_arr, E_total_kWh, T_total_s, compute_time,wait_arr,self.initial_wait

    # ------------------------------------------------------------------
    # Fallback Python (lent, mais correct)
    # ------------------------------------------------------------------

    def _python_fallback(self, h_arr, Meq_arr, Jtot_arr):
        N = len(h_arr)
        E_arr = np.zeros(N)
        T_arr = np.zeros(N)
        K_v = 2.0 * self.rd / self.Dp
        for i in range(N):
            if h_arr[i] == 0.0:
                continue
            E_arr[i], T_arr[i] = self._one_segment(h_arr[i], Meq_arr[i], Jtot_arr[i], K_v)
        return E_arr, T_arr

    def _one_segment(self, h, Meq, Jtot, K_v):
        return _one_segment_energy(
            h, Meq, Jtot, K_v, self.Te, self.Dp, self.Tj, self.Vm,
            self.Am, self.Fm, self.Ad, self.Fd, self.g, self.r1, self.r2,
            self.r3, self.rd,
        )


def _one_segment_energy(
    h, Meq, Jtot, K_v, Te, Dp, Tj, Vm, Am, Fm, Ad, Fd, g, r1, r2, r3, rd
):
    """Calcule l'énergie et la durée d'un déplacement avec le profil du modèle."""
    if h == 0.0:
        return 0.0, 0.0

    up = h > 0
    Accel_max = Am if up else -Ad
    Frein_max = -Fm if up else Fd
    Vit_max = Vm if up else -Vm

    Ja = Accel_max / Tj
    Jd = Frein_max / Tj
    t1 = t3 = t5 = t7 = Tj

    v1 = 0.5 * Ja * t1 ** 2
    v2 = Vit_max - v1
    t2 = (v2 - v1) / Accel_max
    if t2 < 0:
        t2 = 0.0
        Ja = Vit_max / t1 ** 2
        Jd = -Vit_max / t5 ** 2

    v6 = -0.5 * Jd * t1 ** 2
    v5 = Vit_max - v6
    t6 = (v6 - v5) / Frein_max

    l1 = abs(Ja) * t1 ** 3 / 6
    l2 = 0.5 * abs(Accel_max) * t2 ** 2 + abs(v1) * t2
    l3 = abs(Vit_max) * t3 - abs(Ja) * t3 ** 3 / 6
    l5 = abs(Vit_max) * t5 - abs(Jd) * t5 ** 3 / 6
    l6 = 0.5 * abs(Frein_max) * t6 ** 2 + abs(v6) * t6
    l7 = abs(Jd) * t7 ** 3 / 6
    l4 = abs(h) - l1 - l2 - l3 - l5 - l6 - l7

    if l4 < 0:
        Ac = abs(Accel_max); Dc = abs(Frein_max)
        jA = abs(Ja); jD = abs(Jd)
        A = 1 / (2 * Ac) * Dc ** 2 + 0.5 * Dc
        B = Dc / (2 * Ac) * t1 ** 2 * (2 * jD - jA) + 2 * t1 * Dc + 0.5 * jD * t1 ** 2
        C = (-jA / 6 + 11 * jD / 6) * t1 ** 3 - abs(h) + l1 + l7 + 1 / (2 * Ac) * t1 ** 4 * (jD * (jD - jA))
        roots = np.roots([A, B, C])
        pos = roots[roots >= 0]
        if len(pos):
            t6 = float(pos.min())
            t2 = (1 / Ac) * ((jD - jA) * t1 ** 2 + Dc * t6)
            t4 = 0.0
        else:
            h_abs = abs(h)
            tau_a = (h_abs * Dc / (Ac * (Ac + Dc))) ** 0.5
            tau_d = (h_abs * Ac / (Dc * (Ac + Dc))) ** 0.5
            t1 = tau_a;  t3 = tau_a
            t5 = tau_d;  t7 = tau_d
            t2 = 0.0;    t4 = 0.0;  t6 = 0.0
            Ja = Accel_max / tau_a
            Jd = Frein_max / tau_d
            Vit_max = Vit_max / abs(Vit_max) * Ac * tau_a
    else:
        t4 = l4 / abs(Vit_max)

    ttot = t1 + t2 + t3 + t4 + t5 + t6 + t7
    n = int(round(ttot / Te))
    if n < 2:
        return 0.0, ttot

    Omega_t = 2 * abs(Vit_max) / Dp
    Cm2 = (Meq * g * Dp / 2 * Omega_t
           / (r1 * r2)
           / (Omega_t * rd)) if abs(Omega_t) > 1e-12 else 0.0

    T1 = t1; T2 = T1 + t2; T3 = T2 + t3; T4 = T3 + t4; T5 = T4 + t5; T6 = T5 + t6
    omega_m = 0.0
    energy = 0.0
    for j in range(n):
        t_j = j * Te
        if t_j < T1:
            a_j = Ja * t_j
        elif t_j < T2:
            a_j = Accel_max
        elif t_j < T3:
            a_j = Accel_max - Ja * (t_j - T2)
        elif t_j < T4:
            a_j = 0.0
        elif t_j < T5:
            a_j = Jd * (t_j - T4)
        elif t_j < T6:
            a_j = Frein_max
        else:
            a_j = Frein_max - Jd * (t_j - T6)
        alpha_m = a_j * K_v
        omega_m += alpha_m * Te
        Pm_j = (Jtot * alpha_m + Cm2) * omega_m
        if Pm_j > 0:
            energy += Pm_j / r3 * Te
    return energy, ttot


def approximate_elevator_energy(distance: float, w: float) -> float:
    """Approxime en joules l'énergie d'un déplacement vertical avec la charge ``w``.

    ``distance`` est la distance verticale parcourue en mètres et ``w`` la masse
    transportée en kilogrammes. La distance est considérée comme un déplacement
    vers le haut, les paramètres physiques par défaut du modèle ``ElevatorFast``
    sont utilisés, et l'énergie de freinage récupérée n'est pas déduite.
    """
    if not all(np.isfinite(value) for value in (distance, w)):
        raise ValueError("La distance et le poids doivent être des valeurs finies.")
    if distance < 0:
        raise ValueError("La distance verticale doit être positive ou nulle.")
    if w < 0:
        raise ValueError("Le poids transporté doit être positif ou nul.")

    h = float(distance)
    if h == 0.0:
        return 0.0

    Te, Dp, Tj = 0.001, 0.2629, 0.2
    Vm, Am, Fm, Ad, Fd = 4.5, 4.2, 6.2, 6.2, 4.2
    g, r1, r2, r3, rd = 9.81, 0.95, 0.94, 0.8980, 10.148
    Ma, Mc, Jm, Jp = 175.0, 218.6, 107e-4, 0.183 + 0.222
    Meq = Ma + w - Mc
    Jtot = Jm + Jp / rd ** 2 + (Mc + w + Ma) * (Dp / 2) ** 2 / rd ** 2
    K_v = 2.0 * rd / Dp
    energy, _ = _one_segment_energy(
        h, Meq, Jtot, K_v, Te, Dp, Tj, Vm, Am, Fm, Ad, Fd, g, r1, r2, r3, rd
    )
    return float(energy)
