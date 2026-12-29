# -*- coding: utf-8 -*-
"""
Navette — méthode « par segment ».

Calcule l'énergie et la durée de chaque mouvement de la navette sans stocker le
profil temporel. Le modèle est celui de NavetteComplete
(scripts/profil_pos_navette.py), recalculé échantillon par échantillon dans une
boucle compilée par Numba :

  - translation : échelon filtré par 3 moyennes glissantes en cascade
    (équivalent de scipy.signal.lfilter), Te = 0.04 s ;
  - préhension  : profil trapézoïdal, un aller puis un retour.

Les résultats sont ceux de NavetteComplete aux arrondis flottants près
(voir docs/composants/navette.md).

Usage
-----
    nav = NavetteSegment(pose_data, masses, num_nav=0)
    res = nav.compute_energy_segments()          # Numba si disponible
    res.E_total_kWh, res.E_tr_seg, res.E_pr_seg

Dépendances : numpy, numba (optionnel mais fortement recommandé)
"""

import time
import warnings
from dataclasses import dataclass

import numpy as np

def regrouper(*colonnes):
    """
    Regroupe les segments dont toutes les entrées sont identiques.

    Paramètres
    ----------
    colonnes : tableaux (N,) — entrées du calcul d'un segment (h, masse, ...)

    Retour
    ------
    uniques : liste de tableaux (K,), une par colonne, K <= N
    inverse : tableau (N,) d'indices tel que uniques[k][inverse] == colonnes[k]

    La comparaison est exacte (pas d'arrondi) : le résultat est identique à un
    calcul sans regroupement.
    """
    X = np.column_stack([np.asarray(c, dtype=np.float64) for c in colonnes])
    if X.shape[0] == 0:
        return [np.empty(0) for _ in colonnes], np.empty(0, dtype=np.intp)
    U, inverse = np.unique(X, axis=0, return_inverse=True)
    uniques = [np.ascontiguousarray(U[:, k]) for k in range(U.shape[1])]
    return uniques, inverse.reshape(-1)


try:
    import numba
    _NUMBA_OK = True
except ImportError:
    numba = None
    _NUMBA_OK = False
    warnings.warn(
        "Numba non disponible : NavetteSegment utilisera la boucle Python (lente). "
        "Installer avec : pip install numba",
        stacklevel=2,
    )


# ---------------------------------------------------------------------------
# Calcul d'un segment — Python pur, compilé tel quel par Numba si disponible.
# Les opérations suivent l'ordre du code d'origine pour donner les mêmes
# arrondis flottants.
# ---------------------------------------------------------------------------

def _segment_translation(h, Jtot, a_abs, v_abs, tj, Te, Dr, rd, r2, r3, fr, coeff_fr):
    """
    Énergie [J] et durée [s] d'une translation de h mètres.

    Réplique jerk_fun_navette_translation : mêmes temps de filtre, même
    correction check_constraints_t, mêmes différences finies, même intégration.
    La durée est celle de NavetteComplete (dernier instant du vecteur temps),
    soit (n - 1)·Te.
    """
    if h == 0.0:
        return 0.0, 0.0

    h_abs = abs(h)
    alpha = 1.0 if h > 0.0 else -1.0

    # --- Durées des 3 filtres : |h|/v, v/a, a/J ---
    if tj != 0.0:
        j_abs = abs(a_abs / tj)
    else:
        j_abs = np.inf
    T0 = h_abs / v_abs if v_abs != 0.0 else 0.0
    T1 = v_abs / a_abs if a_abs != 0.0 else 0.0
    T2 = a_abs / j_abs if j_abs != 0.0 else 0.0

    # --- check_constraints_t, version itérative (i = 1 puis i = 0) ---
    while True:
        if T1 < T2:
            # somme de queue nulle : a = sqrt(T1 / T2)
            k = (T1 / T2) ** 0.5
            k = min(max(k, 0.95), 0.999999)
            T1 = T1 / k
            T2 = T2 * k
            continue
        if T0 < T1 + T2:
            s = T2
            d = 2.0 * T1
            k = -s / d + ((s / d) ** 2 + T0 / T1) ** 0.5
            k = min(max(k, 0.95), 0.999999)
            T0 = T0 / k
            T1 = T1 * k
            continue
        break

    n = int(np.ceil((T0 + T1 + T2) / Te))
    if n == 0:
        n = 1

    # --- Échelon filtré par 3 moyennes glissantes (lfilter à coefficients 1/L) ---
    p = np.full(n, h_abs)
    q = np.empty(n)
    for T in (T0, T1, T2):
        # round() de Python / NumPy : arrondi au pair le plus proche
        x = T / Te
        r = np.floor(x)
        reste = x - r
        if reste > 0.5 or (reste == 0.5 and r % 2.0 == 1.0):
            r += 1.0
        L = int(r)
        if L > 0:
            inv = 1.0 / L
            acc = 0.0
            for k in range(n):
                acc += p[k]
                if k >= L:
                    acc -= p[k - L]
                q[k] = acc * inv
            p, q = q, p

    # --- Dérivées, couple, puissance, énergie (une seule passe) ---
    demi_D = Dr / 2
    Cm2 = fr * alpha / r2
    omega = 0.0
    E = 0.0
    v_prec = 0.0
    for k in range(n):
        if k == 0:
            v_k = 0.0
            a_k = 0.0
        else:
            v_k = (p[k] - p[k - 1]) / Te
            a_k = (v_k - v_prec) / Te
        v_prec = v_k
        a_k = a_k * alpha

        omega_acc = a_k / demi_D * rd
        Cm1 = Jtot * omega_acc + Cm2
        omega = omega_acc * Te + omega

        # E[i] = max(Pm[i-1]/r3·Te, 0) + E[i-1] : le dernier échantillon ne compte pas
        if k < n - 1:
            Pm = Cm1 * omega + coeff_fr * omega ** 2
            e = Pm / r3 * Te
            if e > 0.0:
                E += e

    return E, (n - 1) * Te


def _segment_prehension(h, Jtot, Fr, a_abs, d_abs, v_abs, Te, Dp, rd, r1, r2, r3, coeff_fr):
    """
    Énergie [J] et durée [s] d'un mouvement de préhension (aller h > 0, retour h < 0).

    Réplique jerk_fun_navette_prehension appelée par NavetteComplete avec
    (a_max = a, d_max = -d, v_max = v).
    """
    a_max = a_abs
    d_max = -d_abs
    if h < 0.0:
        a_max = -a_max
        d_max = -d_max
        v_max = -v_abs
    else:
        v_max = v_abs
    alpha = np.sign(v_max)

    # --- Profil trapézoïdal ---
    l2 = abs(h) - v_max ** 2 / (2 * abs(a_max)) - v_max ** 2 / (2 * abs(d_max))
    if l2 > 0.0:
        t1 = abs(v_max / a_max)
        t3 = abs(v_max / d_max)
        t2 = abs(l2 / v_max)
    else:
        v_max = np.sqrt(2 * abs(a_max * d_max * h) / (abs(d_max) + abs(a_max)))
        t1 = abs(v_max / a_max)
        t2 = 0.0
        t3 = abs(v_max / d_max)
    ttot = t1 + t2 + t3

    # Nombre d'échantillons : max(1, round(ttot / Te)), arrondi au pair
    x = ttot / Te
    r = np.floor(x)
    reste = x - r
    if reste > 0.5 or (reste == 0.5 and r % 2.0 == 1.0):
        r += 1.0
    N = max(1, int(r))
    if N == 1:
        return 0.0, 0.0

    # --- Énergie (temps de np.linspace(0, ttot, N), intégration au pas Te) ---
    pas = ttot / (N - 1)
    t12 = t1 + t2
    demi_D = Dp / 2
    Crt = Fr * Dp / 2
    rr = r1 * r2
    Cm2 = -(Crt * alpha) / rr
    omega = 0.0
    E = 0.0
    for k in range(N):
        t_k = ttot if k == N - 1 else k * pas
        if t_k < t1:
            a_k = a_max
        elif t_k < t12:
            a_k = 0.0
        else:
            a_k = d_max

        omega_acc = -a_k / demi_D * rd
        Cm1 = Jtot / 2 * omega_acc / rr + Cm2
        omega = omega_acc * Te + omega

        if k < N - 1:
            Pm = Cm1 * omega + coeff_fr * omega ** 2
            e = Pm / r3 * Te
            if e > 0.0:
                E += e

    return E, ttot


# ---------------------------------------------------------------------------
# Boucles sur les segments
# ---------------------------------------------------------------------------

def _boucle_translation_python(h, Jtot, *params):
    N = h.shape[0]
    E = np.zeros(N)
    T = np.zeros(N)
    for i in range(N):
        E[i], T[i] = _segment_translation(h[i], Jtot[i], *params)
    return E, T


def _boucle_prehension_python(h, Jtot, Fr, a, d, *params):
    N = h.shape[0]
    E = np.zeros(N)
    T = np.zeros(N)
    for i in range(N):
        E[i], T[i] = _segment_prehension(h[i], Jtot[i], Fr[i], a[i], d[i], *params)
    return E, T


if _NUMBA_OK:
    _segment_translation_nb = numba.njit(cache=True)(_segment_translation)
    _segment_prehension_nb = numba.njit(cache=True)(_segment_prehension)

    @numba.njit(parallel=True, cache=True)
    def _boucle_translation_numba(h, Jtot, a_abs, v_abs, tj, Te, Dr, rd, r2, r3, fr, coeff_fr):
        N = h.shape[0]
        E = np.zeros(N)
        T = np.zeros(N)
        for i in numba.prange(N):
            e, t = _segment_translation_nb(h[i], Jtot[i], a_abs, v_abs, tj, Te,
                                           Dr, rd, r2, r3, fr, coeff_fr)
            E[i] = e
            T[i] = t
        return E, T

    @numba.njit(parallel=True, cache=True)
    def _boucle_prehension_numba(h, Jtot, Fr, a, d, v_abs, Te, Dp, rd, r1, r2, r3, coeff_fr):
        N = h.shape[0]
        E = np.zeros(N)
        T = np.zeros(N)
        for i in numba.prange(N):
            e, t = _segment_prehension_nb(h[i], Jtot[i], Fr[i], a[i], d[i], v_abs,
                                          Te, Dp, rd, r1, r2, r3, coeff_fr)
            E[i] = e
            T[i] = t
        return E, T


# ---------------------------------------------------------------------------
# Résultat
# ---------------------------------------------------------------------------

@dataclass
class ResultatNavette:
    """Sortie de NavetteSegment.compute_energy_segments()."""
    E_tr_seg: np.ndarray      # (N,) énergie de translation par segment [J]
    T_tr_seg: np.ndarray      # (N,) durée de translation par segment [s]
    E_pr_seg: np.ndarray      # (N,) énergie de préhension (aller + retour) au départ du segment [J]
    T_pr_seg: np.ndarray      # (N,) durée de préhension (aller + retour) [s]
    E_tr_kWh: float
    E_pr_kWh: float
    E_total_kWh: float
    T_tr_s: float
    T_pr_s: float
    T_total_s: float         # instant absolu de fin, attentes comprises [s]
    wait_times: np.ndarray   # (N,) attente avant la commande suivante [s]
    initial_wait: float      # attente avant la première commande [s]
    compute_time: float       # [s], préparation + regroupement + calcul
    backend: str              # "numba" ou "python"
    n_calc_tr: int            # translations réellement calculées (après regroupement)
    n_calc_pr: int            # mouvements de préhension réellement calculés


# ---------------------------------------------------------------------------
# Classe principale
# ---------------------------------------------------------------------------

class NavetteSegment:
    """
    Calcul d'énergie de la navette, un scalaire par segment.

    Mêmes entrées et mêmes paramètres que NavetteComplete
    (scripts/profil_pos_navette.py), sans profil temporel ni graphique.

    Entrées
    -------
    pose_data : (N+1, 4) [position, type_action, masse, niveau]
                type_action : 1 = PRISE, 2 = DEPOSE ; niveau : 1 ou 2
    masses    : (N,) masse embarquée pendant le segment i → i+1 [kg]
    num_nav   : numéro de la navette (affichage)
    start_time : instant auquel commence la première commande [s]
    availability_times : (N,) instants de disponibilité après chaque commande
                         [s] ; le dernier élément est sans effet s'il n'y a
                         pas de commande suivante
    """

    Te = 0.04
    Joule_kWh = 1 / (3.6 * 10**6)

    # Translation (identique à NavetteComplete)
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
    coeff_frottement_tr = 0.0

    # Préhension (identique à NavetteComplete)
    Ma_pr = 0
    Jm_pr = 3.7e-4
    J_app_pr = 0.799
    r1_pr = 1
    r2_pr = 0.95
    r3_pr = 0.898
    rd_pr = 9.1010
    Dp_pr = 0.15
    abs_max_v_pr = 1.0
    abs_max_a_pr = {1: {1: 2.0, 2: 1.5}, 2: {1: 1.8, 2: 1.3}}   # [type][niveau]
    abs_max_d_pr = {1: {1: 2.0, 2: 1.5}, 2: {1: 1.8, 2: 1.3}}
    h_pr_base = {1: 0.7, 2: 1.1}
    coeff_frottement_pr = 0.001
    coeff_Fr_pr = 0.1      # Fr = (Ma_pr + masse) · 0.1

    def __init__(self, pose_data, masses, num_nav=0, start_time=0.0,
                 availability_times=None):
        self.current_nav = num_nav
        self.pose = np.asarray(pose_data, dtype=np.float64)
        if self.pose.ndim != 2:
            raise ValueError("pose_data doit être un tableau 2D [position, type, masse, niveau]")
        masses = np.asarray(masses, dtype=np.float64)
        if masses.ndim != 1:
            raise ValueError("masses doit être un tableau 1D (une masse par segment)")
        self.nb_commande = self.pose.shape[0] - 1
        if availability_times is not None:
            availability_times = np.asarray(availability_times, dtype=np.float64)
            if availability_times.ndim != 1 or availability_times.size != self.nb_commande:
                raise ValueError(
                    f"availability_times doit avoir {self.nb_commande} éléments "
                    f"(un par commande), reçu {availability_times.size}."
                )
        self.availability_times = availability_times
        self.start_time = float(start_time)
        self.Time = [0.0]
        self.Energy = [0.0]
        self.wait_times = np.zeros(self.nb_commande, dtype=np.float64)
        self.initial_wait = 0.0

        # Memb = masses[i] si i < len(masses), sinon 0 (comme NavetteComplete)
        self.Memb = np.zeros(self.nb_commande)
        k = min(self.nb_commande, masses.size)
        self.Memb[:k] = masses[:k]

    # ------------------------------------------------------------------
    # Préparation des entrées
    # ------------------------------------------------------------------

    def _entrees_translation(self):
        pos = self.pose[:, 0]
        h = pos[1:] - pos[:-1]
        Jtot = (self.Jm_tr + self.J_app_tr / self.rd_tr**2
                + self.Memb * (self.Dr_tr / 2)**2 / self.rd_tr**2 / 2)
        return h, Jtot

    def _entrees_prehension(self):
        """Indices des segments avec préhension et entrées (aller puis retour)."""
        n = self.nb_commande
        if self.pose.shape[1] <= 3 or n == 0:
            return np.empty(0, dtype=np.intp), [np.empty(0)] * 5

        type_ = np.trunc(self.pose[:n, 1]).astype(np.int64)
        niveau = np.trunc(self.pose[:n, 3]).astype(np.int64)
        actif = ((self.pose[:n, 3] != 0)
                 & np.isin(type_, (1, 2)) & np.isin(niveau, (1, 2)))
        idx = np.nonzero(actif)[0]
        type_, niveau, M = type_[idx], niveau[idx], self.Memb[idx]

        tab_a = np.zeros((3, 3))
        tab_d = np.zeros((3, 3))
        tab_h = np.zeros(3)
        for t in (1, 2):
            for nv in (1, 2):
                tab_a[t, nv] = self.abs_max_a_pr[t][nv]
                tab_d[t, nv] = self.abs_max_d_pr[t][nv]
        for nv in (1, 2):
            tab_h[nv] = self.h_pr_base[nv]
        a = tab_a[type_, niveau]
        d = tab_d[type_, niveau]
        h_pr = tab_h[niveau]

        # Aller : masse portée en DEPOSE ; retour : masse portée en PRISE
        m_aller = np.where(type_ == 2, M, 0.0)
        m_retour = np.where(type_ == 1, M, 0.0)

        def inertie(m):
            return (self.Jm_pr + self.J_app_pr / self.rd_pr**2
                    + m * (self.Dp_pr / 2)**2 / self.rd_pr**2)

        h_all = np.concatenate([h_pr, -h_pr])
        Jtot = np.concatenate([inertie(m_aller), inertie(m_retour)])
        Fr = np.concatenate([(self.Ma_pr + m_aller) * self.coeff_Fr_pr,
                             (self.Ma_pr + m_retour) * self.coeff_Fr_pr])
        return idx, [h_all, Jtot, Fr, np.concatenate([a, a]), np.concatenate([d, d])]

    # ------------------------------------------------------------------
    # Calcul
    # ------------------------------------------------------------------

    def _calcul_translation(self, h, Jtot, numba_actif):
        params = (float(self.abs_max_a_tr), float(self.abs_max_v_tr), float(self.tj_tr),
                  float(self.Te), float(self.Dr_tr), float(self.rd_tr), float(self.r2_tr),
                  float(self.r3_tr), float(self.fr), float(self.coeff_frottement_tr))
        if numba_actif:
            return _boucle_translation_numba(h, Jtot, *params)
        return _boucle_translation_python(h, Jtot, *params)

    def _calcul_prehension(self, h, Jtot, Fr, a, d, numba_actif):
        params = (float(self.abs_max_v_pr), float(self.Te), float(self.Dp_pr),
                  float(self.rd_pr), float(self.r1_pr), float(self.r2_pr),
                  float(self.r3_pr), float(self.coeff_frottement_pr))
        if numba_actif:
            return _boucle_prehension_numba(h, Jtot, Fr, a, d, *params)
        return _boucle_prehension_python(h, Jtot, Fr, a, d, *params)

    def compute_energy_segments(self, dedup=None, backend="auto", verbose=True):
        """
        Énergie et durée de chaque segment, sans profil temporel.

        Paramètres
        ----------
        dedup   : True → les segments aux entrées identiques ne sont calculés
                  qu'une fois (résultat identique bit à bit).
                  None (défaut) → activé seulement avec la boucle Python : avec
                  Numba, le tri des doublons coûte plus que le calcul évité.
        backend : "auto" (Numba si disponible), "numba" ou "python"
        verbose : affiche un résumé

        Retour
        ------
        ResultatNavette
        T_total_s est l'instant de fin absolu, incluant start_time et les
        attentes ; T_tr_s et T_pr_s restent les durées de mouvement.
        """
        if backend == "auto":
            backend = "numba" if _NUMBA_OK else "python"
        if backend == "numba" and not _NUMBA_OK:
            raise RuntimeError("backend='numba' demandé mais Numba n'est pas installé")
        numba_actif = backend == "numba"
        if dedup is None:
            dedup = not numba_actif

        t0 = time.perf_counter()
        n = self.nb_commande

        # --- Translation ---
        h, Jtot = self._entrees_translation()
        if dedup:
            (h_u, J_u), inv = regrouper(h, Jtot)
            E_u, T_u = self._calcul_translation(h_u, J_u, numba_actif)
            E_tr, T_tr = E_u[inv], T_u[inv]
            n_calc_tr = h_u.size
        else:
            E_tr, T_tr = self._calcul_translation(np.ascontiguousarray(h), Jtot, numba_actif)
            n_calc_tr = h.size

        # --- Préhension ---
        idx, entrees = self._entrees_prehension()
        E_pr = np.zeros(n)
        T_pr = np.zeros(n)
        n_calc_pr = 0
        if idx.size:
            if dedup:
                uniques, inv = regrouper(*entrees)
                E_u, T_u = self._calcul_prehension(*uniques, numba_actif)
                E_mv, T_mv = E_u[inv], T_u[inv]
                n_calc_pr = uniques[0].size
            else:
                E_mv, T_mv = self._calcul_prehension(*entrees, numba_actif)
                n_calc_pr = entrees[0].size
            K = idx.size
            E_pr[idx] = E_mv[:K] + E_mv[K:]
            T_pr[idx] = T_mv[:K] + T_mv[K:]

        # Intégration séquentielle du calendrier : chaque commande comprend
        # sa préhension et sa translation, puis la disponibilité de la suivante
        # est vérifiée. Les attentes ne consomment pas d'énergie.
        wait_times = np.zeros(n, dtype=np.float64)
        self.Time = [0.0]
        self.Energy = [0.0]
        current_time = 0.0
        current_energy = 0.0
        initial_wait = max(0.0, self.start_time - current_time)
        if initial_wait:
            current_time += initial_wait
            self.Time.append(current_time)
            self.Energy.append(current_energy)

        for i in range(n):
            current_time += T_tr[i] + T_pr[i]
            current_energy += E_tr[i] + E_pr[i]
            self.Time.append(current_time)
            self.Energy.append(current_energy)

            if self.availability_times is not None and i < n - 1:
                target = self.availability_times[i]
                if not np.isnan(target) and current_time < target:
                    wait = target - current_time
                    wait_times[i] = wait
                    current_time += wait
                    self.Time.append(current_time)
                    self.Energy.append(current_energy)

        self.wait_times = wait_times
        self.initial_wait = initial_wait
        compute_time = time.perf_counter() - t0

        E_tr_kWh = float(np.sum(E_tr)) * self.Joule_kWh
        E_pr_kWh = float(np.sum(E_pr)) * self.Joule_kWh
        res = ResultatNavette(
            E_tr_seg=E_tr, T_tr_seg=T_tr, E_pr_seg=E_pr, T_pr_seg=T_pr,
            E_tr_kWh=E_tr_kWh, E_pr_kWh=E_pr_kWh, E_total_kWh=E_tr_kWh + E_pr_kWh,
            T_tr_s=float(np.sum(T_tr)), T_pr_s=float(np.sum(T_pr)),
            T_total_s=current_time, wait_times=wait_times, initial_wait=initial_wait,
            compute_time=compute_time, backend=backend,
            n_calc_tr=int(n_calc_tr), n_calc_pr=int(n_calc_pr),
        )

        if verbose:
            print(f"Navette {self.current_nav + 1}: "
                  f"translation {res.E_tr_kWh * 1000:.4f} Wh / {res.T_tr_s:.2f} s | "
                  f"préhension {res.E_pr_kWh * 1000:.4f} Wh / {res.T_pr_s:.2f} s | "
                  f"temps écoulé {res.T_total_s:.2f} s | "
                  f"total {res.E_total_kWh:.4f} kWh | "
                  f"calculé en {compute_time:.3f} s ({backend}, "
                  f"{n_calc_tr:,} translations calculées sur {n:,})")
        return res
