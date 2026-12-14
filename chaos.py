"""Module de génération des séquences chaotiques, permutations et S-Box."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, chisquare


@dataclass
class ChaosKey:
    """Clé secrète composée des paramètres des trois cartes chaotiques."""

    x0: float = 0.2
    r: float = 4.0
    v0: float = 0.3141592653589793
    q_tent: float = 0.49
    w0: float = 0.35
    p: float = 0.4

    def to_dict(self) -> dict[str, float]:
        """Retourne les paramètres de la clé sous forme de dictionnaire."""
        return asdict(self)


@dataclass
class ChaosElements:
    """Éléments dérivés d'une clé pour une image de dimensions (N, M)."""

    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    AL: np.ndarray
    BL: np.ndarray
    CL: np.ndarray
    C: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    SB1: np.ndarray
    SB2: np.ndarray
    SB1_inv: np.ndarray
    SB2_inv: np.ndarray


def validate_key(key: ChaosKey) -> None:
    """Valide les domaines mathématiques des paramètres de la clé."""
    if not (0.0 < key.x0 < 1.0):
        raise ValueError("x0 doit appartenir à l'intervalle ouvert ]0, 1[.")
    if not (0.0 < key.r <= 4.0):
        raise ValueError("r doit appartenir à l'intervalle ]0, 4].")
    if not (0.0 < key.v0 < 1.0):
        raise ValueError("v0 doit appartenir à l'intervalle ouvert ]0, 1[.")
    if not (0.0 < key.q_tent < 1.0):
        raise ValueError("q_tent doit appartenir à l'intervalle ouvert ]0, 1[.")
    if not (0.0 < key.w0 < 1.0):
        raise ValueError("w0 doit appartenir à l'intervalle ouvert ]0, 1[.")
    if not (0.0 < key.p < 0.5):
        raise ValueError("p doit appartenir à l'intervalle ouvert ]0, 0.5[.")


def logistic_map(x0: float, r: float, size: int) -> np.ndarray:
    """Génère une séquence chaotique via la carte logistique."""
    if size <= 0:
        raise ValueError("La taille de la séquence doit être strictement positive.")
    u = np.zeros(size, dtype=np.float64)
    u_list = [0.0] * size
    curr = float(x0)
    u_list[0] = curr
    r_f = float(r)
    for i in range(1, size):
        curr = r_f * curr * (1.0 - curr)
        u_list[i] = curr
    u[:] = u_list
    return u


def tent_map(v0: float, size: int, q: float = 0.49) -> np.ndarray:
    """Génère une séquence chaotique via la carte tente asymétrique (Skew Tent Map)."""
    if not (0.0 < v0 < 1.0):
        raise ValueError("v0 doit appartenir à ]0, 1[.")
    if not (0.0 < q < 1.0):
        raise ValueError("q doit appartenir à ]0, 1[.")
    if size <= 0:
        raise ValueError("La taille de la séquence doit être strictement positive.")

    v = np.zeros(size, dtype=np.float64)
    v_list = [0.0] * size
    curr = float(v0)
    v_list[0] = curr
    q_f = float(q)
    one_minus_q = 1.0 - q_f
    for i in range(1, size):
        if curr < q_f:
            curr = curr / q_f
        else:
            curr = (1.0 - curr) / one_minus_q
        v_list[i] = curr
    v[:] = v_list
    return v


def pwlcm(w0: float, p: float, size: int) -> np.ndarray:
    """Génère une séquence chaotique via la carte PWLCM."""
    if not (0.0 < w0 < 1.0):
        raise ValueError("w0 doit appartenir à ]0, 1[.")
    if not (0.0 < p < 0.5):
        raise ValueError("p doit appartenir à ]0, 0.5[.")
    if size <= 0:
        raise ValueError("La taille de la séquence doit être strictement positive.")

    w = np.zeros(size, dtype=np.float64)
    w_list = [0.0] * size
    curr = float(w0)
    w_list[0] = curr
    p_f = float(p)
    half_minus_p = 0.5 - p_f
    one_minus_p = 1.0 - p_f
    for i in range(1, size):
        if 0.0 <= curr < p_f:
            curr = curr / p_f
        elif p_f <= curr < 0.5:
            curr = (curr - p_f) / half_minus_p
        elif 0.5 <= curr < one_minus_p:
            curr = (one_minus_p - curr) / half_minus_p
        else:
            curr = (1.0 - curr) / p_f
        w_list[i] = curr
    w[:] = w_list
    return w


def generer_elements(height: int, width: int, key: ChaosKey | None = None) -> ChaosElements:
    """Génère les séquences, vecteurs AL/BL/CL, contrôle C, permutations et S-Box."""
    if key is None:
        key = ChaosKey()
    validate_key(key)

    length = 3 * height * width
    if length < 256:
        raise ValueError(
            "L'image doit contenir au moins 86 pixels (3 * N * M >= 256) pour construire les permutations."
        )

    u = logistic_map(key.x0, key.r, length)
    v = tent_map(key.v0, length, key.q_tent)
    w = pwlcm(key.w0, key.p, length)

    al = (np.floor(u * 10**14) % 256).astype(np.uint8)
    bl = (np.floor(v * 10**14) % 256).astype(np.uint8)
    cl = (np.floor(w * 10**14) % 256).astype(np.uint8)

    c_ctrl = (u[: height * width] >= w[: height * width]).astype(np.uint8)

    p1 = np.argsort(al[:256], kind="stable").astype(np.uint8)
    p2 = np.argsort(bl[:256], kind="stable").astype(np.uint8)

    sb1 = np.zeros((256, 256), dtype=np.uint8)
    sb2 = np.zeros((256, 256), dtype=np.uint8)
    sb1[0] = p1
    sb2[0] = p2

    for i in range(1, 256):
        sb1[i] = np.roll(sb1[i - 1], -int(al[i]))
        sb2[i] = np.roll(sb2[i - 1], -int(bl[i]))

    sb1_inv = np.argsort(sb1, axis=1).astype(np.uint8)
    sb2_inv = np.argsort(sb2, axis=1).astype(np.uint8)

    return ChaosElements(
        u=u,
        v=v,
        w=w,
        AL=al,
        BL=bl,
        CL=cl,
        C=c_ctrl,
        P1=p1,
        P2=p2,
        SB1=sb1,
        SB2=sb2,
        SB1_inv=sb1_inv,
        SB2_inv=sb2_inv,
    )


def analyser_sequence(sequence: np.ndarray, nom: str) -> dict[str, Any]:
    """Calcule les statistiques descriptives d'une séquence chaotique."""
    taille = len(sequence)
    nb_zeros = int(np.count_nonzero(sequence == 0))
    nb_uniques = int(len(np.unique(sequence)))
    diversite = 100.0 * nb_uniques / taille
    correlation = float(np.corrcoef(sequence[:-1], sequence[1:])[0, 1]) if taille > 1 else 0.0

    return {
        "Carte chaotique": nom,
        "Taille": taille,
        "Valeurs nulles": nb_zeros,
        "Valeurs distinctes": nb_uniques,
        "Diversité (%)": diversite,
        "Minimum": float(np.min(sequence)),
        "Maximum": float(np.max(sequence)),
        "Moyenne": float(np.mean(sequence)),
        "Écart-type": float(np.std(sequence)),
        "Corrélation": correlation,
    }


def analyser_vecteur(vecteur: np.ndarray, nom: str) -> dict[str, Any]:
    """Calcule les statistiques descriptives et l'entropie d'un vecteur d'octets."""
    histogramme = np.bincount(vecteur, minlength=256)
    probabilites = histogramme / len(vecteur)
    p_non_nulles = probabilites[probabilites > 0]
    entropie = float(-np.sum(p_non_nulles * np.log2(p_non_nulles)))
    correlation = (
        float(np.corrcoef(vecteur[:-1], vecteur[1:])[0, 1]) if len(vecteur) > 1 else 0.0
    )

    return {
        "Vecteur": nom,
        "Taille": len(vecteur),
        "Minimum": int(np.min(vecteur)),
        "Maximum": int(np.max(vecteur)),
        "Valeurs distinctes": int(len(np.unique(vecteur))),
        "Moyenne": float(np.mean(vecteur)),
        "Écart-type": float(np.std(vecteur)),
        "Entropie (bits)": entropie,
        "Corrélation": correlation,
    }


def test_chi2_vecteurs(elements: ChaosElements, alpha: float = 0.05) -> pd.DataFrame:
    """Exécute le test d'adéquation du Khi-deux d'uniformité sur AL, BL et CL."""
    ddl = 255
    valeur_critique = float(chi2.ppf(1.0 - alpha, ddl))
    rows = []
    for vecteur, nom in zip([elements.AL, elements.BL, elements.CL], ["AL", "BL", "CL"]):
        observes = np.bincount(vecteur, minlength=256)
        attendus = np.full(256, len(vecteur) / 256.0)
        statistique, p_value = chisquare(observes, f_exp=attendus)
        rows.append(
            {
                "Vecteur": nom,
                "Khi-deux": float(statistique),
                "Valeur critique": valeur_critique,
                "p-value": float(p_value),
                "Décision": "H0 non rejetée (uniforme)" if p_value >= alpha else "H0 rejetée",
            }
        )
    return pd.DataFrame(rows)
