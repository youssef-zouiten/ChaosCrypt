"""Modules d'évaluation statistique, différentielle et cryptographique (Projet 8)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from src.chaos import ChaosElements, ChaosKey, generer_elements, validate_key
from src.cipher import chiffrer_image, dechiffrer_image
from src.samples import apercu

CANAUX = ["R", "G", "B"]
DIRECTIONS = ["Horizontale", "Verticale", "Diagonale"]


@njit
def _compter_ecarts(a, b):
    compte = np.zeros(256, dtype=np.int64)
    for i in range(len(a)):
        compte[abs(np.int64(a[i]) - np.int64(b[i]))] += 1
    return compte


def histogramme_ecarts(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compte les écarts absolus |a - b| de deux tableaux uint8 de même forme."""
    if a.shape != b.shape:
        raise ValueError("Les deux tableaux doivent avoir les mêmes dimensions.")
    return _compter_ecarts(np.ascontiguousarray(a).reshape(-1), np.ascontiguousarray(b).reshape(-1))


def calcul_entropie(canal: np.ndarray) -> float:
    """Calcule l'entropie de Shannon (en bits) pour un canal 8 bits."""
    histogramme = np.bincount(canal.ravel(), minlength=256)
    probabilites = histogramme / canal.size
    probabilites = probabilites[probabilites > 0]
    return float(-np.sum(probabilites * np.log2(probabilites)))


def analyser_entropie_rgb(original: np.ndarray, encrypted: np.ndarray) -> pd.DataFrame:
    """Compare l'entropie de Shannon des trois canaux RGB avant et après chiffrement."""
    rows = []
    for c, nom_canal in enumerate(CANAUX):
        h_orig = calcul_entropie(original[:, :, c])
        h_enc = calcul_entropie(encrypted[:, :, c])
        rows.append(
            {
                "Canal": nom_canal,
                "Entropie originale (bits)": h_orig,
                "Entropie chiffrée (bits)": h_enc,
                "Écart à 8 bits": 8.0 - h_enc,
            }
        )
    return pd.DataFrame(rows)


def paires_adjacentes(canal: np.ndarray, direction: str) -> tuple[np.ndarray, np.ndarray]:
    """Extrait les paires de pixels adjacents dans la direction donnée."""
    if direction == "Horizontale":
        x = canal[:, :-1]
        y = canal[:, 1:]
    elif direction == "Verticale":
        x = canal[:-1, :]
        y = canal[1:, :]
    elif direction == "Diagonale":
        x = canal[:-1, :-1]
        y = canal[1:, 1:]
    else:
        raise ValueError(f"Direction inconnue : {direction}")
    return x.ravel(), y.ravel()


def analyser_correlations(
    original: np.ndarray,
    encrypted: np.ndarray,
    n_pairs: int = 3000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Calcule les coefficients de corrélation H/V/D sur n_pairs paires par canal."""
    rng = np.random.default_rng(seed)
    rows = []
    samples_plot: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for direction in DIRECTIONS:
        x_ref, _ = paires_adjacentes(original[:, :, 0], direction)
        total = len(x_ref)
        if total == 0:  # image d'une seule ligne ou d'une seule colonne
            for canal in CANAUX:
                rows.append({"Direction": direction, "Canal": canal, "Corrélation originale": float("nan"),
                             "Corrélation chiffrée": float("nan"), "Paires": 0})
                vide = np.empty(0, dtype=np.uint8)
                samples_plot[(direction, canal)] = (vide, vide, vide, vide)
            continue
        count = min(n_pairs, total)
        indices = rng.choice(total, size=count, replace=False)

        for c, canal in enumerate(CANAUX):
            x_o, y_o = paires_adjacentes(original[:, :, c], direction)
            x_c, y_c = paires_adjacentes(encrypted[:, :, c], direction)

            xo_s, yo_s = x_o[indices], y_o[indices]
            xc_s, yc_s = x_c[indices], y_c[indices]

            corr_o = float(np.corrcoef(xo_s.astype(float), yo_s.astype(float))[0, 1]) if np.std(xo_s) > 0 and np.std(yo_s) > 0 else float("nan")
            corr_c = float(np.corrcoef(xc_s.astype(float), yc_s.astype(float))[0, 1]) if np.std(xc_s) > 0 and np.std(yc_s) > 0 else float("nan")

            rows.append(
                {
                    "Direction": direction,
                    "Canal": canal,
                    "Corrélation originale": corr_o,
                    "Corrélation chiffrée": corr_c,
                    "Paires": count,
                }
            )
            samples_plot[(direction, canal)] = (xo_s, yo_s, xc_s, yc_s)

    return pd.DataFrame(rows), samples_plot


def evaluer_reconstruction(original: np.ndarray, decrypted: np.ndarray) -> dict[str, Any]:
    """Évalue la fidélité de reconstruction entre l'image originale et déchiffrée."""
    # L'histogramme des écarts évite de convertir toute l'image en float64.
    ecarts = histogramme_ecarts(original, decrypted)
    niveaux = np.arange(256, dtype=np.float64)
    mse = float(np.sum(ecarts * niveaux**2) / original.size)
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0**2) / mse))
    erreur_max = float(np.flatnonzero(ecarts)[-1])
    nb_diff = int(original.size - ecarts[0])
    taux_rec = float(ecarts[0] / original.size * 100.0)

    return {
        "MSE": mse,
        "PSNR (dB)": psnr,
        "Erreur maximale": erreur_max,
        "Composantes différentes": nb_diff,
        "Reconstruction (%)": taux_rec,
    }


def calcul_npcr_uaci(c1: np.ndarray, c2: np.ndarray) -> tuple[float, float]:
    """Calcule les indicateurs différentiels NPCR (%) et UACI (%)."""
    ecarts = histogramme_ecarts(c1, c2)
    npcr = float((c1.size - ecarts[0]) / c1.size * 100.0)
    uaci = float(np.sum(ecarts * np.arange(256)) / (255.0 * c1.size) * 100.0)
    return npcr, uaci


def analyser_differentiel_detail(
    image_rgb: np.ndarray,
    encrypted_rgb: np.ndarray,
    iv_original: int,
    elements: ChaosElements,
    pixel_index: int | None = None,
    channel_index: int = 2,
    bit_index: int = 0,
) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Modifie un bit dans l'image originale et mesure NPCR/UACI global et par canal."""
    height, width, _ = image_rgb.shape
    total_pixels = height * width
    if pixel_index is None:
        pixel_index = total_pixels - 1
    if not (0 <= pixel_index < total_pixels):
        raise ValueError(f"L'indice du pixel doit être compris entre 0 et {total_pixels - 1}.")
    if channel_index not in (0, 1, 2):
        raise ValueError("Le canal doit être 0 (R), 1 (G) ou 2 (B).")
    if not (0 <= bit_index <= 7):
        raise ValueError("Le bit doit être compris entre 0 et 7.")

    x_mod = np.ascontiguousarray(image_rgb, dtype=np.uint8).reshape(-1).copy()
    x_mod[3 * pixel_index + channel_index] ^= np.uint8(1 << bit_index)
    img_mod = x_mod.reshape(height, width, 3)

    enc_mod, _ = chiffrer_image(img_mod, elements=elements)
    ic_mod = enc_mod.encrypted_image

    npcr_g, uaci_g = calcul_npcr_uaci(encrypted_rgb, ic_mod)
    rows = [
        {
            "Portée": "Global",
            "IV original": iv_original,
            "IV modifié": enc_mod.iv,
            "NPCR (%)": npcr_g,
            "UACI (%)": uaci_g,
        }
    ]
    for c, nom in enumerate(CANAUX):
        npcr_c, uaci_c = calcul_npcr_uaci(encrypted_rgb[:, :, c], ic_mod[:, :, c])
        rows.append(
            {
                "Portée": f"Canal {nom}",
                "IV original": iv_original,
                "IV modifié": enc_mod.iv,
                "NPCR (%)": npcr_c,
                "UACI (%)": uaci_c,
            }
        )

    diff_map = np.maximum(encrypted_rgb, ic_mod) - np.minimum(encrypted_rgb, ic_mod)
    return pd.DataFrame(rows), diff_map, enc_mod.iv


def analyser_positions_differentielles(
    image_rgb: np.ndarray,
    encrypted_rgb: np.ndarray,
    elements: ChaosElements,
) -> pd.DataFrame:
    """Teste la sensibilité différentielle sur le premier, le central et le dernier pixel."""
    height, width, _ = image_rgb.shape
    total_pixels = height * width
    positions = {
        "Premier pixel": 0,
        "Pixel central": total_pixels // 2,
        "Dernier pixel": total_pixels - 1,
    }
    rows = []
    for nom_pos, idx in positions.items():
        x_mod = np.ascontiguousarray(image_rgb, dtype=np.uint8).reshape(-1).copy()
        x_mod[3 * idx + 2] ^= np.uint8(1)
        enc_mod, _ = chiffrer_image(x_mod.reshape(height, width, 3), elements=elements)
        npcr, uaci = calcul_npcr_uaci(encrypted_rgb, enc_mod.encrypted_image)
        rows.append(
            {
                "Position": nom_pos,
                "IV modifié": enc_mod.iv,
                "NPCR (%)": npcr,
                "UACI (%)": uaci,
            }
        )
    return pd.DataFrame(rows)


def analyser_sensibilite_cles(
    image_rgb: np.ndarray,
    encrypted_rgb: np.ndarray,
    key: ChaosKey,
    delta: float = 1e-14,
    params: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Teste la sensibilité du chiffrement et du déchiffrement à une perturbation delta."""
    if params is None:
        params = ["x0", "r", "v0", "q_tent", "w0", "p"]

    height, width, _ = image_rgb.shape
    rows = []
    wrong_images: dict[str, np.ndarray] = {}

    for param in params:
        base_val = getattr(key, param)
        # Pour r = 4.0, un delta positif dépasse le domaine ]0, 4], on applique -delta
        step = -abs(delta) if (param == "r" and base_val + delta > 4.0) else delta
        new_val = base_val + step
        mod_key = replace(key, **{param: new_val})

        try:
            validate_key(mod_key)
        except ValueError:
            rows.append(
                {
                    "Paramètre": param,
                    "Perturbation": step,
                    "NPCR chiffrés (%)": float("nan"),
                    "UACI chiffrés (%)": float("nan"),
                    "Erreur déchiffrement (%)": float("nan"),
                    "Statut": "Hors domaine",
                }
            )
            continue

        if new_val == base_val:
            rows.append(
                {
                    "Paramètre": param,
                    "Perturbation": step,
                    "NPCR chiffrés (%)": 0.0,
                    "UACI chiffrés (%)": 0.0,
                    "Erreur déchiffrement (%)": 0.0,
                    "Statut": "Sous précision float64",
                }
            )
            continue

        elems_mod = generer_elements(height, width, mod_key)
        enc_mod, _ = chiffrer_image(image_rgb, elements=elems_mod)
        dec_wrong, _ = dechiffrer_image(encrypted_rgb, elements=elems_mod)

        npcr, uaci = calcul_npcr_uaci(encrypted_rgb, enc_mod.encrypted_image)
        err_pct = float(np.count_nonzero(dec_wrong.decrypted_image != image_rgb) / image_rgb.size * 100.0)

        rows.append(
            {
                "Paramètre": param,
                "Perturbation": step,
                "NPCR chiffrés (%)": npcr,
                "UACI chiffrés (%)": uaci,
                "Erreur déchiffrement (%)": err_pct,
                "Statut": "Reconstruction exacte" if err_pct == 0.0 else "Échec attendu",
            }
        )
        wrong_images[param] = apercu(dec_wrong.decrypted_image)

    return pd.DataFrame(rows), wrong_images


def analyser_espace_cles(precision_exp: int = 14) -> pd.DataFrame:
    """Calcule l'espace nominal des clés pour 4, 5 et 6 paramètres variables."""
    q_grid = 10**precision_exp
    n_x0 = q_grid - 1
    n_v0 = q_grid - 1
    n_w0 = q_grid - 1
    n_q_tent = q_grid - 1
    n_p = q_grid // 2 - 1
    n_r = 43 * q_grid // 100 + 1

    s1 = n_x0 * n_v0 * n_w0 * n_p
    s2 = s1 * n_q_tent
    s3 = s2 * n_r
    seuil = 2**100

    return pd.DataFrame(
        {
            "Scénario": [
                "r et q_tent fixes (4 paramètres)",
                "r fixe (5 paramètres)",
                "Six paramètres variables",
            ],
            "Paramètres variables": [4, 5, 6],
            "Espace nominal": [f"{float(s1):.3e}", f"{float(s2):.3e}", f"{float(s3):.3e}"],
            "Taille (bits)": [math.log2(s1), math.log2(s2), math.log2(s3)],
            "Supérieur à 2^100": [s1 > seuil, s2 > seuil, s3 > seuil],
        }
    )
