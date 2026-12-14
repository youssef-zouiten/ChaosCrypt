"""Moteur de chiffrement et de déchiffrement d'images RGB (Projet 8)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from src.chaos import ChaosElements, ChaosKey, generer_elements


@dataclass
class EncryptionResult:
    """Résultat complet d'un chiffrement d'image RGB."""

    encrypted_image: np.ndarray
    iv: int
    x_pre: np.ndarray
    x_iv: np.ndarray
    cipher_vector: np.ndarray
    elapsed_ms: float


@dataclass
class DecryptionResult:
    """Résultat complet d'un déchiffrement d'image RGB."""

    decrypted_image: np.ndarray
    iv_recomputed: int
    plain_vector: np.ndarray
    elapsed_ms: float


def calculer_iv(vecteur: np.ndarray) -> int:
    """Calcule la valeur d'initialisation IV (en excluant le premier pixel)."""
    if vecteur.ndim != 1 or len(vecteur) % 3 != 0:
        raise ValueError("Le vecteur doit être 1D et sa longueur multiple de 3.")

    pixels = vecteur.reshape(-1, 3)
    xor_rgb = pixels[:, 0] ^ pixels[:, 1] ^ pixels[:, 2]
    somme_iv = np.sum(xor_rgb[1:], dtype=np.uint64)
    return int(somme_iv % 256)


def chiffrer_vecteur(x_original: np.ndarray, elements: ChaosElements) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Chiffre un vecteur 1D uint8 selon les étapes du Projet 8."""
    length = len(x_original)
    if length == 0 or length != len(elements.AL) or length != len(elements.CL):
        raise ValueError("Dimensions incompatibles entre le vecteur image et les éléments chaotiques.")
    if length != 3 * len(elements.C):
        raise ValueError("La longueur du vecteur C doit valoir L / 3.")

    x_pre = np.bitwise_xor(x_original, elements.AL)
    iv_val = calculer_iv(x_pre)

    x_iv = x_pre.copy()
    x_iv[0] ^= np.uint8(iv_val)

    x_iv_list = x_iv.tolist()
    cl_list = elements.CL.tolist()
    c_list = elements.C.tolist()
    sb1_list = elements.SB1.tolist()
    sb2_list = elements.SB2.tolist()

    y_list = [0] * length
    prev = x_iv_list[0]
    y_list[0] = prev

    for i in range(1, length):
        valeur = x_iv_list[i] ^ prev
        ligne = cl_list[i]
        if c_list[i // 3] == 0:
            prev = sb1_list[ligne][valeur]
        else:
            prev = sb2_list[ligne][valeur]
        y_list[i] = prev

    return np.array(y_list, dtype=np.uint8), iv_val, x_pre, x_iv


def dechiffrer_vecteur(y_chiffre: np.ndarray, elements: ChaosElements) -> tuple[np.ndarray, int]:
    """Déchiffre un vecteur 1D uint8 et retrouve le vecteur original exact."""
    length = len(y_chiffre)
    if length == 0 or length != len(elements.AL) or length != len(elements.CL):
        raise ValueError("Dimensions incompatibles entre le vecteur chiffré et les éléments chaotiques.")
    if length != 3 * len(elements.C):
        raise ValueError("La longueur du vecteur C doit valoir L / 3.")

    y_list = y_chiffre.tolist()
    cl_list = elements.CL.tolist()
    c_list = elements.C.tolist()
    sb1_inv_list = elements.SB1_inv.tolist()
    sb2_inv_list = elements.SB2_inv.tolist()

    x_iv_list = [0] * length
    x_iv_list[0] = y_list[0]

    for i in range(length - 1, 0, -1):
        ligne = cl_list[i]
        y_i = y_list[i]
        if c_list[i // 3] == 0:
            valeur = sb1_inv_list[ligne][y_i]
        else:
            valeur = sb2_inv_list[ligne][y_i]
        x_iv_list[i] = valeur ^ y_list[i - 1]

    x_iv_rec = np.array(x_iv_list, dtype=np.uint8)
    iv_local = calculer_iv(x_iv_rec)

    x_pre_rec = x_iv_rec.copy()
    x_pre_rec[0] ^= np.uint8(iv_local)

    x_rec = np.bitwise_xor(x_pre_rec, elements.AL)
    return x_rec, iv_local


def chiffrer_image(
    image_rgb: np.ndarray,
    key: ChaosKey | None = None,
    elements: ChaosElements | None = None,
) -> tuple[EncryptionResult, ChaosElements]:
    """Chiffre une image RGB (N, M, 3) uint8 et retourne le résultat + les éléments."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("L'image doit être au format RGB (N, M, 3).")

    height, width, _ = image_rgb.shape
    if elements is None:
        elements = generer_elements(height, width, key)

    x_flat = np.ascontiguousarray(image_rgb, dtype=np.uint8).reshape(-1)
    start = time.perf_counter()
    y_flat, iv_val, x_pre, x_iv = chiffrer_vecteur(x_flat, elements)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return (
        EncryptionResult(
            encrypted_image=y_flat.reshape(height, width, 3),
            iv=iv_val,
            x_pre=x_pre,
            x_iv=x_iv,
            cipher_vector=y_flat,
            elapsed_ms=elapsed_ms,
        ),
        elements,
    )


def dechiffrer_image(
    encrypted_rgb: np.ndarray,
    key: ChaosKey | None = None,
    elements: ChaosElements | None = None,
) -> tuple[DecryptionResult, ChaosElements]:
    """Déchiffre une image RGB chiffrée (N, M, 3) uint8."""
    if encrypted_rgb.ndim != 3 or encrypted_rgb.shape[2] != 3:
        raise ValueError("L'image chiffrée doit être au format RGB (N, M, 3).")

    height, width, _ = encrypted_rgb.shape
    if elements is None:
        elements = generer_elements(height, width, key)

    y_flat = np.ascontiguousarray(encrypted_rgb, dtype=np.uint8).reshape(-1)
    start = time.perf_counter()
    x_rec, iv_local = dechiffrer_vecteur(y_flat, elements)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return (
        DecryptionResult(
            decrypted_image=x_rec.reshape(height, width, 3),
            iv_recomputed=iv_local,
            plain_vector=x_rec,
            elapsed_ms=elapsed_ms,
        ),
        elements,
    )
