"""Moteur de chiffrement et de déchiffrement d'images RGB (Projet 8)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numba import njit

from src.chaos import ChaosElements, ChaosKey, generer_elements


@dataclass
class EncryptionResult:
    """Résultat complet d'un chiffrement d'image RGB."""

    encrypted_image: np.ndarray
    iv: int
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
    return int(somme_iv) % 256


@njit
def _diffuser(x_iv, cl, c, sb1, sb2):
    """Diffusion chaînée et substitution (parcours direct)."""
    y = np.empty_like(x_iv)
    y[0] = x_iv[0]
    for i in range(1, len(x_iv)):
        valeur = x_iv[i] ^ y[i - 1]
        y[i] = sb1[cl[i], valeur] if c[i // 3] == 0 else sb2[cl[i], valeur]
    return y


@njit
def _inverser_diffusion(y, cl, c, sb1_inv, sb2_inv):
    """Substitution inverse puis annulation du chaînage."""
    x_iv = np.empty_like(y)
    x_iv[0] = y[0]
    for i in range(len(y) - 1, 0, -1):
        valeur = sb1_inv[cl[i], y[i]] if c[i // 3] == 0 else sb2_inv[cl[i], y[i]]
        x_iv[i] = valeur ^ y[i - 1]
    return x_iv


def chiffrer_vecteur(x_original: np.ndarray, elements: ChaosElements) -> tuple[np.ndarray, int]:
    """Chiffre un vecteur 1D uint8 selon les étapes du Projet 8."""
    length = len(x_original)
    if length == 0 or length != len(elements.AL) or length != len(elements.CL):
        raise ValueError("Dimensions incompatibles entre le vecteur image et les éléments chaotiques.")
    if length != 3 * len(elements.C):
        raise ValueError("La longueur du vecteur C doit valoir L / 3.")

    x_pre = np.bitwise_xor(x_original, elements.AL)
    iv_val = calculer_iv(x_pre)

    x_iv = x_pre
    x_iv[0] ^= np.uint8(iv_val)

    y = _diffuser(x_iv, elements.CL, elements.C, elements.SB1, elements.SB2)
    return y, iv_val


def dechiffrer_vecteur(y_chiffre: np.ndarray, elements: ChaosElements) -> tuple[np.ndarray, int]:
    """Déchiffre un vecteur 1D uint8 et retrouve le vecteur original exact."""
    length = len(y_chiffre)
    if length == 0 or length != len(elements.AL) or length != len(elements.CL):
        raise ValueError("Dimensions incompatibles entre le vecteur chiffré et les éléments chaotiques.")
    if length != 3 * len(elements.C):
        raise ValueError("La longueur du vecteur C doit valoir L / 3.")

    x_iv_rec = _inverser_diffusion(
        y_chiffre, elements.CL, elements.C, elements.SB1_inv, elements.SB2_inv
    )
    iv_local = calculer_iv(x_iv_rec)

    x_pre_rec = x_iv_rec
    x_pre_rec[0] ^= np.uint8(iv_local)

    x_rec = np.bitwise_xor(x_pre_rec, elements.AL)
    return x_rec, iv_local


def chiffrer_image(
    image_rgb: np.ndarray,
    key: ChaosKey | None = None,
    elements: ChaosElements | None = None,
) -> tuple[EncryptionResult, ChaosElements]:
    """Chiffre une image RGB (N, M, 3) uint8 et retourne le résultat + les éléments."""
    if image_rgb.dtype != np.uint8:
        raise ValueError("Un tableau uint8 est requis pour préserver les octets.")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("L'image doit être au format RGB (N, M, 3).")

    height, width, _ = image_rgb.shape
    if elements is None:
        elements = generer_elements(height, width, key)

    x_flat = np.ascontiguousarray(image_rgb, dtype=np.uint8).reshape(-1)
    start = time.perf_counter()
    y_flat, iv_val = chiffrer_vecteur(x_flat, elements)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return (
        EncryptionResult(
            encrypted_image=y_flat.reshape(height, width, 3),
            iv=iv_val,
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
    if encrypted_rgb.dtype != np.uint8:
        raise ValueError("Un tableau uint8 est requis pour préserver les octets.")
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
